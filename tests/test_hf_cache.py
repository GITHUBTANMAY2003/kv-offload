"""Phase 6 tests: Qwen2.5-0.5B on our BlockManager.

Two separate questions:

* Does offloading change anything? Compare with our own cache with every block on the GPU: same block
  size, same prefill chunks. Offloading only copies bytes, so tokens *and* logits must be bit-identical,
  in fp16 too.
* Is our cache right at all? Compare with Hugging Face's default cache, but only where rounding cannot
  change the answer. We prefill the prompt block by block; Hugging Face does it in one pass. Same maths,
  but the matrices have other shapes, so fp16 results differ in the last bits (logits by up to about
  0.1), enough to flip a close greedy choice: this happened on a T4, between two tokens 0.05 apart. So
  either Hugging Face's cache gets the same prefill chunks, or both run in float32 (logits differ by
  about 0.0001).

Skipped if transformers is missing or the model is not already downloaded. To download it once:
    hf download Qwen/Qwen2.5-0.5B
"""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from kvoff.hf_cache import OffloadedCache, generate_greedy, generate_hf_offloaded  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
BS = 16
NEW = 24
PROMPT = ("The lighthouse keeper climbed the stairs every evening to light the lamp. One night in winter the "
          "storm was so strong that the windows broke, and he had to keep the flame alive with his own coat. "
          "In the morning a ship's captain came to thank him, and the keeper said")
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(attention, dtype=torch.float32 if DEVICE == "cpu" else torch.float16):
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation=attention,
                                                     local_files_only=True)
    except OSError:
        pytest.skip(f"{MODEL} is not downloaded")
    return model.to(DEVICE).eval()


def run(model, prompt, gpu, cpu=0, ssd=0, **options):
    """Generate with our cache. Returns (tokens, logits of every new token, manager stats)."""
    with OffloadedCache(model, gpu, cpu, ssd, block_size=BS, **options) as cache:
        out = generate_greedy(model, prompt, NEW, cache, return_dict_in_generate=True, output_logits=True)
        return out.sequences, torch.stack(out.logits), cache.manager.stats


def assert_identical(got, expected):
    """Offloading only copies bytes, so there is no tolerance: same tokens, and every logit bit-identical."""
    assert torch.equal(got[0], expected[0]), "offloading changed the tokens"
    assert torch.equal(got[1], expected[1]), "offloading changed the logits"


@pytest.fixture(scope="module")
def model():
    return load("sdpa")


@pytest.fixture(scope="module")
def prompt():
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except OSError:
        pytest.skip(f"{MODEL} is not downloaded")
    return tokenizer(PROMPT, return_tensors="pt").input_ids.to(DEVICE)


@pytest.fixture(scope="module")
def n_blocks(prompt):
    n = -(-(prompt.shape[1] + NEW) // BS)
    assert n >= 5, "the prompt must span enough blocks to spill"
    return n


@pytest.fixture(scope="module")
def all_on_gpu(model, prompt, n_blocks):
    """The reference for offloading: our cache, same block size and prefill chunks, nothing ever moves."""
    result = run(model, prompt, n_blocks)
    stats = result[2]
    assert stats.reads > 0 and stats.misses == 0 and not stats.moved_blocks
    return result


# 1. Our cache is right: everything on the GPU against Hugging Face's default cache.
def test_all_on_gpu_matches_default_cache_with_same_prefill_chunks(model, prompt, n_blocks):
    expected = generate_greedy(model, prompt, NEW, prefill_chunk_size=BS)
    got, stats = generate_hf_offloaded(model, prompt, NEW, gpu_blocks=n_blocks, block_size=BS)
    assert torch.equal(got, expected)
    assert stats.reads > 0 and stats.misses == 0


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
def test_all_on_gpu_matches_default_cache_in_float32(prompt, n_blocks, attention):
    model = load(attention, torch.float32)
    expected = generate_greedy(model, prompt, NEW)  # one-pass prefill, as Hugging Face does by default
    got, _ = generate_hf_offloaded(model, prompt, NEW, gpu_blocks=n_blocks, block_size=BS)
    assert torch.equal(got, expected)


# 2. Small GPU budget, the rest in RAM: identical to everything on the GPU.
@pytest.mark.parametrize("prefetch", [False, True])
def test_ram_spill_is_identical_to_all_on_gpu(model, prompt, all_on_gpu, n_blocks, prefetch):
    got = run(model, prompt, gpu=2, cpu=n_blocks - 2, policy="lru", prefetch=prefetch)
    assert_identical(got, all_on_gpu)
    stats = got[2]
    assert stats.found_in["cpu"] > 0, "the budget is too small for the sequence, so some reads must come from RAM"
    assert (stats.prefetch_hits + stats.prefetch_late > 0) == prefetch


# 3. Small GPU budget, one block in RAM, the rest on SSD: identical to everything on the GPU.
@pytest.mark.parametrize("prefetch", [False, True])
def test_ssd_spill_is_identical_to_all_on_gpu(model, prompt, all_on_gpu, n_blocks, prefetch, tmp_path):
    got = run(model, prompt, gpu=2, cpu=1, ssd=n_blocks - 3, policy="lru", prefetch=prefetch, scratch_dir=tmp_path)
    assert_identical(got, all_on_gpu)
    assert got[2].found_in["ssd"] > 0
    assert not list(tmp_path.iterdir()), "the SSD file is deleted at the end"


# 4. Cache size: 2 (K and V) x layers x key/value heads x head size x bytes per element.
def test_bytes_per_token_matches_the_formula(model, prompt, n_blocks):
    cfg = model.config
    head_size = cfg.hidden_size // cfg.num_attention_heads
    formula = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_size * model.dtype.itemsize
    with OffloadedCache(model, gpu_blocks=n_blocks, block_size=BS) as cache:
        generate_greedy(model, prompt, NEW, cache)
        mgr = cache.manager
        assert mgr.bytes_per_block == formula * BS
        assert sum(mgr.used_bytes().values()) == formula * BS * len(mgr.block_table(cache.seq_id))
        assert cache.get_seq_length() == prompt.shape[1] + NEW - 1  # the last new token is never fed back


# 5. The h2o policy: needs eager attention, changes nothing in the output, and really receives scores.
def test_h2o_is_identical_to_all_on_gpu_with_eager_attention(model, prompt, n_blocks):
    with pytest.raises(ValueError, match="eager"):
        OffloadedCache(model, gpu_blocks=2, cpu_blocks=n_blocks - 2, policy="h2o")
    eager = load("eager")
    expected = run(eager, prompt, n_blocks)  # LRU with no evictions: also shows the score hooks change nothing
    with OffloadedCache(eager, gpu_blocks=3, cpu_blocks=n_blocks - 3, policy="h2o", block_size=BS) as cache:
        out = generate_greedy(eager, prompt, NEW, cache, return_dict_in_generate=True, output_logits=True)
        scores = cache.manager.policy.scores
        assert cache.manager.stats.misses > 0
        assert any(s > 0 for s in scores.values()), "no attention weights reached the policy"
    assert_identical((out.sequences, torch.stack(out.logits)), expected)
    assert not any(layer.self_attn._forward_hooks for layer in eager.model.layers), "hooks must be removed"
