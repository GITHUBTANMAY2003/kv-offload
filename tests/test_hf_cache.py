"""Phase 6 tests: Qwen2.5-0.5B on our BlockManager gives exactly Hugging Face's own output.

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


def load(attention):
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation=attention,
                                                     local_files_only=True)
    except OSError:
        pytest.skip(f"{MODEL} is not downloaded")
    return model.to(DEVICE).eval()


@pytest.fixture(scope="module")
def model():
    return load("sdpa")


@pytest.fixture(scope="module")
def prompt(model):
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)(PROMPT, return_tensors="pt").input_ids.to(DEVICE)


@pytest.fixture(scope="module")
def expected(model, prompt):
    """Hugging Face's default cache and default one-pass prefill."""
    return generate_greedy(model, prompt, NEW)


@pytest.fixture(scope="module")
def n_blocks(prompt):
    n = -(-(prompt.shape[1] + NEW) // BS)
    assert n >= 5, "the prompt must span enough blocks to spill"
    return n


# 1. Everything on the GPU.
def test_all_on_gpu_matches_default_cache(model, prompt, expected, n_blocks):
    got, stats = generate_hf_offloaded(model, prompt, NEW, gpu_blocks=n_blocks, block_size=BS)
    assert torch.equal(got, expected)
    assert stats.reads > 0 and stats.misses == 0


# 2. Small GPU budget, the rest in RAM.
@pytest.mark.parametrize("prefetch", [False, True])
def test_ram_spill_matches_default_cache(model, prompt, expected, n_blocks, prefetch):
    got, stats = generate_hf_offloaded(model, prompt, NEW, gpu_blocks=2, cpu_blocks=n_blocks - 2,
                                       policy="lru", prefetch=prefetch, block_size=BS)
    assert torch.equal(got, expected)
    assert stats.found_in["cpu"] > 0, "the budget is too small for the sequence, so some reads must come from RAM"
    assert (stats.prefetch_hits + stats.prefetch_late > 0) == prefetch


# 3. Small GPU budget, one block in RAM, the rest on SSD.
@pytest.mark.parametrize("prefetch", [False, True])
def test_ssd_spill_matches_default_cache(model, prompt, expected, n_blocks, prefetch, tmp_path):
    got, stats = generate_hf_offloaded(model, prompt, NEW, gpu_blocks=2, cpu_blocks=1, ssd_blocks=n_blocks - 3,
                                       policy="lru", prefetch=prefetch, block_size=BS, scratch_dir=tmp_path)
    assert torch.equal(got, expected)
    assert stats.found_in["ssd"] > 0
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


# The h2o policy: needs eager attention, stays exact, and really receives scores.
def test_h2o_matches_default_cache_with_eager_attention(model, prompt, n_blocks):
    with pytest.raises(ValueError, match="eager"):
        OffloadedCache(model, gpu_blocks=2, cpu_blocks=n_blocks - 2, policy="h2o")
    eager = load("eager")
    expected = generate_greedy(eager, prompt, NEW)
    with OffloadedCache(eager, gpu_blocks=3, cpu_blocks=n_blocks - 3, policy="h2o", block_size=BS) as cache:
        got = generate_greedy(eager, prompt, NEW, cache)
        scores = cache.manager.policy.scores
        assert cache.manager.stats.misses > 0
        assert any(s > 0 for s in scores.values()), "no attention weights reached the policy"
    assert torch.equal(got, expected)
    assert not any(layer.self_attn._forward_hooks for layer in eager.model.layers), "hooks must be removed"
