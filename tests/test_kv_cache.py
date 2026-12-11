"""Phase 2 tests: the naive KV cache must not change what the model computes.

Run on CPU in float32 so comparisons are deterministic.
"""

from pathlib import Path

import pytest
import torch

from kvoff.cache.naive import KVCache
from kvoff.model.tiny_gpt import CharTokenizer, TinyGPT, TinyGPTConfig, generate, generate_cached

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "tiny_gpt.pt"


def make_model(seed: int = 0) -> TinyGPT:
    """Small random model with the full 128-token context."""
    torch.manual_seed(seed)
    config = TinyGPTConfig(vocab_size=40, block_size=128, n_layer=3, n_head=4, n_embd=32, dropout=0.0)
    model = TinyGPT(config).eval()
    # The default 0.02 init gives nearly flat logits, where argmax can flip on
    # float rounding. A larger output head makes greedy choices clear-cut.
    torch.nn.init.normal_(model.head.weight, std=1.0)
    return model


@pytest.mark.parametrize("prompt_len", [1, 7, 32, 100, 127])
def test_greedy_cached_matches_uncached_up_to_block_size(prompt_len):
    model = make_model()
    torch.manual_seed(prompt_len)
    prompt = torch.randint(0, model.config.vocab_size, (1, prompt_len))
    new = model.config.block_size - prompt_len  # total length == block_size exactly

    expected = generate(model, prompt, max_new_tokens=new, temperature=0)
    got = generate_cached(model, prompt, max_new_tokens=new, temperature=0)
    assert got.shape == (1, model.config.block_size)
    assert torch.equal(got, expected)


def test_sampled_cached_matches_uncached_with_same_seed():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3, 4]])
    expected = generate(model, prompt, 60, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(7))
    got = generate_cached(model, prompt, 60, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(7))
    assert torch.equal(got, expected)


def test_prefill_then_one_token_matches_full_forward():
    model = make_model()
    seq = torch.randint(0, model.config.vocab_size, (2, 21))  # batch of 2
    prompt, last = seq[:, :-1], seq[:, -1:]

    with torch.no_grad():
        full_logits, _ = model(seq)  # (2, 21, V), no cache
        cache = KVCache(model.config.n_layer)
        prefill_logits, _ = model(prompt, cache=cache, start_pos=0)  # (2, 20, V)
        step_logits, _ = model(last, cache=cache, start_pos=prompt.shape[1])  # (2, 1, V)

    assert torch.allclose(prefill_logits, full_logits[:, :-1], atol=1e-5)
    assert torch.allclose(step_logits[:, 0], full_logits[:, -1], atol=1e-5)


def test_cache_length_grows_by_one_per_decode_step():
    model = make_model()
    cache = KVCache(model.config.n_layer)
    prompt = torch.randint(0, model.config.vocab_size, (1, 5))
    with torch.no_grad():
        logits, _ = model(prompt, cache=cache, start_pos=0)
        assert len(cache) == 5
        next_id = logits[:, -1].argmax(-1, keepdim=True)
        for step in range(1, 11):
            before = len(cache)
            logits, _ = model(next_id, cache=cache, start_pos=before)
            assert len(cache) == before + 1 == 5 + step
            next_id = logits[:, -1].argmax(-1, keepdim=True)
    # Every layer holds the same number of tokens.
    assert all(k.shape[2] == len(cache) for k in cache.keys)


def test_cache_memory_matches_formula():
    model = make_model()
    cfg = model.config
    cache = KVCache(cfg.n_layer)
    assert cache.nbytes() == 0
    tokens = 50
    with torch.no_grad():
        model(torch.randint(0, cfg.vocab_size, (1, tokens)), cache=cache, start_pos=0)
    # K and V (2) x layers x (heads * head_size = n_embd) x tokens x 4 bytes (float32)
    assert cache.nbytes() == 2 * cfg.n_layer * cfg.n_embd * tokens * 4


def test_exceeding_block_size_raises():
    model = make_model()
    prompt = torch.zeros((1, 100), dtype=torch.long)
    with pytest.raises(ValueError, match="block_size"):
        generate_cached(model, prompt, max_new_tokens=29)  # 100 + 29 = 129 > 128
    # Exactly block_size is allowed.
    out = generate_cached(model, prompt, max_new_tokens=28, temperature=0)
    assert out.shape == (1, 128)


def test_start_pos_without_cache_raises():
    model = make_model()
    with pytest.raises(ValueError, match="cache"):
        model(torch.zeros((1, 3), dtype=torch.long), start_pos=5)


@pytest.mark.skipif(not CKPT.exists(), reason="needs checkpoints/tiny_gpt.pt from scripts/train_tiny.py")
def test_trained_checkpoint_greedy_match():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = TinyGPT(TinyGPTConfig(**ckpt["config"])).eval()
    model.load_state_dict(ckpt["model"])
    tok = CharTokenizer(ckpt["chars"])
    prompt = torch.tensor([tok.encode("ROMEO:\n")])
    new = model.config.block_size - prompt.shape[1]
    expected = generate(model, prompt, new, temperature=0)
    got = generate_cached(model, prompt, new, temperature=0)
    assert torch.equal(got, expected)
