"""Phase 1 tests for the from-scratch tiny GPT (run on CPU for determinism)."""

import torch

from kvoff.model.tiny_gpt import CharTokenizer, TinyGPT, TinyGPTConfig, generate


def small_model(seed: int = 0) -> TinyGPT:
    torch.manual_seed(seed)
    config = TinyGPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    return TinyGPT(config).eval()


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    assert tok.vocab_size == len(set("hello world"))


def test_output_shapes():
    model = small_model()
    B, T, V = 3, 10, model.config.vocab_size
    idx = torch.randint(0, V, (B, T))
    logits, loss = model(idx)
    assert logits.shape == (B, T, V)
    assert loss is None

    logits, loss = model(idx, targets=idx)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_causal_mask_future_tokens_do_not_change_past_logits():
    model = small_model()
    T, V, cut = 12, model.config.vocab_size, 7
    idx = torch.randint(0, V, (1, T))
    changed = idx.clone()
    changed[0, cut:] = (changed[0, cut:] + 1) % V  # change every token from position `cut` on

    with torch.no_grad():
        logits_a, _ = model(idx)
        logits_b, _ = model(changed)

    # Positions before `cut` only see unchanged tokens, so their logits must match.
    assert torch.allclose(logits_a[:, :cut], logits_b[:, :cut], atol=1e-6)
    # Sanity check: the changed positions really do produce different logits.
    assert not torch.allclose(logits_a[:, cut:], logits_b[:, cut:])


def test_generate_is_repeatable_with_fixed_seed():
    model = small_model()
    start = torch.zeros((1, 1), dtype=torch.long)

    def run(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return generate(model, start, max_new_tokens=30, temperature=1.0, generator=g)

    out_a, out_b = run(123), run(123)
    assert out_a.shape == (1, 31)
    assert torch.equal(out_a, out_b)
    # Past block_size the sequence is cropped; generation must still work.
    assert out_a.shape[1] > model.config.block_size


def test_greedy_generate_is_deterministic():
    model = small_model()
    start = torch.tensor([[1, 2, 3]])
    out_a = generate(model, start, max_new_tokens=10, temperature=0)
    out_b = generate(model, start, max_new_tokens=10, temperature=0)
    assert torch.equal(out_a, out_b)
