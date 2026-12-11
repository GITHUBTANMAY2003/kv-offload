"""Phase 3 tests: the paged KV cache must give exactly the same results as no cache.

Run on CPU in float32 so comparisons are deterministic.
"""

import pytest
import torch

from kvoff.cache.paged import OutOfBlocks, PagedKVCache
from kvoff.model.tiny_gpt import TinyGPT, TinyGPTConfig, generate, generate_cached, generate_paged

BS = 16  # tokens per block


def make_model(seed: int = 0) -> TinyGPT:
    """Small random model with the full 128-token context (same recipe as test_kv_cache)."""
    torch.manual_seed(seed)
    config = TinyGPTConfig(vocab_size=40, block_size=128, n_layer=3, n_head=4, n_embd=32, dropout=0.0)
    model = TinyGPT(config).eval()
    torch.nn.init.normal_(model.head.weight, std=1.0)  # clear-cut greedy choices
    return model


def rand_prompt(model, n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, model.config.vocab_size, (1, n), generator=g)


# Total lengths include exact block boundaries (16, 32, 64, 128) and one past (17, 33, 65).
@pytest.mark.parametrize(
    "prompt_len,total",
    [(1, 16), (1, 17), (5, 32), (16, 33), (16, 64), (15, 65), (7, 128), (64, 128), (127, 128)],
)
def test_greedy_paged_matches_uncached_and_cached(prompt_len, total):
    model = make_model()
    prompt = rand_prompt(model, prompt_len, seed=total)
    new = total - prompt_len
    expected = generate(model, prompt, new, temperature=0)
    assert torch.equal(generate_cached(model, prompt, new, temperature=0), expected)
    assert torch.equal(generate_paged(model, prompt, new, temperature=0), expected)


@pytest.mark.parametrize("prompt_len", [16, 17, 32, 33])
def test_prefill_exactly_on_block_boundary(prompt_len):
    """The prompt itself ending on, or one past, a block boundary."""
    model = make_model()
    prompt = rand_prompt(model, prompt_len, seed=prompt_len)
    expected = generate(model, prompt, 20, temperature=0)
    assert torch.equal(generate_paged(model, prompt, 20, temperature=0), expected)


def test_sampled_paged_matches_uncached_with_same_seed():
    model = make_model()
    prompt = rand_prompt(model, 9, seed=1)
    expected = generate(model, prompt, 70, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(3))
    got = generate_paged(model, prompt, 70, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(3))
    assert torch.equal(got, expected)


@torch.no_grad()
def test_interleaved_sequences_share_one_pool():
    model = make_model()
    prompts = [rand_prompt(model, n, seed=n) for n in (3, 20, 41)]
    new_tokens = [60, 45, 80]
    expected = [generate(model, p, n, temperature=0) for p, n in zip(prompts, new_tokens)]

    pool = PagedKVCache(model.config, num_blocks=24, block_size=BS)
    ids = [pool.add_sequence() for _ in prompts]
    outs, last = [], []
    for sid, p in zip(ids, prompts):  # prefill each
        logits, _ = model(p, cache=pool, start_pos=0, seq_id=sid)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        outs.append(torch.cat([p, nxt], dim=1))
        last.append(nxt)

    # Round-robin: one decode step per sequence per round, until each is done.
    remaining = [n - 1 for n in new_tokens]
    while any(remaining):
        for i, sid in enumerate(ids):
            if remaining[i] == 0:
                continue
            logits, _ = model(last[i], cache=pool, start_pos=pool.seq_len(sid), seq_id=sid)
            last[i] = logits[:, -1].argmax(-1, keepdim=True)
            outs[i] = torch.cat([outs[i], last[i]], dim=1)
            remaining[i] -= 1

    for got, exp in zip(outs, expected):
        assert torch.equal(got, exp)
    # The sequences' blocks are interleaved in the pool, not contiguous per sequence.
    tables = [pool.block_table(s) for s in ids]
    assert sorted(b for t in tables for b in t) == sorted(set(b for t in tables for b in t))  # no sharing
    assert any(t != list(range(min(t), min(t) + len(t))) for t in tables)


def test_generate_paged_with_shared_pool_and_keep_sequence():
    model = make_model()
    pool = PagedKVCache(model.config, num_blocks=16, block_size=BS)
    a, b = rand_prompt(model, 10, 1), rand_prompt(model, 30, 2)
    out_a = generate_paged(model, a, 50, temperature=0, cache=pool, seq_id=7, keep_sequence=True)
    out_b = generate_paged(model, b, 40, temperature=0, cache=pool)
    assert torch.equal(out_a, generate(model, a, 50, temperature=0))
    assert torch.equal(out_b, generate(model, b, 40, temperature=0))
    assert pool.seq_len(7) == 59  # prompt + new - 1 (the last token is never fed back)
    assert pool.num_used_blocks() == 4  # only sequence 7 is kept: ceil(59 / 16)


def test_free_sequence_returns_blocks_and_they_are_reused():
    model = make_model()
    pool = PagedKVCache(model.config, num_blocks=8, block_size=BS)
    with torch.no_grad():
        sid = pool.add_sequence()
        model(rand_prompt(model, 50, 0), cache=pool, start_pos=0, seq_id=sid)  # 50 tokens -> 4 blocks
    taken = pool.block_table(sid)
    assert len(taken) == 4 and pool.num_free_blocks() == 4 and pool.num_used_blocks() == 4

    pool.free_sequence(sid)
    assert pool.num_free_blocks() == 8 and pool.num_used_blocks() == 0
    assert pool.used_bytes() == 0 and pool.wasted_bytes() == 0

    # A new sequence picks up the same physical blocks, and still decodes correctly.
    prompt = rand_prompt(model, 20, 1)
    out = generate_paged(model, prompt, 40, temperature=0, cache=pool, keep_sequence=True)
    assert torch.equal(out, generate(model, prompt, 40, temperature=0))
    new_sid = next(iter(pool.seqs))
    assert set(pool.block_table(new_sid)) == set(taken)


@torch.no_grad()
def test_existing_blocks_are_never_copied():
    model = make_model()
    pool = PagedKVCache(model.config, num_blocks=8, block_size=BS)
    sid = pool.add_sequence()
    model(rand_prompt(model, 20, 0), cache=pool, start_pos=0, seq_id=sid)  # 20 tokens: block 0 full, block 1 partly

    ptrs = [p.data_ptr() for p in pool.k_pools + pool.v_pools]
    table_before = pool.block_table(sid)
    snap_k = [p[table_before].clone() for p in pool.k_pools]
    snap_v = [p[table_before].clone() for p in pool.v_pools]

    nxt = torch.zeros((1, 1), dtype=torch.long)
    for _ in range(30):  # fills block 1 and spills into blocks 2 and 3
        model(nxt, cache=pool, start_pos=pool.seq_len(sid), seq_id=sid)

    # Same pool storage (no reallocation), old blocks keep their ids...
    assert [p.data_ptr() for p in pool.k_pools + pool.v_pools] == ptrs
    assert pool.block_table(sid)[: len(table_before)] == table_before
    assert len(pool.block_table(sid)) == 4
    # ...and the 20 tokens written before are bit-for-bit unchanged in every layer.
    for layer in range(model.config.n_layer):
        old_k = snap_k[layer].transpose(0, 1).reshape(model.config.n_head, -1, pool.head_size)[:, :20]
        now_k = pool.k_pools[layer][table_before].transpose(0, 1).reshape(model.config.n_head, -1, pool.head_size)[:, :20]
        old_v = snap_v[layer].transpose(0, 1).reshape(model.config.n_head, -1, pool.head_size)[:, :20]
        now_v = pool.v_pools[layer][table_before].transpose(0, 1).reshape(model.config.n_head, -1, pool.head_size)[:, :20]
        assert torch.equal(old_k, now_k) and torch.equal(old_v, now_v)
    # The first, full block is untouched entirely.
    for layer in range(model.config.n_layer):
        assert torch.equal(pool.k_pools[layer][table_before[0]], snap_k[layer][0])


def test_too_small_pool_raises_out_of_blocks():
    model = make_model()
    pool = PagedKVCache(model.config, num_blocks=2, block_size=BS)  # room for 32 tokens
    prompt = rand_prompt(model, 10, 0)
    with pytest.raises(OutOfBlocks, match="free"):
        generate_paged(model, prompt, 40, temperature=0, cache=pool)
    # The failed sequence was freed, so the pool is whole again.
    assert pool.num_free_blocks() == 2

    # A prompt bigger than the whole pool fails at prefill, before writing anything.
    sid = pool.add_sequence()
    with pytest.raises(OutOfBlocks):
        with torch.no_grad():
            model(rand_prompt(model, 40, 1), cache=pool, start_pos=0, seq_id=sid)
    assert pool.seq_len(sid) == 0 and pool.num_free_blocks() == 2


@pytest.mark.parametrize("n_tokens", [1, 15, 16, 17, 31, 32, 50])
def test_wasted_bytes(n_tokens):
    model = make_model()
    cfg = model.config
    pool = PagedKVCache(cfg, num_blocks=8, block_size=BS)
    sid = pool.add_sequence()
    with torch.no_grad():
        model(rand_prompt(model, n_tokens, 0), cache=pool, start_pos=0, seq_id=sid)

    per_token = 2 * cfg.n_layer * cfg.n_embd * 4  # K+V, all layers, float32
    blocks = -(-n_tokens // BS)
    assert pool.num_used_blocks() == blocks
    assert pool.used_bytes() == n_tokens * per_token
    assert pool.allocated_bytes() == blocks * BS * per_token
    assert pool.wasted_bytes() == (blocks * BS - n_tokens) * per_token
    assert pool.reserved_bytes() == 8 * BS * per_token


def test_paged_cache_needs_seq_id():
    model = make_model()
    pool = PagedKVCache(model.config, num_blocks=2)
    with pytest.raises(ValueError, match="seq_id"):
        model(torch.zeros((1, 3), dtype=torch.long), cache=pool)
