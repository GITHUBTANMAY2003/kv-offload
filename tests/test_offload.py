"""Phase 4 tests: the three-tier block manager must give exactly the same tokens as no cache.

Blocks only ever move between GPU / CPU / SSD; they are never dropped. Each
test builds a small random model with the full 128-token context, so one
sequence spans 8 blocks of 16 tokens.
"""

import pytest
import torch

from kvoff.manager import BlockManager, OffloadError
from kvoff.model.tiny_gpt import TinyGPT, TinyGPTConfig, generate, generate_offloaded
from kvoff.tiers.ssd import SSDTier

BS = 16
POLICIES = ["lru", "h2o"]
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (
    ["cuda"] if torch.cuda.is_available() else [])


def make_model(seed: int = 0, device: str = "cpu") -> TinyGPT:
    torch.manual_seed(seed)
    config = TinyGPTConfig(vocab_size=40, block_size=128, n_layer=3, n_head=4, n_embd=32, dropout=0.0)
    model = TinyGPT(config).eval()
    torch.nn.init.normal_(model.head.weight, std=1.0)  # clear-cut greedy choices
    return model.to(device)


def rand_prompt(model, n, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, model.config.vocab_size, (1, n), generator=g).to(device)


def manager(model, gpu, cpu=0, ssd=0, policy="lru", device="cpu", scratch=None):
    return BlockManager(model.config, gpu, cpu, ssd, block_size=BS, policy=policy, device=device,
                        scratch_dir=scratch or "scratch/kv_ssd_test")


# 1. GPU budget smaller than the sequence: exact match, both policies, CPU and MPS.
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("gpu_blocks,prompt_len", [(2, 7), (3, 7), (4, 40), (5, 100)])
def test_offloaded_matches_uncached_when_gpu_budget_is_too_small(device, policy, gpu_blocks, prompt_len, tmp_path):
    model = make_model(device=device)
    prompt = rand_prompt(model, prompt_len, seed=gpu_blocks, device=device)
    new = 128 - prompt_len
    expected = generate(model, prompt, new, temperature=0)
    with manager(model, gpu_blocks, cpu=8 - gpu_blocks, policy=policy, device=device, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, new, temperature=0, manager=mgr)
        assert mgr.stats.misses > 0, "the GPU budget is below the sequence, so some reads must miss"
        assert mgr.stats.moved_blocks["gpu->cpu"] > 0
    assert torch.equal(got.cpu(), expected.cpu())


@pytest.mark.parametrize("policy", POLICIES)
def test_sampled_offloaded_matches_uncached_with_same_seed(policy, tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 9, seed=1)
    expected = generate(model, prompt, 110, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(3))
    with manager(model, 3, cpu=5, policy=policy, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 110, temperature=1.0, top_k=10, manager=mgr,
                                 generator=torch.Generator().manual_seed(3))
    assert torch.equal(got, expected)


# 2. Tiers so small that blocks reach the SSD: still exact, and the stats show SSD reads.
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", POLICIES)
def test_offloaded_matches_when_blocks_spill_to_ssd(device, policy, tmp_path):
    model = make_model(device=device)
    prompt = rand_prompt(model, 7, seed=5, device=device)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 3, cpu=1, ssd=6, policy=policy, device=device, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        s = mgr.stats
        assert s.found_in["ssd"] > 0, "some reads must find their block on the SSD"
        assert s.moved_blocks["cpu->ssd"] > 0 and s.moved_blocks["ssd->gpu"] > 0
        assert s.peak_used["ssd"] > 0
    assert torch.equal(got.cpu(), expected.cpu())


def test_gpu_straight_to_ssd_when_cpu_tier_is_empty(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=6)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 2, cpu=0, ssd=8, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert mgr.stats.moved_blocks["gpu->ssd"] > 0
    assert torch.equal(got, expected)


def test_all_tiers_full_raises_clear_error(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=7)
    with manager(model, 2, cpu=1, ssd=1, scratch=tmp_path) as mgr:  # room for 4 blocks, sequence needs 8
        with pytest.raises(OffloadError, match="cannot place a new KV block"):
            generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert not mgr.seqs, "the sequence is freed even when generation fails"
        assert all(mgr.tiers[t].num_used == 0 for t in mgr.tiers)


# 3. The SSD tier round-trips a block bit for bit.
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ssd_tier_round_trips_bit_for_bit(dtype, tmp_path):
    shape = (3, 2, 4, BS, 8)
    tier = SSDTier(4, shape, dtype, scratch_dir=tmp_path)
    try:
        assert tier.path.stat().st_size == 4 * tier.slot_bytes, "file is preallocated"
        assert tier.slot_bytes % 4096 == 0
        blocks = {}
        for i in range(4):
            slot = tier.alloc()
            blocks[slot] = torch.randn(shape).to(dtype)
            tier.write(slot, blocks[slot])
        blocks[2][0, 0, 0, 0, 0] = float("nan")  # odd bit patterns survive too
        tier.write(2, blocks[2])
        for slot, block in blocks.items():
            back = tier.read(slot).clone()
            assert back.dtype == dtype and back.shape == shape
            assert torch.equal(back.view(torch.uint8), block.view(torch.uint8)), f"slot {slot} differs"
        assert tier.cache_bypass != "none (tier disabled)"
    finally:
        tier.close()
    assert not tier.path.exists(), "close() deletes the scratch file"


# 4. The newest block, and for H2O the sink block, are never evicted.
@pytest.mark.parametrize("policy", POLICIES)
def test_newest_and_sink_blocks_are_never_evicted(policy, tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=8)
    with manager(model, 3, cpu=2, ssd=4, policy=policy, scratch=tmp_path) as mgr:
        evicted = []
        real_move = mgr._move

        def spy(key, dst):
            seq = mgr.seqs[key[0]]
            src = seq.table[key[1]].tier
            if src == "gpu":
                evicted.append(key)
                assert key[1] != len(seq.table) - 1, f"newest block {key} evicted"
                if policy == "h2o":
                    assert key[1] != 0, "attention-sink block evicted"
            real_move(key, dst)

        mgr._move = spy
        sid = 0
        generate_offloaded(model, prompt, 121, temperature=0, manager=mgr, seq_id=sid, keep_sequence=True)
        assert len(evicted) > 50, "the test must actually exercise eviction"
        table = mgr.block_table(sid)
        assert table[-1][0] == "gpu"
        if policy == "h2o":
            assert table[0][0] == "gpu"
            assert all(key[1] != 0 for key in evicted)


def test_h2o_needs_room_for_sink_plus_newest():
    model = make_model()
    with pytest.raises(ValueError, match="at least 2 GPU blocks"):
        manager(model, 1, cpu=8, policy="h2o")


# 5. Freeing a sequence returns its blocks in every tier.
def test_free_sequence_releases_blocks_in_every_tier(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=9)
    with manager(model, 2, cpu=2, ssd=6, scratch=tmp_path) as mgr:
        sid = generate_and_keep(model, prompt, mgr)
        used = {t: mgr.tiers[t].num_used for t in mgr.tiers}
        assert used["gpu"] == 2 and used["cpu"] == 2 and used["ssd"] == 4, used
        mgr.free_sequence(sid)
        for name, tier in mgr.tiers.items():
            assert tier.num_used == 0 and tier.num_free == tier.capacity, name
            assert not mgr.owner[name]
        mgr.check_invariants()
        # The freed slots are reused by the next sequence and it still decodes correctly.
        expected = generate(model, prompt, 121, temperature=0)
        assert torch.equal(generate_offloaded(model, prompt, 121, temperature=0, manager=mgr), expected)


def generate_and_keep(model, prompt, mgr, new=121, sid=0):
    generate_offloaded(model, prompt, new, temperature=0, manager=mgr, seq_id=sid, keep_sequence=True)
    return sid


# 6. The block table always points at valid, unique slots after a long run with lots of movement.
@pytest.mark.parametrize("policy", POLICIES)
def test_block_tables_stay_valid_with_interleaved_sequences(policy, tmp_path):
    model = make_model()
    lengths = [128, 90, 60]
    prompts = [rand_prompt(model, 5 + i, seed=20 + i) for i in range(3)]
    expected = [generate(model, p, L - p.shape[1], temperature=0) for p, L in zip(prompts, lengths)]
    total_blocks = sum(-(-L // BS) for L in lengths)  # 8 + 6 + 4 = 18
    # H2O pins a sink and a newest block per sequence: 3 sequences need 6 GPU blocks just for those.
    gpu = 4 if policy == "lru" else 7
    with manager(model, gpu, cpu=4, ssd=total_blocks - gpu - 4, policy=policy, scratch=tmp_path) as mgr:
        sids = [mgr.add_sequence() for _ in prompts]
        tokens = [p.clone() for p in prompts]
        # Prefill each sequence one block at a time, then decode round-robin.
        for sid, p in zip(sids, prompts):
            for s in range(0, p.shape[1], BS):
                logits, _ = model(p[:, s : s + BS], cache=mgr, start_pos=s, seq_id=sid)
            tokens[sids.index(sid)] = torch.cat([p, logits[:, -1:].argmax(-1)], dim=1)
            mgr.check_invariants()
        steps = 0
        while any(t.shape[1] < L for t, L in zip(tokens, lengths)):
            for i, sid in enumerate(sids):
                if tokens[i].shape[1] >= lengths[i]:
                    continue
                pos = mgr.seq_len(sid)
                logits, _ = model(tokens[i][:, -1:], cache=mgr, start_pos=pos, seq_id=sid)
                tokens[i] = torch.cat([tokens[i], logits[:, -1:].argmax(-1)], dim=1)
                mgr.check_invariants()
                steps += 1
        moved = sum(mgr.stats.moved_blocks.values())
        assert moved > (500 if policy == "lru" else 100), f"expected lots of movement, got {moved}"
        assert mgr.stats.found_in["ssd"] > 0
        for t, e in zip(tokens, expected):
            assert torch.equal(t, e)
        for sid in sids:
            mgr.free_sequence(sid)
            mgr.check_invariants()


# 7. Everything fits on the GPU: zero misses, zero moves, and output still matches.
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", POLICIES)
def test_everything_fits_on_gpu_has_no_misses(device, policy, tmp_path):
    model = make_model(device=device)
    prompt = rand_prompt(model, 7, seed=10, device=device)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 8, cpu=2, ssd=2, policy=policy, device=device, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        s = mgr.stats
        assert s.misses == 0 and s.hit_rate == 1.0 and s.reads > 0
        assert sum(s.moved_blocks.values()) == 0 and s.stall_s == 0.0
        assert s.peak_used["cpu"] == 0 and s.peak_used["ssd"] == 0
    assert torch.equal(got.cpu(), expected.cpu())


def test_from_config_reads_yaml(tmp_path):
    model = make_model()
    cfg = tmp_path / "offload.yaml"
    cfg.write_text(
        "block_size: 16\ntiers:\n  gpu_blocks: 3\n  cpu_blocks: 2\n  ssd_blocks: 5\n"
        f"policy: h2o\nscratch_dir: {tmp_path / 'ssd'}\n"
    )
    with BlockManager.from_config(cfg, model.config) as mgr:
        assert (mgr.gpu.capacity, mgr.cpu.capacity, mgr.ssd.capacity) == (3, 2, 5)
        assert mgr.policy.name == "h2o" and mgr.wants_attention_scores
        assert mgr.ssd.path.parent == tmp_path / "ssd"


def test_attention_scores_only_reported_when_policy_asks(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=11)
    for policy, should_report in [("lru", False), ("h2o", True)]:
        with manager(model, 3, cpu=5, policy=policy, scratch=tmp_path) as mgr:
            calls = []
            real = mgr.report_attention
            mgr.report_attention = lambda *a: (calls.append(1), real(*a))
            generate_offloaded(model, prompt, 30, temperature=0, manager=mgr)
            assert bool(calls) == should_report, policy


@pytest.mark.parametrize("device", DEVICES)
def test_h2o_reads_scores_back_lazily_at_most_once_per_step(device, tmp_path):
    """Scores stay on the device; the host copy is refreshed only for eviction decisions, <= once per pass."""
    model = make_model(device=device)
    prompt = rand_prompt(model, 7, seed=12, device=device)
    expected = generate(model, prompt, 121, temperature=0)
    passes = 1 + 120  # one prefill chunk (7 tokens) + 120 single-token decode steps

    with manager(model, 8, policy="h2o", device=device, scratch=tmp_path) as mgr:  # everything fits
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert mgr.policy.readbacks == 0, "no eviction, so the scores are never read back"
    assert torch.equal(got.cpu(), expected.cpu())

    with manager(model, 4, cpu=4, policy="h2o", device=device, scratch=tmp_path) as mgr:  # evicts constantly
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert 0 < mgr.policy.readbacks <= passes
        assert mgr.stats.misses > 0
    assert torch.equal(got.cpu(), expected.cpu())


def test_h2o_device_scores_match_a_host_side_sum(tmp_path):
    """The device running sums equal the per-block attention weight summed over layers, heads and queries."""
    model = make_model()
    prompt = rand_prompt(model, 7, seed=13)
    with manager(model, 8, policy="h2o", scratch=tmp_path) as mgr:
        sid = 0
        reference = torch.zeros(8)
        real = mgr.report_attention

        def spy(seq_id, layer_idx, weights):
            w = weights.sum(dim=(0, 1, 2))
            n = len(mgr.seqs[seq_id].table)
            w = torch.nn.functional.pad(w, (0, n * BS - w.shape[0])).view(n, BS).sum(1)
            reference[:n] += w
            real(seq_id, layer_idx, weights)

        mgr.report_attention = spy
        generate_offloaded(model, prompt, 121, temperature=0, manager=mgr, seq_id=sid, keep_sequence=True)
        torch.testing.assert_close(mgr.policy._device_sums[sid].cpu(), reference)


def test_gather_index_is_reused_until_the_slots_change(tmp_path):
    """The all-on-GPU gather keeps its device slot index between layers and steps (no host -> device copy
    per layer), and rebuilds it as soon as a new block or a move changes the slots."""
    model = make_model()
    prompt = rand_prompt(model, 7, seed=14)
    with manager(model, 8, policy="lru", scratch=tmp_path) as mgr:
        sid = 0
        generate_offloaded(model, prompt, 40, temperature=0, manager=mgr, seq_id=sid, keep_sequence=True)
        seq = mgr.seqs[sid]
        idx = seq.gather_idx
        assert seq.gather_slots == tuple(loc.slot for loc in seq.table)
        builds = []
        real_tensor = torch.tensor

        def counting_tensor(*a, **kw):
            builds.append(1)
            return real_tensor(*a, **kw)

        torch.tensor = counting_tensor
        try:
            pos = mgr.seq_len(sid)
            model(torch.zeros((1, 1), dtype=torch.long), cache=mgr, start_pos=pos, seq_id=sid)  # same block
        finally:
            torch.tensor = real_tensor
        assert not builds and seq.gather_idx is idx, "index rebuilt although the slots did not change"

        mgr.check_invariants()
        # A new block changes the slots: the next gather must use a fresh, correct index.
        while mgr.seq_len(sid) % BS:
            pos = mgr.seq_len(sid)
            model(torch.zeros((1, 1), dtype=torch.long), cache=mgr, start_pos=pos, seq_id=sid)
        model(torch.zeros((1, 1), dtype=torch.long), cache=mgr, start_pos=mgr.seq_len(sid), seq_id=sid)
        assert seq.gather_idx is not idx
        assert seq.gather_idx.tolist() == [loc.slot for loc in seq.table]
