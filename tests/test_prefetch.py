"""Phase 5 tests: async prefetch must never change the output, only when data arrives.

Same small random model as test_offload.py (3 layers, 128-token context, 8 blocks of 16 tokens).
"""

import threading
import time

import pytest
import torch

from kvoff.manager import BlockManager, OffloadError
from kvoff.model.tiny_gpt import TinyGPT, TinyGPTConfig, generate, generate_offloaded
from kvoff.prefetch import PrefetchError

BS = 16
POLICIES = ["lru", "h2o"]
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (
    ["cuda"] if torch.cuda.is_available() else [])
SPILLS = {"ram": (3, 5, 0), "ssd": (3, 1, 4)}  # (gpu, cpu, ssd) blocks for an 8-block sequence


def make_model(seed: int = 0, device: str = "cpu") -> TinyGPT:
    torch.manual_seed(seed)
    config = TinyGPTConfig(vocab_size=40, block_size=128, n_layer=3, n_head=4, n_embd=32, dropout=0.0)
    model = TinyGPT(config).eval()
    torch.nn.init.normal_(model.head.weight, std=1.0)
    return model.to(device)


def rand_prompt(model, n, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, model.config.vocab_size, (1, n), generator=g).to(device)


def manager(model, gpu, cpu=0, ssd=0, policy="lru", device="cpu", prefetch=True, scratch=None, **kw):
    return BlockManager(model.config, gpu, cpu, ssd, block_size=BS, policy=policy, device=device,
                        prefetch=prefetch, scratch_dir=scratch or "scratch/kv_ssd_test", **kw)


def prefetch_threads():
    return [t for t in threading.enumerate() if t.name == "kvoff-prefetch"]


# 1. Prefetch on: exact match for both policies, RAM and SSD spill, CPU and MPS.
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spill", SPILLS)
@pytest.mark.parametrize("policy", POLICIES)
def test_prefetch_matches_uncached(device, spill, policy, tmp_path):
    model = make_model(device=device)
    prompt = rand_prompt(model, 7, seed=1, device=device)
    expected = generate(model, prompt, 121, temperature=0)
    gpu, cpu, ssd = SPILLS[spill]
    with manager(model, gpu, cpu, ssd, policy=policy, device=device, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        s = mgr.stats
        assert s.prefetch_issued > 0 and s.prefetch_hits > 0
        assert s.prefetch_hits + s.prefetch_late > s.fallbacks, "most non-GPU reads should be prefetched"
        if spill == "ssd":
            assert s.found_in["ssd"] > 0
        assert mgr.staging_bytes == mgr.staging_slots * mgr.bytes_per_block // model.config.n_layer
    assert torch.equal(got.cpu(), expected.cpu())


def test_prefetch_with_sampling_matches_uncached(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 9, seed=2)
    expected = generate(model, prompt, 110, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(3))
    with manager(model, 2, 2, 6, policy="h2o", scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 110, temperature=1.0, top_k=10, manager=mgr,
                                 generator=torch.Generator().manual_seed(3))
    assert torch.equal(got, expected)


def test_prefetch_with_tiny_staging_falls_back_and_still_matches(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=4)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 3, 5, policy="lru", scratch=tmp_path, staging_slots=2) as mgr:
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert mgr.stats.prefetch_hits > 0 and mgr.stats.fallbacks > 0
    assert torch.equal(got, expected)


# 2. Prefetch off: identical behaviour and stats to Phase 4.
# Golden numbers produced by the Phase 4 commit's BlockManager on this exact model, prompt and tiers.
PHASE4_GOLDEN = {
    'lru-3-5-0': {'blocks_cpu_to_gpu': 1179, 'blocks_gpu_to_cpu': 1184, 'hits_gpu': 507, 'misses_cpu': 1179, 'misses_ssd': 0, 'bypass_reads': 0, 'reads': 1686, 'peak_blocks_gpu': 3, 'peak_blocks_cpu': 5, 'peak_blocks_ssd': 0},
    'lru-3-1-4': {'blocks_cpu_to_gpu': 144, 'blocks_cpu_to_ssd': 1039, 'blocks_gpu_to_cpu': 1184, 'blocks_ssd_to_gpu': 1035, 'hits_gpu': 507, 'misses_cpu': 144, 'misses_ssd': 1035, 'bypass_reads': 0, 'reads': 1686, 'peak_blocks_gpu': 3, 'peak_blocks_cpu': 1, 'peak_blocks_ssd': 4},
    'lru-2-0-8': {'blocks_gpu_to_ssd': 1281, 'blocks_ssd_to_gpu': 1275, 'hits_gpu': 411, 'misses_cpu': 0, 'misses_ssd': 1275, 'bypass_reads': 0, 'reads': 1686, 'peak_blocks_gpu': 2, 'peak_blocks_cpu': 0, 'peak_blocks_ssd': 7},
    'h2o-3-5-0': {'blocks_cpu_to_gpu': 941, 'blocks_gpu_to_cpu': 946, 'hits_gpu': 745, 'misses_cpu': 941, 'misses_ssd': 0, 'bypass_reads': 0, 'reads': 1686, 'peak_blocks_gpu': 3, 'peak_blocks_cpu': 5, 'peak_blocks_ssd': 0},
    'h2o-3-1-4': {'blocks_cpu_to_gpu': 96, 'blocks_cpu_to_ssd': 849, 'blocks_gpu_to_cpu': 946, 'blocks_ssd_to_gpu': 845, 'hits_gpu': 745, 'misses_cpu': 96, 'misses_ssd': 845, 'bypass_reads': 0, 'reads': 1686, 'peak_blocks_gpu': 3, 'peak_blocks_cpu': 1, 'peak_blocks_ssd': 4},
    'h2o-2-0-8': {'blocks_gpu_to_ssd': 6, 'hits_gpu': 696, 'misses_cpu': 0, 'misses_ssd': 990, 'bypass_reads': 990, 'bypass_bytes': 4055040, 'reads': 1686, 'peak_blocks_gpu': 2, 'peak_blocks_cpu': 0, 'peak_blocks_ssd': 6},
}


@pytest.mark.parametrize("case", sorted(PHASE4_GOLDEN))
def test_prefetch_off_reproduces_phase4_stats(case, tmp_path):
    policy, gpu, cpu, ssd = case.split("-")
    model = make_model()
    prompt = torch.randint(0, 40, (1, 7), generator=torch.Generator().manual_seed(31))
    expected = generate(model, prompt, 121, temperature=0)
    before = len(prefetch_threads())
    with manager(model, int(gpu), int(cpu), int(ssd), policy=policy, prefetch=False, scratch=tmp_path) as mgr:
        assert mgr.prefetcher is None and mgr.staging_bytes == 0
        assert len(prefetch_threads()) == before, "prefetch off must not start a thread"
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        d = mgr.stats.as_dict()
    assert torch.equal(got, expected)
    for key, value in PHASE4_GOLDEN[case].items():
        assert d[key] == value, f"{key}: {d[key]} != Phase 4's {value}"
    for key in ("blocks_cpu_to_gpu", "blocks_gpu_to_cpu", "blocks_cpu_to_ssd", "blocks_ssd_to_gpu",
                "blocks_gpu_to_ssd"):
        assert d[key] == PHASE4_GOLDEN[case].get(key, 0), key
    for key in ("prefetch_issued", "prefetch_hits", "prefetch_late", "prefetch_wasted", "prefetch_stale",
                "fallbacks", "stall_prefetch_ready_s", "stall_prefetch_late_s", "pin_waits", "stall_pin_wait_s"):
        assert d[key] == 0, key
    assert d["total_stall_s"] == d["stall_s"]


# 3. A block moved after its prefetch was queued, or changed after it was copied: stale data is never used.
def test_block_moved_after_queueing_is_read_from_its_new_place(tmp_path):
    """The policy moves queued blocks CPU -> SSD and the old CPU slot is filled with NaN.

    If the worker read the location recorded at queue time it would stage NaNs and the output would break.
    """
    model = make_model()
    prompt = rand_prompt(model, 7, seed=5)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 3, 3, 6, policy="lru", scratch=tmp_path) as mgr:
        pf = mgr.prefetcher
        pf.delay_s = 0.002  # keep entries queued long enough to move them
        moved = []
        real_schedule = pf.schedule

        def schedule_then_move(seq_id, layer):
            real_schedule(seq_id, layer)
            with mgr._lock:
                for (key, lay), e in list(pf.entries.items()):
                    loc = mgr.seqs[key[0]].table[key[1]]
                    if (lay == layer and key not in mgr._inflight and loc.tier == "cpu"
                            and mgr.ssd.num_free > 0 and e.state == "queued"):
                        old = loc.slot
                        mgr._move(key, "ssd")  # what an eviction cascade would do
                        mgr.cpu.storage[old].fill_(float("nan"))  # the old place now holds garbage
                        moved.append(key)

        pf.schedule = schedule_then_move
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert len(moved) >= 5, "the test must actually move queued blocks (until the SSD is full)"
        assert mgr.stats.prefetch_hits + mgr.stats.prefetch_late > 0
    assert torch.equal(got, expected)


def test_staged_copy_of_changed_block_is_discarded(tmp_path):
    """After copies are ready, bump the block's data version and poison the staged buffer with NaN."""
    model = make_model()
    prompt = rand_prompt(model, 7, seed=6)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 3, 5, policy="h2o", scratch=tmp_path) as mgr:
        pf = mgr.prefetcher
        poisoned = []
        real_schedule = pf.schedule

        def schedule_then_invalidate(seq_id, layer):
            real_schedule(seq_id, layer)
            pf.wait_idle()
            for (key, lay), e in list(pf.entries.items()):
                if lay == layer and e.state == "ready" and len(poisoned) < 40:
                    mgr.seqs[key[0]].table[key[1]].version = mgr._next_gen()  # "the bytes changed"
                    pf.dev_bufs[e.slot].fill_(float("nan"))
                    poisoned.append(key)

        pf.schedule = schedule_then_invalidate
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert len(poisoned) == 40
        # >= because bumping a version also invalidates that block's staged copy for the other layer.
        assert mgr.stats.prefetch_stale >= 40, "every invalidated copy must be discarded"
    assert torch.equal(got, expected)


def test_in_flight_block_is_never_chosen_as_victim(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=7)
    with manager(model, 3, 1, 4, policy="lru", scratch=tmp_path) as mgr:
        mgr.prefetcher.delay_s = 0.0005
        real_move = mgr._move
        violations = []

        def spy(key, dst):
            if key in mgr._inflight:
                violations.append(key)
            real_move(key, dst)

        mgr._move = spy
        expected = generate(model, prompt, 121, temperature=0)
        assert torch.equal(generate_offloaded(model, prompt, 121, temperature=0, manager=mgr), expected)
        assert not violations


# 4. A slow worker: prefetches arrive late, output still exact.
@pytest.mark.parametrize("device", DEVICES)
def test_slow_worker_late_prefetches_still_exact(device, tmp_path):
    model = make_model(device=device)
    prompt = rand_prompt(model, 7, seed=8, device=device)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 3, 1, 4, policy="lru", device=device, scratch=tmp_path) as mgr:
        mgr.prefetcher.delay_s = 0.003
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        s = mgr.stats
        assert s.prefetch_late > 50, f"expected late prefetches, got {s.prefetch_late}"
        assert s.stall_prefetch_late_s > 0
    assert torch.equal(got.cpu(), expected.cpu())


# 5. An exception inside the worker reaches the main thread.
def test_worker_exception_reaches_main_thread(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=9)
    with manager(model, 3, 5, scratch=tmp_path) as mgr:
        def broken_copy(e, loc):
            raise ValueError("disk on fire")

        mgr.prefetcher._copy = broken_copy
        with pytest.raises(PrefetchError, match="disk on fire") as info:
            generate_offloaded(model, prompt, 121, temperature=0, manager=mgr)
        assert isinstance(info.value.__cause__, ValueError)
        assert not mgr.seqs, "the sequence is still freed"
        assert not mgr._inflight
    assert not prefetch_threads()


# 6. The worker thread is gone after close: no leaked threads.
def test_worker_thread_stops_on_close(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=10)
    before = len(prefetch_threads())
    mgr = manager(model, 3, 1, 4, scratch=tmp_path)
    assert len(prefetch_threads()) == before + 1 and mgr.prefetcher.alive
    generate_offloaded(model, prompt, 60, temperature=0, manager=mgr)
    thread = mgr.prefetcher._thread
    mgr.close()
    assert not thread.is_alive() and mgr.prefetcher is None
    assert len(prefetch_threads()) == before
    mgr.close()  # closing twice is fine


def test_generate_prefetch_switch_restores_setting(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=11)
    expected = generate(model, prompt, 121, temperature=0)
    before = len(prefetch_threads())
    with manager(model, 3, 5, prefetch=False, scratch=tmp_path) as mgr:
        got = generate_offloaded(model, prompt, 121, temperature=0, manager=mgr, prefetch=True)
        assert mgr.stats.prefetch_hits > 0
        assert mgr.prefetcher is None and len(prefetch_threads()) == before
    assert torch.equal(got, expected)


def test_from_config_reads_prefetch_flag(tmp_path):
    model = make_model()
    cfg = tmp_path / "offload.yaml"
    cfg.write_text("tiers:\n  gpu_blocks: 3\n  cpu_blocks: 5\nprefetch: true\n"
                   f"scratch_dir: {tmp_path / 'ssd'}\n")
    with BlockManager.from_config(cfg, model.config) as mgr:
        assert mgr.prefetch and mgr.staging_bytes > 0
    assert not prefetch_threads()


# 7. Block table invariants hold after a long run with prefetch on.
@pytest.mark.parametrize("policy", POLICIES)
def test_invariants_hold_with_prefetch_and_interleaved_sequences(policy, tmp_path):
    model = make_model()
    lengths = [128, 90, 60]
    prompts = [rand_prompt(model, 5 + i, seed=20 + i) for i in range(3)]
    expected = [generate(model, p, L - p.shape[1], temperature=0) for p, L in zip(prompts, lengths)]
    total = sum(-(-L // BS) for L in lengths)
    gpu = 4 if policy == "lru" else 7
    with manager(model, gpu, 4, total - gpu - 4, policy=policy, scratch=tmp_path) as mgr:
        sids = [mgr.add_sequence() for _ in prompts]
        tokens = []
        for sid, p in zip(sids, prompts):
            for s in range(0, p.shape[1], BS):
                logits, _ = model(p[:, s : s + BS], cache=mgr, start_pos=s, seq_id=sid)
            tokens.append(torch.cat([p, logits[:, -1:].argmax(-1)], dim=1))
        while any(t.shape[1] < L for t, L in zip(tokens, lengths)):
            for i, sid in enumerate(sids):
                if tokens[i].shape[1] >= lengths[i]:
                    continue
                logits, _ = model(tokens[i][:, -1:], cache=mgr, start_pos=mgr.seq_len(sid), seq_id=sid)
                tokens[i] = torch.cat([tokens[i], logits[:, -1:].argmax(-1)], dim=1)
                with mgr._lock:
                    mgr.check_invariants()
        s = mgr.stats
        assert s.found_in["ssd"] > 0 and s.prefetch_hits > 0
        assert s.prefetch_wasted > 0, "round-robin decoding wastes the next-step prefetch of the other sequences"
        for t, e in zip(tokens, expected):
            assert torch.equal(t, e)
        mgr.prefetcher.wait_idle()
        assert not mgr._inflight
        for sid in sids:
            mgr.free_sequence(sid)
            mgr.check_invariants()
        assert all(mgr.tiers[t].num_used == 0 for t in mgr.tiers)


# 8. Eviction blocked only by in-flight copies: wait for them (outside the lock) and retry, never fail.
def slow_down_copies(mgr, seconds=0.003):
    """Sleep inside the copy, i.e. while the block is pinned (delay_s sleeps before the pin)."""
    real = mgr.prefetcher._copy

    def slow_copy(e, loc):
        time.sleep(seconds)
        real(e, loc)

    mgr.prefetcher._copy = slow_copy


def run_with_deadline(fn, seconds=60):
    """Run fn in a thread so a deadlock fails the test instead of hanging the suite."""
    result = {}

    def target():
        try:
            result["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"still running after {seconds} s: deadlock?"
    if "error" in result:
        raise result["error"]
    return result["value"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", POLICIES)
def test_new_block_waits_for_pinned_victim(policy, device, tmp_path):
    """GPU full, CPU tier's only block pinned by a slow copy, SSD has room.

    Regression: this raised "cannot place a new KV block" although the pin was about to go away.
    """
    model = make_model(device=device)
    prompt = rand_prompt(model, 7, seed=12, device=device)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 2, 1, 5, policy=policy, device=device, scratch=tmp_path) as mgr:
        slow_down_copies(mgr)
        got = run_with_deadline(lambda: generate_offloaded(model, prompt, 121, temperature=0, manager=mgr))
        s = mgr.stats
        assert s.pin_waits > 0, "the test must actually hit a pinned victim"
        assert s.stall_pin_wait_s > 0
        assert s.total_stall_s == pytest.approx(
            s.stall_s + s.stall_prefetch_ready_s + s.stall_prefetch_late_s + s.stall_pin_wait_s)
        mgr.check_invariants()
    assert torch.equal(got.cpu(), expected.cpu())


def test_fallback_promotion_waits_for_pinned_victim(tmp_path):
    """Same for the read path: one staging slot, so most reads fall back while copies are in flight."""
    model = make_model()
    prompt = rand_prompt(model, 7, seed=13)
    expected = generate(model, prompt, 121, temperature=0)
    with manager(model, 2, 1, 5, policy="lru", scratch=tmp_path, staging_slots=1) as mgr:
        slow_down_copies(mgr, 0.001)
        got = run_with_deadline(lambda: generate_offloaded(model, prompt, 121, temperature=0, manager=mgr))
        assert mgr.stats.fallbacks > 0 and mgr.stats.pin_waits > 0
        assert mgr.stats.bypass_reads == 0, "LRU always has an evictable GPU block once the pin is gone"
    assert torch.equal(got, expected)


def test_pin_wait_does_not_hold_the_lock(tmp_path):
    """While the main thread waits for a pin, another thread (like the worker) can take the manager's lock."""
    model = make_model()
    prompt = rand_prompt(model, 7, seed=14)
    with manager(model, 2, 1, 5, policy="lru", scratch=tmp_path) as mgr:
        slow_down_copies(mgr)
        real_wait = mgr.prefetcher.wait_unpinned
        got_lock = []

        def checked_wait(keys):
            def grab():
                ok = mgr._lock.acquire(timeout=2)
                got_lock.append(ok)
                if ok:
                    mgr._lock.release()

            t = threading.Thread(target=grab)
            t.start()
            t.join()
            real_wait(keys)

        mgr.prefetcher.wait_unpinned = checked_wait
        run_with_deadline(lambda: generate_offloaded(model, prompt, 121, temperature=0, manager=mgr))
        assert got_lock and all(got_lock)
        with mgr._lock:  # waiting with the lock held would deadlock: refused instead
            with pytest.raises(RuntimeError, match="holding the manager lock"):
                mgr._wait_for_pins({(0, 0)})


def test_truly_full_tiers_still_raise_with_prefetch_on(tmp_path):
    model = make_model()
    prompt = rand_prompt(model, 7, seed=15)
    with manager(model, 2, 1, 1, policy="lru", scratch=tmp_path) as mgr:  # room for 4 of 8 blocks
        slow_down_copies(mgr)
        with pytest.raises(OffloadError, match="cannot place a new KV block"):
            run_with_deadline(lambda: generate_offloaded(model, prompt, 121, temperature=0, manager=mgr))
        assert mgr.gpu.num_used == mgr.cpu.num_used == mgr.ssd.num_used == 0, "sequence freed after the error"
    assert not prefetch_threads()
