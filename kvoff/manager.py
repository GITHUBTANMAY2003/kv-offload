"""Block manager: places KV blocks across GPU / CPU / SSD and moves cold ones down.
Blocks are only moved, never dropped, so the output stays exact.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch

from kvoff.policies import BlockKey, EvictionPolicy, make_policy
from kvoff.prefetch import Prefetcher
from kvoff.tiers import BlockTier
from kvoff.tiers.cpu import CPUTier
from kvoff.tiers.gpu import GPUTier
from kvoff.tiers.ssd import SSDTier

TIERS = ("gpu", "cpu", "ssd")


class OffloadError(RuntimeError):
    """A block could not be placed: every tier is full, or every GPU block is pinned."""


@dataclass
class BlockLoc:
    """Where a block lives now, and the version of its data."""

    tier: str
    slot: int
    version: int = 0  # bumped on every write, kept when the block moves


@dataclass
class _Sequence:
    """Block table and length of one sequence."""

    table: list[BlockLoc | None] = field(default_factory=list)  # None only while a new block is being placed
    length: int = 0
    # Cached slot ids on the device: rebuilding them for every layer would stall on a host -> device copy.
    gather_slots: tuple[int, ...] | None = None
    gather_idx: torch.Tensor | None = None


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work, so that timings include it."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class OffloadStats:
    """Counters for one run. Reads are counted per (block, layer): attention reads every block once per layer."""

    block_bytes: int
    reads: int = 0
    found_in: dict = field(default_factory=lambda: {t: 0 for t in TIERS})
    bypass_reads: int = 0  # misses served without taking a GPU slot
    bypass_bytes: int = 0
    moved_blocks: dict = field(default_factory=lambda: defaultdict(int))
    moved_bytes: dict = field(default_factory=lambda: defaultdict(int))
    stall_s: float = 0.0  # synchronous moves and bypass reads only
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_late: int = 0
    prefetch_wasted: int = 0
    prefetch_stale: int = 0  # the block's data changed after it was copied
    fallbacks: int = 0
    stall_prefetch_ready_s: float = 0.0
    stall_prefetch_late_s: float = 0.0
    pin_waits: int = 0
    stall_pin_wait_s: float = 0.0
    peak_used: dict = field(default_factory=lambda: {t: 0 for t in TIERS})

    @property
    def hits(self) -> int:
        return self.found_in["gpu"]

    @property
    def misses(self) -> int:
        return self.reads - self.hits

    @property
    def hit_rate(self) -> float:
        return self.hits / self.reads if self.reads else 1.0

    @property
    def total_stall_s(self) -> float:
        return self.stall_s + self.stall_prefetch_ready_s + self.stall_prefetch_late_s + self.stall_pin_wait_s

    def as_dict(self) -> dict:
        d = {
            "reads": self.reads,
            "hits_gpu": self.found_in["gpu"],
            "misses_cpu": self.found_in["cpu"],
            "misses_ssd": self.found_in["ssd"],
            "gpu_hit_rate": self.hit_rate,
            "bypass_reads": self.bypass_reads,
            "bypass_bytes": self.bypass_bytes,
            "stall_s": self.stall_s,
            "total_stall_s": self.total_stall_s,
            "stall_prefetch_ready_s": self.stall_prefetch_ready_s,
            "stall_prefetch_late_s": self.stall_prefetch_late_s,
            "stall_pin_wait_s": self.stall_pin_wait_s,
            "pin_waits": self.pin_waits,
            "prefetch_issued": self.prefetch_issued,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_late": self.prefetch_late,
            "prefetch_wasted": self.prefetch_wasted,
            "prefetch_stale": self.prefetch_stale,
            "fallbacks": self.fallbacks,
        }
        for src in TIERS:
            for dst in TIERS:
                if src != dst:
                    pair = f"{src}->{dst}"
                    d[f"blocks_{src}_to_{dst}"] = self.moved_blocks.get(pair, 0)
                    d[f"bytes_{src}_to_{dst}"] = self.moved_bytes.get(pair, 0)
        for t in TIERS:
            d[f"peak_blocks_{t}"] = self.peak_used[t]
        return d


class BlockManager:
    """Three-tier KV block manager. Drop-in for PagedKVCache in TinyGPT's forward pass."""

    def __init__(
        self,
        config,
        gpu_blocks: int,
        cpu_blocks: int = 0,
        ssd_blocks: int = 0,
        block_size: int = 16,
        policy: str | EvictionPolicy = "lru",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        scratch_dir: str | os.PathLike = "scratch/kv_ssd",
        prefetch: bool = False,
        staging_slots: int | None = None,
    ):
        if gpu_blocks < 1:
            raise ValueError("the GPU tier needs at least 1 block: the newest block is always written there")
        self.policy = make_policy(policy) if isinstance(policy, str) else policy
        if gpu_blocks < self.policy.min_gpu_blocks:
            raise ValueError(
                f"the {self.policy.name} policy needs at least {self.policy.min_gpu_blocks} GPU blocks "
                f"(pinned blocks plus the newest block), got {gpu_blocks}"
            )
        self.n_layer = config.n_layer
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.block_size = block_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.block_shape = (self.n_layer, 2, self.n_head, block_size, self.head_size)  # (L, K/V, H, BS, D)
        self.scratch_dir = Path(scratch_dir)

        self.gpu = GPUTier(gpu_blocks, self.block_shape, dtype, self.device)
        self.cpu = CPUTier(cpu_blocks, self.block_shape, dtype)
        self.ssd = SSDTier(ssd_blocks, self.block_shape, dtype, scratch_dir)
        self.tiers: dict[str, BlockTier] = {"gpu": self.gpu, "cpu": self.cpu, "ssd": self.ssd}
        self.owner: dict[str, dict[int, BlockKey]] = {t: {} for t in TIERS}

        self.seqs: dict[int, _Sequence] = {}
        self._next_id = 0
        self.stats = OffloadStats(self.bytes_per_block)

        # Guards block tables, owner maps and free lists against the prefetch worker.
        self._lock = threading.RLock()
        self._inflight: dict[BlockKey, int] = {}
        self._pin_blockers: set[BlockKey] = set()
        self._gen = 0
        # Twice the off-GPU blocks: one layer is being read while the next one is filled.
        self.staging_slots = 2 * (cpu_blocks + ssd_blocks) if staging_slots is None else staging_slots
        self.prefetcher: Prefetcher | None = None
        self._closed = False
        self.set_prefetch(prefetch)

    @classmethod
    def from_config(cls, cfg: dict | str | os.PathLike, model_config, device="cpu", dtype=torch.float32,
                    **overrides) -> "BlockManager":
        """Build from a YAML file (see configs/offload_small.yaml) or an already-loaded dict."""
        if not isinstance(cfg, dict):
            import yaml

            cfg = yaml.safe_load(Path(cfg).read_text())
        tiers = cfg.get("tiers", {})
        kwargs = dict(
            gpu_blocks=tiers.get("gpu_blocks", 4),
            cpu_blocks=tiers.get("cpu_blocks", 0),
            ssd_blocks=tiers.get("ssd_blocks", 0),
            block_size=cfg.get("block_size", 16),
            policy=cfg.get("policy", "lru"),
            scratch_dir=cfg.get("scratch_dir", "scratch/kv_ssd"),
            prefetch=cfg.get("prefetch", False),
        )
        kwargs.update(overrides)
        return cls(model_config, device=device, dtype=dtype, **kwargs)

    def add_sequence(self, seq_id: int | None = None) -> int:
        if seq_id is None:
            while self._next_id in self.seqs:
                self._next_id += 1
            seq_id = self._next_id
        if seq_id in self.seqs:
            raise ValueError(f"sequence {seq_id} already exists")
        self.seqs[seq_id] = _Sequence()
        return seq_id

    def free_sequence(self, seq_id: int) -> None:
        """Forget a sequence and release its blocks in every tier."""
        if self.prefetcher is not None:
            self.prefetcher.cancel_sequence(seq_id)  # no copy may still be reading its slots
        with self._lock:
            seq = self.seqs.pop(seq_id)
            for j, loc in enumerate(seq.table):
                if loc is None:
                    continue
                self.tiers[loc.tier].free(loc.slot)
                del self.owner[loc.tier][loc.slot]
                self.policy.on_free((seq_id, j))

    def seq_len(self, seq_id: int) -> int:
        return self.seqs[seq_id].length

    def block_table(self, seq_id: int) -> list[tuple[str, int]]:
        return [(loc.tier, loc.slot) for loc in self.seqs[seq_id].table if loc is not None]

    def reset_stats(self) -> None:
        self.stats = OffloadStats(self.bytes_per_block)
        self._update_peaks()

    def set_prefetch(self, on: bool) -> None:
        """Turn the background prefetcher on (starts the worker thread) or off (stops and joins it)."""
        if on and self.prefetcher is None:
            if self._closed:
                raise RuntimeError("the manager is closed")
            self.prefetcher = Prefetcher(self, self.staging_slots)
        elif not on and self.prefetcher is not None:
            pf, self.prefetcher = self.prefetcher, None
            pf.close()

    @property
    def prefetch(self) -> bool:
        return self.prefetcher is not None

    @property
    def staging_bytes(self) -> int:
        """GPU memory used by the prefetch staging buffers (0 with prefetch off)."""
        return self.prefetcher.staging_bytes if self.prefetcher is not None else 0

    def close(self) -> None:
        """Stop the prefetch worker (if any) and delete the SSD scratch file."""
        try:
            self.set_prefetch(False)
        finally:
            self._closed = True
            self.ssd.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _next_gen(self) -> int:
        self._gen += 1
        return self._gen

    def _pin(self, key: BlockKey) -> None:
        self._inflight[key] = self._inflight.get(key, 0) + 1

    def _unpin(self, key: BlockKey) -> None:
        n = self._inflight.get(key, 0) - 1
        if n > 0:
            self._inflight[key] = n
        else:
            self._inflight.pop(key, None)

    def _protected(self) -> set[BlockKey]:
        """Blocks that must stay where they are: every sequence's newest block."""
        return {(sid, len(s.table) - 1) for sid, s in self.seqs.items() if s.table}

    def _lower_tier(self, tier: str) -> str | None:
        for t in TIERS[TIERS.index(tier) + 1:]:
            if self.tiers[t].capacity > 0:
                return t
        return None

    def _make_room(self, tier: str, exclude: set[BlockKey]) -> bool:
        """Free one slot in `tier` by moving a victim one tier down (recursively).
        False if impossible, and then every tier is unchanged.
        """
        if self.tiers[tier].num_free > 0:
            return True
        if self.tiers[tier].capacity == 0:
            return False
        candidates = [k for k in self.owner[tier].values() if k not in exclude and k not in self._inflight]
        victim = self.policy.choose_victim(candidates, tier)
        if victim is None:
            self._pin_blockers.update(k for k in self.owner[tier].values() if k in self._inflight
                                      and k not in exclude and not self.policy.pinned(k, tier))
            return False
        lower = self._lower_tier(tier)
        if lower is None or not self._make_room(lower, exclude):
            return False
        self._move(victim, lower)
        return True

    def _wait_for_pins(self, keys: set[BlockKey]) -> None:
        """Wait until a copy pinning one of `keys` ends, counted as stall.
        Never call this holding the lock: the worker needs it to unpin.
        """
        if self._lock._is_owned():
            raise RuntimeError("cannot wait for the prefetch worker while holding the manager lock")
        t0 = time.perf_counter()
        try:
            self.prefetcher.wait_unpinned(keys)
        finally:
            self.stats.pin_waits += 1
            self.stats.stall_pin_wait_s += time.perf_counter() - t0

    def _move(self, key: BlockKey, dst: str) -> None:
        """Copy a block to `dst`, free its old slot and repoint the block table. Timed as stall."""
        seq_id, j = key
        loc = self.seqs[seq_id].table[j]
        src_tier, dst_tier = self.tiers[loc.tier], self.tiers[dst]
        slot = dst_tier.alloc()
        _sync(self.device)  # don't bill queued compute to the move
        t0 = time.perf_counter()
        dst_tier.write(slot, src_tier.read(loc.slot))
        _sync(self.device)
        self.stats.stall_s += time.perf_counter() - t0

        src_tier.free(loc.slot)
        del self.owner[loc.tier][loc.slot]
        self.owner[dst][slot] = key
        pair = f"{loc.tier}->{dst}"
        self.stats.moved_blocks[pair] += 1
        self.stats.moved_bytes[pair] += self.bytes_per_block
        self.seqs[seq_id].table[j] = BlockLoc(dst, slot, loc.version)
        self._update_peaks()
        if self.prefetcher is not None and pair.startswith("gpu->"):
            self.prefetcher.on_evicted(key)

    def _update_peaks(self) -> None:
        for t in TIERS:
            self.stats.peak_used[t] = max(self.stats.peak_used[t], self.tiers[t].num_used)

    def _new_block(self, seq_id: int) -> None:
        """Append a block to the sequence, on the GPU. The previous newest block becomes evictable."""
        while True:
            with self._lock:
                blockers = self._new_block_locked(seq_id)
            if not blockers:
                return
            self._wait_for_pins(blockers)  # outside the lock: the worker needs it to unpin

    def _new_block_locked(self, seq_id: int) -> set[BlockKey]:
        """Place the block, or return the pinned blocks to wait for. Raises if waiting cannot help."""
        seq = self.seqs[seq_id]
        self._pin_blockers.clear()
        seq.table.append(None)  # the old newest block is no longer protected
        key = (seq_id, len(seq.table) - 1)
        if not self._make_room("gpu", self._protected()):
            seq.table.pop()
            if self._pin_blockers:
                return set(self._pin_blockers)
            raise OffloadError(
                f"cannot place a new KV block for sequence {seq_id}: "
                + ", ".join(f"{t.upper()} {self.tiers[t].num_used}/{self.tiers[t].capacity}" for t in TIERS)
                + " blocks used. Either every tier is full, or every GPU block is a newest block "
                "or pinned by the eviction policy. Give the tiers more blocks."
            )
        slot = self.gpu.alloc()
        self.owner["gpu"][slot] = key
        seq.table[-1] = BlockLoc("gpu", slot, self._next_gen())
        self.policy.on_new_block(key)
        self._update_peaks()
        return set()

    def _ensure_on_gpu(self, key: BlockKey, pinned: set[BlockKey]) -> int | None:
        """GPU slot of `key`, moving it up if needed. None if no GPU slot could be freed."""
        loc = self.seqs[key[0]].table[key[1]]
        if loc.tier == "gpu":
            return loc.slot
        while True:
            with self._lock:
                if key in self._inflight:  # a block whose copy is in flight is never moved
                    blockers = {key}
                else:
                    self._pin_blockers.clear()
                    exclude = self._protected() | pinned | {key}
                    if self._make_room("gpu", exclude):
                        self._move(key, "gpu")
                        return self.seqs[key[0]].table[key[1]].slot
                    if self._swap_up(key, exclude):
                        return self.seqs[key[0]].table[key[1]].slot
                    if not self._pin_blockers:
                        return None
                    blockers = set(self._pin_blockers)
            self._wait_for_pins(blockers)  # outside the lock: the worker needs it to unpin

    def _swap_up(self, key: BlockKey, exclude: set[BlockKey]) -> bool:
        """Move `key` up when the tiers below are full: stage it, free its slot, then evict into that slot."""
        seq_id, j = key
        loc = self.seqs[seq_id].table[j]
        src = self.tiers[loc.tier]
        _sync(self.device)
        t0 = time.perf_counter()
        staged = src.read(loc.slot).clone()  # the slot may be overwritten by the victim below
        self.stats.stall_s += time.perf_counter() - t0
        src.free(loc.slot)
        del self.owner[loc.tier][loc.slot]

        if not self._make_room("gpu", exclude):  # nothing moved, so the freed slot is still free
            slot = src.alloc()
            assert slot == loc.slot
            self.owner[loc.tier][slot] = key
            return False

        slot = self.gpu.alloc()
        _sync(self.device)
        t0 = time.perf_counter()
        self.gpu.write(slot, staged)
        _sync(self.device)
        self.stats.stall_s += time.perf_counter() - t0
        self.owner["gpu"][slot] = key
        pair = f"{loc.tier}->gpu"
        self.stats.moved_blocks[pair] += 1
        self.stats.moved_bytes[pair] += self.bytes_per_block
        self.seqs[seq_id].table[j] = BlockLoc("gpu", slot, loc.version)
        self._update_peaks()
        return True

    def _bypass_read(self, loc: BlockLoc, layer_idx: int) -> torch.Tensor:
        """Copy one layer of a non-GPU block straight to the device, without installing it."""
        _sync(self.device)
        t0 = time.perf_counter()
        part = self.tiers[loc.tier].read(loc.slot)[layer_idx].to(self.device)
        _sync(self.device)
        self.stats.stall_s += time.perf_counter() - t0
        self.stats.bypass_reads += 1
        self.stats.bypass_bytes += self.bytes_per_block // self.n_layer
        return part

    def update(
        self, seq_id: int, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V for one layer of one sequence; return that layer's full K and V in token order."""
        B, H, T, D = k_new.shape
        if B != 1:
            raise ValueError(f"BlockManager.update handles one sequence per call, got batch {B}")
        seq = self.seqs[seq_id]
        BS = self.block_size
        start, end = seq.length, seq.length + T
        first, last = start // BS, (end - 1) // BS
        if layer_idx == 0:
            self.policy.begin_step()
            while len(seq.table) <= last:
                self._new_block(seq_id)
        if self.prefetcher is not None:
            # The last layer prefetches layer 0 of the next step.
            self.prefetcher.schedule(seq_id, (layer_idx + 1) % self.n_layer)

        touched = {(seq_id, j) for j in range(first, last + 1)}
        for j in range(first, last + 1):
            slot = self._ensure_on_gpu((seq_id, j), touched)
            if slot is None:
                raise OffloadError(
                    f"{T} new tokens span blocks {first}..{last}, but they cannot all be on the GPU at once "
                    f"({self.gpu.capacity} GPU blocks). Prefill one block at a time (generate_offloaded does)."
                )
            a, b = max(start, j * BS), min(end, (j + 1) * BS)
            dst = self.gpu.storage[slot, layer_idx]
            dst[0, :, a - j * BS : b - j * BS] = k_new[0, :, a - start : b - start].to(self.dtype)
            dst[1, :, a - j * BS : b - j * BS] = v_new[0, :, a - start : b - start].to(self.dtype)
            self.seqs[seq_id].table[j].version = self._next_gen()  # the bytes changed: older copies are stale
            self.policy.on_access((seq_id, j))

        if layer_idx == self.n_layer - 1:
            seq.length = end
        kv = self._gather(seq_id, layer_idx, end)
        if self.prefetcher is not None:
            self.prefetcher.retire_layer(layer_idx)
        return kv[0].unsqueeze(0), kv[1].unsqueeze(0)

    def _gather(self, seq_id: int, layer_idx: int, end: int) -> torch.Tensor:
        """Read every block of the sequence for one layer, in order."""
        seq = self.seqs[seq_id]
        BS, n = self.block_size, len(seq.table)
        self.stats.reads += n

        if all(loc.tier == "gpu" for loc in seq.table):
            self.stats.found_in["gpu"] += n
            for j in range(n):
                self.policy.on_access((seq_id, j))
            slots = tuple(loc.slot for loc in seq.table)
            if slots != seq.gather_slots:
                seq.gather_idx = torch.tensor(slots, device=self.device)
                seq.gather_slots = slots
            idx = seq.gather_idx
            blocks = self.gpu.storage[idx, layer_idx]
            out = blocks.permute(1, 2, 0, 3, 4).reshape(2, self.n_head, n * BS, self.head_size)
            return out[:, :, :end]

        out = torch.empty((2, self.n_head, n * BS, self.head_size), device=self.device, dtype=self.dtype)
        pf = self.prefetcher
        for j in range(n):
            loc = seq.table[j]
            self.stats.found_in[loc.tier] += 1
            if pf is not None and loc.tier != "gpu":
                entry = pf.take((seq_id, j), layer_idx)
                if entry is not None:
                    out[:, :, j * BS : (j + 1) * BS] = pf.buffer(entry)
                    pf.release(entry)
                    self.policy.on_access((seq_id, j))
                    continue
                self.stats.fallbacks += 1
            slot = self._ensure_on_gpu((seq_id, j), set())
            # Copy right away: fetching a later block may evict this one again.
            src = self.gpu.storage[slot, layer_idx] if slot is not None else self._bypass_read(loc, layer_idx)
            out[:, :, j * BS : (j + 1) * BS] = src
            self.policy.on_access((seq_id, j))
        return out[:, :, :end]

    @property
    def wants_attention_scores(self) -> bool:
        return self.policy.wants_attention_scores

    def report_attention(self, seq_id: int, layer_idx: int, weights: torch.Tensor) -> None:
        """Pass each block's share of the attention weights to the policy, without a host sync."""
        per_key = weights.sum(dim=(0, 1, 2))
        n = len(self.seqs[seq_id].table)
        per_key = torch.nn.functional.pad(per_key, (0, n * self.block_size - per_key.shape[0]))
        self.policy.on_attention(seq_id, per_key.view(n, self.block_size).sum(dim=1))

    @property
    def bytes_per_block(self) -> int:
        return self.gpu.bytes_per_block

    def used_bytes(self) -> dict[str, int]:
        return {t: self.tiers[t].used_bytes() for t in TIERS}

    def reserved_bytes(self) -> dict[str, int]:
        return {t: self.tiers[t].reserved_bytes() for t in TIERS}

    def check_invariants(self) -> None:
        """Raise AssertionError if any block table entry, owner map or free list is inconsistent."""
        seen: set[tuple[str, int]] = set()
        for sid, seq in self.seqs.items():
            assert len(seq.table) >= -(-seq.length // self.block_size), f"seq {sid}: table too short"
            for j, loc in enumerate(seq.table):
                assert loc is not None, f"seq {sid} block {j} has no location"
                tier = self.tiers[loc.tier]
                assert 0 <= loc.slot < tier.capacity, f"seq {sid} block {j}: slot {loc.slot} out of range"
                assert loc.slot in tier.used_slots, f"seq {sid} block {j}: slot {loc.slot} not allocated"
                assert (loc.tier, loc.slot) not in seen, f"seq {sid} block {j}: slot shared by two blocks"
                assert self.owner[loc.tier].get(loc.slot) == (sid, j), f"seq {sid} block {j}: owner map wrong"
                seen.add((loc.tier, loc.slot))
            if seq.table:
                assert seq.table[-1].tier == "gpu", f"seq {sid}: newest block is not on the GPU"
                for j, loc in enumerate(seq.table):
                    if self.policy.pinned((sid, j), "gpu"):
                        assert loc.tier == "gpu", f"seq {sid}: pinned block {j} left the GPU"
        versions = [loc.version for s in self.seqs.values() for loc in s.table]
        assert len(versions) == len(set(versions)), "two blocks share a data version"
        assert not self._inflight or self.prefetcher is not None, "blocks pinned with no prefetcher"
        for t in TIERS:
            tier = self.tiers[t]
            assert len(tier.free_slots) == len(set(tier.free_slots)), f"{t}: duplicate free slots"
            assert not (set(tier.free_slots) & tier.used_slots), f"{t}: slot both free and used"
            assert len(tier.free_slots) + len(tier.used_slots) == tier.capacity, f"{t}: slots lost"
            assert set(self.owner[t]) == tier.used_slots, f"{t}: used slots without an owner"
        assert len(seen) == sum(len(self.owner[t]) for t in TIERS), "owned slots not in any block table"
