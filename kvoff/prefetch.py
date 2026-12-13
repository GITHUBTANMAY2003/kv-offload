"""Phase 5: background prefetcher that loads layer l+1's blocks while layer l computes.

Why this works
--------------
TinyGPT runs its layers in a fixed order, and with dense attention every layer
reads every block of the sequence. So when layer l starts we already know
exactly what layer l+1 will read: one (2, H, BS, D) slice of every block. The
manager calls `schedule(seq, l+1)` at the start of layer l (and, at the last
layer, `schedule(seq, 0)` for the next decode step). The lookahead is exactly
one layer.

Blocks evicted from the GPU *after* that schedule (by a fallback promotion or
a new block) are queued for the same pending layer as they leave
(`on_evicted`); otherwise each fallback would evict a block that then has no
prefetch for the next layer, whose fallback evicts another, and so on.

For every block of the sequence that is not on the GPU, a background worker
thread copies that layer's slice into one of a small, fixed set of GPU staging
buffers: SSD -> host buffer -> device, or CPU tier -> device. Prefetched slices
are only *staged*: the block stays in its tier, nothing is promoted or evicted
by the prefetcher.

When attention reads the block (`take`):
  * ready    -> use the staged copy (a prefetch hit, no waiting),
  * in flight or still queued -> wait for just that entry (a late prefetch),
  * never prefetched, or invalid -> the caller falls back to the synchronous
    Phase 4 path.

Correctness never depends on prefetch
-------------------------------------
* A block whose copy is in flight is pinned (`manager._inflight`): the manager
  will not evict or move it, so its source slot cannot be reused mid-copy.
* A queued request is *not* pinned. The worker looks the block up again, under
  the manager's lock, when it starts the copy, so if the policy moved the block
  after the request was queued, the worker reads it from where it is now (or
  skips it if it is on the GPU by then).
* Every block carries a data version (BlockLoc.version): new for every block,
  bumped on every write, kept when the block moves (a move copies the bytes
  unchanged). A staged copy records the version it read; if the block's data
  has changed since (or the block was freed and its id reused), the copy is
  discarded as stale and the read falls back to the synchronous path. Stale
  data is never used.

  Why not invalidate on every move: blocks are written only while they are on
  the GPU and only the newest block is written during decoding, so a block the
  worker copies (never on the GPU) keeps its bytes until it is freed. Dropping
  copies on every move made prefetch useless on MPS: a fallback promotion
  evicts another block, which discarded that block's staged copy, which caused
  the next fallback, and so on.
* If an eviction fails only because its candidates are pinned, the main thread
  releases the manager's lock, waits for those copies (`wait_unpinned`) and
  tries again. This cannot deadlock: the only lock the worker needs is the
  manager's, and the main thread never waits for the worker while holding it.
* An exception in the worker is stored and re-raised in the main thread (as
  PrefetchError) at the next schedule / take / close. Waiting never hangs on a
  dead worker.

Devices
-------
* CUDA: staging host buffers are pinned, the worker copies on its own CUDA
  stream with non_blocking=True and waits on its stream before marking an entry
  ready. Before overwriting a staging buffer it makes its stream wait for the
  main stream's last read of that buffer.
* MPS and CPU: a plain thread with blocking copies. SSD reads (which release
  the GIL) still overlap with compute. MPS has one command queue for every
  thread, so the worker's host -> device copies cannot run beside the model's
  kernels.

Threading rules: the main thread owns the entry table, the free-slot list and
all stats. The worker only reads tiers and the block table (under the lock, to
pin) and fills the staging buffer of the entry it was handed.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import torch

from kvoff.policies import BlockKey


class PrefetchError(RuntimeError):
    """The prefetch worker thread raised an exception; the original is the __cause__."""


# Entry states
QUEUED, IN_FLIGHT, READY, SKIPPED = "queued", "in_flight", "ready", "skipped"


@dataclass
class _Entry:
    key: BlockKey
    layer: int
    slot: int  # staging slot index
    state: str = QUEUED
    version: int = -1  # data version of the block the copy was read from
    cancelled: bool = False
    done: threading.Event = field(default_factory=threading.Event)


class Prefetcher:
    def __init__(self, manager, num_slots: int):
        self.mgr = manager
        self.device = manager.device
        self.num_slots = num_slots
        slice_shape = manager.block_shape[1:]  # (2, H, BS, D): one layer of one block
        self.cuda = self.device.type == "cuda"
        self.dev_bufs = torch.zeros((num_slots, *slice_shape), dtype=manager.dtype, device=self.device)
        # Host bounce buffers for SSD reads (pinned on CUDA). On a CPU "GPU" the device buffer is host memory.
        self.host_bufs = (self.dev_bufs if self.device.type == "cpu" else
                          torch.zeros((num_slots, *slice_shape), dtype=manager.dtype, pin_memory=self.cuda))
        self.free_slots: list[int] = list(range(num_slots - 1, -1, -1))
        self.entries: dict[tuple[BlockKey, int], _Entry] = {}
        self.pending: tuple[int, int] | None = None  # (seq_id, layer) of the last schedule()

        if self.cuda:
            self.stream = torch.cuda.Stream(device=self.device)
            self.released = [None] * num_slots  # main-stream event after the last read of each slot

        self._ssd_buf = manager.ssd.make_io_buffer() if manager.ssd.capacity > 0 else None
        self._queue: queue.Queue[_Entry | None] = queue.Queue()
        self.error: BaseException | None = None
        self._error_reported = False
        self.delay_s = 0.0  # test hook: artificial slowness per copy
        self._thread = threading.Thread(target=self._run, name="kvoff-prefetch", daemon=True)
        self._thread.start()

    @property
    def staging_bytes(self) -> int:
        """Device memory taken by the staging buffers."""
        return self.dev_bufs.numel() * self.dev_bufs.element_size()

    # ------------------------------------------------------------------ #
    # Main thread
    # ------------------------------------------------------------------ #
    def check(self) -> None:
        """Re-raise a worker exception in the calling (main) thread."""
        if self.error is not None and not self._error_reported:
            self._error_reported = True
            raise PrefetchError(f"prefetch worker failed: {self.error!r}") from self.error
        if self.error is not None:
            raise PrefetchError("prefetch worker is dead (its error was already reported)") from self.error

    def schedule(self, seq_id: int, layer: int) -> None:
        """Queue `layer`'s slice of every non-GPU block of `seq_id`, as far as staging slots allow."""
        self.check()
        self.retire_layer(layer)  # leftovers for this layer (e.g. another sequence's) were never used
        self.pending = (seq_id, layer)
        for j, loc in enumerate(self.mgr.seqs[seq_id].table):
            if loc is None or loc.tier == "gpu":
                continue
            if not self._enqueue((seq_id, j), layer):
                break  # out of staging slots: the rest fall back to the synchronous path

    def on_evicted(self, key: BlockKey) -> None:
        """A block just left the GPU (main thread, under the manager's lock): queue it for the pending layer."""
        if self.pending is None or self.pending[0] != key[0] or self.error is not None:
            return
        layer = self.pending[1]
        old = self.entries.get((key, layer))
        if old is not None:
            if not (old.done.is_set() and old.state == SKIPPED):
                return  # already queued, in flight, or ready
            del self.entries[(key, layer)]  # skipped while the block was on the GPU: try again
            self.mgr.stats.prefetch_wasted += 1
            self._free(old)
        self._enqueue(key, layer)

    def _enqueue(self, key: BlockKey, layer: int) -> bool:
        if not self.free_slots:
            return False
        e = _Entry(key, layer, self.free_slots.pop())
        self.entries[(key, layer)] = e
        self.mgr.stats.prefetch_issued += 1
        self._queue.put(e)
        return True

    def take(self, key: BlockKey, layer: int) -> _Entry | None:
        """The staged copy for (key, layer), waiting if it is in flight. None means: use the sync path.

        On success the caller copies `buffer(entry)` and then calls `release(entry)`.
        """
        e = self.entries.pop((key, layer), None)
        if e is None:
            return None
        stats = self.mgr.stats
        t0 = time.perf_counter()
        late = not e.done.is_set()
        self._wait(e)
        waited = time.perf_counter() - t0
        if late:
            stats.prefetch_late += 1
            stats.stall_prefetch_late_s += waited
        else:
            stats.stall_prefetch_ready_s += waited

        loc = self.mgr.seqs[key[0]].table[key[1]]
        if e.state != READY:  # skipped: the block was on the GPU by the time the worker got to it
            stats.prefetch_wasted += 1
            self._free(e)
            return None
        if loc.version != e.version:  # the block's bytes changed after the copy: never use it
            stats.prefetch_stale += 1
            stats.prefetch_wasted += 1
            self._free(e)
            return None
        if not late:
            stats.prefetch_hits += 1
        return e

    def buffer(self, e: _Entry) -> torch.Tensor:
        return self.dev_bufs[e.slot]

    def release(self, e: _Entry) -> None:
        """Give a used entry's slot back (after the caller has queued its read of the buffer)."""
        if self.cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self.released[e.slot] = ev
        self._free(e)

    def retire_layer(self, layer: int) -> None:
        """Drop every unused entry for `layer` (counted as wasted). Waits for in-flight ones first."""
        for k in [k for k in self.entries if k[1] == layer]:
            e = self.entries.pop(k)
            e.cancelled = True
            if not e.done.is_set():  # decoding waits here too, so it is stall like any other late copy
                t0 = time.perf_counter()
                self._wait(e)
                self.mgr.stats.stall_prefetch_late_s += time.perf_counter() - t0
            self.check()
            self.mgr.stats.prefetch_wasted += 1
            self._free(e)

    def cancel_sequence(self, seq_id: int) -> None:
        """Before a sequence is freed: cancel its entries and wait until none is in flight."""
        for k in [k for k in self.entries if k[0][0] == seq_id]:
            e = self.entries.pop(k)
            e.cancelled = True
            self._wait(e, raise_error=False)
            self.mgr.stats.prefetch_wasted += 1
            self._free(e)

    def wait_unpinned(self, keys: set[BlockKey]) -> None:
        """Wait for the in-flight copy of one of `keys` to end. The caller then re-checks under the lock.

        Only copies that have started are waited for: queued ones do not pin their block.
        """
        for e in list(self.entries.values()):
            if e.key in keys and e.state == IN_FLIGHT and not e.done.is_set():
                self._wait(e)
                return
        self.check()  # already unpinned since the caller looked (or the worker died)

    def wait_idle(self) -> None:
        """Wait until every queued entry is finished (tests and benchmarks)."""
        for e in list(self.entries.values()):
            self._wait(e)

    def close(self) -> None:
        """Stop the worker and join it. Re-raises a worker error that was never reported."""
        if self._thread.is_alive():
            for k in list(self.entries):
                self.entries[k].cancelled = True
            self._queue.put(None)
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise PrefetchError("prefetch worker did not stop within 10 s")
        self.entries.clear()
        if self._ssd_buf is not None:
            self._ssd_buf.close()
            self._ssd_buf = None
        if self.error is not None and not self._error_reported:
            self.check()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _free(self, e: _Entry) -> None:
        self.free_slots.append(e.slot)

    def _wait(self, e: _Entry, raise_error: bool = True) -> None:
        while not e.done.wait(0.05):
            if self.error is not None or not self._thread.is_alive():
                break
        if raise_error:
            self.check()
        if not e.done.is_set() and raise_error:
            raise PrefetchError("prefetch worker stopped with work outstanding")

    # ------------------------------------------------------------------ #
    # Worker thread
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        while True:
            e = self._queue.get()
            if e is None:
                return
            try:
                self._process(e)
            except BaseException as exc:  # noqa: BLE001 - reported to the main thread
                self.error = exc
                with self.mgr._lock:
                    self.mgr._unpin(e.key)
                e.state = SKIPPED
                e.done.set()
                self._drain()
                return

    def _drain(self) -> None:
        """After an error: release everyone waiting on queued entries."""
        while True:
            try:
                e = self._queue.get_nowait()
            except queue.Empty:
                return
            if e is None:
                return
            e.state = SKIPPED
            e.done.set()

    def _process(self, e: _Entry) -> None:
        if self.delay_s:
            time.sleep(self.delay_s)
        mgr = self.mgr
        with mgr._lock:  # resolve where the block is *now*, and pin it for the copy
            seq = mgr.seqs.get(e.key[0])
            loc = seq.table[e.key[1]] if seq is not None and e.key[1] < len(seq.table) else None
            if e.cancelled or loc is None or loc.tier == "gpu":
                e.state = SKIPPED
                e.done.set()
                return
            mgr._pin(e.key)
            e.version = loc.version
            e.state = IN_FLIGHT
        try:
            self._copy(e, loc)
        finally:
            with mgr._lock:
                mgr._unpin(e.key)
        e.state = READY
        e.done.set()

    def _copy(self, e: _Entry, loc) -> None:
        """Copy layer e.layer of the block at `loc` into staging slot e.slot."""
        mgr = self.mgr
        if loc.tier == "ssd":
            src = mgr.ssd.read_layer(loc.slot, e.layer, self._ssd_buf)  # disk -> worker's aligned buffer
            self.host_bufs[e.slot].copy_(src)  # -> host staging (pinned on CUDA)
            src = self.host_bufs[e.slot]
        else:  # CPU tier: the tier itself is host memory (pinned on CUDA)
            src = mgr.cpu.storage[loc.slot, e.layer]
        dst = self.dev_bufs[e.slot]
        if self.cuda:
            with torch.cuda.stream(self.stream):
                if self.released[e.slot] is not None:
                    self.stream.wait_event(self.released[e.slot])  # main stream finished reading this slot
                dst.copy_(src, non_blocking=True)
            # The source slot is unpinned and the host buffer reused after this, so the copy must be done.
            # Only the worker blocks here; the main stream keeps computing.
            self.stream.synchronize()
        elif dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
