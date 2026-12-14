"""Background prefetcher: copies layer l+1's blocks to the GPU while layer l computes.
It only stages copies: if one is missing or stale, the manager reads the block synchronously.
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


QUEUED, IN_FLIGHT, READY, SKIPPED = "queued", "in_flight", "ready", "skipped"


@dataclass
class _Entry:
    """One queued or staged copy: one layer of one block."""

    key: BlockKey
    layer: int
    slot: int
    state: str = QUEUED
    version: int = -1
    cancelled: bool = False
    done: threading.Event = field(default_factory=threading.Event)


class Prefetcher:
    """Worker thread plus a fixed set of staging buffers. The main thread owns the entries and the stats."""

    def __init__(self, manager, num_slots: int):
        self.mgr = manager
        self.device = manager.device
        self.num_slots = num_slots
        slice_shape = manager.block_shape[1:]
        self.cuda = self.device.type == "cuda"
        self.dev_bufs = torch.zeros((num_slots, *slice_shape), dtype=manager.dtype, device=self.device)
        # On a CPU "GPU" the device buffer is already host memory.
        self.host_bufs = (self.dev_bufs if self.device.type == "cpu" else
                          torch.zeros((num_slots, *slice_shape), dtype=manager.dtype, pin_memory=self.cuda))
        self.free_slots: list[int] = list(range(num_slots - 1, -1, -1))
        self.entries: dict[tuple[BlockKey, int], _Entry] = {}
        self.pending: tuple[int, int] | None = None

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
        self.retire_layer(layer)
        self.pending = (seq_id, layer)
        for j, loc in enumerate(self.mgr.seqs[seq_id].table):
            if loc is None or loc.tier == "gpu":
                continue
            if not self._enqueue((seq_id, j), layer):
                break  # out of staging slots: the rest use the synchronous path

    def on_evicted(self, key: BlockKey) -> None:
        """A block just left the GPU (main thread, under the manager's lock): queue it for the pending layer."""
        if self.pending is None or self.pending[0] != key[0] or self.error is not None:
            return
        layer = self.pending[1]
        old = self.entries.get((key, layer))
        if old is not None:
            if not (old.done.is_set() and old.state == SKIPPED):
                return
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
        """The staged copy for (key, layer), waiting if it is in flight. None means: use the sync path."""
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
        if e.state != READY:  # skipped: the block was already on the GPU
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
            if not e.done.is_set():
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
        """Wait for the in-flight copy of one of `keys` to end. The caller then re-checks under the lock."""
        for e in list(self.entries.values()):
            if e.key in keys and e.state == IN_FLIGHT and not e.done.is_set():
                self._wait(e)
                return
        self.check()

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
        """Copy one queued slice, with its block pinned until the copy is done."""
        if self.delay_s:
            time.sleep(self.delay_s)
        mgr = self.mgr
        with mgr._lock:  # look it up now: the block may have moved since it was queued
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
            src = mgr.ssd.read_layer(loc.slot, e.layer, self._ssd_buf)
            self.host_bufs[e.slot].copy_(src)
            src = self.host_bufs[e.slot]
        else:
            src = mgr.cpu.storage[loc.slot, e.layer]
        dst = self.dev_bufs[e.slot]
        if self.cuda:
            with torch.cuda.stream(self.stream):
                if self.released[e.slot] is not None:
                    self.stream.wait_event(self.released[e.slot])  # main stream finished reading this slot
                dst.copy_(src, non_blocking=True)
            # The source slot can be reused after this, so the copy must be finished.
            self.stream.synchronize()
        elif dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
