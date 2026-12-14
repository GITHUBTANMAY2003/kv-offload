"""SSD tier: KV blocks in one preallocated file, read and written with explicit positional I/O.
It bypasses the OS file cache where it can, so reads really come from the disk.
"""

from __future__ import annotations

import mmap
import os
import sys
import uuid
from pathlib import Path

import torch

from kvoff.tiers import BlockTier

_ALIGN = 4096
_F_NOCACHE = 48  # macOS value, in case the fcntl module lacks the name


class SSDTier(BlockTier):
    """One fixed-size slot per block. `cache_bypass` says which bypass method is active."""

    name = "ssd"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype = torch.float32,
                 scratch_dir: str | os.PathLike = "scratch/kv_ssd"):
        super().__init__(capacity, block_shape, dtype)
        self.slot_bytes = -(-self.bytes_per_block // _ALIGN) * _ALIGN  # direct I/O needs 4 KiB aligned sizes
        self.path: Path | None = None
        self.fd: int | None = None
        self.cache_bypass = "none (tier disabled)"
        self._fadvise = False
        if capacity == 0:
            return

        scratch = Path(scratch_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        self.path = scratch / f"kv_blocks_{os.getpid()}_{uuid.uuid4().hex[:8]}.bin"
        self.fd, self.cache_bypass = self._open(self.path)
        # Direct I/O needs a page-aligned buffer, which mmap always gives.
        self._buf = mmap.mmap(-1, self.slot_bytes)
        self._buf_view = memoryview(self._buf)
        self._preallocate()

    def _open(self, path: Path) -> tuple[int, str]:
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        if sys.platform.startswith("linux") and hasattr(os, "O_DIRECT"):
            try:
                return os.open(path, flags | os.O_DIRECT, 0o600), "O_DIRECT (Linux)"
            except OSError:
                pass  # e.g. tmpfs: fall back to fadvise below
        fd = os.open(path, flags, 0o600)
        if sys.platform == "darwin":
            import fcntl

            try:
                fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", _F_NOCACHE), 1)
                return fd, "F_NOCACHE (macOS)"
            except OSError:
                return fd, "none (F_NOCACHE failed; reads may come from the page cache)"
        if hasattr(os, "posix_fadvise"):
            self._fadvise = True
            return fd, "posix_fadvise DONTNEED (Linux)"
        return fd, "none (reads may come from the page cache)"

    def _preallocate(self) -> None:
        """Write zeros to every slot so the file really occupies `capacity` slots on disk."""
        self._buf_view[:] = bytes(self.slot_bytes)
        for slot in range(self.capacity):
            self._pwrite(slot)
        os.fsync(self.fd)

    def _pwrite(self, slot: int) -> None:
        off = slot * self.slot_bytes
        n = os.pwritev(self.fd, [self._buf_view], off)
        if n != self.slot_bytes:
            raise OSError(f"short write to SSD slot {slot}: {n} of {self.slot_bytes} bytes")
        if self._fadvise:
            os.fdatasync(self.fd)
            os.posix_fadvise(self.fd, off, self.slot_bytes, os.POSIX_FADV_DONTNEED)

    def write(self, slot: int, block: torch.Tensor) -> None:
        if slot not in self.used_slots:
            raise RuntimeError(f"ssd slot {slot} is not allocated")
        raw = block.detach().to("cpu", self.dtype).contiguous().view(-1).view(torch.uint8)
        dst = torch.frombuffer(self._buf, dtype=torch.uint8, count=self.bytes_per_block)
        dst.copy_(raw)
        self._pwrite(slot)

    def read(self, slot: int) -> torch.Tensor:
        """Read a slot from disk into the shared I/O buffer; returns a CPU view of it. Copy before the next read."""
        if slot not in self.used_slots:
            raise RuntimeError(f"ssd slot {slot} is not allocated")
        off = slot * self.slot_bytes
        n = os.preadv(self.fd, [self._buf_view], off)
        if n != self.slot_bytes:
            raise OSError(f"short read from SSD slot {slot}: {n} of {self.slot_bytes} bytes")
        if self._fadvise:
            os.posix_fadvise(self.fd, off, self.slot_bytes, os.POSIX_FADV_DONTNEED)
        raw = torch.frombuffer(self._buf, dtype=torch.uint8, count=self.bytes_per_block)
        return raw.view(self.dtype).view(self.block_shape)

    @property
    def layer_bytes(self) -> int:
        """Bytes of one layer of one block."""
        return self.bytes_per_block // self.block_shape[0]

    def make_io_buffer(self) -> mmap.mmap:
        """A page-aligned buffer big enough for one slot, for a thread other than the main one."""
        return mmap.mmap(-1, max(self.slot_bytes, _ALIGN))

    def read_layer(self, slot: int, layer: int, buf: mmap.mmap) -> torch.Tensor:
        """Read one layer of a block into `buf` (from make_io_buffer); returns a CPU view of it.
        Reads the whole slot if a layer isn't a multiple of 4 KiB, to keep the I/O aligned.
        """
        lb = self.layer_bytes
        view = memoryview(buf)
        try:
            if lb % _ALIGN == 0:
                off, n_want, start = slot * self.slot_bytes + layer * lb, lb, 0
            else:
                off, n_want, start = slot * self.slot_bytes, self.slot_bytes, layer * lb
            n = os.preadv(self.fd, [view[:n_want]], off)
            if n != n_want:
                raise OSError(f"short read from SSD slot {slot}: {n} of {n_want} bytes")
            if self._fadvise:
                os.posix_fadvise(self.fd, off, n_want, os.POSIX_FADV_DONTNEED)
        finally:
            view.release()
        raw = torch.frombuffer(buf, dtype=torch.uint8, count=lb, offset=start)
        return raw.view(self.dtype).view(self.block_shape[1:])

    def reserved_bytes(self) -> int:
        return self.capacity * self.slot_bytes

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if getattr(self, "_buf", None) is not None:
            try:
                self._buf_view.release()
                self._buf.close()
            except BufferError:
                pass  # a tensor returned by read() still points at the buffer; it is freed with it
            self._buf = None
        if self.path is not None and self.path.exists():
            self.path.unlink()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
