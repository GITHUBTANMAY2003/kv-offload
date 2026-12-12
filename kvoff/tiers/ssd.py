"""Phase 4: SSD tier, KV blocks stored in one preallocated file with a fixed-size slot per block.

Slot i starts at byte i * slot_bytes. Blocks are read and written with plain
positional file reads and writes (preadv / pwritev) at those offsets; there is
no memory mapping, so every access is an explicit I/O call.

Bypassing the OS file cache
---------------------------
Without care, a block written a moment ago is still sitting in the kernel's
page cache, and "reading it from SSD" really copies it from RAM. To make the
SSD numbers honest the tier tries, in order:

* macOS:  fcntl(F_NOCACHE, 1) on the file descriptor. Reads and writes then
          skip the unified buffer cache (most effective with page-aligned
          offsets, sizes and buffers, which is why slots are padded to 4 KiB
          and the I/O buffer comes from mmap).
* Linux:  O_DIRECT (needs the same alignment, and a filesystem that supports
          it; tmpfs does not). If opening with O_DIRECT fails:
          posix_fadvise(POSIX_FADV_DONTNEED) after every write (after
          fdatasync, since only clean pages can be dropped) and after every
          read.
* else:   nothing; reads may be served from RAM.

`cache_bypass` says which one is active. The benchmark prints it.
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
_F_NOCACHE = 48  # from <sys/fcntl.h> on macOS, in case the fcntl module lacks the name


class SSDTier(BlockTier):
    name = "ssd"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype = torch.float32,
                 scratch_dir: str | os.PathLike = "scratch/kv_ssd"):
        super().__init__(capacity, block_shape, dtype)
        self.slot_bytes = -(-self.bytes_per_block // _ALIGN) * _ALIGN  # pad each slot to 4 KiB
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
        # Page-aligned I/O buffer (anonymous mmap is always page aligned), reused for every read/write.
        self._buf = mmap.mmap(-1, self.slot_bytes)
        self._buf_view = memoryview(self._buf)
        self._preallocate()

    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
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
