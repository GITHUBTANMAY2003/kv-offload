"""Storage tiers for KV blocks (Phase 4).

Every tier is a store of fixed-size blocks with a capacity (in blocks) and a
free list. A block is the K and V of every layer for `block_size` tokens, laid
out as (L, 2, H, BS, D): layer, K-or-V, head, token slot, head dimension. That
is the same unit as one physical block of the Phase 3 paged cache.

Tiers only store bytes. Which block lives where, and when it moves, is decided
by kvoff.manager.BlockManager.
"""

from __future__ import annotations

import math

import torch


class BlockTier:
    """Base class: capacity, free list and size accounting. Subclasses store the data."""

    name = "tier"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype):
        if capacity < 0:
            raise ValueError(f"{self.name} capacity must be >= 0, got {capacity}")
        self.capacity = capacity
        self.block_shape = tuple(block_shape)
        self.dtype = dtype
        self.free_slots: list[int] = list(range(capacity - 1, -1, -1))  # pop() hands out 0, 1, 2, ...
        self.used_slots: set[int] = set()

    # -- free list ------------------------------------------------------- #
    def alloc(self) -> int:
        if not self.free_slots:
            raise RuntimeError(f"{self.name} tier is full ({self.capacity} blocks)")
        slot = self.free_slots.pop()
        self.used_slots.add(slot)
        return slot

    def free(self, slot: int) -> None:
        if slot not in self.used_slots:
            raise RuntimeError(f"{self.name} slot {slot} is not allocated")
        self.used_slots.remove(slot)
        self.free_slots.append(slot)

    @property
    def num_free(self) -> int:
        return len(self.free_slots)

    @property
    def num_used(self) -> int:
        return len(self.used_slots)

    @property
    def is_full(self) -> bool:
        return not self.free_slots

    # -- sizes ----------------------------------------------------------- #
    @property
    def bytes_per_block(self) -> int:
        elem = torch.empty((), dtype=self.dtype).element_size()
        return math.prod(self.block_shape) * elem

    def reserved_bytes(self) -> int:
        return self.capacity * self.bytes_per_block

    def used_bytes(self) -> int:
        return self.num_used * self.bytes_per_block

    # -- data (subclasses) ----------------------------------------------- #
    def read(self, slot: int) -> torch.Tensor:
        """The block in `slot`, shape block_shape. May be a view or a reused buffer: copy it before the next read."""
        raise NotImplementedError

    def write(self, slot: int, block: torch.Tensor) -> None:
        """Store `block` (shape block_shape, any device) in `slot`."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class TensorTier(BlockTier):
    """A tier backed by one preallocated tensor of shape (capacity, *block_shape)."""

    def __init__(self, capacity, block_shape, dtype, device, pin_memory: bool = False):
        super().__init__(capacity, block_shape, dtype)
        self.device = torch.device(device)
        self.storage = torch.zeros((capacity, *self.block_shape), dtype=dtype, device=self.device,
                                   pin_memory=pin_memory)

    def read(self, slot: int) -> torch.Tensor:
        return self.storage[slot]

    def write(self, slot: int, block: torch.Tensor) -> None:
        self.storage[slot].copy_(block)
