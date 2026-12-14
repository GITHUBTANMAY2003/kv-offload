"""Paged KV cache: fixed-size blocks from one shared pool, with a block table per sequence."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


class OutOfBlocks(RuntimeError):
    """The pool has no free blocks left."""


@dataclass
class _Sequence:
    """Block table and length of one sequence."""

    table: list[int] = field(default_factory=list)
    length: int = 0
    table_tensor: torch.Tensor | None = None


class PagedKVCache:
    """A fixed pool of KV blocks shared by many sequences."""

    def __init__(
        self,
        config,
        num_blocks: int,
        block_size: int = 16,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.n_layer = config.n_layer
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (num_blocks, self.n_head, block_size, self.head_size)
        self.k_pools = [torch.zeros(shape, device=self.device, dtype=dtype) for _ in range(self.n_layer)]
        self.v_pools = [torch.zeros(shape, device=self.device, dtype=dtype) for _ in range(self.n_layer)]

        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.seqs: dict[int, _Sequence] = {}
        self._next_id = 0

    def add_sequence(self, seq_id: int | None = None) -> int:
        """Register a new, empty sequence and return its id."""
        if seq_id is None:
            while self._next_id in self.seqs:
                self._next_id += 1
            seq_id = self._next_id
        if seq_id in self.seqs:
            raise ValueError(f"sequence {seq_id} already exists")
        self.seqs[seq_id] = _Sequence()
        return seq_id

    def free_sequence(self, seq_id: int) -> None:
        """Forget a sequence and return all its blocks to the free list."""
        seq = self.seqs.pop(seq_id)
        self.free_blocks.extend(reversed(seq.table))

    def seq_len(self, seq_id: int) -> int:
        """Number of tokens cached for a sequence."""
        return self.seqs[seq_id].length

    def block_table(self, seq_id: int) -> list[int]:
        return list(self.seqs[seq_id].table)

    def _ensure_capacity(self, seq: _Sequence, n_tokens: int) -> None:
        """Make sure `seq` owns enough blocks for n_tokens. All-or-nothing."""
        needed = -(-n_tokens // self.block_size) - len(seq.table)
        if needed <= 0:
            return
        if needed > len(self.free_blocks):
            raise OutOfBlocks(
                f"need {needed} more block(s) of {self.block_size} tokens but only "
                f"{len(self.free_blocks)} of {self.num_blocks} are free"
            )
        for _ in range(needed):
            seq.table.append(self.free_blocks.pop())
        seq.table_tensor = torch.tensor(seq.table, device=self.device, dtype=torch.long)

    def update(
        self, seq_id: int, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V for one layer of one sequence; return that layer's full K and V.
        The length only advances after the last layer, so every layer writes to the same positions.
        """
        B, H, T, D = k_new.shape
        if B != 1:
            raise ValueError(f"PagedKVCache.update handles one sequence per call, got batch {B}")
        seq = self.seqs[seq_id]
        start, end = seq.length, seq.length + T
        if layer_idx == 0:
            self._ensure_capacity(seq, end)  # raises OutOfBlocks before anything is written

        pos = torch.arange(start, end, device=self.device)
        blocks = seq.table_tensor[pos // self.block_size]
        slots = pos % self.block_size

        k_pool, v_pool = self.k_pools[layer_idx], self.v_pools[layer_idx]
        # Indexing the pool gives (T, H, D), but new K/V are (1, H, T, D).
        k_pool[blocks, :, slots] = k_new[0].transpose(0, 1).to(self.dtype)
        v_pool[blocks, :, slots] = v_new[0].transpose(0, 1).to(self.dtype)

        if layer_idx == self.n_layer - 1:
            seq.length = end

        n = len(seq.table)
        k = k_pool[seq.table_tensor]
        v = v_pool[seq.table_tensor]
        k = k.transpose(0, 1).reshape(H, n * self.block_size, D)[:, :end]
        v = v.transpose(0, 1).reshape(H, n * self.block_size, D)[:, :end]
        return k.unsqueeze(0), v.unsqueeze(0)

    @property
    def bytes_per_token(self) -> int:
        """K and V, all layers, one token: 2 * L * H * D * element size."""
        elem = torch.empty((), dtype=self.dtype).element_size()
        return 2 * self.n_layer * self.n_head * self.head_size * elem

    @property
    def bytes_per_block(self) -> int:
        return self.bytes_per_token * self.block_size

    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def reserved_bytes(self) -> int:
        """Bytes the whole pool takes, used or not."""
        return self.num_blocks * self.bytes_per_block

    def allocated_bytes(self) -> int:
        """Bytes in blocks currently owned by some sequence."""
        return self.num_used_blocks() * self.bytes_per_block

    def used_bytes(self) -> int:
        """Bytes actually holding tokens."""
        return sum(s.length for s in self.seqs.values()) * self.bytes_per_token

    def wasted_bytes(self) -> int:
        """Empty slots in sequences' partly filled last blocks."""
        return self.allocated_bytes() - self.used_bytes()
