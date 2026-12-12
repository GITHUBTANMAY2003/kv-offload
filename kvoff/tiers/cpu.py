"""Phase 4: CPU tier, KV blocks held in host memory.

Pinned (page-locked) memory is used only when CUDA is available: it is what
lets CUDA copy host -> device asynchronously (Phase 5). MPS has no pinned
memory, and on Apple silicon CPU and GPU share the same physical RAM anyway.
"""

from __future__ import annotations

import torch

from kvoff.tiers import TensorTier


class CPUTier(TensorTier):
    name = "cpu"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype = torch.float32):
        self.pinned = torch.cuda.is_available() and capacity > 0
        super().__init__(capacity, block_shape, dtype, "cpu", pin_memory=self.pinned)
