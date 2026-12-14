"""CPU tier: KV blocks in host memory."""

from __future__ import annotations

import torch

from kvoff.tiers import TensorTier


class CPUTier(TensorTier):
    """Pinned only when CUDA is available: that is what allows asynchronous copies to the GPU."""

    name = "cpu"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype = torch.float32):
        self.pinned = torch.cuda.is_available() and capacity > 0
        super().__init__(capacity, block_shape, dtype, "cpu", pin_memory=self.pinned)
