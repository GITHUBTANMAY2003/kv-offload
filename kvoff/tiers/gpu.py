"""GPU tier: KV blocks on the model's device, under a fixed block budget."""

from __future__ import annotations

import torch

from kvoff.tiers import TensorTier


class GPUTier(TensorTier):
    """Allocated once, up front. The manager reads and writes `storage` directly."""

    name = "gpu"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype = torch.float32,
                 device: torch.device | str = "cpu"):
        super().__init__(capacity, block_shape, dtype, device)
