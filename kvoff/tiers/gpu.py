"""Phase 4: GPU tier, KV blocks held on the model's device under a fixed block budget.

The device is whatever the model runs on: CUDA, MPS, or CPU if that is all
there is (then the "GPU" tier is just another tensor in RAM, which is fine for
correctness tests). The whole budget is allocated once, up front, so memory
use on the device never grows past `capacity` blocks.

New tokens are written straight into `storage[slot]`, and attention reads from
it, so the manager accesses `storage` directly instead of going through read().
"""

from __future__ import annotations

import torch

from kvoff.tiers import TensorTier


class GPUTier(TensorTier):
    name = "gpu"

    def __init__(self, capacity: int, block_shape: tuple[int, ...], dtype: torch.dtype = torch.float32,
                 device: torch.device | str = "cpu"):
        super().__init__(capacity, block_shape, dtype, device)
