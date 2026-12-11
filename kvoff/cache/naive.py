"""Phase 2: a naive per-layer K/V store that grows each decode step.

During decoding, every new token needs the keys and values of all earlier
tokens. Instead of recomputing them each step, we keep them here, one entry
per layer, and append the new token's K and V along the tokens axis.

"Naive" because appending uses torch.cat, which allocates a new tensor and
copies the whole history every step. Phase 3 replaces this with fixed-size
blocks in a preallocated pool.

Shape legend: B = batch, H = heads, T = tokens, D = head size.
"""

from __future__ import annotations

import torch


class KVCache:
    """Holds keys and values for every layer, each shaped (B, H, T, D)."""

    def __init__(self, n_layer: int):
        self.n_layer = n_layer
        self.keys: list[torch.Tensor | None] = [None] * n_layer
        self.values: list[torch.Tensor | None] = [None] * n_layer

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new keys/values for one layer and return that layer's full K and V.

        k_new, v_new: (B, H, T_new, D)
        returns:      (B, H, T_past + T_new, D) each
        """
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k_new
            self.values[layer_idx] = v_new
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k_new], dim=2)  # along T
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v_new], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]

    def __len__(self) -> int:
        """Number of tokens cached so far (read from the last layer, which is filled last)."""
        k = self.keys[-1]
        return 0 if k is None else k.shape[2]

    @property
    def seq_len(self) -> int:
        return len(self)

    def nbytes(self) -> int:
        """Bytes used by all cached keys and values across all layers."""
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total

    def reset(self) -> None:
        self.keys = [None] * self.n_layer
        self.values = [None] * self.n_layer
