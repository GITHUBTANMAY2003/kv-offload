"""Naive KV cache: one key and one value tensor per layer, growing with every token."""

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
        """Append new K/V for one layer and return that layer's full K and V."""
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k_new
            self.values[layer_idx] = v_new
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k_new], dim=2)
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
