"""Attention-score (H2O) eviction policy: evicts the block the model has attended to least."""

from __future__ import annotations

import torch

from kvoff.policies import BlockKey, EvictionPolicy


class H2OPolicy(EvictionPolicy):
    """Keeps a running attention sum per block. The first `sink_blocks` blocks never leave the GPU."""

    name = "h2o"
    wants_attention_scores = True

    def __init__(self, sink_blocks: int = 1):
        self.sink_blocks = sink_blocks
        self.min_gpu_blocks = sink_blocks + 1
        self.scores: dict[BlockKey, float] = {}  # host copy, refreshed lazily
        self._device_sums: dict[int, torch.Tensor] = {}
        self._dirty: set[int] = set()
        self._read_this_step = False
        self.readbacks = 0

    def begin_step(self) -> None:
        self._read_this_step = False

    def on_new_block(self, key: BlockKey) -> None:
        self.scores[key] = 0.0

    def on_attention(self, seq_id: int, block_weights: torch.Tensor) -> None:
        sums = self._device_sums.get(seq_id)
        n = block_weights.shape[0]
        if sums is None:
            sums = torch.zeros(n, dtype=torch.float32, device=block_weights.device)
        elif sums.shape[0] < n:
            sums = torch.nn.functional.pad(sums, (0, n - sums.shape[0]))
        sums[:n] += block_weights.float()
        self._device_sums[seq_id] = sums
        self._dirty.add(seq_id)

    def on_free(self, key: BlockKey) -> None:
        self.scores.pop(key, None)
        self._device_sums.pop(key[0], None)
        self._dirty.discard(key[0])

    def pinned(self, key: BlockKey, tier: str) -> bool:
        return tier == "gpu" and key[1] < self.sink_blocks

    def _refresh(self) -> None:
        """Copy the device sums to `scores`: one host sync for all dirty sequences, at most once per step."""
        if not self._dirty or self._read_this_step:
            return
        seqs = sorted(self._dirty)
        values = torch.cat([self._device_sums[s] for s in seqs]).tolist()  # the only host sync
        self.readbacks += 1
        self._read_this_step = True
        self._dirty.clear()
        i = 0
        for s in seqs:
            n = self._device_sums[s].shape[0]
            for j in range(n):
                if (s, j) in self.scores:
                    self.scores[(s, j)] = values[i + j]
            i += n

    def _pick(self, candidates: list[BlockKey], tier: str) -> BlockKey:
        self._refresh()
        return min(candidates, key=lambda k: (self.scores.get(k, 0.0), k))
