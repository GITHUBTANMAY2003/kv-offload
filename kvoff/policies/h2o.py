"""Phase 4: attention-score (H2O "heavy hitter") eviction policy, keeping the attention sink on the GPU.

Attention reports, for every layer and step, how much softmax weight each
block received (summed over heads and over the new queries). The policy keeps
a running sum per block and evicts the GPU block with the lowest score: the
block the model has cared least about so far.

The first `sink_blocks` blocks of every sequence never leave the GPU. Models
put a lot of attention on the first tokens (attention sinks, StreamingLLM), so
moving them away would make nearly every step miss.

Unlike the H2O paper we never *drop* low-score tokens; we only move them to a
slower tier, so the output stays exact.

Keeping the scores on the device
--------------------------------
The running sums live in one tensor per sequence on the model's device, and
reports are added there with no host round trip. Reading them back to Python
(`.tolist()`) forces the GPU to finish all queued work, so it happens only
when an eviction decision needs the scores, and at most once per decode step
(`begin_step`). Decisions therefore use the scores as of the end of the
previous step (the current step's earlier layers are added at the next
readback). `readbacks` counts the host syncs.
"""

from __future__ import annotations

import torch

from kvoff.policies import BlockKey, EvictionPolicy


class H2OPolicy(EvictionPolicy):
    name = "h2o"
    wants_attention_scores = True

    def __init__(self, sink_blocks: int = 1):
        self.sink_blocks = sink_blocks
        self.min_gpu_blocks = sink_blocks + 1  # sinks + the newest block
        self.scores: dict[BlockKey, float] = {}  # host copy, refreshed lazily from the device sums
        self._device_sums: dict[int, torch.Tensor] = {}  # seq_id -> (n_blocks,) running sums on device
        self._dirty: set[int] = set()  # sequences with reports not yet copied to `scores`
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
        elif sums.shape[0] < n:  # the sequence grew a block since the last report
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
        values = torch.cat([self._device_sums[s] for s in seqs]).tolist()  # the only sync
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
