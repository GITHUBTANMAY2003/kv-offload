"""Eviction policies (Phase 4).

A policy only decides *which* block leaves a tier when the manager needs room.
It never drops data: the manager moves the chosen block one tier down.

Blocks are named by a key (seq_id, logical_block_index). The manager tells the
policy when a decode step begins, when a block is created, read or freed, and
(if the policy sets `wants_attention_scores`) how much attention weight each
block received, as a device tensor so no host sync is forced.

The manager never offers a sequence's newest block (it is being written to).
A policy can pin more blocks with `pinned`, e.g. the attention sink.
"""

from __future__ import annotations

from typing import Iterable

BlockKey = tuple[int, int]  # (seq_id, logical block index)


class EvictionPolicy:
    name = "base"
    wants_attention_scores = False  # if True, attention reports per-block weights via on_attention
    min_gpu_blocks = 1  # the newest block must always fit on the GPU

    def begin_step(self) -> None:
        """Called once per forward pass (decode step or prefill chunk), before its first layer."""

    def on_new_block(self, key: BlockKey) -> None:
        pass

    def on_access(self, key: BlockKey) -> None:
        pass

    def on_attention(self, seq_id: int, block_weights) -> None:
        """block_weights: (n_blocks,) tensor on the model's device, this layer's weight per block."""

    def on_free(self, key: BlockKey) -> None:
        pass

    def pinned(self, key: BlockKey, tier: str) -> bool:
        """True if `key` must not leave `tier` (on top of the manager's newest-block rule)."""
        return False

    def choose_victim(self, candidates: Iterable[BlockKey], tier: str) -> BlockKey | None:
        """Pick the block to move out of `tier`, or None if every candidate is pinned."""
        allowed = [k for k in candidates if not self.pinned(k, tier)]
        return self._pick(allowed, tier) if allowed else None

    def _pick(self, candidates: list[BlockKey], tier: str) -> BlockKey:
        raise NotImplementedError


def make_policy(name: str, **kwargs) -> EvictionPolicy:
    from kvoff.policies.h2o import H2OPolicy
    from kvoff.policies.lru import LRUPolicy

    policies = {"lru": LRUPolicy, "h2o": H2OPolicy}
    if name not in policies:
        raise ValueError(f"unknown eviction policy {name!r}; choose one of {sorted(policies)}")
    return policies[name](**kwargs)
