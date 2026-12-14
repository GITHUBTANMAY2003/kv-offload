"""Eviction policies: they choose which block leaves a tier, and never drop data."""

from __future__ import annotations

from typing import Iterable

BlockKey = tuple[int, int]


class EvictionPolicy:
    """Base class. The manager never offers a sequence's newest block as a victim."""

    name = "base"
    wants_attention_scores = False
    min_gpu_blocks = 1  # the newest block must always fit on the GPU

    def begin_step(self) -> None:
        """Called once per forward pass (decode step or prefill chunk), before its first layer."""

    def on_new_block(self, key: BlockKey) -> None:
        pass

    def on_access(self, key: BlockKey) -> None:
        pass

    def on_attention(self, seq_id: int, block_weights) -> None:
        """block_weights: this layer's attention weight per block, as a device tensor."""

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
