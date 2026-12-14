"""Least-recently-used eviction policy."""

from __future__ import annotations

from collections import OrderedDict

from kvoff.policies import BlockKey, EvictionPolicy


class LRUPolicy(EvictionPolicy):
    """Evicts the block whose last read (or creation) is oldest."""

    name = "lru"

    def __init__(self):
        self._order: OrderedDict[BlockKey, None] = OrderedDict()  # oldest first

    def on_new_block(self, key: BlockKey) -> None:
        self._order[key] = None
        self._order.move_to_end(key)

    def on_access(self, key: BlockKey) -> None:
        self._order.move_to_end(key)

    def on_free(self, key: BlockKey) -> None:
        self._order.pop(key, None)

    def _pick(self, candidates: list[BlockKey], tier: str) -> BlockKey:
        allowed = set(candidates)
        for key in self._order:
            if key in allowed:
                return key
        raise KeyError("candidate blocks unknown to the LRU policy")
