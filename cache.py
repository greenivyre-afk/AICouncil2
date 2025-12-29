from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Tuple


@dataclass
class _Entry:
    value: Any
    expires_at: Optional[float]  # epoch seconds


class LruTtlCache:
    """
    A small, dependency-free, in-memory LRU cache with optional TTL.

    Goals:
      - Bound memory (max_items)
      - Keep API tiny (get/set/clear)
      - Predictable eviction (LRU)

    Notes:
      - This is process-local and NOT thread-safe. The AI Council runtime is expected
        to run in a single Streamlit script thread.
    """

    def __init__(self, max_items: int = 2048, default_ttl_s: Optional[float] = None) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be > 0")
        self.max_items = int(max_items)
        self.default_ttl_s = default_ttl_s
        self._od: "OrderedDict[str, _Entry]" = OrderedDict()

    def _now(self) -> float:
        return time.time()

    def _expired(self, e: _Entry, now: float) -> bool:
        return e.expires_at is not None and now >= e.expires_at

    def get(self, key: str, default: Any = None) -> Any:
        now = self._now()
        e = self._od.get(key)
        if e is None:
            return default
        if self._expired(e, now):
            # expire
            try:
                del self._od[key]
            except KeyError:
                pass
            return default
        # LRU bump
        self._od.move_to_end(key, last=True)
        return e.value

    def set(self, key: str, value: Any, ttl_s: Optional[float] = None) -> None:
        if ttl_s is None:
            ttl_s = self.default_ttl_s
        expires_at = None
        if ttl_s is not None:
            expires_at = self._now() + float(ttl_s)
        # insert/update
        self._od[key] = _Entry(value=value, expires_at=expires_at)
        self._od.move_to_end(key, last=True)
        # evict
        while len(self._od) > self.max_items:
            self._od.popitem(last=False)

    def clear(self) -> None:
        self._od.clear()

    def __len__(self) -> int:
        # Note: does not purge expired entries; keep it O(1).
        return len(self._od)
