from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from utils import sha256_hex


def cache_key_for(
    provider_key: str,
    kind: str,
    payload_digest: str,
    *,
    json_mode: bool = False,
    model: str | None = None,
) -> str:
    """Create a stable cache key for prompt/messages payloads."""
    base = f"ac2|{provider_key}|{kind}|{payload_digest}|{model or ''}|{1 if json_mode else 0}"
    return "ac2:" + sha256_hex(base.encode("utf-8", errors="replace"))


@dataclass
class _DiskEntry:
    value: str
    expires_at: float


class TTLCache:
    """Small disk-backed TTL cache.

    Why disk-backed?
      - Streamlit reruns can wipe process memory.
      - Provider health state and LLM responses benefit from persistence.

    Safety:
      - Values are stored as UTF-8 text.
      - Keys are hashed to filenames (no path traversal).
    """

    def __init__(self, *, path: str, ttl_s: int) -> None:
        self.path = Path(path)
        self.ttl_s = int(ttl_s)
        self.path.mkdir(parents=True, exist_ok=True)

    def _fp(self, key: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8", errors="replace")).hexdigest()
        return self.path / f"{h}.json"

    def get(self, key: str) -> Optional[str]:
        try:
            fp = self._fp(key)
            if not fp.exists():
                return None
            raw = fp.read_text(encoding="utf-8", errors="replace")
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                return None
            exp = float(obj.get("expires_at") or 0.0)
            if time.time() >= exp:
                try:
                    fp.unlink(missing_ok=True)
                except Exception:
                    pass
                return None
            v = obj.get("value")
            return str(v) if v is not None else None
        except Exception:
            return None

    def set(self, key: str, value: str) -> None:
        try:
            fp = self._fp(key)
            tmp = fp.with_suffix(fp.suffix + ".tmp")
            obj = {"value": str(value), "expires_at": time.time() + float(self.ttl_s)}
            tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
            tmp.replace(fp)
        except Exception:
            return

    def clear(self) -> None:
        try:
            for p in self.path.glob("*.json"):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            return


_CACHE: Optional[TTLCache] = None


def _get_cache() -> TTLCache:
    global _CACHE
    if _CACHE is None:
        cache_dir = os.getenv("AI_COUNCIL_CACHE_DIR", ".council_cache_r4")
        ttl_s = int(os.getenv("AI_COUNCIL_CACHE_TTL_S", "86400"))
        _CACHE = TTLCache(path=cache_dir, ttl_s=ttl_s)
    return _CACHE


def cache_get(key: str) -> Optional[str]:
    try:
        return _get_cache().get(key)
    except Exception:
        return None


def cache_set(key: str, value: str) -> None:
    try:
        _get_cache().set(key, value)
    except Exception:
        return


def cache_clear() -> None:
    try:
        _get_cache().clear()
    except Exception:
        return
