from __future__ import annotations

import asyncio
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import httpx
# Streamlit is optional for CLI tools. If AI_COUNCIL_NO_STREAMLIT=1, avoid importing it.
if os.environ.get("AI_COUNCIL_NO_STREAMLIT") == "1":
    class _StubStreamlit:
        session_state: dict = {}
    st = _StubStreamlit()  # type: ignore
else:
    import streamlit as st

from llm_cache import cache_get, cache_set, cache_key_for
from telemetry import redact_secrets, telem
from utils import sha256_hex, sanitize_for_output


# --- Error payload logging policy ---
# By default we DO NOT include provider response bodies in error strings/telemetry, because some providers
# echo parts of prompts or include user-adjacent content in diagnostics. Enable explicitly for debugging.
_VERBOSE_ERRORS = os.getenv("AI_COUNCIL_VERBOSE_ERRORS", "").strip().lower() in ("1", "true", "yes", "y", "on")

# Keys that may contain user content or prompt payloads in provider error JSON; we drop these when logging.
_SENSITIVE_ERROR_JSON_KEYS = {
    "prompt",
    "messages",
    "input",
    "inputs",
    "request",
    "requests",
    "payload",
    "body",
    "contents",  # Gemini-style
}

def _scrub_error_body_for_logs(body: str, *, max_chars: int = 800) -> str:
    """Scrub provider error payloads for logs (single-line, redacted, size-capped).

    Policy:
    - If body is JSON, drop known prompt/payload fields (_SENSITIVE_ERROR_JSON_KEYS), cap depth/size,
      then apply canonical sanitize_for_output() (recursive redact + truncate).
    - Otherwise, apply canonical redact_secrets().
    - Always returns a single-line string clipped to max_chars.

    This intentionally over-redacts to prevent key leakage through provider error bodies.
    """
    if not body:
        return ""
    raw = body.strip()
    try:
        if raw.startswith("{") or raw.startswith("["):
            obj = json.loads(raw)

            def _scrub(x, depth: int = 0):
                if depth > 4:
                    return "…"
                if isinstance(x, dict):
                    out = {}
                    for k, v in x.items():
                        if str(k).lower() in _SENSITIVE_ERROR_JSON_KEYS:
                            continue
                        out[k] = _scrub(v, depth + 1)
                    return out
                if isinstance(x, list):
                    # Avoid huge logs: cap list length
                    return [_scrub(v, depth + 1) for v in x[:20]]
                return x

            scrubbed = _scrub(obj)
            scrubbed = sanitize_for_output(scrubbed, max_len=2000)
            raw = json.dumps(scrubbed, ensure_ascii=False, separators=(",", ":"))
        else:
            raw = redact_secrets(raw)
    except Exception:
        raw = redact_secrets(raw)

    raw = re.sub(r"\s+", " ", raw.replace("\n", " ").replace("\r", " ")).strip()
    if max_chars and len(raw) > max_chars:
        raw = raw[: max(0, max_chars - 1)] + "…"
    return raw


def _sanitize_reason_for_logs(reason: Any, *, max_chars: int = 280) -> str:
    """Redact secrets, flatten whitespace, and cap length for reasons stored in health/telemetry."""
    try:
        txt = str(reason or "")
    except Exception:
        try:
            txt = repr(reason)
        except Exception:
            txt = ""
    txt = txt.replace("\r", " ").replace("\n", " ").strip()
    txt = re.sub(r"\s+", " ", txt)
    txt = redact_secrets(txt)
    if max_chars and len(txt) > max_chars:
        # keep it single-line and readable
        txt = txt[: max(0, max_chars - 1)] + "…"
    return txt



@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for an API provider endpoint."""

    key: str
    name: str
    kind: str  # "gemini" or "openai" or other compat types
    base_url: str
    model: str
    env_vars: List[str]
    ping_model: Optional[str] = None

    temperature: float = 0.2
    max_tokens: int = 1024


def get_api_key(env_vars: List[str]) -> Optional[str]:
    for k in env_vars:
        v = os.getenv(k)
        if v and v.strip():
            return v.strip()
    return None


def get_provider_api_key(cfg: ProviderConfig) -> Optional[str]:
    try:
        return get_api_key(cfg.env_vars)
    except Exception:
        return None


# -------------------------
# Provider registry
# -------------------------

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
DEFAULT_GITHUB_MODEL = os.getenv("GITHUB_MODEL", "gpt-4o")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_ROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
DEFAULT_MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")

# These were referenced in fix31b but missing. We default to env-only to avoid silently using wrong model IDs.
DEFAULT_FIREWORKS_MODEL = os.getenv("FIREWORKS_MODEL", "accounts/fireworks/models/llama-v3p3-70b-instruct")
DEFAULT_CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "llama-3.3-70b")
DEFAULT_HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
DEFAULT_COHERE_MODEL = os.getenv("COHERE_MODEL", "command-a-03-2025")
DEFAULT_CLOUDFLARE_MODEL = os.getenv("CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct")

# Provider-specific env var for selecting a default model.
MODEL_ENV_VARS = {
    "GEMINI": "GEMINI_MODEL",
    "GITHUB": "GITHUB_MODEL",
    "GROQ": "GROQ_MODEL",
    "ROUTER": "OPENROUTER_MODEL",
    "MISTRAL": "MISTRAL_MODEL",
    "FIREWORKS": "FIREWORKS_MODEL",
    "CEREBRAS": "CEREBRAS_MODEL",
    "HUGGINGFACE": "HF_MODEL",
    "COHERE": "COHERE_MODEL",
    "CLOUDFLARE": "CLOUDFLARE_MODEL",
}


def _p(
    key: str,
    name: str,
    base_url: str,
    model: str,
    *,
    kind: str = "openai",
    env_vars: Optional[List[str]] = None,
    ping_model: Optional[str] = None,
) -> ProviderConfig:
    return ProviderConfig(
        key=key,
        name=name,
        kind=kind,
        base_url=base_url,
        model=model,
        ping_model=ping_model,
        env_vars=list(env_vars or []),
    )


PROVIDERS: Dict[str, ProviderConfig] = {
    "GEMINI": _p(
        "GEMINI",
        "Gemini",
        "https://generativelanguage.googleapis.com/v1beta/models",
        DEFAULT_GEMINI_MODEL,
        kind="gemini",
        env_vars=["GEMINI_API_KEY", "GEMINI_KEY"],
    ),
    "GITHUB": _p(
        "GITHUB",
        "GitHub Models",
        "https://models.inference.ai.azure.com",
        DEFAULT_GITHUB_MODEL,
        env_vars=["GITHUB_TOKEN", "GITHUB_KEY"],
    ),
    "ROUTER": _p(
        "ROUTER",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        DEFAULT_ROUTER_MODEL,
        env_vars=["OPENROUTER_API_KEY", "ROUTER_API_KEY", "ROUTER_KEY"],
    ),

    "DEEPSEEK_OR": _p(
        "DEEPSEEK_OR",
        "OpenRouter (DeepSeek)",
        "https://openrouter.ai/api/v1",
        os.getenv("DEEPSEEK_OR_MODEL", "deepseek/deepseek-r1-0528:free").strip(),
        env_vars=["OPENROUTER_API_KEY", "ROUTER_API_KEY", "ROUTER_KEY"],
    ),
    "LLAMA4_OR": _p(
        "LLAMA4_OR",
        "OpenRouter (Llama)",
        "https://openrouter.ai/api/v1",
        os.getenv("LLAMA4_OR_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip(),
        env_vars=["OPENROUTER_API_KEY", "ROUTER_API_KEY", "ROUTER_KEY"],
    ),
    "GROQ": _p(
        "GROQ",
        "Groq",
        "https://api.groq.com/openai/v1",
        DEFAULT_GROQ_MODEL,
        env_vars=["GROQ_API_KEY", "GROQ_KEY"],
    ),
    "MISTRAL": _p(
        "MISTRAL",
        "Mistral",
        "https://api.mistral.ai/v1",
        DEFAULT_MISTRAL_MODEL,
        env_vars=["MISTRAL_API_KEY", "MISTRAL_KEY"],
    ),
    "FIREWORKS": _p(
        "FIREWORKS",
        "Fireworks",
        "https://api.fireworks.ai/inference/v1",
        DEFAULT_FIREWORKS_MODEL,
        env_vars=["FIREWORKS_API_KEY", "FIREWORKS_KEY"],
    ),
    "CEREBRAS": _p(
        "CEREBRAS",
        "Cerebras",
        "https://api.cerebras.ai/v1",
        DEFAULT_CEREBRAS_MODEL,
        env_vars=["CEREBRAS_API_KEY", "CEREBRAS_KEY"],
    ),
    "HUGGINGFACE": _p(
        "HUGGINGFACE",
        "HuggingFace",
        os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1"),
        os.getenv("HF_MODEL", DEFAULT_HF_MODEL),
        env_vars=["HUGGINGFACE_API_KEY", "HF_API_KEY", "HF_KEY"],
        ping_model=os.getenv("HF_PING_MODEL", os.getenv("HF_MODEL", DEFAULT_HF_MODEL)),
    ),
    "COHERE": _p(
        "COHERE",
        "Cohere",
        os.getenv("COHERE_BASE_URL", "https://api.cohere.com/compatibility/v1"),
        DEFAULT_COHERE_MODEL,
        env_vars=["COHERE_API_KEY", "COHERE_KEY"],
    ),
    "CLOUDFLARE": _p(
        "CLOUDFLARE",
        "Cloudflare Workers AI",
        f"https://api.cloudflare.com/client/v4/accounts/{os.getenv('CLOUDFLARE_ACCOUNT_ID','MISSING')}/ai/v1",
        DEFAULT_CLOUDFLARE_MODEL,
        kind="cloudflare",
        env_vars=["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_TOKEN", "CLOUDFLARE_API_KEY", "CLOUDFLARE_KEY"],
    ),
}




def refresh_providers_from_env() -> None:
    """Refresh ProviderConfig fields from current os.environ.

    WHY: runtime imports providers before runtime.force_load_env() executes.
    If ProviderConfig defaults are read at import time, .env values won't
    be reflected unless we refresh after dotenv load (and on Reload .env).

    This function is intentionally side-effect limited: it only updates
    base_url/model/ping_model fields in the PROVIDERS dict.
    """

    def _get(name: str, fallback: str) -> str:
        v = os.getenv(name)
        if v is None:
            return fallback
        v = str(v).strip()
        return v

    def _set(key: str, **kwargs) -> None:
        if key not in PROVIDERS:
            return
        try:
            PROVIDERS[key] = replace(PROVIDERS[key], **kwargs)
        except Exception:
            # Fail-safe: do not crash import/boot because of refresh.
            return

    # OpenRouter defaults + aliases
    _set("ROUTER", model=_get("OPENROUTER_MODEL", PROVIDERS["ROUTER"].model))
    if "DEEPSEEK_OR" in PROVIDERS:
        _set("DEEPSEEK_OR", model=_get("DEEPSEEK_OR_MODEL", PROVIDERS["DEEPSEEK_OR"].model))
    if "LLAMA4_OR" in PROVIDERS:
        _set("LLAMA4_OR", model=_get("LLAMA4_OR_MODEL", PROVIDERS["LLAMA4_OR"].model))

    # Standard OpenAI-compat providers
    for k, env_name in (
        ("GROQ", "GROQ_MODEL"),
        ("GITHUB", "GITHUB_MODEL"),
        ("MISTRAL", "MISTRAL_MODEL"),
        ("FIREWORKS", "FIREWORKS_MODEL"),
        ("CEREBRAS", "CEREBRAS_MODEL"),
        ("COHERE", "COHERE_MODEL"),
    ):
        if k in PROVIDERS:
            _set(k, model=_get(env_name, PROVIDERS[k].model))


    # Optional: override Cohere compatibility base URL (domain differences: cohere.ai vs cohere.com)
    if "COHERE" in PROVIDERS:
        _set("COHERE", base_url=_get("COHERE_BASE_URL", PROVIDERS["COHERE"].base_url))

    # Gemini (non OpenAI-compat base_url)
    if "GEMINI" in PROVIDERS:
        _set("GEMINI", model=_get("GEMINI_MODEL", PROVIDERS["GEMINI"].model))

    # HuggingFace router has env-controlled base_url, model, and ping_model
    if "HUGGINGFACE" in PROVIDERS:
        base = _get("HF_BASE_URL", PROVIDERS["HUGGINGFACE"].base_url)
        model = _get("HF_MODEL", PROVIDERS["HUGGINGFACE"].model)
        ping_model = _get("HF_PING_MODEL", model)
        _set("HUGGINGFACE", base_url=base, model=model, ping_model=ping_model)

    # Cloudflare Workers AI needs account id in base_url + explicit model
    if "CLOUDFLARE" in PROVIDERS:
        acct = _get("CLOUDFLARE_ACCOUNT_ID", "MISSING")
        base = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/v1"
        model = _get("CLOUDFLARE_MODEL", PROVIDERS["CLOUDFLARE"].model)
        _set("CLOUDFLARE", base_url=base, model=model)


def sys_user_call_kwargs(
    provider_key: str,
    system: str,
    user: str,
    *,
    gemini_style: str = "plain",
) -> Dict[str, Any]:
    """Build call kwargs for a simple system+user exchange.

    Purpose: avoid repeating provider-kind branching across stages.

    gemini_style:
      - "plain": f"{system}\n\n{user}" (no explicit role tags)
      - "tag_user": f"{system}\n\nUser:\n{user}" (legacy formatting)

    For non-Gemini providers, we return standard OpenAI-style messages.
    """
    cfg = PROVIDERS.get(provider_key)
    kind = getattr(cfg, "kind", "") if cfg is not None else ""

    sys_txt = (system or "").strip()
    user_txt = (user or "").strip()

    if kind == "gemini":
        if gemini_style == "tag_user":
            return {"prompt": f"{sys_txt}\n\nUser:\n{user_txt}".strip()}
        # default: plain
        return {"prompt": f"{sys_txt}\n\n{user_txt}".strip()}

    return {
        "messages": [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_txt},
        ]
    }


# -------------------------
# Provider health (circuit breaker)
# -------------------------

PROVIDER_HEALTH_LOCK = threading.Lock()

PROVIDER_HEALTH_CACHE_PREFIX = "provider_health:"
_PROVIDER_STATE_ORDER = {"OK": 0, "ERROR": 1, "COOLDOWN": 2, "EXHAUSTED": 3}


def _health_cache_key(pkey: str) -> str:
    return f"{PROVIDER_HEALTH_CACHE_PREFIX}{(pkey or '').upper()}"


def _load_persisted_health(pkey: str) -> Optional[Dict[str, Any]]:
    try:
        raw = cache_get(_health_cache_key(pkey))
        if not raw:
            return None
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None



def _sanitize_parse_failures(obj: Any) -> Dict[str, Dict[str, Any]]:
    """Normalize persisted parse-failure capability state.

    Structure per stage:
      {stage: {"count": int, "last": float, "blocked_until": float, "last_error": str?}}
    """
    if not isinstance(obj, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in obj.items():
        if not isinstance(k, str) or not k.strip():
            continue
        stage = k.strip()[:64]
        entry: Dict[str, Any] = {}
        if isinstance(v, int):
            entry = {"count": int(v), "last": 0.0, "blocked_until": 0.0}
        elif isinstance(v, dict):
            entry = dict(v)
        else:
            continue
        try:
            count = int(entry.get("count", 0) or 0)
        except Exception:
            count = 0
        try:
            last = float(entry.get("last", 0.0) or 0.0)
        except Exception:
            last = 0.0
        try:
            blocked_until = float(entry.get("blocked_until", 0.0) or 0.0)
        except Exception:
            blocked_until = 0.0
        last_error = entry.get("last_error")
        if not isinstance(last_error, str):
            last_error = ""
        out[stage] = {
            "count": max(0, min(count, 50)),
            "last": max(0.0, last),
            "blocked_until": max(0.0, blocked_until),
            "last_error": last_error[:200],
        }
    return out


def _merge_parse_failures(a: Any, b: Any) -> Dict[str, Dict[str, Any]]:
    """Merge session + persisted parse-failure state conservatively (worse-of)."""
    aa = _sanitize_parse_failures(a)
    bb = _sanitize_parse_failures(b)
    if not aa and not bb:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for stage in set(aa.keys()) | set(bb.keys()):
        ea = aa.get(stage) or {}
        eb = bb.get(stage) or {}
        out[stage] = {
            "count": int(max(ea.get("count", 0) or 0, eb.get("count", 0) or 0)),
            "last": float(max(ea.get("last", 0.0) or 0.0, eb.get("last", 0.0) or 0.0)),
            "blocked_until": float(max(ea.get("blocked_until", 0.0) or 0.0, eb.get("blocked_until", 0.0) or 0.0)),
            "last_error": str(ea.get("last_error") or eb.get("last_error") or "")[:200],
        }
    return out


def _persist_health(pkey: str, h: Dict[str, Any]) -> None:
    try:
        safe = {
            "state": str(h.get("state", "OK") or "OK").upper(),
            "failures": int(h.get("failures", 0) or 0),
            "last_fail": float(h.get("last_fail", 0.0) or 0.0),
            "cooldown_until": float(h.get("cooldown_until", 0.0) or 0.0),
            "cooldown_reason": _sanitize_reason_for_logs(h.get("cooldown_reason") or "", max_chars=280),
            "exhausted_reason": _sanitize_reason_for_logs(h.get("exhausted_reason") or "", max_chars=280),
            "parse_failures": _sanitize_parse_failures(h.get("parse_failures")),
            "persisted_at": time.time(),
        }
        cache_set(_health_cache_key(pkey), json.dumps(safe, separators=(",", ":")))
    except Exception:
        return


def _merge_health(session_h: Optional[Dict[str, Any]], persisted_h: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base: Dict[str, Any] = {}
    if isinstance(persisted_h, dict):
        base.update(persisted_h)
    if isinstance(session_h, dict):
        s_state = str(session_h.get("state", "OK") or "OK").upper()
        p_state = str(base.get("state", "OK") or "OK").upper()
        worse = s_state if _PROVIDER_STATE_ORDER.get(s_state, 0) >= _PROVIDER_STATE_ORDER.get(p_state, 0) else p_state
        base.update(session_h)
        base["state"] = worse
        base["cooldown_until"] = max(
            float(base.get("cooldown_until", 0.0) or 0.0),
            float(persisted_h.get("cooldown_until", 0.0) or 0.0) if isinstance(persisted_h, dict) else 0.0,
        )

    pf = _merge_parse_failures(
        session_h.get("parse_failures") if isinstance(session_h, dict) else None,
        persisted_h.get("parse_failures") if isinstance(persisted_h, dict) else None,
    )
    if pf:
        base["parse_failures"] = pf
    else:
        base.pop("parse_failures", None)

    base["state"] = str(base.get("state", "OK") or "OK").upper()
    base["failures"] = int(base.get("failures", 0) or 0)
    base["last_fail"] = float(base.get("last_fail", 0.0) or 0.0)
    base["cooldown_until"] = float(base.get("cooldown_until", 0.0) or 0.0)
    return base


def _health() -> Dict[str, Dict[str, Any]]:
    if "provider_health" not in st.session_state:
        st.session_state["provider_health"] = {}
    return st.session_state["provider_health"]  # type: ignore[return-value]


def record_provider_failure(pkey: str, reason: str | None = None) -> None:
    with PROVIDER_HEALTH_LOCK:
        h = _health().setdefault(pkey, {"state": "OK", "failures": 0, "last_fail": 0.0, "cooldown_until": 0.0})
        h["failures"] = int(h.get("failures", 0)) + 1
        h["last_fail"] = time.time()
        if reason:
            h["last_error"] = _sanitize_reason_for_logs(reason, max_chars=300)
        if h["failures"] >= 3 and h.get("state") != "EXHAUSTED":
            h["state"] = "ERROR"


def mark_provider_exhausted(pkey: str, reason: str = "rate_limited") -> None:
    with PROVIDER_HEALTH_LOCK:
        h = _health().setdefault(pkey, {"state": "OK", "failures": 0, "last_fail": 0.0, "cooldown_until": 0.0})
        h["state"] = "EXHAUSTED"
        h["failures"] = 0
        h["cooldown_until"] = time.time() + 6 * 3600  # default 6h
        h["exhausted_at"] = time.time()
        h["exhausted_reason"] = _sanitize_reason_for_logs(reason, max_chars=280)
        _persist_health(pkey, h)


def mark_provider_cooldown(pkey: str, retry_after_s: float, reason: str = "rate_limited") -> None:
    with PROVIDER_HEALTH_LOCK:
        h = _health().setdefault(pkey, {"state": "OK", "failures": 0, "last_fail": 0.0, "cooldown_until": 0.0})
        h["state"] = "COOLDOWN"
        h["failures"] = 0
        h["cooldown_until"] = time.time() + float(max(0.0, retry_after_s))
        h["cooldown_reason"] = _sanitize_reason_for_logs(reason, max_chars=280)
        _persist_health(pkey, h)


def mark_provider_ok(pkey: str) -> None:
    with PROVIDER_HEALTH_LOCK:
        h = _health().setdefault(pkey, {"state": "OK", "failures": 0, "last_fail": 0.0, "cooldown_until": 0.0})
        h["state"] = "OK"
        h["failures"] = 0
        h["cooldown_until"] = 0.0
        h.pop("cooldown_reason", None)
        h.pop("exhausted_reason", None)
        h.pop("exhausted_at", None)
        _persist_health(pkey, h)


def record_provider_success(pkey: str) -> None:
    mark_provider_ok(pkey)


def provider_health_status(pkey: str) -> Dict[str, Any]:
    """Return merged health state + retry info for UI and for circuit-open errors."""
    with PROVIDER_HEALTH_LOCK:
        session_h = _health().get(pkey)
        persisted_h = _load_persisted_health(pkey)
        h = _merge_health(session_h, persisted_h)
        _health()[pkey] = h
        state = str(h.get("state", "OK") or "OK").upper()
        now = time.time()
        until = float(h.get("cooldown_until", 0.0) or 0.0)
        retry_after_s = max(0.0, until - now) if state in ("COOLDOWN", "EXHAUSTED") else 0.0
        reason = _sanitize_reason_for_logs(h.get("cooldown_reason") or h.get("exhausted_reason") or h.get("last_error") or "", max_chars=280)
        return {"state": state, "retry_after_s": retry_after_s, "reason": reason}


def is_provider_healthy(pkey: str) -> bool:
    with PROVIDER_HEALTH_LOCK:
        session_h = _health().get(pkey)
        persisted_h = _load_persisted_health(pkey)
        h = _merge_health(session_h, persisted_h)
        if not session_h and not persisted_h:
            return True
        _health()[pkey] = h
        state = str(h.get("state", "OK") or "OK").upper()
        now = time.time()

        if state in ("COOLDOWN", "EXHAUSTED"):
            until = float(h.get("cooldown_until") or 0.0)
            if now >= until:
                h["state"] = "OK"
                h["failures"] = 0
                h["cooldown_until"] = 0.0
                h.pop("cooldown_reason", None)
                h.pop("exhausted_reason", None)
                h.pop("exhausted_at", None)
                _persist_health(pkey, h)
                return True
            return False

        if state == "ERROR":
            last_fail = float(h.get("last_fail") or 0.0)
            if now - last_fail < 60.0:
                return False
            return True

        return True



# -------------------------
# Stage capability health (parse-failure circuit for JSON stages)
# -------------------------

_PARSE_FAIL_THRESHOLD = int(os.getenv("AI_COUNCIL_PARSE_FAIL_THRESHOLD", "3"))
_PARSE_FAIL_COOLDOWN_S = float(os.getenv("AI_COUNCIL_PARSE_FAIL_COOLDOWN_S", "900"))  # 15 min
_PARSE_FAIL_RESET_S = float(os.getenv("AI_COUNCIL_PARSE_FAIL_RESET_S", "1800"))  # 30 min


def record_stage_parse_failure(
    pkey: str,
    stage_name: str,
    *,
    json_mode: bool = False,
    reason: Optional[str] = None,
) -> None:
    """Record a structured-parse failure for a specific stage.

    Rationale:
      - A provider may be totally fine for free-form text stages but unreliable at JSON output.
      - We treat repeated JSON parse failures as a *stage-scoped* cooldown, not a global unhealthy mark.

    Behavior:
      - Only active when json_mode=True.
      - After N failures in the window, provider is skipped for that stage for cooldown_s.
      - Failures decay/reset after reset_s.
    """
    if not json_mode:
        return
    stage = (stage_name or "").strip()
    if not stage:
        return

    now = time.time()

    with PROVIDER_HEALTH_LOCK:
        h = _health().setdefault(pkey, {"state": "OK", "failures": 0, "last_fail": 0.0, "cooldown_until": 0.0})
        pf = h.setdefault("parse_failures", {})
        entry = pf.get(stage)
        if not isinstance(entry, dict):
            entry = {"count": 0, "last": 0.0, "blocked_until": 0.0, "last_error": ""}
        # decay window
        last = float(entry.get("last", 0.0) or 0.0)
        if last and (now - last) > _PARSE_FAIL_RESET_S:
            entry["count"] = 0
            entry["blocked_until"] = 0.0

        entry["count"] = int(entry.get("count", 0) or 0) + 1
        entry["last"] = now

        if reason:
            entry["last_error"] = redact_secrets(str(reason))[:200]

        if int(entry.get("count", 0) or 0) >= max(1, _PARSE_FAIL_THRESHOLD):
            entry["blocked_until"] = max(float(entry.get("blocked_until", 0.0) or 0.0), now + _PARSE_FAIL_COOLDOWN_S)
            entry["count"] = 0

        pf[stage] = entry
        h["parse_failures"] = pf
        _persist_health(pkey, h)


def is_provider_stage_capable(pkey: str, stage_name: str, *, json_mode: bool = False) -> bool:
    """Return False if provider is temporarily blocked for this stage due to repeated JSON parse failures."""
    if not json_mode:
        return True
    stage = (stage_name or "").strip()
    if not stage:
        return True

    now = time.time()
    with PROVIDER_HEALTH_LOCK:
        session_h = _health().get(pkey)
        persisted_h = _load_persisted_health(pkey)
        h = _merge_health(session_h, persisted_h)
        _health()[pkey] = h

        pf = _sanitize_parse_failures(h.get("parse_failures"))
        entry = pf.get(stage) or {}
        blocked_until = float(entry.get("blocked_until", 0.0) or 0.0)
        if blocked_until and now < blocked_until:
            return False

        # If a block expired, clear it so future merges don't resurrect it.
        if blocked_until and now >= blocked_until:
            if isinstance(session_h, dict):
                s_pf = session_h.get("parse_failures")
                if isinstance(s_pf, dict) and stage in s_pf and isinstance(s_pf.get(stage), dict):
                    s_pf[stage]["blocked_until"] = 0.0
                    s_pf[stage]["count"] = 0
                    s_pf[stage]["last"] = now
                    session_h["parse_failures"] = s_pf
                    _health()[pkey] = session_h
                    _persist_health(pkey, session_h)

        return True


def get_provider_state(pkey: str) -> Tuple[str, str]:
    """Return (state, detail) for display."""
    cfg = PROVIDERS.get(pkey)
    if not cfg:
        return ("UNKNOWN", "not configured")
    if not get_api_key(cfg.env_vars):
        return ("NO_KEY", "missing api key")

    h = provider_health_status(pkey)
    state = h.get("state", "OK")
    detail = ""
    if state == "COOLDOWN":
        detail = f"retry in {float(h.get('retry_after_s') or 0.0):.0f}s"
    elif state == "EXHAUSTED":
        detail = f"{h.get('reason') or 'quota/429'} (auto-retry in {float(h.get('retry_after_s') or 0.0)/3600:.1f}h)"
    elif state == "ERROR":
        detail = f"failures={(_health().get(pkey) or {}).get('failures', 0)}"
    return (str(state), str(detail))


# -------------------------
# HTTP calls
# -------------------------


async def call_gemini(prompt: str, cfg: ProviderConfig, api_key: str, *, timeout_s: float, model_override: Optional[str] = None) -> str:
    if not api_key:
        raise RuntimeError("Missing Gemini API key")

    model = model_override or cfg.model
    if not (model or "").strip():
        raise RuntimeError("Missing Gemini model (set GEMINI_MODEL)")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": float(cfg.temperature), "maxOutputTokens": int(cfg.max_tokens)},
    }
    headers = {"Content-Type": "application/json"}

    t0 = time.time()
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        r = await client.post(url, headers=headers, json=payload)
        try:
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            try:
                status = getattr(getattr(e, "response", None), "status_code", None)
                # PR4: Redact URL to prevent API key leak (Gemini embeds key in query string)
                safe_url = redact_secrets(url)
                note = f"Provider={cfg.key} url={safe_url} status={status}"
                if _VERBOSE_ERRORS:
                    body = ""
                    resp = getattr(e, "response", None)
                    if resp is not None:
                        # In async contexts, ensure we actually read the response body.
                        try:
                            body = resp.text or ""
                        except Exception:
                            body = ""
                        if not body:
                            try:
                                raw = await resp.aread()
                                body = raw.decode("utf-8", errors="replace")
                            except Exception:
                                pass
                    snip = _scrub_error_body_for_logs(body, max_chars=500)
                    snip = redact_secrets(snip)
                    if snip:
                        note = f"{note} body_snip={snip}"
                e.add_note(note)
            except Exception:
                pass
            raise
        data = r.json()

    telem("PROVIDER_OK", provider="GEMINI", latency_s=time.time() - t0)

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates")
    content = (candidates[0].get("content") or {})
    parts = content.get("parts") or []
    if not parts:
        raise RuntimeError("Gemini returned no parts")
    return str(parts[0].get("text") or "")


async def call_openai_chat(
    messages: List[Dict[str, str]],
    cfg: ProviderConfig,
    api_key: str,
    *,
    timeout_s: float,
    json_mode: bool = False,
    model_override: Optional[str] = None,
) -> str:
    if not api_key:
        raise RuntimeError("Missing OpenAI-style API key")

    model = model_override or cfg.model
    if not (model or "").strip():
        envvar = MODEL_ENV_VARS.get(cfg.key, f"{cfg.key}_MODEL")
        raise RuntimeError(f"Missing model for provider {cfg.key}. Set {envvar} in .env (or via UI model catalog) and reload.")

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}

    if "openrouter.ai" in cfg.base_url:
        # OpenRouter recommends these headers for proper routing and tracking
        referer = (os.getenv("OPENROUTER_HTTP_REFERER") or "https://github.com/ai-council").strip()
        title = (os.getenv("OPENROUTER_X_TITLE") or "AI Council").strip()
        headers["HTTP-Referer"] = referer
        headers["X-Title"] = title

    if cfg.key == "HUGGINGFACE":
        bill_to = (os.getenv("HF_BILL_TO") or "").strip()
        if bill_to:
            headers["X-HF-Bill-To"] = bill_to

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(cfg.temperature),
        "max_tokens": int(cfg.max_tokens),
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    t0 = time.time()
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        try:
            r = await client.post(url, headers=headers, json=payload)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            try:
                status = getattr(getattr(e, "response", None), "status_code", None)
                # PR4b: Redact URL to prevent secret leakage
                safe_url = redact_secrets(url)
                note = f"Provider={cfg.key} url={safe_url} model={model} status={status}"
                # Add context to speed up diagnosis (no secrets).
                try:
                    ct = (getattr(e, 'response', None).headers.get('content-type') if getattr(e, 'response', None) is not None else None)
                except Exception:
                    ct = None
                # Track whether model was explicitly set via env var vs default
                try:
                    model_env_key = MODEL_ENV_VARS.get(cfg.key)
                    model_env_val = os.getenv(model_env_key) if model_env_key else None
                    model_source = 'env' if (model_env_val and model_env_val.strip()) else 'default'
                except Exception:
                    model_env_key = None
                    model_source = 'unknown'
                note = f"{note} model_source={model_source} model_env={model_env_key or 'n/a'} content_type={ct or 'n/a'}"
                if _VERBOSE_ERRORS:
                    body = ""
                    resp = getattr(e, "response", None)
                    if resp is not None:
                        # In async contexts, ensure we actually read the response body.
                        try:
                            body = resp.text or ""
                        except Exception:
                            body = ""
                        if not body:
                            try:
                                raw = await resp.aread()
                                body = raw.decode("utf-8", errors="replace")
                            except Exception:
                                pass
                    snip = _scrub_error_body_for_logs(body, max_chars=800)
                    snip = redact_secrets(snip)
                    if snip:
                        note = f"{note} body_snip={snip}"
                e.add_note(note)
            except Exception:
                pass
            raise
        except httpx.RequestError as e:
            try:
                # PR4b: Redact URL to prevent secret leakage
                e.add_note(f"Provider={cfg.key} url={redact_secrets(url)} model={model} request_error={type(e).__name__}")
            except Exception:
                pass
            raise
        data = r.json()

    telem("PROVIDER_OK", provider=cfg.key, latency_s=time.time() - t0)

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI-style returned no choices")
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


# -------------------------
# Router model catalog (UI/debug)
# -------------------------


def _extract_status_code_from_error_message(msg: str) -> Optional[int]:
    if not msg:
        return None
    m = re.match(r"\s*HTTP\s+(\d{3})\b", msg)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


async def _fetch_openai_compat_model_ids(base_url: str, api_key: str, *, timeout_s: float = 10.0) -> List[str]:
    try:
        url = base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.get(url, headers=headers)
            r.raise_for_status()
            js = r.json()
        data = js.get("data") if isinstance(js, dict) else None
        if not isinstance(data, list):
            return []
        out: List[str] = []
        for item in data:
            if isinstance(item, dict):
                mid = item.get("id") or item.get("model") or item.get("name")
                if isinstance(mid, str) and mid.strip():
                    out.append(mid.strip())
        return out
    except Exception:
        return []


def _format_model_hint(provider_key: str, current_model: str, model_ids: List[str], *, limit: int = 12) -> str:
    if not model_ids:
        return "MODEL_CATALOG_HINT: (could not fetch /models or catalog is empty for this token)"
    mids = model_ids
    env = "MODEL"
    if provider_key == "HUGGINGFACE":
        rel = [m for m in model_ids if any(k in m.lower() for k in ("instruct", "chat", "llama", "qwen", "deepseek"))]
        mids = rel or model_ids
        env = "HF_MODEL"
    shown = ", ".join(mids[:limit])
    return f"MODEL_CATALOG_HINT: token sees {len(model_ids)} models. Try setting {env} to one of: {shown} (current={current_model})"


async def list_models_for_provider(provider_key: str, *, timeout_s: float = 10.0) -> Dict[str, Any]:
    cfg = PROVIDERS.get(provider_key)
    if provider_key == "CLOUDFLARE" and cfg:
        # Cloudflare Workers AI OpenAI-compat endpoints do not consistently expose GET /models.
        # Provide a curated list of common text-generation model IDs.
        return {
            "ok": True,
            "provider": provider_key,
            "base_url": cfg.base_url,
            "models": [
                "@cf/meta/llama-3.1-8b-instruct",
                "@cf/meta/llama-3.1-70b-instruct",
                "@cf/openai/gpt-oss-120b",
                "@cf/openai/gpt-oss-20b",
            ],
            "note": "Curated list (Cloudflare does not reliably implement GET /models). NOTE: Requires CLOUDFLARE_ACCOUNT_ID to actually call endpoints.",
        }
    if provider_key == "COHERE" and cfg:
        # Cohere OpenAI-compat does not reliably expose GET /models.
        return {
            "ok": True,
            "provider": provider_key,
            "base_url": cfg.base_url,
            "models": [
                "command-r-plus",
                "command-r",
                "command-a-03-2025",
            ],
            "note": "Curated list (Cohere does not reliably implement GET /models).",
        }
    if not cfg:
        return {"ok": False, "provider": provider_key, "error": "unknown_provider", "models": []}
    api_key = get_api_key(cfg.env_vars)
    if not api_key:
        return {"ok": False, "provider": provider_key, "error": "missing_key", "models": []}
    models = await _fetch_openai_compat_model_ids(cfg.base_url, api_key, timeout_s=timeout_s)
    return {"ok": True, "provider": provider_key, "models": models, "base_url": cfg.base_url}


# -------------------------
# Unified call (health + caching + minimal retry)
# -------------------------


async def safe_api_call(
    provider_key: str,
    *,
    prompt: Optional[str] = None,
    messages: Optional[List[Dict[str, str]]] = None,
    timeout_s: float = 10.0,
    json_mode: bool = False,
    model_override: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    if (prompt is None) == (messages is None):
        return {"success": False, "provider": provider_key, "error": "Provide exactly one of prompt or messages"}

    cfg = PROVIDERS[provider_key]

    # Config validation: Cloudflare requires an Account ID to form a usable base_url.
    if provider_key == "CLOUDFLARE":
        acct = (os.getenv("CLOUDFLARE_ACCOUNT_ID") or "").strip()
        if (not acct) or acct.upper() == "MISSING" or "/MISSING/" in (cfg.base_url or ""):
            msg = "Missing CLOUDFLARE_ACCOUNT_ID. Set it in .env and Reload .env before using Cloudflare."
            telem("PROVIDER_CONFIG_ERROR", provider=provider_key, error=msg)
            return {"success": False, "provider": provider_key, "error": msg}

    def _messages_to_prompt(msgs: Optional[List[Dict[str, str]]]) -> str:
        parts: List[str] = []
        for m in (msgs or []):
            try:
                role = str((m or {}).get("role", "user")).upper()
                content = str((m or {}).get("content", "")).strip()
            except Exception:
                continue
            if not content:
                continue
            parts.append(f"{role}:\n{content}")
        return "\n\n".join(parts).strip()

    model_used = model_override or cfg.model
    if not is_provider_healthy(provider_key):
        h = provider_health_status(provider_key)
        return {
            "success": False,
            "provider": provider_key,
            "error": f"circuit_open:{h.get('state')}:{h.get('retry_after_s')}:{h.get('reason')}",
        }

    api_key = get_provider_api_key(cfg)
    if not api_key:
        return {"success": False, "provider": provider_key, "error": "no_api_key"}

    if not (model_used or "").strip():
        env_var = MODEL_ENV_VARS.get(provider_key, f"{provider_key}_MODEL")
        return {
            "success": False,
            "provider": provider_key,
            "error": "missing_model",
            "detail": f"Set {env_var} in .env (then click Reload .env) or choose a model explicitly.",
        }

    cache_key = None
    if use_cache:
        kind = "prompt" if prompt is not None else "messages"
        payload = prompt if prompt is not None else json.dumps(messages, sort_keys=True)
        cache_key = cache_key_for(
            provider_key,
            kind,
            sha256_hex(payload),
            json_mode=json_mode,
            model=model_used,
        )
        cached = cache_get(cache_key)
        if cached is not None:
            return {"success": True, "provider": provider_key, "data": cached, "text": cached, "cached": True}

    max_attempts = 2
    last_exc: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        try:
            if provider_key == "GEMINI":
                gem_prompt = prompt
                if gem_prompt is None and messages is not None:
                    gem_prompt = _messages_to_prompt(messages)
                if not (gem_prompt or "").strip():
                    raise RuntimeError("GEMINI: empty prompt/messages")
                text = await call_gemini(gem_prompt, cfg, api_key, timeout_s=timeout_s, model_override=model_used)
            else:
                if messages is None:
                    assert prompt is not None
                    messages = [{"role": "user", "content": prompt}]
                try:
                    text = await call_openai_chat(
                        messages,
                        cfg,
                        api_key,
                        timeout_s=timeout_s,
                        json_mode=json_mode,
                        model_override=model_used,
                    )
                except TypeError as e:
                    # Compatibility fallback for older call_openai_chat signatures.
                    if "unexpected keyword argument" in str(e) and "model_override" in str(e):
                        cfg2 = cfg
                        if model_used and model_used != cfg.model:
                            cfg2 = replace(cfg, model=model_used)
                        text = await call_openai_chat(
                            messages,
                            cfg2,
                            api_key,
                            timeout_s=timeout_s,
                            json_mode=json_mode,
                        )
                        telem("CALL_OPENAI_CHAT_SIG_MISMATCH", provider=provider_key, error=redact_secrets(str(e)))
                    else:
                        raise

            record_provider_success(provider_key)
            if use_cache and cache_key:
                cache_set(cache_key, text)
            return {
                "success": True,
                "provider": provider_key,
                "data": text,
                "text": text,
                "cached": False,
                "latency_s": time.time() - t0,
            }

        except Exception as e:
            last_exc = e
            msg = str(e) or repr(e)
            exc_type = type(e).__name__

            status_code: Optional[int] = None
            try:
                if isinstance(e, httpx.HTTPStatusError):
                    status_code = int(e.response.status_code)
                    body = ""
                    try:
                        body = (e.response.text or "")
                    except Exception:
                        body = ""
                    if body and _VERBOSE_ERRORS:
                        snip = _scrub_error_body_for_logs(body, max_chars=800)
                        snip = redact_secrets(snip)
                        if snip and snip not in msg:
                            msg = f"{msg} | body: {snip}"
            except Exception:
                status_code = None

            if status_code is None:
                status_code = _extract_status_code_from_error_message(msg)

            # Transient failures: retry once

            # Do not retry timeouts: retrying silently doubles wall-clock beyond the caller's timeout_s,
            # which breaks latency budgets and makes diagnostics misleading.
            if isinstance(e, httpx.TimeoutException):
                transient = False
            else:
                transient = isinstance(e, (httpx.ConnectError, httpx.RemoteProtocolError)) or (
                    status_code in (500, 502, 503, 504)
                )
            if transient and attempt < max_attempts:
                backoff_s = min(8.0, 0.6 * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25))
                telem(
                    "PROVIDER_RETRY",
                    provider=provider_key,
                    attempt=attempt,
                    backoff_s=backoff_s,
                    exc_type=exc_type,
                    error=redact_secrets(msg),
                )
                await asyncio.sleep(backoff_s)
                continue

            # 429 handling (cooldown vs exhausted)
            if status_code == 429:
                retry_after = None
                try:
                    if isinstance(e, httpx.HTTPStatusError):
                        ra = e.response.headers.get("Retry-After")
                        if ra:
                            retry_after = float(ra.strip())
                except Exception:
                    retry_after = None

                quota_like = bool(re.search(r"(insufficient\s+quota|quota|billing|exceeded\s+quota|hard\s+limit)", msg, re.I))

                if retry_after is not None and 0 < retry_after <= 3600:
                    mark_provider_cooldown(provider_key, retry_after_s=retry_after, reason=msg)
                    telem("PROVIDER_COOLDOWN", provider=provider_key, retry_after_s=retry_after, exc_type=exc_type, error=redact_secrets(msg))
                elif quota_like:
                    mark_provider_exhausted(provider_key, reason=msg)
                    telem("PROVIDER_EXHAUSTED", provider=provider_key, exc_type=exc_type, error=redact_secrets(msg))
                else:
                    mark_provider_cooldown(provider_key, retry_after_s=900.0, reason=msg)
                    telem("PROVIDER_COOLDOWN", provider=provider_key, retry_after_s=900.0, exc_type=exc_type, error=redact_secrets(msg))

            else:
                record_provider_failure(provider_key, msg)
                telem("PROVIDER_FAIL", provider=provider_key, status=status_code, exc_type=exc_type, error=redact_secrets(msg))

            return {"success": False, "provider": provider_key, "error": redact_secrets(msg), "status_code": status_code}

    return {
        "success": False,
        "provider": provider_key,
        "error": redact_secrets(str(last_exc) if last_exc else "unknown_error"),
    }