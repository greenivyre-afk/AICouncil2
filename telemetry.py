from __future__ import annotations

from typing import Any, Dict
import time

# Streamlit is optional for CLI tools. If AI_COUNCIL_NO_STREAMLIT=1, avoid importing it.
import os

if os.environ.get("AI_COUNCIL_NO_STREAMLIT") == "1":
    class _StubStreamlit:
        session_state: dict = {}
    st = _StubStreamlit()  # type: ignore
else:
    import streamlit as st

# PR4b: Import canonical redaction from utils.py (single source of truth)
from utils import redact_secrets, _redact_obj, sanitize_for_output


def now_ms() -> int:
    return int(time.time() * 1000)


# Session state caps to prevent UI lag
MAX_TELEMETRY_ITEMS = 500
MAX_MESSAGES = 50


def _prune_session_state_lists() -> None:
    """Bound growth of session state lists to avoid Streamlit memory creep.
    
    Caps:
    - telemetry: MAX_TELEMETRY_ITEMS (500)
    - messages: MAX_MESSAGES (50)
    
    Wrapped in try/except so cleanup never throws and masks real failures.
    """
    try:
        # Cap telemetry
        tel = st.session_state.get("telemetry")
        if isinstance(tel, list) and len(tel) > MAX_TELEMETRY_ITEMS:
            st.session_state["telemetry"] = tel[-MAX_TELEMETRY_ITEMS:]
        
        # Cap messages (Objective D: prevent UI lag from message growth)
        msgs = st.session_state.get("messages")
        if isinstance(msgs, list) and len(msgs) > MAX_MESSAGES:
            st.session_state["messages"] = msgs[-MAX_MESSAGES:]
    except Exception:
        pass  # Cleanup must never throw


def prune_session_state_lists() -> None:
    """Public helper for callers that want explicit pruning."""
    _prune_session_state_lists()


def telem(event: str, **fields: Any) -> None:
    if "telemetry" not in st.session_state:
        st.session_state["telemetry"] = []
    item: Dict[str, Any] = {"ts_ms": now_ms(), "event": event}
    safe_fields = {}
    for k, v in fields.items():
        safe_fields[k] = _redact_obj(v)
    item.update(safe_fields)
    st.session_state["telemetry"].append(item)
    _prune_session_state_lists()


def inject_telem_into_contracts() -> None:
    """Replace contracts.telem no-op with runtime telemetry so web/evidence modules emit telemetry."""
    try:
        import contracts
        setattr(contracts, "telem", telem)
    except Exception:
        return
