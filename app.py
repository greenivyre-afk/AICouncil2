from __future__ import annotations

# app_round11.py — Streamlit UI entrypoint
# Generated from app_round10_3.py split into 3 files
# PATCHED8: Update HuggingFace default model to catalog-listed ID (no :fastest).

import asyncio
import json
import os
import re
import streamlit as st

from utils import redact_secrets

# Must be called before other Streamlit calls
st.set_page_config(page_title="AI Council — Round 11", page_icon="🧠", layout="wide")

from pathlib import Path
from typing import Any, Dict, List

# =========================
# Deterministic runtime loader (PR1: LOC reduction round)
# =========================
# Policy:
#   1. AI_COUNCIL_RUNTIME_FILE set → load exactly that file or fail
#   2. Otherwise → import runtime (canonical runtime.py)
#   3. No filesystem scanning, no version roulette
#
# CRITICAL (B1 fix): Override must set sys.modules["runtime"] to prevent split-brain
# CRITICAL (B2 fix): Override must insert _here into sys.path for sibling imports
# =========================
import sys as _sys

_here = Path(__file__).resolve().parent

# B2 fix: ALWAYS ensure sibling modules are importable (both paths need this)
if str(_here) not in _sys.path:
    _sys.path.insert(0, str(_here))
from utils import load_override_module as _load_override_module, sanitize_for_output


_runtime_override = (os.environ.get("AI_COUNCIL_RUNTIME_FILE") or os.environ.get("AI_COUNCIL_RUNTIME") or "").strip()

if _runtime_override:
    # Explicit override: load exactly that file or fail-fast
    _runtime_path = _here / _runtime_override
    try:
        _rt = _load_override_module("runtime", str(_runtime_path), aliases=["rt"])
    except ImportError as _e:
        raise ImportError(
            f"Failed to load runtime override from AI_COUNCIL_RUNTIME_FILE={_runtime_override!r} "
            f"(resolved path: {_runtime_path}). Remove the env var to use canonical runtime.py."
        ) from _e
    setattr(_rt, "__runtime_filename__", _runtime_path.name)
    setattr(_rt, "__runtime_path__", str(_runtime_path))
else:
    # Canonical import: runtime.py in same directory
    import runtime as _rt
    _sys.modules["rt"] = _rt  # Legacy alias
    setattr(_rt, "__runtime_filename__", "runtime.py")
    setattr(_rt, "__runtime_path__", str(_here / "runtime.py"))

# B1 fix (smoke_tests): ensure canonical module name points to _rt
_sys.modules["runtime"] = _rt
rt = _rt  # alias for legacy references

# =========================
# Re-export required runtime symbols
# =========================
# Core orchestration
orchestrate = _rt.orchestrate
run_coro_sync = getattr(_rt, "run_coro_sync")
set_serper_api_key = getattr(_rt, "set_serper_api_key", lambda *_a, **_k: None)

# Configuration constants (from runtime or contracts via runtime's star import)
WEB_GROUNDING_DEFAULT = getattr(_rt, "WEB_GROUNDING_DEFAULT", "AUTO")
SEARCH_BACKEND = getattr(_rt, "SEARCH_BACKEND", "SERPER")
COUNCIL_CONTRACT_DEFAULT = getattr(_rt, "COUNCIL_CONTRACT_DEFAULT", "CHALLENGE")
RISK_APPETITE_DEFAULT = getattr(_rt, "RISK_APPETITE_DEFAULT", 60)
GLOBAL_ORCHESTRATE_TIMEOUT_S = getattr(_rt, "GLOBAL_ORCHESTRATE_TIMEOUT_S", 35.0)

# Provider infrastructure
PROVIDERS = getattr(_rt, "PROVIDERS", {})
get_provider_state = getattr(_rt, "get_provider_state")

# Diagnostics moved to CLI tools:
#   python ping_providers.py --providers all --timeout 12
#   python run_regression_suite.py

# Utilities
force_load_env = getattr(_rt, "force_load_env")
cache_clear = getattr(_rt, "cache_clear", None)
web_cache = getattr(_rt, "web_cache", None)
redact_secrets = getattr(_rt, "redact_secrets")


def blueprint_to_dot(bp) -> str:
    """Create a Graphviz DOT representation of the blueprint (UI-only helper)."""
    def _short(s: str, n: int = 60) -> str:
        s = (s or "").replace("\n", " ").strip()
        return (s[: n - 1] + "…") if len(s) > n else s

    lines = ["digraph G {", "rankdir=LR;"]
    for node in (bp.nodes or []):
        nid = str(node.id)
        label = f"{nid}\n{getattr(node, 'node_type', '')}\n{_short(getattr(node, 'text', ''))}"
        lines.append(f'"{nid}" [shape=box, label={json.dumps(label)}];')
    for e in (bp.edges or []):
        src = str(e.from_id)
        dst = str(e.to_id)
        et = str(getattr(e, 'edge_type', '') or '')
        lines.append(f'"{src}" -> "{dst}" [label={json.dumps(et)}];')
    lines.append("}")
    return "\n".join(lines)


# =========================
# 14) UI
# =========================
def main():
    # Initialize session state from environment variables (first load only)

    with st.sidebar:
        st.caption(f"Build: {getattr(_rt, 'BUILD_ID', 'unknown')}")
        st.header("⚙️ Settings")

        operating_mode = st.radio(
            "Operating mode",
            ["API Council (API calls)", "Subscription Cockpit (manual copy/paste)"],
            index=1,  # Cockpit is core/default
        )

        # Provider status + hints
        rows: List[Dict[str, Any]] = []
        exhausted_now: List[str] = []
        cooldown_now: List[str] = []
        for pkey in sorted(PROVIDERS.keys()):
            state, detail = get_provider_state(pkey)
            rows.append({"provider": pkey, "state": state, "detail": detail or ""})
            if state == "EXHAUSTED":
                exhausted_now.append(pkey)
            elif state == "COOLDOWN":
                cooldown_now.append(pkey)

        if exhausted_now:
            st.warning(f"Providers EXHAUSTED: {', '.join(exhausted_now)} (quota).")
        if cooldown_now:
            st.info(f"Providers in COOLDOWN: {', '.join(cooldown_now)} (Retry-After).")

        st.subheader("Provider Status")
        st.dataframe(sanitize_for_output(rows), use_container_width=True, hide_index=True)

        mode = st.selectbox("Mode", ["DIRECT", "FAST", "FULL"], index=2, key="ui_mode")
        contract = st.selectbox("Contract", ["AUTO", "CHALLENGE", "VERIFY"],
                                index=1 if COUNCIL_CONTRACT_DEFAULT == "CHALLENGE" else 2, key="ui_contract")
        risk_appetite = st.slider("Risk appetite", 0, 100, value=RISK_APPETITE_DEFAULT, step=5, key="ui_risk")
        global_timeout_s = st.number_input("Global timeout (seconds)", min_value=60.0, max_value=900.0,
                                           step=5.0, value=float(st.session_state.get("global_timeout_s", 240.0)),
                                           key="global_timeout_s")

        with st.expander("Advanced pipeline options", expanded=False):
            enable_conversation_context = st.checkbox("Enable conversation context", value=True, key="enable_conversation_context")
            conversation_max_turns = int(st.number_input("Max messages (history)", min_value=0, max_value=50, value=8, key="conversation_max_turns"))
            conversation_max_chars = int(st.number_input("Max chars (history blob)", min_value=1000, max_value=50000, value=8000, key="conversation_max_chars"))

            toggle_specs = [
                ("Better questions", "enable_better_questions", True),
                ("Tribunal factioning", "enable_tribunal_factioning", (mode == "FULL")),
                ("Challenger stage", "enable_challenger", True),
                ("Deep thought draft", "enable_deep_thought", True),
                ("Dynamic personas", "enable_dynamic_personas", True),
                ("Stress test scenarios", "enable_stress_test", True),
                ("Show argument graph", "show_argument_graph", False),
                ("Hemingway pass", "enable_hemingway_pass", False),
                ("Repair in Challenge", "enable_challenge_repair", False),
            ]
            for label, key, default in toggle_specs:
                st.checkbox(label, value=bool(default), key=key)

            enable_better_questions = bool(st.session_state["enable_better_questions"])
            enable_tribunal_factioning = bool(st.session_state["enable_tribunal_factioning"])
            enable_challenger = bool(st.session_state["enable_challenger"])
            enable_deep_thought = bool(st.session_state["enable_deep_thought"])
            enable_dynamic_personas = bool(st.session_state["enable_dynamic_personas"])
            enable_stress_test = bool(st.session_state["enable_stress_test"])
            show_argument_graph = bool(st.session_state["show_argument_graph"])
            enable_hemingway_pass = bool(st.session_state["enable_hemingway_pass"])
            enable_challenge_repair = bool(st.session_state["enable_challenge_repair"])

        with st.expander("Maintenance", expanded=False):
            if st.button("Reload .env"):
                force_load_env()
                st.rerun()
            if st.button("Purge Cache"):
                if callable(cache_clear):
                    cache_clear()
                if web_cache is not None and hasattr(web_cache, "clear"):
                    web_cache.clear()
                st.toast("System cache purged (LLM + web)")
            if st.button("Reset provider health"):
                st.session_state.pop("provider_health", None)
                st.toast("Provider health reset")

        grounding = WEB_GROUNDING_DEFAULT  # ENV/runtime-driven (hidden from UI)



    st.title("🧠 AI Council (Round 11)")

    # -------------------------
    # Subscription Cockpit mode
    # -------------------------
    if operating_mode.startswith("Subscription Cockpit"):
        st.caption("Manual mode: build a Serper-backed EvidencePack, then copy/paste a single prompt into a subscription LLM (Opus/Gemini Deep Research/etc). Optionally run a local deterministic audit on the returned answer.")

        q = st.text_area("Question / task", key="cockpit_question", height=160, placeholder="Paste the exact question you want to send to a subscription model…")
        cockpit_contract = st.selectbox("Contract", ["VERIFY", "CHALLENGE"], index=0, key="cockpit_contract")
        cockpit_grounding = WEB_GROUNDING_DEFAULT  # from ENV/runtime (hidden from UI)

        colA, colB = st.columns(2)
        with colA:
            build_btn = st.button("Build EvidencePack", key="cockpit_build")
        with colB:
            clear_btn = st.button("Clear", key="cockpit_clear")

        if clear_btn:
            st.session_state.pop("cockpit_ep", None)
            st.session_state.pop("cockpit_audit", None)

        if build_btn and q.strip():
            ep = rt.run_coro_sync(rt.build_evidence_pack(q, mode="COCKPIT", grounding=cockpit_grounding))
            st.session_state["cockpit_ep"] = ep

        ep = st.session_state.get("cockpit_ep")

        if ep:
            st.markdown("#### EvidencePack (for anchoring)")
            evidence_md = redact_secrets(rt.format_evidence_for_prompt(ep))
            st.code(evidence_md, language="markdown")
            if getattr(ep, "status", "") in ("failed", "critical_failure"):
                st.warning(f"Evidence grounding status: {getattr(ep, 'status', '')} — {redact_secrets(str(getattr(ep, 'failure_reason', '')))}")

            st.markdown("#### Copy/paste prompt for a subscription model")
            merged_prompt = (
                rt.SYNTHESIS_SYSTEM.strip()
                + f"\n\nContract: {cockpit_contract}\n"
                + f"Web grounding: {cockpit_grounding}\n"
                + "\nUser request:\n"
                + q.strip()
                + "\n\n"
                + evidence_md
                + "\n\nReturn the answer now."
            )
            st.text_area("Prompt", value=merged_prompt, height=360, key="cockpit_prompt")

            st.markdown("#### Paste the model's answer (optional) and run deterministic audit")
            ans = st.text_area("Model output", key="cockpit_answer", height=260)

            if st.button("Run deterministic audit", key="cockpit_audit_btn") and ans.strip():
                audit = rt.run_coro_sync(rt.run_audit(
                    user_prompt=q.strip(),
                    answer_md=ans.strip(),
                    evidence_pack=ep,
                    contract=cockpit_contract,
                    grounding_required=(cockpit_grounding == "ON"),
                ))
                st.session_state["cockpit_audit"] = audit

            cockpit_audit = st.session_state.get("cockpit_audit")
            if cockpit_audit:
                st.markdown("#### AuditResult")
                # PR4b: Sanitize output to prevent secret leakage
                st.json(sanitize_for_output(cockpit_audit))
        else:
            st.info("Build an EvidencePack to generate a prompt.")

        st.stop()  # Stop here for Cockpit mode - don't show chat interface

    # -------------------------
    # API Council mode (chat interface)
    # -------------------------
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input():
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Keep session state bounded to avoid Streamlit lag/crashes
        rt.prune_session_state_lists()
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.status("Council is deliberating...", expanded=True) as status:
            try:
                coro = orchestrate(
                        prompt,
                        mode,
                        grounding,
                        contract=contract,
                        risk_appetite=risk_appetite,
                        enable_better_questions=enable_better_questions,
                        enable_tribunal_factioning=enable_tribunal_factioning,
                        enable_challenger=enable_challenger,
                        enable_deep_thought=enable_deep_thought,
                        enable_dynamic_personas=enable_dynamic_personas,
                        enable_stress_test=enable_stress_test,
                        enable_hemingway_pass=enable_hemingway_pass,
                        enable_challenge_repair=enable_challenge_repair,
                        enable_conversation_context=enable_conversation_context,
                        conversation_messages=(st.session_state.get("messages", [])[:-1]),
                        conversation_max_turns=conversation_max_turns,
                        conversation_max_chars=conversation_max_chars
)
                answer, blueprint, audit = run_coro_sync(coro, timeout_s=float(global_timeout_s))

                status.update(label="Complete", state="complete")

                with st.chat_message("assistant"):
                    score = audit.score or 0
                    trace_cov = audit.traceability_coverage or 0.0
                    if score > 80:
                        st.success(f"Audit Score: {score} | Traceability: {trace_cov:.2f}")
                    else:
                        st.warning(f"Audit Score: {score} | Traceability: {trace_cov:.2f}")
                    st.markdown(answer)

                    if st.session_state.get("last_evidence_pack"):
                        with st.expander("EvidencePack"):
                            # PR4b: Sanitize output to prevent secret leakage
                            st.json(sanitize_for_output(st.session_state["last_evidence_pack"]))

                    with st.expander("Blueprint"):
                        if show_argument_graph:
                            try:
                                st.graphviz_chart(blueprint_to_dot(blueprint))
                            except Exception as _e:
                                st.info("Graph rendering unavailable.")
                        # PR4b: Sanitize output to prevent secret leakage
                        st.json(sanitize_for_output(blueprint.model_dump()))
                    with st.expander("Audit"):
                        # PR4b: Sanitize output to prevent secret leakage
                        st.json(sanitize_for_output(audit.model_dump()))
                    with st.expander("Telemetry"):
                        # PR4b: Sanitize telemetry (already sanitized by telem() but defense in depth)
                        st.json(sanitize_for_output(st.session_state.get("telemetry", [])))

                st.session_state.messages.append({"role": "assistant", "content": answer})
                # Keep session state bounded to avoid Streamlit lag/crashes
                rt.prune_session_state_lists()

            except asyncio.TimeoutError:
                status.update(label="Timeout", state="error")
                st.error(f"Global orchestration timeout ({float(global_timeout_s):.1f}s) reached.")
            except Exception as e:
                status.update(label="Error", state="error")
                st.error(f"Fatal error: {redact_secrets(str(e))}")


if __name__ == "__main__":
    main()
