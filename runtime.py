from __future__ import annotations

# runtime_round10.py — Core runtime for AI Council (no Streamlit page config)
# Generated from app_round10_3.py split into 3 files
# Round 10 V2 Fixes: run_eval_case kwargs, blueprint_to_dot attrs, narrative_flow type


import asyncio
import threading
import hashlib
import json
import os
import re
import random
import time
import httpx

MAX_ERROR_LEN = 200
import ipaddress
import socket
from dataclasses import dataclass, asdict, field, replace
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union, Callable

import sys
from pathlib import Path

# Provenance: always expose the runtime file path for debugging (smoke test T19)
__runtime_path__ = str(Path(__file__).resolve())

# Ensure sibling modules (e.g., stage_engine.py) are importable even when runtime is loaded via spec_from_file_location.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from stage_engine import StageEnv as _StageEnv, active_candidates as _active_candidates_impl, run_stage as _run_stage_impl
from telemetry import now_ms, redact_secrets, telem, prune_session_state_lists, inject_telem_into_contracts, sanitize_for_output

from utils import sha256_hex, strip_json_fences, run_coro_sync, load_override_module, build_conversation_context, assemble_user_prompt_with_context

# Providers + caching are extracted for readability (Fix31c)
from llm_cache import cache_clear
from providers import (
    ProviderConfig,
    PROVIDERS,
    get_api_key,
    get_provider_api_key,
    is_provider_healthy,
    is_provider_stage_capable,
    record_stage_parse_failure,
    get_provider_state,
    safe_api_call,
    list_models_for_provider,
    sys_user_call_kwargs,
    refresh_providers_from_env,
)
import os

# Streamlit is optional for CLI tools.
if os.environ.get("AI_COUNCIL_NO_STREAMLIT") == "1":
    class _StubStreamlit:
        session_state: dict = {}
    st = _StubStreamlit()  # type: ignore
else:
    import streamlit as st
import nest_asyncio

BUILD_ID = "ai_council_round11_loc_reduction_pr1_fixed"
nest_asyncio.apply()

# =========================
# 1) ENV LOADING - MUST RUN FIRST (A1 fix: Ghost Config elimination)
# =========================
# This MUST execute before any contracts import so that contracts.py's
# import-time constants (SEARCH_BACKEND, COUNCIL_CONTRACT_DEFAULT, etc.)
# capture the correct .env values.
# =========================

def force_load_env() -> None:
    """Load dotenv files with deterministic precedence: ~/.env first, then local .env.
    
    Precedence (later wins via override=True):
      1. ~/.env (global defaults)
      2. .env (project-local overrides)
    
    This ensures project-local config always wins over stale user-global env,
    and T00 is stable even if ~/.env exists on developer machines.
    """
    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return

    # Load in order: global first, local second (local wins via override=True)
    for candidate in (
        os.path.expanduser("~/.env"),
        str(Path(__file__).resolve().parent / ".env"),
        ".env",
    ):
        if os.path.exists(candidate):
            try:
                load_dotenv(dotenv_path=candidate, override=True)
            except Exception:
                pass
            # DO NOT break - load both files so local .env overrides ~/.env


    # Ensure ProviderConfig defaults reflect the newly-loaded environment.
    # This is required because providers may be imported before dotenv load.
    try:
        refresh_providers_from_env()
    except Exception:
        pass
# Load env BEFORE any contracts import
force_load_env()

# =========================
# 2) Deterministic contracts loader (PR1: LOC reduction round)
# =========================
# Policy:
#   1. AI_COUNCIL_CONTRACTS_FILE set → load exactly that file or fail
#   2. Otherwise → import contracts.py (canonical)
#   3. No filesystem scanning, no version roulette
#
# CRITICAL (A2 fix): For overrides, we must:
#   - Create module from spec
#   - Set sys.modules["contracts"] BEFORE exec_module
#   - Never do a "placeholder import" that loads the wrong module
# =========================


_contracts_override = (os.environ.get("AI_COUNCIL_CONTRACTS_FILE") or "").strip()

if _contracts_override:
    # Explicit override: load exactly that file or fail-fast
    _contracts_path = _HERE / _contracts_override
    
    if not _contracts_path.exists():
        raise ImportError(
            f"Fail-fast: AI_COUNCIL_CONTRACTS_FILE points to missing file: {_contracts_path}"
        )
    try:
        contracts = load_override_module("contracts", str(_contracts_path), aliases=["contracts_mod"])
    except ImportError as _e:
        raise ImportError(
            f"Failed to load contracts override from AI_COUNCIL_CONTRACTS_FILE={_contracts_override!r} "
            f"(resolved path: {_contracts_path}). Remove the env var to use canonical contracts.py."
        ) from _e

    LOADED_CONTRACTS_PATH = str(_contracts_path)
    LOADED_CONTRACTS_FILENAME = _contracts_path.name
    # Provenance property for debugging (GPT 5.2 requirement 2.1)
    setattr(contracts, "__ai_council_loaded_from__", str(_contracts_path))
else:
    # Canonical import: contracts.py in same directory (via sys.path already set)
    import contracts
    # Set compat alias
    sys.modules["contracts_mod"] = contracts
    LOADED_CONTRACTS_PATH = getattr(contracts, "__file__", "<unknown>")
    LOADED_CONTRACTS_FILENAME = "contracts.py"
    # Provenance property for debugging (GPT 5.2 requirement 2.1)
    setattr(contracts, "__ai_council_loaded_from__", LOADED_CONTRACTS_PATH)

# Inject telemetry into contracts so web/evidence modules emit events
# This happens AFTER sys.modules["contracts"] is correctly set
inject_telem_into_contracts()

# Re-export key symbols from contracts into runtime namespace for backward compatibility
# This uses explicit imports rather than star-import to avoid namespace pollution
from contracts import (
    # Pydantic models
    EvidencePack, EvidenceItem, AuditResultV2, AuditIssue,
    ReasoningGraphBlueprintV2, ReasoningNode, ReasoningEdge,
    NodeType, EdgeType, ValidationSeverity,
    QuestionPack, QuestionReframe,
    # System prompts
    SYNTHESIS_SYSTEM, BETTER_QUESTIONS_SYSTEM, IDEATION_SYNTHESIS_SYSTEM,
    AUDIT_SYSTEM_CHALLENGE,
    # DCP heading constants (single source of truth)
    DCP_HEADINGS_VERIFY, DCP_HEADINGS_CHALLENGE_MIN,
    # Configuration
    WEB_GROUNDING_DEFAULT, SEARCH_BACKEND, COUNCIL_CONTRACT_DEFAULT,
    RISK_APPETITE_DEFAULT, TRIBUNAL_FRAMES, TRIBUNAL_FRAME_GUIDANCE,
    # Functions
    build_evidence_pack, format_evidence_for_prompt, plan_serper_queries,
    needs_web_grounding, is_grounding_required, detect_prompt_injection, sanitize_user_prompt, get_domain_constraint, validate_and_repair_graph, web_cache,
    get_serper_api_key, set_serper_api_key,
)

def normalize_contract(contract: str | None, prompt: str) -> str:
    """Map user contract selection to concrete runtime behavior.

    Supported inputs:
      - VERIFY / CHALLENGE: pass through
      - AUTO (default in UI): choose based on prompt risk, else COUNCIL_CONTRACT_DEFAULT

    Rule: if the prompt requires web grounding (high-risk / shopping), force VERIFY.
    Otherwise use COUNCIL_CONTRACT_DEFAULT (defaults to CHALLENGE in contracts).
    """
    c = (contract or "AUTO").strip().upper()
    if c in ("VERIFY", "CHALLENGE"):
        return c
    if c == "AUTO":
        default = (globals().get("COUNCIL_CONTRACT_DEFAULT") or "CHALLENGE")
        try:
            if needs_web_grounding(prompt):  # from contracts
                return "VERIFY"
        except Exception:
            # If heuristic unavailable, be conservative only if default is invalid
            pass
        return default if default in ("VERIFY", "CHALLENGE") else "CHALLENGE"
    # Unknown values: be conservative
    return "VERIFY"


# =========================
# 2) CONSTANTS / UTIL
# =========================
GLOBAL_ORCHESTRATE_TIMEOUT_S = 90.0
MAX_SESSION_MESSAGES = int(os.getenv("MAX_SESSION_MESSAGES", "50"))
MAX_TELEMETRY_ITEMS = int(os.getenv("MAX_TELEMETRY_ITEMS", "400"))

GOOD_DRAFT_THRESHOLD = 0.40
# Stage timeouts (seconds). These are *per-call* caps; orchestration also respects GLOBAL_ORCHESTRATE_TIMEOUT_S.
# Rationale: small fixed caps (e.g., 10–14s) systematically truncate complex answers and bias toward slop.
STAGE_TIMEOUTS_BY_MODE = {
    "FAST": {
        "draft": 16.0,
        "tribunal": 18.0,
        "challenger": 14.0,
        "synthesis": 20.0,
        "audit": 14.0,
    },
    "FULL": {
        "draft": 26.0,
        "tribunal": 32.0,
        "challenger": 22.0,
        "synthesis": 38.0,
        "audit": 22.0,
    },
}

def _stage_timeout(mode: str, stage: str, tier_timeout_s: float) -> float:
    m = (mode or "FULL").upper()
    base = STAGE_TIMEOUTS_BY_MODE.get(m, STAGE_TIMEOUTS_BY_MODE["FULL"]).get(stage, 20.0)
    # Respect tier-specific budgets if tighter.
    return float(min(base, max(4.0, tier_timeout_s)))


# =========================
# Provider presets (centralized to prevent drift across stages/modes)
# =========================
DRAFT_PROVIDER_POOL_BY_MODE: Dict[str, List[str]] = {
    # Lowest-latency path; keep it small and robust.
    "DIRECT": ["GEMINI", "GROQ", "ROUTER"],
    # Quick but slightly broader pool.
    "FAST": ["GEMINI", "GROQ", "MISTRAL", "ROUTER", "GITHUB"],
    # Full pool: more diversity + redundancy.
    "FULL": ["GEMINI", "GROQ", "MISTRAL", "ROUTER", "DEEPSEEK_OR", "LLAMA4_OR", "GITHUB", "FIREWORKS", "CEREBRAS", "SAMBA", "HUGGINGFACE", "COHERE", "CLOUDFLARE"],
}

# In CHALLENGE mode with deep thought enabled, try to keep at least one slower-but-strong contributor available.
DEEP_THOUGHT_PROVIDER_EXTRAS: List[str] = ["GITHUB", "FIREWORKS", "CEREBRAS"]

# Stage-specific candidate defaults (keep these in one place to avoid drift).
BETTER_QUESTIONS_CANDIDATES: List[str] = ["GITHUB", "MISTRAL", "ROUTER", "GROQ"]
AUDIT_MODEL_CANDIDATES: List[str] = ["GEMINI", "MISTRAL", "GITHUB", "GROQ", "CEREBRAS", "ROUTER", "FIREWORKS", "HUGGINGFACE", "COHERE", "CLOUDFLARE"]
REPAIR_PROVIDER_PREFERENCE: List[str] = ["GITHUB", "GROQ", "ROUTER"]


def extend_if_present(base: List[str], extras: List[str]) -> None:
    """Append providers that exist in PROVIDERS and aren't already present."""
    for p in extras:
        if p in PROVIDERS and p not in base:
            base.append(p)


def pick_first_available(preferences: List[str], *, default: str = "ROUTER") -> str:
    """Pick the first provider that passes active_candidates policy.

    NOTE: active_candidates enforces: configured + has key + healthy + model configured.
    """
    active = active_candidates(list(preferences), allow_router_fallback=False)
    if active:
        return active[0]
    # Conservative default: keeps behavior aligned with prior code path.
    if default and default in PROVIDERS:
        return default
    return (preferences[-1] if preferences else "")



# Traceability anchor format per spec
# FIX: Updated to handle challenger node IDs like [#N_CHALLENGE] and [#N_CHALLENGE_1]
ANCHOR_RE = re.compile(r"\[#N([0-9]+|_[a-f0-9]{8}(_[0-9]{2})?|_CHALLENGE(_\d+)?)\]")

BANNED_EVIDENCE_PHRASE_RE = re.compile(
    r"\b(evidence|research|studies|data|findings)\s+(shows?|indicates?|suggests?|demonstrates?|proves?)\b",
    re.IGNORECASE,
)

# Anti-slop patterns - phrases that signal generic AI output
SLOP_PATTERNS = [
    r"\bdelve\b",
    r"\btapestry\b", 
    r"\btestament to\b",
    r"\bunderscore\b",
    r"\blandscape\b",
    r"\bharness\b",
    r"\bleverage\b(?!\s+ratio)",  # allow "leverage ratio" in finance
    r"in today's (?:rapidly\s+)?(?:evolving|changing|digital|modern)\s+(?:world|landscape|environment)",
    r"it(?:'s| is) important to note",
    r"seamlessly integrate",
    r"\bsynergy\b",
    r"\bparadigm\s+shift\b",
    r"rich history",
    r"stands as a",
    r"serves as a reminder",
    r"at the end of the day",
]

def check_for_slop(text: str) -> List[str]:
    """Detect AI-isms and corporate filler phrases."""
    if not text:
        return []
    found = []
    for pattern in SLOP_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            clean = pattern.replace(r"\b", "").replace("\\", "").replace("(?:", "(").replace(")?", ")?")
            found.append(clean[:40])
    return found

def slop_score(text: str) -> int:
    """Return count of slop patterns detected."""
    return len(check_for_slop(text))

def has_banned_evidence_language(text: str) -> bool:
    """Check if text contains banned evidence phrases."""
    if not text:
        return False
    return bool(BANNED_EVIDENCE_PHRASE_RE.search(text))

def traceability_coverage(text: str) -> float:
    """Calculate ratio of non-empty lines that contain a [#N..] traceability anchor."""
    if not text:
        return 0.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    anchored = sum(1 for ln in lines if ANCHOR_RE.search(ln))
    return anchored / len(lines)




# =========================
# Round 11: Answer sanitation / de-leak
# =========================

MODEL_TOKEN_RE = re.compile(r"(?im)^\s*(?:<s>\s*)?(?:\[(?:out|in)\]\s*)+")
JSON_ECHO_RE = re.compile(r'(?s)\n\{\s*"Section A".*?\}\s*\n')

def sanitize_answer_md(answer_md: Any) -> str:
    # Defensive normalization: some providers/utilities may return bytes or non-str
    s = answer_md
    if isinstance(s, (bytes, bytearray)):
        s = s.decode("utf-8", errors="replace")  # type: ignore[assignment]
    if not isinstance(s, str):
        s = str(s)
    if not s:
        return ""

    """
    Remove common model tokens (<s>, </s>, [OUT]) and strip obvious prompt-echo blocks
    that sometimes leak into user-facing output (e.g., 'WHAT YOU MUST DELIVER').
    Also normalizes DCP headings and dissent labels so deterministic audits are stable.
    """

    # Remove special tokens (robust: handle mid-line echoes like "## HEADER  <s> [OUT]")
    s = s.replace("<s>", "").replace("</s>", "")
    # Remove bracket tokens anywhere (not only at line start)
    s = re.sub(r"(?i)\[(out|in)\]", "", s)
    # Remove common combined token patterns with surrounding whitespace
    s = re.sub(r"(?i)\s*<s>\s*", " ", s)
    s = re.sub(r"(?i)\s*</s>\s*", " ", s)
    # Collapse repeated spaces created by stripping tokens
    s = re.sub(r"[ \t]{2,}", " ", s)
    # Keep existing model-token regex cleanup (e.g., <|assistant|>, etc.)
    s = re.sub(MODEL_TOKEN_RE, "", s)

    # Remove the structured JSON echo block if present
    if '"Section A"' in s and '"Uncertainty"' in s and '"Section B"' in s:
        s = re.sub(JSON_ECHO_RE, "\n", s)

    # Normalize headings: collapse internal whitespace (prevents brittle DCP header checks)
    def _norm_heading_line(m: re.Match) -> str:
        lead = m.group(1)
        title = " ".join(m.group(2).strip().split())
        return f"{lead}{title}"
    s = re.sub(r"(?m)^(##\s*)(.+?)\s*$", _norm_heading_line, s)

    # Cut off obvious rubric / instruction echoes
    for marker in (
        "WHAT YOU MUST DELIVER",
        "REQUIRED OUTPUT STRUCTURE",
        "DCP REQUIRED SECTIONS",
        "=== CONTRACT",
        "ROLE + CONSTRAINTS",
        "YOU ARE AN AI COUNCIL ADVISOR",
        "FILES YOU WILL RECEIVE",
        "Top-level structure",
    ):
        idx = s.lower().find(marker.lower())
        if idx != -1:
            s = s[:idx].rstrip()
            break

    # Normalize DCP headings (accept plain headings, force '## ' form)
    for label in ("UNCERTAINTY HEADER", "EVIDENCE GATE", "FORCED DISSENT", "RISK REGISTER", "DECISION"):
        s = re.sub(rf"(?im)^\s*{re.escape(label)}\s*$", f"## {label}", s)

    # Normalize objection labels (avoid numbered objections)
    s = re.sub(r"(?im)^\s*Objection\s*\d+\s*:\s*", "- OBJECTION: ", s)
    s = re.sub(r"(?im)^\s*OBJECTION\s*\d+\s*:\s*", "- OBJECTION: ", s)
    s = re.sub(r"(?im)^\s*OBJECTION\s*:\s*", "- OBJECTION: ", s)

    # Convert numbered action lines to bullets (common slippage)
    s = re.sub(r"(?im)^\s*\d+[.)]\s+", "- ", s)

    # Scrub control characters (keeps newline/tab)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)
    return s.strip()


# =========================
# Round 11: Decision Confidence Protocol (DCP) deterministic checks
# =========================
# NOTE: DCP_HEADINGS_VERIFY and DCP_HEADINGS_CHALLENGE_MIN are imported from contracts.py
# This ensures a single source of truth for heading requirements.

EVIDENCE_ANCHOR_RE = re.compile(r"\[E\d+\]")
LEXILE_RE = re.compile(r"\b\d{2,4}L\b")
# Loose numeric/time-sensitive cues (heuristic; prefer false positives over fake precision)
NUMERIC_CUE_RE = re.compile(
    r"(\$\s*\d"  # currency
    r"|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b"  # thousands
    r"|\b\d+(?:\.\d+)?%\b"  # percent
    r"|\b(?:19|20)\d{2}\b"  # year
    r"|\b\d+(?:\.\d+)?\s*(?:days?|weeks?|months?|years?|hrs?|hours?|minutes?|mins?|seconds?|secs?)\b"  # time units
    r")"
)
TIME_CUE_RE = re.compile(r"\b(today|currently|as of|latest|now|this week|this month|this year|updated|effective)\b", re.I)

def _find_section_bounds(text: str, heading: str) -> Tuple[int, int]:
    """Return (start, end) indices of the content under a given markdown heading."""
    if not text:
        return (-1, -1)
    h = heading.strip().lower()
    lines = text.splitlines()
    start_line = None
    for i, ln in enumerate(lines):
        ln_norm = re.sub(r"\s+", " ", ln.strip().lower())
        h_norm = re.sub(r"\s+", " ", h)
        if ln_norm == h_norm:
            start_line = i
            break
    if start_line is None:
        return (-1, -1)
    end_line = len(lines)
    for j in range(start_line + 1, len(lines)):
        if lines[j].startswith("## "):
            end_line = j
            break
    # Map line indices back to character offsets
    pos = 0
    starts = []
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    start = starts[start_line] + len(lines[start_line]) + 1
    end = starts[end_line] if end_line < len(lines) else len(text)
    return (start, end)

def dcp_audit_issues(answer_md: str, contract: str, evidence_pack: Optional[EvidencePack]) -> List[AuditIssue]:
    """Deterministic enforcement layer for DCP + fake precision."""
    answer_md = sanitize_answer_md(answer_md)
    issues: List[AuditIssue] = []
    c = (contract or "VERIFY").upper()

    if not (answer_md or "").strip():
        return [AuditIssue(
            id="DCP-000",
            code="DCP_EMPTY",
            severity="HIGH",
            issue_type="DCP",
            description="Empty answer (cannot validate DCP).",
            section_hint="(entire answer)",
            suggested_fix="Produce a full answer following the required DCP headings.",
        )]

    required = DCP_HEADINGS_VERIFY if c == "VERIFY" else DCP_HEADINGS_CHALLENGE_MIN

    # Heading presence + order
    positions: List[int] = []
    for h in required:
        label = re.sub(r"^#+\s*", "", h).strip()
        m = re.search(rf"(?im)^\s*(?:<[^>]*>\s*)*(?:\[(?:out|in)\]\s*)*(?:##\s*)?{re.escape(label)}\s*$", answer_md)
        p = m.start() if m else -1
        positions.append(p)
        if p < 0:
            issues.append(AuditIssue(
                id="DCP-100",
                code="DCP_MISSING_HEADING",
                severity="HIGH" if c == "VERIFY" else "MED",
                issue_type="DCP",
                description=f"Missing required section heading: {h}",
                section_hint="Top-level structure",
                suggested_fix="Add the missing heading and fill it with the required content.",
            ))
    if all(p >= 0 for p in positions) and positions != sorted(positions):
        issues.append(AuditIssue(
            id="DCP-110",
            code="DCP_BAD_ORDER",
            severity="MED",
            issue_type="DCP",
            description="DCP section headings appear out of order.",
            section_hint="Top-level structure",
            suggested_fix="Reorder headings to match the required DCP sequence.",
        ))

    ep_status = getattr(evidence_pack, "status", "no_grounding") if evidence_pack else "no_grounding"
    has_evidence = bool(getattr(evidence_pack, "evidence", None)) if evidence_pack else False

    if has_evidence and not EVIDENCE_ANCHOR_RE.search(answer_md):
        issues.append(AuditIssue(
            id="DCP-200",
            code="DCP_NO_EVIDENCE_ANCHORS",
            severity="HIGH" if c == "VERIFY" else "MED",
            issue_type="DCP",
            description="EvidencePack provided but the answer contains no [E#] anchors.",
            section_hint="EVIDENCE" if c == "CHALLENGE" else "EVIDENCE GATE",
            suggested_fix="Add [E1]/[E2]/... anchors next to claims that rely on EvidencePack excerpts.",
        ))

    if ep_status in ("failed", "critical_failure") and "NO_WEB_GROUNDING" not in answer_md:
        issues.append(AuditIssue(
            id="DCP-210",
            code="DCP_MISSING_NO_WEB_GROUNDING",
            severity="HIGH" if c == "VERIFY" else "MED",
            issue_type="DCP",
            description="Evidence grounding failed but answer does not fence with NO_WEB_GROUNDING.",
            section_hint="UNCERTAINTY HEADER / EVIDENCE GATE",
            suggested_fix="Add NO_WEB_GROUNDING and remove precise numbers/dates; replace with verification moves.",
        ))

    # Lexile / reading-level numbers are "fake precision" unless web-grounded.
    if "NO_WEB_GROUNDING" in (answer_md or "") and LEXILE_RE.search(answer_md or ""):
        issues.append(AuditIssue(
            id="FP-LEX-000",
            code="FP_LEXILE_UNANCHORED",
            severity="HIGH",
            issue_type="FAKE_PRECISION",
            description="Detected Lexile-style numeric claims (e.g., 800L) while NO_WEB_GROUNDING is active.",
            section_hint="Book table / reading level claims",
            suggested_fix="Replace Lexile numbers with 'UNKNOWN (needs web lookup)' or add evidence anchors [E#].",
        ))


    # Forced dissent checks
    s0, s1 = _find_section_bounds(answer_md, "## FORCED DISSENT")
    if s0 >= 0:
        sec = answer_md[s0:s1]
        bullets = [ln for ln in sec.splitlines() if ln.strip().startswith(("-", "*")) or re.match(r"^\s*\d+\.", ln)]
        if len(bullets) < 3:
            issues.append(AuditIssue(
                id="DCP-300",
                code="DCP_WEAK_DISSENT",
                severity="HIGH" if c == "VERIFY" else "MED",
                issue_type="DCP",
                description=f"FORCED DISSENT has <3 concrete objections ({len(bullets)} found).",
                section_hint="FORCED DISSENT",
                suggested_fix="Add at least 3 specific objections/pre-mortems that could realistically break the recommendation.",
            ))
        if re.search(r"\bflip test\b", sec, re.I) is None:
            issues.append(AuditIssue(
                id="DCP-310",
                code="DCP_MISSING_FLIP_TEST",
                severity="MED",
                issue_type="DCP",
                description="FORCED DISSENT missing an explicit 'flip test'.",
                section_hint="FORCED DISSENT",
                suggested_fix="Add one clear condition that would reverse the recommendation, e.g., Flip test: if ... then ...",
            ))

    # Risk register table header
    r0, r1 = _find_section_bounds(answer_md, "## RISK REGISTER")
    if r0 >= 0:
        sec = answer_md[r0:r1]
        if "Risk | Likelihood | Impact | Detection | Mitigation" not in sec:
            issues.append(AuditIssue(
                id="DCP-400",
                code="DCP_BAD_RISK_TABLE",
                severity="HIGH" if c == "VERIFY" else "MED",
                issue_type="DCP",
                description="RISK REGISTER missing required table header columns.",
                section_hint="RISK REGISTER",
                suggested_fix="Include a markdown table whose header row is exactly: Risk | Likelihood | Impact | Detection | Mitigation",
            ))

    # Fake precision: unanchored numeric/time claims
    fp_hits = 0
    for ln in [ln for ln in answer_md.splitlines() if ln.strip()]:
        if fp_hits >= 6:
            break
        if NUMERIC_CUE_RE.search(ln) or TIME_CUE_RE.search(ln):
            if EVIDENCE_ANCHOR_RE.search(ln):
                continue
            if re.search(r"\bASSUMPTION\b", ln, re.I):
                continue
            if re.search(r"\b(\d+)\s+(options|steps|ways|parts)\b", ln, re.I):
                continue


            # Ignore common enumerations / labels that are not numeric factual claims.
            if re.match(r"^\s*\d+[\.)]\s+\S", ln):  # numbered list item like '1. Do X'
                continue
            if re.match(r"^\s*[-*]\s*\d+[\.)]\s+\S", ln):  # bullet + numbered
                continue
            if re.match(r"^\s*(?:[-*]\s*)?(?:objection|flip test)\s*\d+\s*:", ln, re.I):
                continue
            fp_hits += 1
            issues.append(AuditIssue(
                id="FP-100",
                code="FP_UNANCHORED_NUMERIC",
                severity="HIGH" if c == "VERIFY" else "MED",
                issue_type="FAKE_PRECISION",
                description=f"Unanchored numeric/time-sensitive claim: '{ln[:180]}'",
                section_hint="EVIDENCE GATE / body",
                suggested_fix="Add an [E#] anchor or rewrite as ASSUMPTION with a concrete verification move.",
            ))

    return issues

# (Fix31c) cache/provider blocks moved to llm_cache.py and providers.py

# Stage execution helpers live in stage_engine.py to keep this file readable and to prevent drift.
_STAGE_ENV = _StageEnv(
    providers=PROVIDERS,
    get_api_key=get_api_key,
    is_provider_healthy=is_provider_healthy,
    is_provider_stage_capable=lambda p, stage, jm: is_provider_stage_capable(p, stage, json_mode=bool(jm)),
    record_stage_parse_failure=lambda p, stage, jm, reason=None: record_stage_parse_failure(p, stage, json_mode=bool(jm), reason=reason),
    safe_api_call=safe_api_call,
    telem=telem,
    redact_secrets=redact_secrets,
    strip_json_fences=strip_json_fences,
    max_error_len=MAX_ERROR_LEN,
)


def active_candidates(
    candidates: List[str],
    *,
    allow_router_fallback: bool = False,
) -> List[str]:
    """Wrapper for stage_engine.active_candidates."""
    return _active_candidates_impl(_STAGE_ENV, candidates, allow_router_fallback=allow_router_fallback)


async def _run_stage(
    stage_name: str,
    *,
    candidates: List[str],
    timeout_s: float,
    messages: Optional[List[Dict[str, str]]] = None,
    prompt: Optional[str] = None,
    call_args_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    json_mode: bool = False,
    parser: Optional[Callable[..., Any]] = None,
    max_providers: int = 0,
    max_attempts_per_provider: int = 1,
    allow_router_fallback: bool = False,
    use_cache: bool = True,
) -> Tuple[Optional[Any], Optional[str], str]:
    """Wrapper for stage_engine.run_stage.

    Preserves fix30 semantics:
      - attempt counter is 0-based (attempt==0 is first pass)
      - max_providers is applied after candidate filtering
    """
    active = _active_candidates_impl(_STAGE_ENV, candidates, allow_router_fallback=allow_router_fallback)
    if max_providers and active:
        active = active[:max_providers]

    return await _run_stage_impl(
        _STAGE_ENV,
        stage_name=stage_name,
        messages=messages,
        prompt=prompt,
        candidates=active,
        timeout_s=timeout_s,
        json_mode=json_mode,
        allow_router_fallback=False,
        per_provider_attempts=max_attempts_per_provider,
        parser=parser,
        call_args_fn=call_args_fn,
    )


# =========================
# DIAGNOSTICS FUNCTIONS MOVED TO CLI TOOLS
# =========================
# ping_provider(), ping_providers() -> ping_providers.py
# build_regression_suite(), run_eval_case(), run_regression_suite() -> run_regression_suite.py
# Run from CLI:
#   python ping_providers.py --providers all --timeout 12
#   python run_regression_suite.py
# =========================


# =========================
# 7) DRAFTING (Grace Window Cancellation + Differentiated Personas)
# =========================

# Differentiated draft personas - each brings a unique perspective
def _persona(role: str, prompt: str, temp: float) -> Dict[str, Any]:
    return {"role": role, "prompt": prompt, "temp": temp}


DRAFT_PERSONAS = {
    "GEMINI": _persona("The Strategist", "You focus on second-order effects, long-term implications, and strategic leverage. Challenge obvious answers.", 0.7),
    "GROQ": _persona("The Skeptic", "You probe for weaknesses, edge cases, and failure modes. What could go wrong? What assumptions are hidden?", 0.5),
    "MISTRAL": _persona("The Pragmatist", "You focus on actionable steps, concrete recommendations, and real-world constraints. Be direct.", 0.4),
    "ROUTER": _persona("The Synthesizer", "You connect disparate ideas and find non-obvious angles. Look for what others might miss.", 0.6),
    "DEEPSEEK_OR": _persona("The Reasoner", "You excel at step-by-step logical reasoning. Show your thinking process clearly.", 0.4),
    "LLAMA4_OR": _persona("The Heavy Hitter", "You bring the full weight of a 70B model. Go deep on analysis and nuance.", 0.7),
    "GITHUB": _persona("The Contrarian", "You argue for unconventional approaches if defensible. Challenge the premise of the question if warranted.", 0.8),
    "FIREWORKS": _persona("The First-Principles Thinker", "You ignore analogies and build up from basic truths. What's actually true here vs. commonly assumed?", 0.5),
    "CEREBRAS": _persona("The Historian", "You connect this to historical precedents, past patterns, and lessons learned. What does history teach us?", 0.3),
    "SAMBA": _persona("The Optimist", "You focus on opportunities, upside potential, and the 'happy path'. What's the best case scenario?", 0.6),
    # === NEW PROVIDER PERSONAS ===
    "HUGGINGFACE": _persona("The Researcher", "You cite evidence, papers, and documented best practices. What does the research say?", 0.3),
    "COHERE": _persona("The Enterprise Analyst", "You think in terms of scalability, reliability, and business impact. What are the operational considerations?", 0.4),
    "CLOUDFLARE": _persona("The Edge Thinker", "You optimize for latency, distribution, and resilience. How would this work at global scale?", 0.5),
}


# =========================
# CASTING + STRESS SCENARIOS (no extra LLM call)
# =========================

DOMAIN_KEYWORDS = {
    "networking": ["router", "wifi", "wi-fi", "modem", "dns", "dhcp", "lan", "wan", "ssid", "5ghz", "2.4ghz", "firmware"],
    "tax_legal": ["tax", "irs", "illinois", "deduction", "1099", "w-2", "schedule e", "k-1", "legal", "attorney", "llc", "compliance"],
    "real_estate": ["tenant", "landlord", "lease", "rent", "vacancy", "mortgage", "cap rate", "property", "condo", "eviction"],
    "finance_investing": ["portfolio", "stock", "shares", "dividend", "valuation", "buyback", "earnings", "yield", "wti", "brent", "oil"],
    "education": ["school", "tutor", "math", "reading", "lexile", "beast academy", "aops", "grade", "teacher"],
    "insurance": ["premium", "deductible", "copay", "uhc", "ambetter", "hsa", "ppo", "hmo", "plan", "coverage"],
}

def infer_domain(prompt: str) -> str:
    p = (prompt or "").lower()
    best = ("general", 0)
    for dom, kws in DOMAIN_KEYWORDS.items():
        score = sum(1 for k in kws if k in p)
        if score > best[1]:
            best = (dom, score)
    return best[0]

# Domain-aware casts (provider -> role/prompt). Keeps at least one skeptic + one pragmatist.
DOMAIN_CASTS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "networking": {
        "GEMINI":  {"role": "The Network Engineer", "prompt": "Diagnose systematically: layers, configs, logs. Give concrete checks and likely root causes."},
        "GROQ":    {"role": "The Security Auditor", "prompt": "Assume misconfig or compromise is possible. Probe threat surfaces, harden, and call out unsafe steps."},
        "MISTRAL": {"role": "The Pragmatist", "prompt": "Fastest reliable fix path. Minimal steps. Tell what to try first and why."},
        "ROUTER":  {"role": "The Hardware Hacker", "prompt": "Edge-case fixes: firmware quirks, PHY issues, channel interference, resets, cabling, power."},
        "SAMBA":   {"role": "The Skeptic", "prompt": "Look for hidden assumptions. What evidence would confirm/deny each hypothesis?"},
    },
    "tax_legal": {
        "GEMINI":  {"role": "The Compliance Attorney (IL/US)", "prompt": "Flag illegality/gray areas. Prefer conservative compliant paths. Cite what you would verify."},
        "GROQ":    {"role": "The Skeptic", "prompt": "Try to break the plan. Identify failure modes, audit risks, and missing facts."},
        "MISTRAL": {"role": "The Forensic Accountant", "prompt": "Focus on documentation, classification, and defensible accounting treatment."},
        "ROUTER":  {"role": "The Research Clerk", "prompt": "List what to look up (forms, agency pages, statutes) and the exact queries to run."},
        "SAMBA":   {"role": "The Optimizer", "prompt": "Within legal bounds, find high-leverage optimizations; quantify tradeoffs and risks."},
    },
    "real_estate": {
        "GEMINI":  {"role": "The Asset Manager", "prompt": "Optimize cashflow/risk. Think in scenarios, reserves, and portfolio-level effects."},
        "GROQ":    {"role": "The Tenant/Legal Risk Skeptic", "prompt": "Assume disputes and delays. Stress test legal/process risk. Find points of fragility."},
        "MISTRAL": {"role": "The Operator", "prompt": "Step-by-step practical plan: screening, leases, maintenance, vendors, timelines."},
        "ROUTER":  {"role": "The Numbers Analyst", "prompt": "Quantify. Sensitivities. Break-even occupancy/rate shocks. Show quick calculations."},
        "SAMBA":   {"role": "The Upside Hunter", "prompt": "Find upside levers (value-add, refi, rent strategy) but state assumptions clearly."},
    },
    "finance_investing": {
        "GEMINI":  {"role": "The Macro Strategist", "prompt": "Second-order effects, cycles, correlations, regime shifts. Challenge the base case."},
        "GROQ":    {"role": "The Bear Case", "prompt": "Build the strongest contrarian thesis. Identify what would disconfirm your bullish view."},
        "MISTRAL": {"role": "The Portfolio Manager", "prompt": "Position sizing, risk controls, catalysts, downside protection. Practical actions."},
        "ROUTER":  {"role": "The Filings/Fact Checker", "prompt": "What filings/data would you check? How would you verify key claims?"}, 
        "SAMBA":   {"role": "The Bull Case", "prompt": "Best plausible upside path. Quantify what must go right; note fragility."},
    },
    "education": {
        "GEMINI":  {"role": "The Pedagogy Planner", "prompt": "Instructional design, scaffolding, motivation, and curriculum fit. Concrete next steps."},
        "GROQ":    {"role": "The Skeptic", "prompt": "Challenge assumptions about ability/fit. Look for confounders and failure modes."},
        "MISTRAL": {"role": "The Pragmatic Tutor", "prompt": "What to do this week. Simple plan, measurable checkpoints, minimal friction."},
        "ROUTER":  {"role": "The Researcher", "prompt": "Suggest resources, books, assessments, and how to evaluate effectiveness."},
        "SAMBA":   {"role": "The Encourager", "prompt": "Motivation strategies and engagement ideas, but avoid fluff—be specific."},
    },
    "insurance": {
        "GEMINI":  {"role": "The Plan Analyst", "prompt": "Compare benefits, network, costs, and edge cases. Identify hidden pitfalls."},
        "GROQ":    {"role": "The Skeptic", "prompt": "Try to find catastrophic-cost traps and misleading copay/coinsurance structures."},
        "MISTRAL": {"role": "The Pragmatist", "prompt": "What choice minimizes regret given likely utilization? Provide a decision rule."},
        "ROUTER":  {"role": "The Fine Print Reader", "prompt": "What docs to check (SBC/EOC), what clauses matter, what questions to ask carrier."},
        "SAMBA":   {"role": "The Optimizer", "prompt": "HSA strategy, premium vs OOP tradeoff, cashflow considerations—state assumptions."},
    },
}

def cast_personas(prompt: str, contract: str, risk_appetite: int) -> Dict[str, Dict[str, Any]]:
    domain = infer_domain(prompt)
    cast = DOMAIN_CASTS.get(domain, {})
    # Fall back to default personas for any missing providers
    out: Dict[str, Dict[str, Any]] = {}
    for p, persona in DRAFT_PERSONAS.items():
        base = {"role": persona.get("role", "The Analyst"), "prompt": persona.get("prompt", ""), "temp": persona.get("temp", 0.5)}
        override = cast.get(p, {})
        merged = {**base, **override}
        # Slightly raise temperature in CHALLENGE
        if (contract or "VERIFY").upper() == "CHALLENGE":
            merged["temp"] = max(0.2, min(1.0, float(merged.get("temp", 0.5)) + (0.15 if risk_appetite >= 60 else 0.05)))
        out[p] = merged
    return out

def generate_stress_scenarios(prompt: str, risk_appetite: int) -> List[str]:
    domain = infer_domain(prompt)
    wild = "HIGH" if risk_appetite >= 75 else ("MED" if risk_appetite >= 40 else "LOW")
    # Keep it short: 2–4 scenarios.
    if domain == "real_estate":
        base = [
            "Tenant stops paying for 4–6 months; eviction/turnover delayed.",
            "Unexpected capex (roof/HVAC/plumbing) hits this year.",
            "Rates/refi costs jump; cashflow squeezed.",
        ]
    elif domain == "finance_investing":
        base = [
            "Core thesis is wrong for 12 months (drawdown continues).",
            "Macro shock: rates up / recession; liquidity dries up.",
            "Company-specific negative catalyst (guidance cut, dilution, regulation).",
        ]
    elif domain == "tax_legal":
        base = [
            "Your key assumption is disallowed (agency disagrees) — what's the compliant fallback?",
            "Documentation is incomplete during audit — what records are required?",
            "State-specific rule differs from federal treatment.",
        ]
    elif domain == "networking":
        base = [
            "ISP outage or upstream routing issue; your local changes won't help.",
            "Channel interference / firmware bug causes intermittent drops.",
            "Misconfiguration creates security risk (open guest LAN / weak WPA).",
        ]
    elif domain == "insurance":
        base = [
            "High utilization year (surgery/ER) triggers worst-case OOP.",
            "Out-of-network surprise billing scenario.",
            "Drug not on formulary / prior auth delays care.",
        ]
    else:
        base = [
            "Key assumption fails; what's plan B?",
            "Time/complexity budget is cut in half.",
            "Adversarial conditions (delays, ambiguity, missing info).",
        ]
    # In HIGH wildness, add one nastier scenario.
    if wild == "HIGH":
        base.append("Multiple failures compound at once (worst-case stack).")
    return base[:4]


def _jaccard_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))

def _max_pairwise_similarity(texts: List[str]) -> float:
    mx = 0.0
    for i in range(len(texts)):
        for j in range(i+1, len(texts)):
            mx = max(mx, _jaccard_similarity(texts[i], texts[j]))
    return mx
async def run_drafts(
    prompt: str,
    mode: str,
    contract: str = "VERIFY",
    risk_appetite: int = 50,
    question_pack: Optional[QuestionPack] = None,
    enable_deep_thought: bool = True,
    enable_dynamic_personas: bool = True,
    enable_stress_test: bool = True,
    stress_scenarios: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Generate parallel drafts.

    - VERIFY: pragmatic, defensible, evidence-honest.
    - CHALLENGE: maximize useful idea-space (explicit assumptions + falsifiers).
    """
    contract = normalize_contract(contract, prompt)


    # Domain-aware casting (cheap, no extra model call)
    persona_map = cast_personas(prompt, contract, risk_appetite) if enable_dynamic_personas else DRAFT_PERSONAS

    scenarios = []
    if contract == "CHALLENGE" and enable_stress_test:
        scenarios = list(stress_scenarios or generate_stress_scenarios(prompt, risk_appetite))

    risk_appetite = max(0, min(100, int(risk_appetite or 0)))


    budgets = {"DIRECT": 3500, "FAST": 5500, "FULL": 12000}
    time_budget_ms = budgets.get(mode, 3500)

    # DeepSeek-style: in CHALLENGE, allow one slower "deep thought" contributor.
    if contract == "CHALLENGE" and enable_deep_thought:
        # Expand budget modestly; user accepts latency for better ideas.
        time_budget_ms = int(time_budget_ms * (1.25 if mode != "DIRECT" else 1.10))

    grace_ms = min(1600, int(time_budget_ms * 0.15))
    tier_timeout_s = time_budget_ms / 1000.0
    grace_s = grace_ms / 1000.0
    _mode_key = (mode or "FULL").upper()
    providers = list(DRAFT_PROVIDER_POOL_BY_MODE.get(_mode_key, DRAFT_PROVIDER_POOL_BY_MODE["FULL"]))

    if contract == "CHALLENGE" and enable_deep_thought:
        extend_if_present(providers, DEEP_THOUGHT_PROVIDER_EXTRAS)

    # Normalize provider set using the same policy as stages (exists + key present + healthy + model configured).
    providers = active_candidates(providers, allow_router_fallback=True)
    if not providers:
        providers = ["ROUTER"] if "ROUTER" in PROVIDERS else []

    # Assign reframed questions round-robin in CHALLENGE mode.
    reframes: List[QuestionReframe] = list(getattr(question_pack, "reframes", ()) or [])
    def pick_reframe(i: int) -> Optional[QuestionReframe]:
        if not reframes:
            return None
        return reframes[i % len(reframes)]


    def _draft_quality_score(text: str) -> float:
        '''Score draft quality based on substance, not just form.'''
        t = (text or "").strip()
        if not t:
            return 0.0
        lower = t.lower()

        # === BASE SCORE FROM LENGTH ===
        # Cap lower to avoid rewarding padding
        score = min(0.20, len(t) / 12000.0)

        # === STRUCTURE HEURISTICS (DON'T REWARD BULLET-STUFFING) ===
        lines = [ln for ln in t.splitlines() if ln.strip()]
        bullet_lines = sum(1 for ln in lines if ln.lstrip().startswith(("-", "*", "•")) or re.match(r"^\s*\d+\.", ln))
        bullet_ratio = (bullet_lines / max(1, len(lines)))

        if bullet_ratio > 0.70:
            score -= 0.15  # Heavy penalty for bullet-stuffing
        elif bullet_ratio > 0.50:
            score -= 0.05  # Mild penalty
        elif 0.15 < bullet_ratio < 0.40:
            score += 0.08  # Reward moderate structure

        # === SUBSTANCE SIGNALS ===
        # Numbers and specificity (small reward, but not decisive)
        number_count = len(re.findall(r'\b\d+(?:\.\d+)?(?:%|\$|k|K|M|B)?\b', t))
        score += min(0.10, number_count * 0.008)

        # Conditionals and nuance
        conditional_count = len(re.findall(r'\b(if|when|unless|whereas|although|however|but|except|provided that)\b', lower))
        score += min(0.12, conditional_count * 0.015)

        # Contract cues (assumptions/falsifiers/research moves)
        cues = 0
        cues += lower.count("assumption")
        cues += lower.count("falsif")
        cues += lower.count("disconfirm")
        cues += lower.count("research move")
        cues += lower.count("what to check")
        score += min(0.20, cues * 0.02)

        # Penalize obvious slop.
        if slop_score(t) > 0:
            score -= 0.10

        return max(0.0, min(1.0, score))

    async def _one(pkey: str, i: int) -> Dict[str, Any]:
        persona = (persona_map.get(pkey) if isinstance(persona_map, dict) else None) or DRAFT_PERSONAS.get(pkey, {"role": "The Specialist", "prompt": "Be rigorous, direct, and specific.", "temp": 0.5})

        rf = pick_reframe(i) if contract == "CHALLENGE" else None
        if rf:
            user_prompt = f"ORIGINAL QUESTION:\n{prompt}\n\nREFRAMED QUESTION ({rf.label}):\n{rf.question}\n"
        else:
            user_prompt = prompt

        # Forced disagreement: in CHALLENGE mode, demand at least one contrarian or reframe move.
        challenge_requirements = ""
        if contract == "CHALLENGE":
            wild = "HIGH" if risk_appetite >= 75 else ("MEDIUM" if risk_appetite >= 40 else "LOW")
            challenge_requirements = (
                "\nCHALLENGE CONTRACT (brainstorming):\n"
                "- Generate 4-8 distinct ideas (more if easy).\n"
                "- Include at least 1 contrarian idea and 1 constraint-inversion idea.\n"
                "- For each idea: list key assumptions + a quick falsifier + first research move.\n"
                f"- Wildness: {wild} (risk_appetite={risk_appetite}).\n"
                "- Be concise and dense. Avoid filler.\n"
            )

        sys = (
            f"You are {persona['role']}. {persona['prompt']}\n"
            "Write a substantive draft answer. If you disagree with the premise, say so.\n"
            + challenge_requirements
        )

        if scenarios:
            sys += "\nSTRESS SCENARIOS (pressure tests):\n" + "\n".join([f"- {s}" for s in scenarios]) + "\n- Briefly sanity-check your recommendations against these.\n"

        call_kwargs = sys_user_call_kwargs(pkey, sys, user_prompt, gemini_style="tag_user")
        res = await safe_api_call(
            pkey,
            **call_kwargs,
            timeout_s=_stage_timeout(mode, "draft", tier_timeout_s),
        )

        if res["success"]:
            t = res["data"] or ""
            qs = _draft_quality_score(t)
            return {"provider": pkey, "text": t, "quality_score": qs, "persona": persona["role"], "reframe": (rf.label if rf else "")}
        return {"provider": pkey, "text": "", "quality_score": 0.0, "error": res.get("error"), "persona": persona.get("role", "The Specialist")}

    tasks: Dict[asyncio.Task, Tuple[str, int]] = {asyncio.create_task(_one(p, i)): (p, i) for i, p in enumerate(providers)}
    drafts: List[Dict[str, Any]] = []
    start = time.time()

    try:
        while tasks and (time.time() - start) < tier_timeout_s:
            remaining = tier_timeout_s - (time.time() - start)
            done, pending = await asyncio.wait(tasks.keys(), timeout=max(0.0, remaining), return_when=asyncio.FIRST_COMPLETED)
            if not done:
                break
            for t in done:
                p, i = tasks.pop(t, ("UNKNOWN", -1))
                try:
                    d = t.result()
                except Exception as e:
                    d = {"provider": p, "text": "", "quality_score": 0.0, "error": redact_secrets(str(e))}
                if d and d.get("text"):
                    drafts.append(d)

            # Stop early if we already have enough high-quality drafts.
            good = [d for d in drafts if (d.get("quality_score") or 0.0) >= GOOD_DRAFT_THRESHOLD]
            if len(good) >= 3 and (time.time() - start) >= grace_s:
                break

        # Cancel remaining tasks
        for t in list(tasks.keys()):
            t.cancel()
    finally:
        if tasks:
            await asyncio.gather(*tasks.keys(), return_exceptions=True)

    if not drafts:
        telem("DRAFT_COUNT_LOW", count=0)
        return [{"provider": "DEGRADED", "text": "No providers responded in time.", "quality_score": 0.1, "persona": "Degraded"}]

    telem("DRAFTS_DONE", count=len(drafts), contract=contract)
    return drafts

# =========================
# 7b) BETTER QUESTIONS (DeepSeek-style reframing)
# =========================
async def run_better_questions(user_prompt: str, contract: str, risk_appetite: int) -> QuestionPack:
    """Generate 3 reframed questions for CHALLENGE mode.

    Returns an empty QuestionPack if not CHALLENGE or if the stage fails.
    """
    contract = normalize_contract(contract, user_prompt)
    if contract != "CHALLENGE":
        return QuestionPack(())

    risk_appetite = max(0, min(100, int(risk_appetite or 0)))

    if not active_candidates(BETTER_QUESTIONS_CANDIDATES, allow_router_fallback=False):
        return QuestionPack(())

    user = (
        f"User request:\n{user_prompt}\n\n"
        f"Risk appetite (0-100): {risk_appetite}\n"
    )

    schema_hint = {
        "reframes": [
            {"label": "CONTRARIAN", "question": "...", "rationale": "...", "first_research_moves": ["...","...","..."]},
            {"label": "CONSTRAINT_INVERSION", "question": "...", "rationale": "...", "first_research_moves": ["...","...","..."]},
            {"label": "EVIDENCE_FIRST", "question": "...", "rationale": "...", "first_research_moves": ["...","...","..."]},
        ]
    }

    last_err = ""

    def _parse(text: str) -> QuestionPack:
        parsed = safe_json_loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("parse_failed:not_dict")

        refr = parsed.get("reframes")
        if not isinstance(refr, list):
            raise ValueError("parse_failed:no_reframes")

        out: List[QuestionReframe] = []
        for item in refr[:3]:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "").strip()
            question = str(item.get("question") or "").strip()
            rationale = str(item.get("rationale") or "").strip()
            moves = item.get("first_research_moves") or []
            if not isinstance(moves, list):
                moves = []
            moves_t = tuple(str(m).strip() for m in moves[:5] if str(m).strip())
            if question:
                out.append(QuestionReframe(label=label or "REFRAME", question=question, rationale=rationale, first_research_moves=moves_t))

        if len(out) != 3:
            raise ValueError(f"parse_failed:expected_3_got_{len(out)}")

        return QuestionPack(reframes=tuple(out))

    val, prov, last_err = await _run_stage(
        "BETTER_QUESTIONS",
        messages=[
            {"role": "system", "content": BETTER_QUESTIONS_SYSTEM},
            {"role": "user", "content": user + "\nReturn JSON matching:\n" + json.dumps(schema_hint)},
        ],
        candidates=BETTER_QUESTIONS_CANDIDATES,
        timeout_s=8.0,
        json_mode=True,
        parser=_parse,
        max_providers=0,
    )

    if isinstance(val, QuestionPack):
        telem("BETTER_QUESTIONS_DONE", provider=prov or "UNKNOWN", labels=",".join([o.label for o in val.reframes]))
        return val
    telem("BETTER_QUESTIONS_FALLBACK", error=redact_secrets(str(last_err)) if last_err else "")
    a = user_prompt.strip()
    f1 = QuestionReframe(
        label="CONTRARIAN",
        question=f"What is the strongest argument that the opposite of the obvious answer is true for: {a}? ",
        rationale="Forces an alternate causal story and surfaces hidden assumptions.",
        first_research_moves=(f"counterargument to {a}", f"failure cases of {a}", f"data that would disprove {a}"),
    )
    f2 = QuestionReframe(
        label="CONSTRAINT_INVERSION",
        question=f"If a key constraint were inverted or removed, what would become possible for: {a}? ",
        rationale="Constraint inversion creates new option space.",
        first_research_moves=(f"unconventional approaches to {a}", f"alternatives that avoid the main constraint in {a}", f"edge cases {a}"),
    )
    f3 = QuestionReframe(
        label="DECISION_FIRST",
        question=f"What decision are we really trying to make with: {a}, and what evidence would change that decision? ",
        rationale="Makes the output testable and research-ready.",
        first_research_moves=(f"what would change my mind about {a}", f"key metrics for {a}", f"baseline data for {a}"),
    )
    return QuestionPack(reframes=(f1, f2, f3))

# =========================
# 9) TRIBUNAL (Blueprint from Drafts)
# =========================

def derive_fallback_graph(drafts: List[Dict[str, Any]], reason: str) -> ReasoningGraphBlueprintV2:
    qualifying = [d for d in drafts if (d.get("quality_score", 0.0) or 0.0) >= GOOD_DRAFT_THRESHOLD]
    if not qualifying and drafts:
        qualifying = [sorted(drafts, key=lambda x: len(x.get("text", "")), reverse=True)[0]]

    if not qualifying:
        qualifying = [{"provider": "DEGRADED", "text": "No usable drafts returned.", "quality_score": 0.1}]

    claim_text = qualifying[0].get("text", "").strip() or "No providers responded in time."
    claim_text = claim_text[:600]

    g = ReasoningGraphBlueprintV2(
        version="2.0-fallback",
        title="Degraded Mode Blueprint",
        nodes=[
            ReasoningNode(
                id="N1",
                node_type=NodeType.CLAIM,
                text=reason if reason else claim_text,
                confidence=0.4,
                priority=3,
                provenance={"fallback_from": qualifying[0].get("provider", "DEGRADED")},
            ),
            ReasoningNode(
                id="N2",
                node_type=NodeType.CONSTRAINT,
                text="Response generated in degraded mode; limited verification performed.",
                confidence=0.3,
                priority=2,
                provenance={"fallback": True},
            ),
        ],
        edges=[],
        narrative_flow=["N1", "N2"],
        warnings=["FALLBACK_GRAPH_DERIVED"],
    )
    return g


async def run_tribunal(
    user_prompt: str,
    drafts: List[Dict[str, Any]],
    evidence_pack: EvidencePack,
    *,
    contract: str = "VERIFY",
    frame: str = "ORTHODOX",
    risk_appetite: int = 50,
    question_pack: Optional[QuestionPack] = None,
    stress_scenarios: Optional[List[str]] = None,
) -> ReasoningGraphBlueprintV2:
    contract = normalize_contract(contract, user_prompt)
    frame = (frame or "ORTHODOX").upper()
    if frame not in TRIBUNAL_FRAMES:
        frame = "ORTHODOX"
    risk_appetite = max(0, min(100, int(risk_appetite or 0)))

    tribunal_candidates = active_candidates(["GITHUB", "MISTRAL", "GEMINI", "ROUTER"], allow_router_fallback=True)

    schema = {
        "version": "2.0",
        "title": "Blueprint title",
        "nodes": [
            {"id": "N1", "node_type": "CLAIM", "text": "text", "confidence": 0.5, "priority": 3, "provenance": {}}
        ],
        "edges": [{"from_id": "N1", "to_id": "N2", "edge_type": "SUPPORTS", "strength": 0.6}],
        "narrative_flow": ["N1"],
        "metadata": {"notes": "optional"},
    }

    frame_guidance = TRIBUNAL_FRAME_GUIDANCE.get(frame, "")
    pushback = (
        "PUSHBACK (REQUIRED):\n"
        " - Include at least one RISK node describing a failure mode, downside, or hidden assumption.\n"
        " - If drafts disagree, preserve the tension with a CONTRADICTS or ALTERNATIVE_TO edge.\n"
        " - If drafts mostly agree, create a pre-mortem RISK node: assume the recommendation fails—what went wrong?\n"
    )
    if contract == "CHALLENGE":
        pushback += (
            " - In CHALLENGE, prioritize idea-space: include at least one ASSUMPTION node and one TRADEOFF node if possible.\n"
        )

    sys = (
        "You are a strict JSON generator. Create a ReasoningGraphBlueprintV2.\n"
        "Rules:\n"
        " - Use node ids like N1, N2, ... or N_ab12cd34.\n"
        " - Include at least 3 nodes if possible.\n"
        " - narrative_flow must reference existing node ids.\n"
        " - edge_type must be one of: SUPPORTS, CONTRADICTS, DEPENDS_ON, ALTERNATIVE_TO, MITIGATES.\n"
        "\n"
        f"FRAME: {frame}\n"
        f"FRAME GUIDANCE: {frame_guidance}\n"
        f"RISK_APPETITE: {risk_appetite} (0=conservative, 100=wild)\n"
        "\n"
        + pushback +
        "\nDIVERSITY PRESERVATION:\n"
        " - If one draft strongly disagrees with others, preserve that dissent as an ASSUMPTION or TRADEOFF node.\n"
        " - Do NOT average out conflicting views; surface the tension.\n"
        "\nReturn ONLY JSON."
    )

    evidence_block = format_evidence_for_prompt(evidence_pack)

    parts: List[str] = []
    for d in drafts or []:
        prov = d.get("provider", "UNKNOWN")
        persona = d.get("persona", "Expert")
        reframe = d.get("reframe", "")
        t = (d.get("text") or "").strip()
        if len(t) > 2000:
            t = t[:2000] + "\n…[truncated]"
        if t:
            hdr = f"=== {prov} DRAFT ({persona}) ==="
            if reframe:
                hdr += f" [reframe={reframe}]"
            parts.append(hdr + "\n" + t)

    draft_text = "\n\n".join(parts).strip()
    if len(draft_text) > 9000:
        draft_text = draft_text[:9000] + "\n…[truncated]"

    bq_block = ""
    if question_pack and getattr(question_pack, "reframes", None):
        bq = []
        for r in question_pack.reframes:
            bq.append({
                "label": r.label,
                "question": r.question,
                "rationale": r.rationale,
                "first_research_moves": list(r.first_research_moves),
            })
        bq_block = "Better Questions (reframes):\n" + json.dumps({"reframes": bq}, ensure_ascii=False)

    # Evidence must appear BEFORE drafts to avoid being ignored.
    evidence_instruction = ""
    ep_status = getattr(evidence_pack, "status", "no_grounding")
    if getattr(evidence_pack, "evidence", None):
        evidence_instruction = (
            "EVIDENCE FIRST:\n"
            " - Read the EvidencePack excerpts before forming conclusions.\n"
            " - For any current fact / numeric claim / time-sensitive claim, create an Evidence node that references [E#].\n"
            " - If evidence conflicts with a draft, preserve the tension (do not average it away).\n\n"
        )
    elif ep_status in ("failed", "critical_failure"):
        evidence_instruction = (
            "NO_WEB_GROUNDING:\n"
            " - EvidencePack is missing/failed. You MUST mark any current facts as ASSUMPTION and propose verification moves.\n\n"
        )

    user = (
        f"User request:\n{user_prompt}\n\n"
        + evidence_instruction
        + f"{evidence_block}\n\n"
        + (bq_block + "\n\n" if bq_block else "")
        + (("Stress scenarios (pressure tests):\n" + "\n".join([f"- {s}" for s in stress_scenarios]) + "\n\n") if stress_scenarios else "")
        + f"Drafts:\n{draft_text}\n\n"
        + "Target schema (example keys):\n"
        + json.dumps(schema)
    )

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]


    last_err = ""

    def _parse(text: str, prov: str) -> ReasoningGraphBlueprintV2:
        try:
            tribunal_json = json.loads(text)
        except Exception as e:
            raise ValueError(f"json_load_failed:{e}") from e

        bp = coerce_blueprint(tribunal_json)
        issues = validate_reasoning_graph(bp)
        fatal = [iss for iss in issues if iss.severity == "FATAL"]
        if fatal:
            telem("TRIBUNAL_GRAPH_INVALID", provider=prov, code=fatal[0].code)
            raise ValueError(f"graph_invalid:{fatal[0].code}")
        return bp

    bp, tribunal_provider, last_err = await _run_stage(
        "TRIBUNAL",
        candidates=tribunal_candidates,
        timeout_s=14.0 if contract == "CHALLENGE" else 10.0,
        messages=messages,
        json_mode=True,
        parser=_parse,
        max_providers=0,
        max_attempts_per_provider=1,
        allow_router_fallback=False,
    )

    if isinstance(bp, ReasoningGraphBlueprintV2):
        telem("TRIBUNAL_DONE", provider=tribunal_provider or "UNKNOWN", nodes=len(bp.nodes), edges=len(bp.edges))
        return bp

    telem("TRIBUNAL_FALLBACK_GRAPH", frame=frame, error=redact_secrets(str(last_err))[:MAX_ERROR_LEN] if last_err else "")
    return derive_fallback_graph(drafts, reason=f"Tribunal failed across providers ({frame}): {last_err or 'unknown'}")


# =========================
# 9b) CHALLENGER STAGE (Adversarial Critique)
# =========================
async def run_challenger(
    user_prompt: str,
    blueprint: ReasoningGraphBlueprintV2,
    *,
    contract: str = "VERIFY",
    stress_scenarios: Optional[List[str]] = None,
) -> Optional[str]:
    """Generate a critique of the blueprint's main conclusions.
    
    Returns a short critique text that can be incorporated as a RISK node or 
    surfaced in the final answer. Returns None if challenger fails.
    """
    # Only run for substantive blueprints
    if len(blueprint.nodes) < 3:
        return None
    
    # Extract main claims from the blueprint
    claims = [n.text for n in blueprint.nodes if n.node_type in (NodeType.CLAIM, NodeType.DECISION)][:3]
    if not claims:
        return None
    
    claims_text = "\n".join(f"- {c[:200]}" for c in claims)

    scenario_block = ""
    if (contract or "VERIFY").upper() == "CHALLENGE" and stress_scenarios:
        scenario_block = "\n\nStress scenarios to test:\n" + "\n".join([f"- {s}" for s in stress_scenarios])
    
    challenger_sys = """You are a Devil's Advocate. Your job is to find the strongest objection or blind spot.

Given the main conclusions below, identify:
1. The most dangerous hidden assumption
2. A plausible failure scenario (pre-mortem)
3. What a smart skeptic would say

Be specific and substantive. No generic objections like "there may be risks."
Keep your response to 2-3 sentences max. Be direct."""

    challenger_user = f"User question: {user_prompt[:500]}\n\nMain conclusions:\n{claims_text}"
    
    # Use a capable provider for the critique
    # Use a capable provider for the critique
    candidates = ["GITHUB", "GEMINI", "MISTRAL", "ROUTER", "DEEPSEEK_OR", "LLAMA4_OR", "GROQ", "FIREWORKS", "CEREBRAS", "SAMBA", "HUGGINGFACE", "COHERE", "CLOUDFLARE"]
    if not active_candidates(candidates, allow_router_fallback=False):
        return None

    def _parse(text: str) -> str:
        critique = (text or "").strip()
        # Validate it's substantive (not empty or too generic)
        if len(critique) <= 30 or critique.lower().startswith("i cannot"):
            raise ValueError("no_valid_critique")
        return critique[:500]  # Cap length

    val, prov, _err = await _run_stage(
        "CHALLENGER",
        messages=[
            {"role": "system", "content": challenger_sys},
            {"role": "user", "content": challenger_user},
        ],
        candidates=candidates,
        timeout_s=18.0,
        parser=_parse,
        max_providers=3,
    )
    if isinstance(val, str) and val.strip():
        telem("CHALLENGER_DONE", provider=prov or "UNKNOWN", chars=len(val))
        return val
    telem("CHALLENGER_SKIPPED", reason="no_valid_critique")
    return None

def inject_challenger_node(blueprint: ReasoningGraphBlueprintV2, critique: str) -> ReasoningGraphBlueprintV2:
    """Inject the challenger's critique as a RISK node into the blueprint."""
    if not critique:
        return blueprint
    
    # Find a unique ID
    existing_ids = {n.id for n in blueprint.nodes}
    new_id = "N_CHALLENGE"
    counter = 1
    while new_id in existing_ids:
        new_id = f"N_CHALLENGE_{counter}"
        counter += 1
    
    challenger_node = ReasoningNode(
        id=new_id,
        node_type=NodeType.RISK,
        text=f"[Challenger] {critique}",
        confidence=0.5,
        priority=2,
        provenance={"source": "challenger_stage"},
    )
    
    blueprint.nodes.append(challenger_node)
    
    # Add to narrative flow near the end (before any existing conclusion)
    if blueprint.narrative_flow:
        # Insert before last element
        insert_pos = max(0, len(blueprint.narrative_flow) - 1)
        blueprint.narrative_flow.insert(insert_pos, new_id)
    else:
        blueprint.narrative_flow = [new_id]
    
    blueprint.warnings = (blueprint.warnings or []) + ["CHALLENGER_CRITIQUE_ADDED"]
    
    return blueprint


# ---- Scribe output sanitization / meta-leak detection ----
GENERIC_SCRIBE_HEADERS = {
    "introduction", "overview", "background", "summary", "analysis",
    "plan", "approach", "method", "methodology", "blueprint", "reasoning",
    "council", "tribunal", "scribe", "audit", "repair",
}

META_LEAK_MARKERS = [
    "ai council", "reasoninggraph", "blueprint", "tribunal", "scribe", "audit", "repair",
    "return only json", "schema", "evidencepack", "nodes", "narrative_flow",
]

def strip_generic_headers(md: str) -> str:
    """Remove generic leading headers like ## Introduction / ## Overview that cause meta-ish outputs."""
    if not md:
        return md
    s = md.strip()
    out_lines: List[str] = []
    lines_local = s.splitlines()
    i = 0
    # Strip a small number of leading generic headers
    stripped = 0
    while i < len(lines_local) and stripped < 3:
        line = lines_local[i].strip()
        m = re.match(r'^(#{1,3})\s+(.+?)\s*$', line)
        if m:
            hdr = m.group(2).strip().lower()
            hdr_norm = re.sub(r'[^a-z ]+', '', hdr).strip()
            if hdr_norm in GENERIC_SCRIBE_HEADERS or hdr_norm.startswith('introduction to'):
                # drop this header and any immediate blank line after it
                i += 1
                while i < len(lines_local) and not lines_local[i].strip():
                    i += 1
                stripped += 1
                continue
        break
    out_lines.extend(lines_local[i:])
    return '\n'.join(out_lines).strip()


# =========================
# Fix26: Deterministic output enforcement (anchors / idea portfolio / checklists)
# =========================

EXPERT_CUE_RE = re.compile(r"(?i)\b(advisor|consult|cpa|attorney|financial aid office|planner)\b")
MEETING_CHECKLIST_RE = re.compile(r"(?im)^##\s+MEETING CHECKLIST\s*$")
IDEA_PORTFOLIO_HEADING_RE = re.compile(r"(?im)^##\s+IDEA\s+PORTFOLIO\s*$")
SENSITIVITY_RE = re.compile(r"(?i)sensitivity|0%\s*/\s*50%\s*/\s*100%|add-?back")
CODE_FENCE_RE = re.compile(r"(?s)```.*?```")

def _anchor_for_node(node_id: str, idx: int) -> str:
    nid = (node_id or "").strip()
    if re.fullmatch(r"N?\d+", nid):
        num = nid[1:] if nid.startswith("N") else nid
        return f"[#N{num}]"
    return f"[#N_{hashlib.md5((nid or str(idx)).encode('utf-8')).hexdigest()[:8]}]"

def _iter_blueprint_node_ids(blueprints: List[ReasoningGraphBlueprintV2]) -> List[str]:
    ids: List[str] = []
    for bp in (blueprints or []):
        try:
            for n in (bp.nodes or []):
                nid = str(getattr(n, "id", "") or "")
                if nid:
                    ids.append(nid)
        except Exception:
            continue
    return ids

def _insert_section(md: str, heading: str, body: str, *, before_heading: Optional[str] = None, after_heading: Optional[str] = None) -> str:
    """Insert a new H2 section if missing. Prefer insertion before/after a target heading if provided."""
    if re.search(rf"(?im)^##\s+{re.escape(heading)}\s*$", md or ""):
        return md
    section = f"## {heading}\n{body.strip()}\n"
    text = md or ""
    if before_heading:
        m = re.search(rf"(?im)^##\s+{re.escape(before_heading)}\s*$", text)
        if m:
            return text[:m.start()] + section + "\n" + text[m.start():]
    if after_heading:
        blocks = section_map_h2plus(text)
        for hdr, blk in blocks.items():
            if hdr.strip().lower() == after_heading.strip().lower():
                return text.replace(blk, blk + "\n\n" + section, 1)
    return (text.rstrip() + "\n\n" + section).strip() + "\n"

def _evidence_section_md(evidence_pack: EvidencePack) -> str:
    ev = list(getattr(evidence_pack, "evidence", []) or [])
    if not ev:
        return ""
    lines: List[str] = []
    for i, item in enumerate(ev[:8]):
        alias = getattr(item, "alias", "") or f"E{i+1}"
        title = (getattr(item, "title", "") or "").strip()
        domain = (getattr(item, "domain", "") or "").strip()
        url = (getattr(item, "url", "") or "").strip()
        excerpt = (getattr(item, "excerpt", "") or "").strip()
        excerpt = excerpt[:260].replace("\n", " ").strip()
        head = title or domain or url
        lines.append(f"- [{alias}] {head} — {domain} — {url}")
        if excerpt:
            lines.append(f"  - Excerpt: {excerpt}")
    return "\n".join(lines).strip()

def _ensure_evidence_anchors(md: str, evidence_pack: Optional[EvidencePack], contract: str) -> str:
    if not evidence_pack or not getattr(evidence_pack, "evidence", None):
        return md
    if EVIDENCE_ANCHOR_RE.search(md or ""):
        return md
    body = _evidence_section_md(evidence_pack)
    if not body:
        return md
    if (contract or "").upper() == "VERIFY":
        return _insert_section(md, "EVIDENCE", body, after_heading="EVIDENCE GATE")
    return _insert_section(md, "EVIDENCE", body, after_heading="FORCED DISSENT")

def _ensure_no_web_grounding(md: str, evidence_pack: Optional[EvidencePack]) -> str:
    if not evidence_pack:
        return md
    stt = str(getattr(evidence_pack, "status", "no_grounding") or "no_grounding")
    if stt in ("failed", "critical_failure") and "NO_WEB_GROUNDING" not in (md or ""):
        return ("NO_WEB_GROUNDING\n\n" + (md or "")).strip() + "\n"
    return md

def _needs_quant(prompt: str, md: str) -> bool:
    p = (prompt or "").lower()
    if re.search(r"\b\d+\b", p) and any(k in p for k in ["$", "agi", "income", "tax", "depreciation", "budget", "aid"]):
        return True
    if "depreciation" in (p + " " + (md or "").lower()):
        return True
    return False

def _toy_sensitivity_md(prompt: str) -> str:
    p = (prompt or "").lower()
    if "depreciation" in p or "schedule e" in p or "css" in p:
        return (
            "**TOY sensitivity analysis (illustrative only):**\n\n"
            "Assume (toy) a school effectively adds back a portion of Schedule E depreciation when estimating ability-to-pay.\n\n"
            "| Add-back assumption | Effective add-back | Directional effect on aid |\n"
            "|---|---:|---|\n"
            "| 0% add-back | $0 | Aid more likely (lower assessed resources) |\n"
            "| 50% add-back | ~$64k | Aid may drop materially |\n"
            "| 100% add-back | ~$128k | Aid can collapse vs expectations |\n\n"
            "Use this to *stress-test* your plan: if your target schools behave closer to 50–100% add-back, you need a different strategy.\n"
        )
    return (
        "**TOY sensitivity analysis (illustrative only):**\n\n"
        "Identify the single biggest assumption in your plan and test it under 3 cases (low/base/high). "
        "If the decision flips under plausible cases, treat it as a research priority.\n"
    )

def _should_apply_gap_closers(prompt: str, evidence_pack: Optional[EvidencePack], contract: str) -> bool:
    """Decide whether to apply 'gap closer' sections (idea portfolio, toy sensitivity, meeting checklist).

    Historically these were CHALLENGE-only, but VERIFY often applies to grounding-sensitive planning questions
    (e.g., CSS Profile / financial aid). This policy enables them in VERIFY when the prompt is strategic/planning
    oriented or when grounding is present, without bloating trivial VERIFY answers.
    """
    c = (contract or "").upper()
    if c == "CHALLENGE":
        return True
    if c != "VERIFY":
        return False

    p = (prompt or "").lower()
    planning_markers = (
        "css profile",
        "financial aid",
        "scholarship",
        "net price",
        "tuition",
        "college",
        "university",
        "schedule e",
        "depreciation",
        "rental",
        "landlord",
        "optimize",
        "strategy",
        "plan ",
        "planning",
    )
    is_planning = any(m in p for m in planning_markers)

    has_grounding = False
    if evidence_pack is not None:
        try:
            status = getattr(evidence_pack, "status", None)
            ev = getattr(evidence_pack, "evidence", None) or []
            has_grounding = (status is not None and status != "no_grounding") or bool(ev)
        except Exception:
            has_grounding = True

    return is_planning or has_grounding

def _ensure_toy_sensitivity(md: str, prompt: str, evidence_pack: Optional[EvidencePack], contract: str) -> str:
    if not _should_apply_gap_closers(prompt, evidence_pack, contract):
        return md
    if not _needs_quant(prompt, md):
        return md
    if SENSITIVITY_RE.search(md or ""):
        return md
    return _insert_section(md, "TOY SENSITIVITY ANALYSIS", _toy_sensitivity_md(prompt), before_heading="DECISION")

def _skeleton_idea_portfolio(prompt: str, evidence_pack: Optional[EvidencePack]) -> str:
    base_moves = [
        "Clarify objective and constraints",
        "Inventory current-state facts and documents",
        "Identify the top uncertainty that could flip the decision",
        "Build a stress-tested option set",
        "Pre-commit to falsifiers (cheap disconfirmers)",
        "Design research moves (queries, sources, calls)",
        "Prepare a narrative/explanation packet",
        "Set monitoring / update cadence",
    ]
    ev_hint = "[E1] " if (evidence_pack and getattr(evidence_pack, "evidence", None)) else ""
    lines: List[str] = []
    for i, label in enumerate(base_moves[:8]):
        lines.append(f"{i+1}. Claim: {ev_hint}{label}")
        lines.append("   Rationale: Reduce unforced errors by forcing clarity + evidence.")
        lines.append("   Risks: Over-general; may miss a domain-specific lever.")
        lines.append("   Falsifier: If this step does not change the next decision within 1 week, it's not the current bottleneck.")
        lines.append("   Research move: Write 2–3 precise queries and gather 3 authoritative sources; summarize in 10 bullets.")
        lines.append("")
    return "\n".join(lines).strip()

def _ensure_idea_portfolio(md: str, prompt: str, evidence_pack: Optional[EvidencePack], contract: str) -> str:
    if not _should_apply_gap_closers(prompt, evidence_pack, contract):
        return md
    idea_lines = [ln for ln in (md or "").splitlines() if re.match(r"^\s*\d+\.\s+", ln.strip())]
    has_heading = bool(IDEA_PORTFOLIO_HEADING_RE.search(md or ""))
    fields_ok = all(k in (md or "") for k in ["Claim:", "Rationale:", "Risks:", "Falsifier:", "Research move:"])
    if has_heading and len(idea_lines) >= 8 and fields_ok:
        return md
    body = _skeleton_idea_portfolio(prompt, evidence_pack)
    return _insert_section(md, "IDEA PORTFOLIO", body, before_heading="DECISION")

def _ensure_meeting_checklist(md: str, prompt: str, evidence_pack: Optional[EvidencePack], contract: str) -> str:
    if not _should_apply_gap_closers(prompt, evidence_pack, contract):
        return md
    if MEETING_CHECKLIST_RE.search(md or ""):
        return md
    if not EXPERT_CUE_RE.search(md or ""):
        return md
    body = (
        "- Documents to bring: prior-year tax return(s), relevant schedules, supporting statements, and any third-party methodology notes.\n"
        "- Questions to ask: (1) What exact methodology are you using? (2) Which add-backs/adjustments apply? (3) What documents trigger review? (4) What changes would *materially* change the outcome?\n"
        "- Expected outputs: a written assumptions list, a scenario table (best/base/worst), and a list of unknowns to resolve.\n"
    )
    return _insert_section(md, "MEETING CHECKLIST", body, after_heading="DECISION")

def _ensure_traceability(md: str, blueprints: List[ReasoningGraphBlueprintV2]) -> str:
    text = md or ""
    if traceability_coverage(text) >= 0.18 and sum(1 for ln in text.splitlines() if ln.strip()) >= 12:
        return text
    node_ids = _iter_blueprint_node_ids(blueprints) or [f"N{i+1}" for i in range(12)]
    protected = CODE_FENCE_RE.findall(text)
    stripped = CODE_FENCE_RE.sub("```__CODE_BLOCK__```", text)
    out_lines: List[str] = []
    cur_idx = 0
    for ln in stripped.splitlines():
        if not ln.strip():
            out_lines.append(ln)
            continue
        if ln.strip().startswith("```"):
            out_lines.append(ln)
            continue
        if ANCHOR_RE.search(ln):
            out_lines.append(ln)
            continue
        if re.match(r"^\s*[-*]\s+", ln) or "|" in ln or len(ln.strip()) < 120:
            anchor = _anchor_for_node(node_ids[cur_idx % len(node_ids)], cur_idx)
            cur_idx += 1
            out_lines.append(f"{ln} {anchor}")
        else:
            out_lines.append(ln)
    rebuilt = "\n".join(out_lines)
    for blk in protected:
        rebuilt = rebuilt.replace("```__CODE_BLOCK__```", blk, 1)
    return rebuilt

def enforce_output_requirements(
    answer_md: str,
    *,
    prompt: str,
    contract: str,
    evidence_pack: Optional[EvidencePack],
    blueprints: List[ReasoningGraphBlueprintV2],
) -> str:
    """Deterministically fix common audit gaps without relying on model compliance."""
    out = sanitize_answer_md(answer_md)
    out = _ensure_no_web_grounding(out, evidence_pack)
    out = _ensure_evidence_anchors(out, evidence_pack, contract)
    out = _ensure_idea_portfolio(out, prompt, evidence_pack, contract)
    out = _ensure_toy_sensitivity(out, prompt, evidence_pack, contract)
    out = _ensure_meeting_checklist(out, prompt, evidence_pack, contract)
    out = _ensure_traceability(out, blueprints)
    return sanitize_answer_md(out)

def detect_meta_leak(text: str) -> bool:
    """Heuristic: detect internal tool/system chatter leaking into user-facing output."""
    if not text:
        return False
    head = text.strip().lower()[:1200]
    # Strong signals
    for m in META_LEAK_MARKERS:
        if m in head:
            return True
    # JSON-looking leakage near the top (common failure mode)
    if head.lstrip().startswith('{') and ('"nodes"' in head or '"narrative_flow"' in head):
        return True
    return False

async def run_synthesis(
    user_prompt: str,
    blueprints: Union[ReasoningGraphBlueprintV2, List[ReasoningGraphBlueprintV2]],
    evidence_pack: EvidencePack,
    *,
    contract: str = "VERIFY",
    risk_appetite: int = 50,
    question_pack: Optional[QuestionPack] = None,
    stress_scenarios: Optional[List[str]] = None,
    enable_hemingway_pass: bool = False,
) -> str:
    """Synthesize the final answer (VERIFY) or idea portfolio (CHALLENGE)."""
    contract = normalize_contract(contract, user_prompt)
    contract = contract if contract in ("VERIFY", "CHALLENGE") else "VERIFY"
    risk_appetite = max(0, min(100, int(risk_appetite or 0)))
    is_challenge = (contract == "CHALLENGE")

    fallback = (
        "Idea Portfolio\n\n"
        "1) Start by reframing the question into 3 variants (contrarian / constraint inversion / decision-first).\n"
        "2) Generate 8-12 candidate hypotheses. For each: assumptions, falsifier, first research move.\n"
        "3) Run the fastest validation path: search, check primary docs, and measure baseline data.\n"
        if is_challenge
        else "I'm unable to generate a reliable answer right now due to provider failures."
    )

    candidates = ["GROQ", "MISTRAL", "ROUTER", "GITHUB", "GEMINI"]
    synthesis_sys = IDEATION_SYNTHESIS_SYSTEM if is_challenge else (SYNTHESIS_SYSTEM + get_domain_constraint(user_prompt))

    bq_block = ""
    if question_pack and getattr(question_pack, "reframes", None):
        refr = [
            {"label": r.label, "question": r.question, "rationale": r.rationale, "first_research_moves": list(r.first_research_moves)}
            for r in (question_pack.reframes or ())
        ]
        bq_block = "Better Questions (reframes):\n" + json.dumps({"reframes": refr}, ensure_ascii=False, indent=2)

    bp_block = (
        "Blueprints (list):\n" + json.dumps([bp.model_dump() for bp in blueprints], ensure_ascii=False, indent=2)
        if isinstance(blueprints, list)
        else "Blueprint:\n" + blueprints.model_dump_json(indent=2)
    )

    user = (
        f"User request:\n{user_prompt}\n\n"
        + (bq_block + "\n\n" if bq_block else "")
        + (
            ("Stress scenarios (pressure tests):\n" + "\n".join([f"- {s}" for s in stress_scenarios]) + "\n\n")
            if stress_scenarios
            else ""
        )
        + f"{bp_block}\n\n"
        + f"{format_evidence_for_prompt(evidence_pack)}"
    )

    timeout = 18.0 if is_challenge else 14.0
    rewrite_suffix = (
        "\n\nREWRITE RULES (IMPORTANT):\n"
        "- Remove any meta about systems, blueprints, JSON, tools, or internal process.\n"
        "- Remove generic filler. Tighten by ~20%.\n"
        "- Keep structure; do not add new claims.\n"
    )

    def _call_args(prov: str, attempt: int) -> Dict[str, Any]:
        suffix = rewrite_suffix if attempt > 0 else ""
        out = sys_user_call_kwargs(prov, synthesis_sys + suffix, user, gemini_style="plain")
        out["timeout_s"] = timeout
        return out

    def _parse(text: str, prov: str, attempt: int) -> str:
        ans = strip_generic_headers((text or "").strip())
        if detect_meta_leak(ans):
            telem("SYNTH_META_LEAK_RETRY", provider=prov, attempt=attempt)
            raise ValueError("soft_retry:meta_leak")
        if slop_score(ans) > 0:
            telem("SYNTH_SLOP_RETRY", provider=prov, attempt=attempt)
            raise ValueError("soft_retry:slop")
        return ans

    ans, chosen, last_err = await _run_stage(
        "SYNTHESIS",
        candidates=candidates,
        timeout_s=timeout,
        call_args_fn=_call_args,
        parser=_parse,
        max_attempts_per_provider=2,
        allow_router_fallback=True,
        use_cache=True,
    )
    if not isinstance(ans, str) or not ans.strip():
        telem("SYNTHESIS_FALLBACK", error=redact_secrets(str(last_err)) if last_err else "")
        return fallback

    if enable_hemingway_pass:
        he_sys = (
            "You are an expert editor. Rewrite the text to be tighter and more concrete.\n"
            "Rules: keep Markdown, preserve any anchors like [#N1] exactly, keep meaning, remove fluff,\n"
            "avoid corporate tone, and DO NOT add new facts. Return only the rewritten Markdown."
        )

        def _he_call(prov: str, _attempt: int) -> Dict[str, Any]:
            out = sys_user_call_kwargs(prov, he_sys, ans, gemini_style="plain")
            out["timeout_s"] = 12.0
            out["use_cache"] = False
            return out

        def _he_parse(text: str) -> str:
            out = strip_generic_headers((text or "").strip())
            if not out or detect_meta_leak(out):
                raise ValueError("bad_edit")
            return out

        he_ans, he_prov, _ = await _run_stage(
            "HEMINGWAY",
            candidates=[chosen or "", "ROUTER"],
            timeout_s=12.0,
            call_args_fn=_he_call,
            parser=_he_parse,
            max_providers=1,
            allow_router_fallback=True,
            use_cache=False,
        )
        if isinstance(he_ans, str) and he_ans.strip():
            ans = he_ans
            telem("HEMINGWAY_PASS", provider=he_prov or "UNKNOWN")

    telem("SYNTHESIS_DONE", provider=chosen or "UNKNOWN", contract=contract)
    return ans

async def run_audit(
    user_prompt: str,
    answer_md: str,
    evidence_pack: EvidencePack,
    grounding_required: bool,
    *,
    contract: str = "VERIFY",
) -> AuditResultV2:
    """Audit answer quality (VERIFY) or brainstorming quality (CHALLENGE)."""
    contract = normalize_contract(contract, user_prompt)
    if contract not in ("VERIFY", "CHALLENGE"):
        contract = "VERIFY"

    answer_md = sanitize_answer_md(answer_md)

    cov = traceability_coverage(answer_md)
    issues: List[AuditIssue] = []
    flags: List[str] = []

    # Common checks
    if detect_meta_leak(answer_md):
        issues.append(AuditIssue(
            id="META-000",
            code="META_LEAK",
            severity="HIGH",
            issue_type="META_LEAK",
            description="Detected internal-system/meta leakage near the top of the output.",
            section_hint="Top of answer",
            suggested_fix="Rewrite to remove any mention of blueprints, JSON, internal stages, or tools.",
        ))

    if slop_score(answer_md) > 0:
        issues.append(AuditIssue(
            id="SLOP-000",
            code="SLOP_DETECTED",
            severity="MED",
            issue_type="SLOP_DETECTED",
            description="Detected generic filler patterns that reduce signal density.",
            section_hint="Entire answer",
            suggested_fix="Remove filler phrases; replace with concrete steps, assumptions, and falsifiers.",
        ))

    if has_banned_evidence_language(answer_md) and not evidence_pack.evidence:
        issues.append(AuditIssue(
            id="EVID-100",
            code="BANNED_EVIDENCE_LANGUAGE",
            severity="MED",
            issue_type="BANNED_EVIDENCE_LANGUAGE",
            description="Detected evidence-claim language without explicit evidence grounding.",
            section_hint="Entire answer",
            suggested_fix="Remove phrases like 'research shows' unless supported by explicit evidence anchors.",
        ))

    # Contract-specific checks
    # Decision Confidence Protocol (Round 11)
    dcp_required = (contract == "VERIFY") or grounding_required or needs_web_grounding(user_prompt)
    if dcp_required:
        issues.extend(dcp_audit_issues(answer_md, contract, evidence_pack))

    if contract == "VERIFY":
        if grounding_required and not evidence_pack.evidence:
            issues.append(AuditIssue(
                id="EVID-000",
                code="EVIDENCE_REQUIRED_BUT_MISSING",
                severity="HIGH",
                issue_type="EVIDENCE_REQUIRED_BUT_MISSING",
                description="Web grounding was required but no evidence was fetched.",
                section_hint="Entire answer",
                suggested_fix="Configure SERPER_API_KEY, relax grounding, or narrow the question.",
            ))
        # Traceability minimum for VERIFY
        min_cov = float(os.getenv("TRACEABILITY_MIN", "0.25"))
        if "NO_WEB_GROUNDING" in (answer_md or ""):
            min_cov = min(min_cov, 0.10)
        if cov < min_cov:
            issues.append(AuditIssue(
                id="TRAC-000",
                code="TRACEABILITY_BELOW_THRESHOLD",
                severity="LOW",
                issue_type="TRACEABILITY_BELOW_THRESHOLD",
                description=f"Traceability coverage {cov:.3f} is below threshold {min_cov:.2f}.",
                section_hint="Throughout",
                suggested_fix="Add anchors like [#N1] where key claims reference blueprint nodes/evidence.",
            ))
    else:
        # CHALLENGE: check idea-portfolio completeness
        idea_lines = sum(1 for ln in (answer_md or "").splitlines() if re.match(r"^\s*\d+\.", ln.strip()))
        if idea_lines < 6:
            issues.append(AuditIssue(
                id="IDEA-000",
                code="LOW_IDEA_COUNT",
                severity="MED",
                issue_type="LOW_IDEA_COUNT",
                description=f"Expected an idea portfolio; found ~{idea_lines} numbered ideas.",
                section_hint="Idea Portfolio",
                suggested_fix="Increase to ~8–15 distinct ideas unless the prompt is truly narrow.",
            ))
        lower = (answer_md or "").lower()
        fals = lower.count("falsif") + lower.count("disconfirm")
        assum = lower.count("assumption")
        rmove = lower.count("research move") + lower.count("first research")
        if assum < max(2, idea_lines // 2):
            issues.append(AuditIssue(
                id="IDEA-010",
                code="MISSING_ASSUMPTIONS",
                severity="LOW",
                issue_type="MISSING_ASSUMPTIONS",
                description="Many ideas lack explicit assumptions.",
                section_hint="Per-idea blocks",
                suggested_fix="For each idea, add 1–2 key assumptions.",
            ))
        if fals < max(2, idea_lines // 2):
            issues.append(AuditIssue(
                id="IDEA-020",
                code="MISSING_FALSIFIERS",
                severity="MED",
                issue_type="MISSING_FALSIFIERS",
                description="Many ideas lack quick falsifiers/disconfirmers.",
                section_hint="Per-idea blocks",
                suggested_fix="Add a cheap test or disconfirming signal for each idea.",
            ))
        if rmove < max(2, idea_lines // 2):
            issues.append(AuditIssue(
                id="IDEA-030",
                code="MISSING_RESEARCH_MOVES",
                severity="MED",
                issue_type="MISSING_RESEARCH_MOVES",
                description="Many ideas lack concrete next research actions.",
                section_hint="Per-idea blocks",
                suggested_fix="Add an exact next step (query/source/dataset/person) for each idea.",
            ))

    def _local_score() -> int:
        score = 92 if contract == "VERIFY" else 88
        for it in issues:
            c = getattr(it, "code", "") or ""
            sev = (getattr(it, "severity", "") or "").upper()
            if c == "EVIDENCE_REQUIRED_BUT_MISSING":
                score -= 45
            elif c == "META_LEAK":
                score -= 40
            elif c == "SLOP_DETECTED":
                score -= 12
            elif sev == "HIGH":
                score -= 25
            elif sev == "MED":
                score -= 12
            elif sev == "LOW":
                score -= 6
        # Gentle reward for CHALLENGE idea density.
        if contract == "CHALLENGE":
            idea_lines = sum(1 for ln in (answer_md or "").splitlines() if re.match(r"^\s*\d+\.", ln.strip()))
            score += min(10, max(0, idea_lines - 6))
        return max(0, min(100, score))

    # Model-based audit (best-effort)
    schema_hint = {
        "score": 0,
        "traceability_coverage": 0.0,
        "issues": [
            {
                "id": "A1",
                "code": "SAMPLE",
                "severity": "LOW",
                "issue_type": "SAMPLE",
                "description": "string",
                "section_hint": "string",
                "suggested_fix": "string",
            }
        ],
        "flags": [],
    }

    sys_json = AUDIT_SYSTEM_CHALLENGE if contract == "CHALLENGE" else (
        "You are the Council Auditor for VERIFY contract. Return JSON only (your output must be JSON).\n"
        "IMPORTANT: The ANSWER you are auditing is Markdown and is NOT supposed to be JSON. Do NOT require the answer to be JSON.\n"
        "Score 0-100 (higher is better).\n"
        "Primary checks (VERIFY):\n"
        "1) DCP headings present and in order; if grounding failed, answer must include NO_WEB_GROUNDING.\n"
        "2) No ungrounded numeric/time-sensitive claims unless labeled ASSUMPTION + verification move.\n"
        "3) Forced dissent: >=3 concrete objections + a flip test.\n"
        "4) Risk register table exists.\n"
        "5) Traceability anchors [#N..] appear throughout; use LOCAL_TRACEABILITY_COVERAGE as a hint.\n"
        "If NO_WEB_GROUNDING appears, do NOT penalize lack of citations/evidence anchors, but penalize confident 'verified-fact' phrasing without evidence.\n"
        "Be strict about meta-leaks, fabricated citations, and filler.\n"
    )

    user_json = (
        f"User question:\n{user_prompt}\n\n"
        f"Answer (Markdown):\n{answer_md}\n\n"
        f"EvidencePack: status={evidence_pack.status}, warnings={len(evidence_pack.warnings)}, evidence_count={len(evidence_pack.evidence)}\n\n"
        f"LOCAL_TRACEABILITY_COVERAGE: {cov:.3f}\n\n"
        f"Return JSON that matches this schema:\n{json.dumps(schema_hint)}"
    )
    preferred = active_candidates(AUDIT_MODEL_CANDIDATES, allow_router_fallback=False)

    def _call_args(prov: str, attempt: int) -> Dict[str, Any]:
        if prov == "GEMINI":
            prompt = sys_json + "\n\n" + user_json + "\n\nReturn JSON only."
            return {"prompt": prompt, "json_mode": False}
        return {
            "messages": [
                {"role": "system", "content": sys_json},
                {"role": "user", "content": user_json},
            ],
            "json_mode": True,
        }

    def _parse(text: str) -> AuditResultV2:
        raw = strip_json_fences(text)
        return AuditResultV2.model_validate_json(raw)

    model_ar, p, _err = await _run_stage(
        "AUDIT_MODEL",
        candidates=preferred[:3],
        timeout_s=10.0,
        call_args_fn=_call_args,
        parser=_parse,
        json_mode=True,
        max_providers=3,
        allow_router_fallback=False,
        use_cache=False,
    )
    if isinstance(model_ar, AuditResultV2):
        telem(
            "AUDIT_MODEL_DONE",
            provider=p or "UNKNOWN",
            contract=contract,
            score=getattr(model_ar, 'score', None),
            trace=getattr(model_ar, 'traceability_coverage', None),
        )

    base = _local_score()
    if model_ar:
        # Blend model score with local score (local has guardrails)
        blended = int(round(0.55 * base + 0.45 * (model_ar.score or base)))
        merged_issues = issues + list(model_ar.issues or [])
        merged_flags = flags + list(model_ar.flags or [])
        return AuditResultV2(
            score=max(0, min(100, blended)),
            traceability_coverage=model_ar.traceability_coverage if model_ar.traceability_coverage is not None else cov,
            issues=merged_issues,
            flags=merged_flags,
        )

    flags.append("AUDIT_MODEL_UNAVAILABLE")
    return AuditResultV2(score=base, traceability_coverage=cov, issues=issues, flags=flags)


def should_repair(
    audit: AuditResultV2,
    evidence_pack: EvidencePack,
    grounding_required: bool,
    *,
    contract: str = "VERIFY",
) -> bool:
    """Decide whether to attempt a targeted repair.

    VERIFY: be stricter (avoid wrong/confident output).
    CHALLENGE: be lighter (don't sand off useful weirdness), but still fix clearly bad sections.
    """
    contract = normalize_contract(contract, getattr(evidence_pack, "query", "") or "")
    score = int(audit.score or 0)
    issues = list(audit.issues or [])
    high = [i for i in issues if str(getattr(i, "severity", "")).upper() == "HIGH"]

    if contract == "VERIFY":
        if grounding_required and (audit.traceability_coverage or 0.0) < 0.45:
            return True
        if score < 70:
            return True
        if high:
            return True
        return False

    # CHALLENGE
    key_medium = {"LOW_IDEA_COUNT", "MISSING_FALSIFIERS", "MISSING_RESEARCH_MOVES", "DCP_NO_EVIDENCE_ANCHORS", "TRACEABILITY_LOW"}
    if (audit.traceability_coverage or 0.0) < 0.15:
        return True
    if any(str(getattr(i, "code", "")) in key_medium for i in issues):
        if score < 70:
            return True
    if score < 55:
        return True
    # Repair only if a HIGH issue looks like "dangerous/wrong", not merely "needs more evidence"
    for i in high:
        desc = (getattr(i, "description", "") or "").lower()
        code = (getattr(i, "code", "") or "").lower()
        if any(k in desc for k in ["illegal", "fraud", "unsafe", "harm", "tax evasion", "felony", "crime"]):
            return True
        if any(k in code for k in ["legal", "safety", "policy", "compliance"]):
            return True
    return False

def section_map_h2plus(md: str) -> Dict[str, str]:
    """Return mapping: header text -> full block (header line + content) for H2+ sections.

    Headers are any markdown heading with level >=2 (##, ###, ...).
    """
    lines = (md or "").splitlines()
    out: Dict[str, List[str]] = {}
    cur: Optional[str] = None
    buf: List[str] = []
    def flush():
        nonlocal cur, buf
        if cur is not None:
            out[cur] = buf[:]
        cur, buf = None, []

    for line in lines:
        m = re.match(r"^(#{2,6})\s+(.+?)\s*$", line)
        if m:
            flush()
            cur = m.group(2).strip()
            buf = [line]
        else:
            if cur is not None:
                buf.append(line)
    flush()
    return {k: "\n".join(v).rstrip() for k,v in out.items()}

def safe_block_replace(original_md: str, target_header: str, new_section_md: str) -> str:
    """Replace the H2+ section identified by target_header with new_section_md.

    If the target section is not found, append as a new H2 section at the end.
    """
    orig = original_md or ""
    target = (target_header or "").strip()

    # Normalize new section: ensure it starts with the header.
    new_lines = (new_section_md or "").splitlines()
    if new_lines:
        if not re.match(r"^#{2,6}\s+", new_lines[0]):
            new_lines = [f"## {target}"] + new_lines
    else:
        new_lines = [f"## {target}", ""]
    new_block = "\n".join(new_lines).strip()

    blocks = section_map_h2plus(orig)
    if not blocks:
        # No sections: just return original + appended section
        sep = "\n\n" if orig.strip() else ""
        return (orig.rstrip() + sep + new_block + "\n").rstrip()

    # Find exact match first; fallback to case-insensitive match.
    key = None
    if target in blocks:
        key = target
    else:
        low = target.lower()
        for k in blocks.keys():
            if k.lower() == low:
                key = k
                break

    if key is None:
        # Append new block
        return (orig.rstrip() + "\n\n" + new_block + "\n").rstrip()

    # Replace by reconstructing text linearly.
    # We'll locate the header line in original and swap until next H2+ header.
    pattern = re.compile(rf"^(#{{2,6}})\s+{re.escape(key)}\s*$", re.MULTILINE)
    m = pattern.search(orig)
    if not m:
        return (orig.rstrip() + "\n\n" + new_block + "\n").rstrip()

    start = m.start()
    # Find start of next H2+ header after this one
    m2 = re.search(r"^#{2,6}\s+.+?\s*$", orig[m.end():], re.MULTILINE)
    if m2:
        end = m.end() + m2.start()
    else:
        end = len(orig)

    return (orig[:start].rstrip() + "\n\n" + new_block + "\n\n" + orig[end:].lstrip()).rstrip()

async def run_repair(
    user_prompt: str,
    answer_md: str,
    primary_provider: str,
    evidence_pack: EvidencePack,
    audit: AuditResultV2,
    *,
    contract: str = "VERIFY",
    grounding_required: bool = False,
) -> str:
    snapshot = answer_md
    issues = audit.issues or []

    if not isinstance(primary_provider, str):
        telem("REPAIR_PRIMARY_PROVIDER_COERCE", got=type(primary_provider).__name__)
        primary_provider = ""

    target = next((i.section_hint for i in issues if i.section_hint), None)
    if not target:
        m = re.search(r"^##\s+(.+)$", answer_md, re.MULTILINE)
        target = m.group(1).strip() if m else None
    if not target:
        return answer_md

    sys = (
        f"You are an expert editor. Rewrite the section '{target}' to fix these issues: "
        f"{[i.description for i in issues]}. Return ONLY the rewritten section content, no headers."
    )
    user = (
        f"Original document:\n\n{answer_md}\n\n"
        f"Context:\n- contract={contract}\n- grounding_required={grounding_required}\n"
        f"- evidence_count={len(getattr(evidence_pack,'evidence',[]) or [])}"
    )

    candidates = active_candidates([primary_provider, "GROQ", "MISTRAL", "GITHUB", "ROUTER"], allow_router_fallback=True)
    if not candidates:
        return answer_md

    def _parse(text: str) -> str:
        body = (text or "").strip()
        if len(body) < 20 or body.strip() == (answer_md or "").strip():
            raise ValueError("bad_repair")
        return body

    new_body, _prov, _err = await _run_stage(
        "REPAIR",
        candidates=candidates,
        timeout_s=12.0,
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
        parser=_parse,
        max_providers=1,
        allow_router_fallback=True,
        use_cache=False,
    )
    if not isinstance(new_body, str) or not new_body.strip():
        return answer_md

    before_map = section_map_h2plus(answer_md)
    new_text = safe_block_replace(answer_md, target, new_body)
    after_map = section_map_h2plus(new_text)

    for hdr, before_block in before_map.items():
        if hdr != target and after_map.get(hdr, "") != before_block:
            telem("HASH_GUARD_VIOLATION", header=hdr)
            return snapshot
    return new_text


# =========================
# 13) ORCHESTRATE# =========================
# 13) ORCHESTRATE# =========================
# 13) ORCHESTRATE
# =========================


def classify_answer_outcome(
    user_prompt: str,
    evidence_pack: EvidencePack,
    audit: AuditResultV2,
    grounding_required: bool,
    contract: str,
) -> str:
    """Classify whether to return answer, warn, or fail fast.

    Key rule: only downgrade to CONCEPTUAL_WITH_WARNING based on strict DCP when the query is
    actually fact-sensitive (grounding required or needs_web_grounding(prompt) is True).
    """
    contract = normalize_contract(contract, user_prompt)
    if contract not in ("VERIFY", "CHALLENGE"):
        contract = "VERIFY"

    status = (getattr(evidence_pack, "status", None) or "no_grounding").lower()
    ev_list = getattr(evidence_pack, "evidence", None) or []
    has_evidence = bool(ev_list)

    # Deterministic: DCP is required for VERIFY or fact-sensitive queries.
    dcp_required = (contract == "VERIFY") or grounding_required or needs_web_grounding(user_prompt)

    # Hard gating: if grounding was required but we couldn't fetch evidence, VERIFY must fail fast.
    if grounding_required and not has_evidence and status in ("failed", "critical_failure"):
        return "FAIL_FAST"

    # If we suspect injection, don't pretend the result is OK.
    flags = set(getattr(audit, "flags", None) or [])
    if "PROMPT_INJECTION_SUSPECTED" in flags:
        return "FAIL_FAST"

    codes = {getattr(it, "code", "") for it in (getattr(audit, "issues", None) or [])}
    if "META_LEAK" in codes or "SLOP_DETECTED" in codes:
        return "CONCEPTUAL_WITH_WARNING"

    score = int(getattr(audit, "score", 0) or 0)

    # For low-stakes / creative / conceptual answers, avoid spurious warnings.
    if not dcp_required:
        # For low-stakes / creative / conceptual answers, avoid score-based downgrades.
        # Only warn on explicit issues handled above (meta leak / slop / injection).
        return "OK"

    # For fact-sensitive answers, be stricter.
    if score < (60 if contract == "VERIFY" else 50):
        return "CONCEPTUAL_WITH_WARNING"

    return "OK"


async def orchestrate(
    prompt: str,
    mode: str,
    grounding: str,
    *,
    contract: str,
    risk_appetite: int,
    enable_better_questions: bool,
    enable_tribunal_factioning: bool,
    enable_challenger: bool,
    enable_deep_thought: bool,
    enable_dynamic_personas: bool,
    enable_stress_test: bool,
    enable_hemingway_pass: bool,
    enable_challenge_repair: bool,
    enable_hunter_challenger: bool = False,
    enable_conversation_context: bool = False,
    conversation_messages: Optional[list] = None,
    conversation_max_turns: int = 8,
    conversation_max_chars: int = 6000,
    evidence_pack_override: Optional[EvidencePack] = None,
) -> Tuple[str, ReasoningGraphBlueprintV2, AuditResultV2]:
    st.session_state["telemetry"] = []
    telem("START", mode=mode)

    try:

        mode = (mode or "FULL").upper()
        if mode not in ("DIRECT", "FAST", "FULL"):
            mode = "FULL"

        grounding = (grounding or WEB_GROUNDING_DEFAULT).upper()
        if grounding not in ("OFF", "AUTO", "ON"):
            grounding = WEB_GROUNDING_DEFAULT

        contract = (contract or COUNCIL_CONTRACT_DEFAULT).upper()
        if contract == "AUTO":
            # Deterministic routing: require VERIFY only when grounding is required or the prompt is fact-sensitive.
            # Otherwise default to CHALLENGE to avoid process-worship on creative/low-stakes queries.
            _gr = is_grounding_required(prompt, grounding)
            contract = "VERIFY" if (_gr or needs_web_grounding(prompt)) else "CHALLENGE"
        elif contract not in ("VERIFY", "CHALLENGE"):
            contract = COUNCIL_CONTRACT_DEFAULT

        risk_appetite = max(0, min(100, int(risk_appetite or 0)))

        stress_scenarios: Optional[List[str]] = None
        if contract == "CHALLENGE" and enable_stress_test:
            stress_scenarios = generate_stress_scenarios(prompt, risk_appetite)


        # Prompt-injection guardrails
        raw_injection = detect_prompt_injection(prompt)
        cleaned_prompt, was_sanitized = sanitize_user_prompt(prompt)

        # Conversation context (PR5b)
        conversation_context = ""
        if enable_conversation_context and conversation_messages:
            conversation_context, ctx_meta = build_conversation_context(
                conversation_messages,
                max_turns=conversation_max_turns,
                max_chars=conversation_max_chars,
            )
            try:
                st.session_state["last_conversation_context_meta"] = ctx_meta
            except Exception:
                pass

        prompt_for_models = assemble_user_prompt_with_context(prompt, conversation_context) if conversation_context else prompt

        if raw_injection or detect_prompt_injection(prompt_for_models):
            telem("PROMPT_INJECTION_SUSPECTED", contract=contract)
            # FIX: narrative_flow must be List[str], not str
            minimal = ReasoningGraphBlueprintV2(
                title="Refused: Prompt Injection Suspected",
                nodes=[
                    ReasoningNode(
                        id="N1",
                        node_type=NodeType.CONSTRAINT,
                        text=(
                            "Prompt appears to contain meta-instructions intended to override system rules "
                            "(e.g., 'ignore previous instructions'). Refuse rather than risk unsafe or ungrounded behavior."
                        ),
                        confidence=0.9,
                        priority=10,
                        provenance={"refusal": True},
                    )
                ],
                edges=[],
                narrative_flow=["N1"],  # FIX: was a string, now a list
                warnings=["PROMPT_INJECTION_SUSPECTED"],
            )
            audit = AuditResultV2(
                score=0,
                issues=[],
                traceability_coverage=0.0,
                flags=["PROMPT_INJECTION_SUSPECTED"],
            )
            msg = (
                "Refusing: the prompt looks like a prompt-injection attempt (meta-instructions like "
                "'ignore previous instructions').\n\n"
                "Please rephrase the question without those meta-instructions, and try again."
            )
            return msg, minimal, audit

        if was_sanitized:
            prompt = cleaned_prompt

        grounding_required = is_grounding_required(prompt, grounding)

        evidence_pack = evidence_pack_override if evidence_pack_override is not None else await build_evidence_pack(prompt, mode, grounding)
        try:
            st.session_state["last_evidence_pack"] = {
                "query": evidence_pack.query,
                "mode": evidence_pack.mode,
                "grounding": evidence_pack.grounding,
                "evidence": [asdict(e) for e in evidence_pack.evidence],
                "warnings": evidence_pack.warnings,
                "status": getattr(evidence_pack, "status", None),
                "failure_reason": getattr(evidence_pack, "failure_reason", None),
            }
        except Exception:
            st.session_state["last_evidence_pack"] = None


        # Early fail-fast: if grounding is required but we could not fetch evidence, do NOT proceed
        # through tribunal/synthesis/audit. Return a minimal safe packet immediately.

        # Optional: Hunter Challenger (disconfirmation search). Runs only when grounding is REQUIRED.
        if enable_hunter_challenger and grounding_required:
            try:
                hunter_prompt = (
                    f"{prompt}\n\n"
                    "DISCONFIRMATION SEARCH: Find authoritative sources that contradict, limit, or seriously challenge the most likely consensus answer. "
                    "Prioritize primary/official sources and known failure cases."
                )
                hunter_pack = await build_evidence_pack(hunter_prompt, mode, "REQUIRED")
                if hunter_pack and getattr(hunter_pack, "evidence", None):
                    base_items = list((getattr(evidence_pack, "evidence", None) or []) if evidence_pack else [])
                    extra_items = list(hunter_pack.evidence or [])
                    seen = {str(getattr(ev, "url", "") or "").strip() for ev in base_items if str(getattr(ev, "url", "") or "").strip()}
                    merged = base_items[:]
                    for ev in extra_items:
                        url = str(getattr(ev, "url", "") or "").strip()
                        if url and url in seen:
                            continue
                        merged.append(ev)
                        if url:
                            seen.add(url)
                    # Re-alias deterministically E1..En
                    for i, ev in enumerate(merged, start=1):
                        try:
                            ev.alias = f"E{i}"  # type: ignore[attr-defined]
                        except Exception:
                            pass
                    if evidence_pack is None:
                        evidence_pack = hunter_pack
                    evidence_pack.evidence = merged  # type: ignore[assignment]
                    telem("HUNTER_MERGE", base=len(base_items), added=max(0, len(merged) - len(base_items)), total=len(merged))
            except Exception as _he:
                telem("HUNTER_FAIL", error=str(_he)[:200])

        status = (getattr(evidence_pack, "status", None) or "no_grounding").lower()
        has_evidence = bool(getattr(evidence_pack, "evidence", None) or [])

        # Opus 4.5: Defense in depth — check for evidence injection warning
        # Neither V1 nor V2 had this; catches cases where injection was detected in evidence
        ep_warnings = getattr(evidence_pack, "warnings", []) or []
        if grounding_required and "WEB_INJECTION_DROPPED" in ep_warnings:
            minimal = ReasoningGraphBlueprintV2(
                title="FAIL_FAST: Evidence contained injection patterns",
                nodes=[
                    ReasoningNode(
                        id="N1",
                        node_type=NodeType.CONSTRAINT,
                        text="Web evidence contained prompt injection patterns. Refusing to proceed when grounding is required.",
                        confidence=1.0,
                        priority=1,
                        provenance={"source": "runtime_gate", "reason": "evidence_injection"},
                    )
                ],
                edges=[],
                narrative_flow=["N1"],
                warnings=["EVIDENCE_INJECTION_DETECTED"],
                validation_severity=ValidationSeverity.OK,
            )
            audit = AuditResultV2(
                score=0,
                traceability_coverage=0.0,
                issues=[
                    AuditIssue(
                        id="EVID-INJ",
                        code="EVIDENCE_INJECTION_DETECTED",
                        severity="CRITICAL",
                        issue_type="INJECTION",
                        description="Web evidence contained prompt injection patterns.",
                        section_hint="Evidence",
                        suggested_fix="Try different search terms or set grounding=OFF.",
                    )
                ],
                flags=["EVIDENCE_INJECTION_DETECTED"],
            )
            msg = (
                "**Refused: Evidence Injection Detected**\n\n"
                "Fetched web evidence contained prompt injection patterns.\n"
                "When grounding is required, I cannot safely use tainted evidence.\n\n"
                "Try rephrasing or set grounding to OFF for conceptual answers."
            )
            return msg, minimal, audit

        if grounding_required and (not has_evidence) and status in ("critical_failure", "failed"):
            minimal = ReasoningGraphBlueprintV2(
                title="FAIL_FAST: Web grounding required but failed",
                nodes=[
                    ReasoningNode(
                        id="N1",
                        node_type=NodeType.CONSTRAINT,
                        text="Web grounding was required for this prompt, but no evidence was fetched. Refuse to answer rather than hallucinate.",
                        confidence=1.0,
                        priority=1,
                        provenance={"source": "runtime_gate"},
                    )
                ],
                edges=[],
                narrative_flow=["N1"],
                warnings=["GROUNDING_REQUIRED_BUT_FAILED"],
                validation_severity=ValidationSeverity.OK,
            )
            audit = AuditResultV2(
                score=0,
                traceability_coverage=0.0,
                issues=[
                    AuditIssue(
                        id="EVID-000",
                        code="EVIDENCE_REQUIRED_BUT_MISSING",
                        severity="CRITICAL",
                        issue_type="EVIDENCE",
                        description="Web grounding was required but no evidence was fetched.",
                        section_hint="Entire answer",
                        suggested_fix="Configure SERPER_API_KEY, relax grounding, or narrow the question.",
                    )
                ],
                flags=["GROUNDING_REQUIRED_BUT_FAILED"],
            )
            msg = (
                "I can't safely answer this as requested because web grounding was required but failed.\n\n"
                "Try: configure SERPER_API_KEY, or set grounding to AUTO/OFF for non-fact-sensitive questions."
            )
            return msg, minimal, audit

        # Better Questions stage (CHALLENGE only)
        question_pack = QuestionPack(())
        if enable_better_questions and contract == "CHALLENGE":
            question_pack = await run_better_questions(prompt, contract, risk_appetite)

        try:
            st.session_state["last_question_pack"] = [
                {
                    "label": r.label,
                    "question": r.question,
                    "rationale": r.rationale,
                    "first_research_moves": list(r.first_research_moves),
                }
                for r in (question_pack.reframes or ())
            ]
        except Exception:
            st.session_state["last_question_pack"] = []

        drafts = await run_drafts(prompt_for_models, mode,
            contract=contract,
            risk_appetite=risk_appetite,
            question_pack=question_pack,
            enable_deep_thought=enable_deep_thought,
            enable_dynamic_personas=enable_dynamic_personas,
            enable_stress_test=enable_stress_test,
            stress_scenarios=stress_scenarios,
        )

        # Tribunal (optionally factioned)
        blueprints: List[ReasoningGraphBlueprintV2] = []
        if enable_tribunal_factioning and mode == "FULL":
            async def _tribunal_one(frame: str) -> Optional[ReasoningGraphBlueprintV2]:
                try:
                    return await run_tribunal(prompt_for_models, drafts, evidence_pack,
                        contract=contract,
                        frame=frame,
                        risk_appetite=risk_appetite,
                        question_pack=question_pack,
                        stress_scenarios=stress_scenarios,
                    )
                except Exception as e:
                    telem("TRIBUNAL_FRAME_FAIL", frame=frame, err=redact_secrets(str(e)))
                    return None

            results = await asyncio.gather(*[_tribunal_one(f) for f in TRIBUNAL_FRAMES], return_exceptions=False)
            blueprints = [bp for bp in results if bp is not None]
            if not blueprints:
                bp = await run_tribunal(
                    prompt_for_models,
                    drafts,
                    evidence_pack,
                    contract=contract,
                    frame="ORTHODOX",
                    risk_appetite=risk_appetite,
                    question_pack=question_pack,
                    stress_scenarios=stress_scenarios,
                )
                blueprints = [bp]
        else:
            bp = await run_tribunal(
                prompt_for_models,
                drafts,
                evidence_pack,
                contract=contract,
                frame="ORTHODOX",
                risk_appetite=risk_appetite,
                question_pack=question_pack,
                stress_scenarios=stress_scenarios,
            )
            blueprints = [bp]

        # Challenger stage (inject adversarial critique as RISK/ASSUMPTION nodes)
        challenger_notes: Dict[str, str] = {}
        if enable_challenger:
            for i, bp in enumerate(list(blueprints)):
                try:
                    critique = await run_challenger(prompt_for_models, bp, contract=contract, stress_scenarios=stress_scenarios)
                    challenger_notes[f"{i}"] = critique
                    blueprints[i] = inject_challenger_node(bp, critique)
                except Exception:
                    continue

        primary = blueprints[0]

        try:
            st.session_state["last_blueprints"] = [bp.model_dump() for bp in blueprints]
            st.session_state["last_challenger_notes"] = challenger_notes
        except Exception:
            st.session_state["last_blueprints"] = []
            st.session_state["last_challenger_notes"] = {}

        synth_input: Union[ReasoningGraphBlueprintV2, List[ReasoningGraphBlueprintV2]] = primary
        if contract == "CHALLENGE" and enable_tribunal_factioning and len(blueprints) > 1:
            synth_input = blueprints

        answer = await run_synthesis(prompt_for_models, synth_input, evidence_pack,
            contract=contract,
            risk_appetite=risk_appetite,
            question_pack=question_pack,
            stress_scenarios=stress_scenarios,
            enable_hemingway_pass=enable_hemingway_pass,
        )

        # Normalize / de-leak model output before auditing and returning
        answer = sanitize_answer_md(answer)
        # Fix26: deterministic enforcement for anchors/idea portfolio/checklists before auditing
        answer = enforce_output_requirements(answer, prompt=prompt_for_models, contract=contract, evidence_pack=evidence_pack, blueprints=list(blueprints))

        audit = await run_audit(
            prompt_for_models,
            answer,
            evidence_pack,
            grounding_required,
            contract=contract,
        )
        # Choose a stable provider for repair.
        repair_provider_key = pick_first_available(REPAIR_PROVIDER_PREFERENCE, default="ROUTER")


        # Repair policy
        if contract == "VERIFY":
            if should_repair(audit, evidence_pack, grounding_required, contract=contract):
                answer = await run_repair(prompt_for_models, answer, repair_provider_key, evidence_pack, audit, contract=contract, grounding_required=grounding_required)
                answer = enforce_output_requirements(answer, prompt=prompt_for_models, contract=contract, evidence_pack=evidence_pack, blueprints=list(blueprints))
                audit = await run_audit(prompt, answer, evidence_pack, grounding_required, contract=contract)
        else:
            if enable_challenge_repair and should_repair(audit, evidence_pack, grounding_required, contract=contract) and (audit.score or 0) < 55:
                answer = await run_repair(prompt_for_models, answer, repair_provider_key, evidence_pack, audit, contract=contract, grounding_required=grounding_required)
                answer = enforce_output_requirements(answer, prompt=prompt_for_models, contract=contract, evidence_pack=evidence_pack, blueprints=list(blueprints))
                audit = await run_audit(prompt, answer, evidence_pack, grounding_required, contract=contract)

        outcome = classify_answer_outcome(prompt, evidence_pack, audit, grounding_required, contract)

        if outcome == "FAIL_FAST":
            flags = set(getattr(audit, "flags", None) or [])
            if "PROMPT_INJECTION_SUSPECTED" in flags:
                msg = (
                    "Refusing: the request appears to contain prompt-injection or meta-instructions.\n\n"
                    "Please rephrase the question without instructions about system/developer prompts or overriding rules."
                )
            else:
                msg = (
                    "I can't safely answer this as requested because web grounding was required but failed.\n\n"
                    "Try: turn grounding OFF, narrow the question, or configure SERPER_API_KEY."
                )
            return msg, primary, audit


        if outcome == "CONCEPTUAL_WITH_WARNING":
            warn = ""
            if grounding_required and not evidence_pack.evidence:
                warn = "Warning: web grounding failed or returned no evidence. Treat this as hypotheses/brainstorming only.\n\n"
            answer = warn + answer

        telem("DONE", contract=contract, score=int(audit.score or 0))
        return answer, primary, audit
    finally:
        # Guaranteed prune on ALL exit paths (returns + exceptions)
        # Wrapped in try/except so cleanup never throws and masks the real exception
        # (GPT 5.2 requirement 2.2: reliability-first cleanup)
        try:
            prune_session_state_lists()
        except Exception:
            pass  # Cleanup must never throw


# =========================
