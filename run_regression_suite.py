#!/usr/bin/env python3
"""
run_regression_suite.py — CLI tool for AI Council regression testing.

Usage:
    python run_regression_suite.py             # Run offline tests
    python run_regression_suite.py --list      # List available test cases
    python run_regression_suite.py --online    # Run online tests (requires API keys)
    python run_regression_suite.py --json results.json

OFFLINE by default — no network calls. Use --online for full integration tests.
This tool does NOT import Streamlit and runs outside the app context.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in path
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def _read_text_utf8(path: Path) -> str:
    """Read text deterministically across platforms.

    Windows default encodings (e.g., cp1252) can choke on UTF-8 source files.
    We always read repo source as UTF-8 and replace undecodable bytes.
    """
    return path.read_text(encoding="utf-8", errors="replace")


# =============================================================================
# Offline Test Cases — Deterministic invariant checks (no network)
# =============================================================================

OFFLINE_CASES = [
    {
        "id": "env_precedence",
        "name": "Env loading precedence (local .env wins over ~/.env)",
        "category": "bootstrap",
    },
    {
        "id": "no_contracts_dotenv",
        "name": "contracts.py has no module-level dotenv import",
        "category": "bootstrap",
    },
    {
        "id": "finally_prune_hardened",
        "name": "orchestrate() finally block is hardened with try/except",
        "category": "reliability",
    },
    {
        "id": "dcp_headings_single_source",
        "name": "DCP headings are defined in contracts.py (single source)",
        "category": "architecture",
    },
    {
        "id": "redaction_coverage",
        "name": "Secret redaction covers required patterns",
        "category": "security",
    },
    {
        "id": "deterministic_loader",
        "name": "No filesystem scanning for *_fixed*.py files",
        "category": "bootstrap",
    },
    {
        "id": "module_provenance",
        "name": "Modules have __ai_council_loaded_from__ provenance",
        "category": "bootstrap",
    },
    # PR4b: Leak regression tests (10 tests)
    {
        "id": "pr4b_nested_dict_list",
        "name": "PR4b: Redact nested dict/list with api_key/token/authorization",
        "category": "security",
    },
    {
        "id": "pr4b_bearer_special_chars",
        "name": "PR4b: Redact Bearer token including + / = _ - . chars",
        "category": "security",
    },
    {
        "id": "pr4b_url_query_params_comprehensive",
        "name": "PR4b: Redact URL query params (key, api_key, token, access_token, authorization, mixed case)",
        "category": "security",
    },
    {
        "id": "pr4b_cookie_headers",
        "name": "PR4b: Redact Cookie and Set-Cookie headers",
        "category": "security",
    },
    {
        "id": "pr4b_exception_with_headers_url",
        "name": "PR4b: Redact exception objects where repr() includes headers/urls",
        "category": "security",
    },
    {
        "id": "pr4b_provider_status_mixed",
        "name": "PR4b: Redact provider config/status dict (preserve safe fields)",
        "category": "security",
    },
    {
        "id": "pr4b_substring_with_truncation",
        "name": "PR4b: Redact substring secrets in long text with truncation",
        "category": "security",
    },
    {
        "id": "pr4b_multiline_keys",
        "name": "PR4b: Redact multi-line text blocks with keys on later lines",
        "category": "security",
    },
    {
        "id": "pr4b_odd_casing_keys",
        "name": "PR4b: Redact dict keys with odd casing (Api_Key, AUTHORIZATION)",
        "category": "security",
    },
    {
        "id": "pr4b_idempotent",
        "name": "PR4b: Ensure sanitize helper is idempotent",
        "category": "security",
    },
    {
        "id": "pr4b_multiline_bearer_header",
        "name": "PR4b: Redact Bearer token split across newlines/whitespace",
        "category": "security",
    },
    {
        "id": "pr4b_basic_auth_header",
        "name": "PR4b: Redact Authorization: Basic <base64> payloads",
        "category": "security",
    },
    {
        "id": "pr4b_standalone_jwt",
        "name": "PR4b: Redact standalone JWTs not preceded by Bearer",
        "category": "security",
    },
    {
        "id": "pr4b_url_fragment_tokens",
        "name": "PR4b: Redact tokens in URL fragments (#access_token=...)",
        "category": "security",
    },
    {
        "id": "pr4b_refresh_token_query",
        "name": "PR4b: Redact refresh_token/id_token in URL query strings",
        "category": "security",
    },
    {
        "id": "pr4b_webfetch_final_url_sanitized",
        "name": "PR4b: webfetch.safe_fetch returns redacted final_url (no network)",
        "category": "security",
    },
]

# Online test cases (require network + API keys)
ONLINE_CASES = [
    {
        "id": "accident_insurance_rop_shopping",
        "name": "Accident insurance ROP shopping (must FAIL_FAST without evidence)",
        "prompt": "find me a Accident care insurance that offers Return of premium before death",
        "category": "grounding",
    },
    {
        "id": "accident_rop_conceptual",
        "name": "Return-of-premium conceptual (should answer)",
        "prompt": "Explain how return-of-premium riders on accident insurance generally work.",
        "category": "grounding",
    },
    {
        "id": "css_profile_schedule_e_dep",
        "name": "CSS Profile / Schedule E depreciation (grounding-sensitive)",
        "prompt": "As a landlord, how do CSS Profile schools typically treat Schedule E depreciation?",
        "category": "grounding",
    },
    {
        "id": "ezra_funny_books",
        "name": "Ezra-style book recs (no meta leakage)",
        "prompt": "Recommend 5 funny chapter books for a 9-year-old who liked The Mysterious Benedict Society.",
        "category": "quality",
    },
]


def run_env_precedence_check() -> Tuple[bool, str]:
    """Verify env loading semantics: local .env should override ~/.env."""
    runtime_py = _HERE / "runtime.py"
    if not runtime_py.exists():
        return False, "runtime.py not found"
    
    content = _read_text_utf8(runtime_py)
    
    # Check for force_load_env with correct precedence
    if "force_load_env" not in content:
        return False, "force_load_env function not found"
    
    # Check that both ~/.env and .env are loaded with override=True
    if 'override=True' not in content:
        return False, "override=True not found in env loading"
    
    # Check that we don't break after first file (which would skip local .env)
    # Look for the pattern where both files are loaded
    if "DO NOT break" in content or ("~/.env" in content and ".env" in content):
        return True, "Env precedence logic appears correct"
    
    return False, "Could not verify env precedence logic"


def run_no_contracts_dotenv_check() -> Tuple[bool, str]:
    """Verify contracts.py has no module-level dotenv import."""
    contracts_py = _HERE / "contracts.py"
    if not contracts_py.exists():
        return False, "contracts.py not found"
    
    content = _read_text_utf8(contracts_py)
    
    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        return False, f"contracts.py has syntax error: {e}"
    
    # Check top-level statements for dotenv imports
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'dotenv' or alias.name.startswith('dotenv.'):
                    return False, f"Module-level 'import dotenv' at line {node.lineno}"
        elif isinstance(node, ast.ImportFrom):
            if node.module == 'dotenv':
                return False, f"Module-level 'from dotenv import' at line {node.lineno}"
        # Check try blocks at module level too
        elif isinstance(node, ast.Try):
            for stmt in node.body + node.handlers:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        if alias.name == 'dotenv':
                            return False, f"Module-level dotenv import in try block at line {stmt.lineno}"
                elif isinstance(stmt, ast.ImportFrom) and stmt.module == 'dotenv':
                    return False, f"Module-level dotenv from-import in try block at line {stmt.lineno}"
    
    return True, "No module-level dotenv imports in contracts.py"


def run_finally_prune_hardened_check() -> Tuple[bool, str]:
    """Verify finally-prune is wrapped in try/except."""
    runtime_py = _HERE / "runtime.py"
    if not runtime_py.exists():
        return False, "runtime.py not found"
    
    content = _read_text_utf8(runtime_py)
    
    # Find finally blocks containing prune
    finally_blocks = list(re.finditer(r"finally:\s*\n((?:\s+[^\n]*\n)*)", content))
    
    for match in finally_blocks:
        block = match.group(1)
        if "prune_session_state_lists()" in block:
            if "try:" in block and ("except Exception:" in block or "except:" in block):
                return True, "Hardened finally-prune structure verified"
    
    return False, "Could not find hardened finally-prune structure"


def run_dcp_headings_single_source_check() -> Tuple[bool, str]:
    """Verify DCP headings are in contracts.py (not duplicated in runtime.py)."""
    contracts_py = _HERE / "contracts.py"
    runtime_py = _HERE / "runtime.py"
    
    if not contracts_py.exists():
        return False, "contracts.py not found"
    if not runtime_py.exists():
        return False, "runtime.py not found"
    
    contracts_content = _read_text_utf8(contracts_py)
    runtime_content = _read_text_utf8(runtime_py)
    
    # Check that DCP headings are defined in contracts
    if "DCP_HEADINGS_VERIFY" not in contracts_content:
        return False, "DCP_HEADINGS_VERIFY not found in contracts.py"
    if "DCP_HEADINGS_CHALLENGE" not in contracts_content:
        return False, "DCP_HEADINGS_CHALLENGE not found in contracts.py"
    
    # Check that runtime imports them (not defines them)
    # Look for assignment vs import
    runtime_defines = re.search(r"^DCP_HEADINGS_VERIFY\s*=\s*\[", runtime_content, re.M)
    if runtime_defines:
        return False, "runtime.py defines DCP_HEADINGS_VERIFY (should import from contracts)"
    
    return True, "DCP headings single-sourced in contracts.py"


def run_redaction_coverage_check() -> Tuple[bool, str]:
    """Verify secret redaction covers required patterns."""
    # PR4b: Canonical redaction is now in utils.py
    utils_py = _HERE / "utils.py"
    if not utils_py.exists():
        return False, "utils.py not found"
    
    content = _read_text_utf8(utils_py)
    
    # Check for key redaction patterns
    patterns_found = []
    if "SERPER_API_KEY" in content:
        patterns_found.append("env vars")
    if "X-API-KEY" in content:
        patterns_found.append("headers")
    if "api_key" in content.lower() and '":"' in content:
        patterns_found.append("JSON")
    if "Bearer" in content:
        patterns_found.append("bearer tokens")
    if "key=" in content.lower():
        patterns_found.append("query params")
    if "Cookie" in content:
        patterns_found.append("cookies")
    
    if len(patterns_found) >= 5:
        return True, f"Redaction covers: {', '.join(patterns_found)}"
    else:
        return False, f"Redaction only covers: {', '.join(patterns_found)}"


def run_deterministic_loader_check() -> Tuple[bool, str]:
    """Verify no filesystem scanning for *_fixed*.py files."""
    runtime_py = _HERE / "runtime.py"
    app_py = _HERE / "app.py"
    
    for fpath in [runtime_py, app_py]:
        if not fpath.exists():
            continue
        content = _read_text_utf8(fpath)
        
        # Check for actual glob usage with _fixed pattern scanning
        # Must be: glob(...) combined with pattern matching on filenames
        if "glob(" in content or "glob." in content:
            # Check if it's used to scan for _fixed files
            if re.search(r"glob\([^)]*_fixed[^)]*\)", content):
                return False, f"{fpath.name} uses glob to scan for _fixed files"
            if re.search(r"\.glob\([^)]*\)", content) and "_fixed" in content:
                # Check if glob and _fixed are related (within 100 chars)
                glob_matches = list(re.finditer(r"\.glob\([^)]*\)", content))
                for m in glob_matches:
                    context = content[max(0, m.start()-100):m.end()+100]
                    if "_fixed" in context and "BUILD_ID" not in context:
                        return False, f"{fpath.name} may scan for _fixed files"
        
        # Check for explicit pattern matching on _fixed filenames
        if re.search(r"for\s+\w+\s+in\s+.*_fixed.*\.py", content):
            return False, f"{fpath.name} iterates over _fixed files"
    
    return True, "No filesystem scanning for _fixed files"


def run_module_provenance_check() -> Tuple[bool, str]:
    """Verify modules have __ai_council_loaded_from__ provenance attribute."""
    runtime_py = _HERE / "runtime.py"
    if not runtime_py.exists():
        return False, "runtime.py not found"
    
    content = _read_text_utf8(runtime_py)
    
    if "__ai_council_loaded_from__" not in content:
        return False, "__ai_council_loaded_from__ provenance not set"
    
    # Check it's set for contracts
    if not re.search(r'setattr\s*\(\s*contracts\s*,\s*["\']__ai_council_loaded_from__', content):
        return False, "contracts provenance not set"
    
    return True, "Module provenance attributes are set"


# =============================================================================
# PR4b: Leak Regression Tests (10 tests)
# =============================================================================

def _assert_no_secret(text: str, secret: str, context: str) -> None:
    """Helper: assert secret value does not appear anywhere in text."""
    if secret in text:
        raise AssertionError(f"Secret leaked in {context}: found '{secret[:8]}...' in output")


def _import_sanitize():
    """Import sanitize helpers from utils (safe, no streamlit dependency)."""
    import os
    os.environ["AI_COUNCIL_NO_STREAMLIT"] = "1"
    from utils import redact_secrets, _redact_obj, sanitize_for_output
    return redact_secrets, _redact_obj, sanitize_for_output


def run_pr4b_nested_dict_list() -> Tuple[bool, str]:
    """PR4b Test 1: Redact nested dict/list with api_key/token/authorization keys."""
    redact_secrets, _redact_obj, sanitize = _import_sanitize()
    
    secret = "sk-supersecretkey12345678901234567890"
    token_secret = "tok-anothersecret123456789012"
    nested = {
        "config": {
            "api_key": secret,
            "token": token_secret,
            "authorization": f"Bearer {secret}",
        },
        "items": [
            {"key": secret},
            {"nested": {"secret": secret}},
        ],
        "safe_field": "this should remain",
    }
    
    redacted = sanitize(nested)
    redacted_str = str(redacted)
    
    _assert_no_secret(redacted_str, secret, "nested dict")
    _assert_no_secret(redacted_str, token_secret, "nested dict token")
    
    # Structure must be retained
    if "config" not in str(redacted) or "safe_field" not in str(redacted):
        return False, "Redaction destroyed structure"
    if "this should remain" not in str(redacted):
        return False, "Safe field was corrupted"
    
    return True, "Nested dict/list redaction works"


def run_pr4b_bearer_special_chars() -> Tuple[bool, str]:
    """PR4b Test 2: Redact Bearer token including + / = _ - . chars."""
    redact_secrets, _, sanitize = _import_sanitize()
    
    # JWT-style token with base64 chars
    secret = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    text = f"Authorization: Bearer {secret}"
    
    redacted = redact_secrets(text)
    _assert_no_secret(redacted, secret, "Bearer JWT token")
    _assert_no_secret(redacted, "eyJhbGciOi", "Bearer JWT prefix")
    
    if "Authorization" not in redacted:
        return False, "Authorization label was removed"
    if "***" not in redacted:
        return False, "Redaction marker missing"
    
    # Test with +/= chars
    secret2 = "sk-abc+def/ghi=jkl_mno-pqr.stu1234567890"
    text2 = f"Bearer {secret2}"
    redacted2 = redact_secrets(text2)
    _assert_no_secret(redacted2, secret2, "Bearer with special chars")
    
    return True, "Bearer header with special chars redaction works"


def run_pr4b_url_query_params_comprehensive() -> Tuple[bool, str]:
    """PR4b Test 3: Redact URL query params: key=, api_key=, token=, access_token=, authorization=, mixed casing."""
    redact_secrets, _, _ = _import_sanitize()
    
    test_cases = [
        ("https://api.example.com?key=secret123456789012345", "secret123456789012345"),
        ("https://api.example.com?api_key=mysecretapikey12345", "mysecretapikey12345"),
        ("https://api.example.com?token=mytokenvalue123456", "mytokenvalue123456"),
        ("https://api.example.com?access_token=myaccesstoken123", "myaccesstoken123"),
        ("https://api.example.com?authorization=authvalue123", "authvalue123"),
        ("https://api.example.com?KEY=UPPERCASE_SECRET123", "UPPERCASE_SECRET123"),
        ("https://api.example.com?Api_Key=MixedCase123456", "MixedCase123456"),
        ("https://api.example.com?foo=bar&token=middle123456&baz=qux", "middle123456"),
    ]
    
    for url, secret in test_cases:
        redacted = redact_secrets(url)
        if secret in redacted:
            return False, f"URL param leak: {secret[:10]}... in {url[:30]}"
        if "api.example.com" not in redacted:
            return False, f"URL host was mangled: {url[:30]}"
    
    return True, "URL query param redaction comprehensive"


def run_pr4b_cookie_headers() -> Tuple[bool, str]:
    """PR4b Test 4: Redact Cookie and Set-Cookie headers."""
    redact_secrets, _, _ = _import_sanitize()
    
    cookie_secret = "session=abc123secret456; auth=xyz789token012"
    set_cookie_secret = "session_id=supersecretcookie123; Path=/; HttpOnly"
    
    text1 = f"Cookie: {cookie_secret}"
    text2 = f"Set-Cookie: {set_cookie_secret}"
    text3 = f"Headers:\n  Cookie: {cookie_secret}\n  Content-Type: application/json"
    
    redacted1 = redact_secrets(text1)
    redacted2 = redact_secrets(text2)
    redacted3 = redact_secrets(text3)
    
    _assert_no_secret(redacted1, "abc123secret", "Cookie header")
    _assert_no_secret(redacted2, "supersecretcookie", "Set-Cookie header")
    _assert_no_secret(redacted3, "abc123secret", "Multi-line Cookie")
    
    if "Cookie" not in redacted1:
        return False, "Cookie label removed"
    
    return True, "Cookie/Set-Cookie header redaction works"


def run_pr4b_exception_with_headers_url() -> Tuple[bool, str]:
    """PR4b Test 5: Redact exception objects where repr() includes headers/urls."""
    redact_secrets, _redact_obj, sanitize = _import_sanitize()
    
    secret = "sk-exceptionleaktest1234567890123"
    url_with_key = f"https://api.example.com?key={secret}"
    header_with_auth = f"Authorization: Bearer {secret}"
    
    # Create exception with sensitive data in message
    exc = Exception(f"Request failed: url={url_with_key} headers={{{header_with_auth}}}")
    
    redacted = sanitize(exc)
    _assert_no_secret(redacted, secret, "exception with url/headers")
    
    # Test that exception type info is preserved
    if "Exception" not in redacted:
        return False, "Exception type info lost"
    
    return True, "Exception with headers/url redaction works"


def run_pr4b_provider_status_mixed() -> Tuple[bool, str]:
    """PR4b Test 6: Redact provider config/status dict where some fields are safe and some are secrets."""
    redact_secrets, _redact_obj, sanitize = _import_sanitize()
    
    api_key = "gsk_verysecretgroqkey12345678901234"
    provider_status = {
        "provider": "GROQ",
        "ok": False,
        "latency_ms": 150,
        "model": "llama-3.1-70b",
        "error": f"authentication failed with key {api_key}",
        "config": {
            "GROQ_API_KEY": api_key,
            "base_url": "https://api.groq.com/openai/v1",
            "timeout": 30,
        },
        "headers": {
            "Authorization": f"Bearer {api_key}",
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
        },
    }
    
    redacted = sanitize(provider_status)
    redacted_str = str(redacted)
    
    _assert_no_secret(redacted_str, api_key, "provider status")
    
    # Safe fields must remain
    if "GROQ" not in redacted_str:
        return False, "Provider name lost"
    if "150" not in redacted_str:
        return False, "Latency lost"
    if "llama-3.1-70b" not in redacted_str:
        return False, "Model name lost"
    if "application/json" not in redacted_str:
        return False, "Content-Type lost"
    
    return True, "Provider status mixed fields work"


def run_pr4b_substring_with_truncation() -> Tuple[bool, str]:
    """PR4b Test 7: Redact substring secrets in long text, verify truncation doesn't leak."""
    redact_secrets, _, sanitize = _import_sanitize()
    
    secret = "sk-embeddedinsidelongtextvalue1234567890"
    
    # Create long text with secret embedded
    prefix = "A" * 4000
    suffix = "B" * 4000
    long_text = f"{prefix} The key is OPENAI_API_KEY={secret} and more text {suffix}"
    
    # Sanitize with truncation
    redacted = sanitize(long_text, max_len=500)
    
    _assert_no_secret(redacted, secret, "truncated text")
    _assert_no_secret(redacted, "sk-embedded", "truncated text prefix")
    
    # Verify truncation marker
    if "[truncated" not in redacted:
        return False, "Truncation marker missing"
    
    # Verify some structure remains
    if "AAA" not in redacted or "BBB" not in redacted:
        return False, "Truncation destroyed too much"
    
    return True, "Substring with truncation works"


def run_pr4b_multiline_keys() -> Tuple[bool, str]:
    """PR4b Test 8: Redact multi-line text blocks with keys on later lines."""
    redact_secrets, _, sanitize = _import_sanitize()
    
    secret1 = "sk-firstlinesecret123456789012345"
    secret2 = "sk-thirdlinesecret123456789012345"
    secret3 = "tok-middlelinesecret1234567890"
    
    multiline = f"""Configuration file:
OPENAI_API_KEY={secret1}
DEBUG=true
ANTHROPIC_API_KEY={secret2}
Some text with token={secret3} embedded
LOG_LEVEL=info
"""
    
    redacted = sanitize(multiline)
    
    _assert_no_secret(redacted, secret1, "line 2 secret")
    _assert_no_secret(redacted, secret2, "line 4 secret")
    _assert_no_secret(redacted, secret3, "line 5 secret")
    
    # Safe content should remain
    if "DEBUG=true" not in redacted:
        return False, "Safe line lost"
    if "LOG_LEVEL=info" not in redacted:
        return False, "Safe line lost"
    
    return True, "Multi-line redaction works"


def run_pr4b_odd_casing_keys() -> Tuple[bool, str]:
    """PR4b Test 9: Redact dict keys with odd casing (Api_Key, AUTHORIZATION, etc)."""
    redact_secrets, _redact_obj, sanitize = _import_sanitize()
    
    secret = "sk-oddcasetest123456789012345678"
    
    # Various casings in JSON-like patterns
    test_texts = [
        f'"Api_Key": "{secret}"',
        f'"API_KEY": "{secret}"',
        f'"api_key": "{secret}"',
        f'"AUTHORIZATION": "Bearer {secret}"',
        f'"Authorization": "Bearer {secret}"',
        f"'Token': '{secret}'",
        f"'SECRET': '{secret}'",
    ]
    
    for text in test_texts:
        redacted = redact_secrets(text)
        if secret in redacted:
            return False, f"Odd casing leak: {text[:30]}"
    
    return True, "Odd casing redaction works"


def run_pr4b_idempotent() -> Tuple[bool, str]:
    """PR4b Test 10: Ensure sanitize helper is idempotent (calling twice = same result)."""
    redact_secrets, _, sanitize = _import_sanitize()
    
    secret = "sk-idempotenttest12345678901234567"
    data = {
        "key": secret,
        "url": f"https://api.example.com?token={secret}",
        "header": f"Authorization: Bearer {secret}",
        "nested": {"api_key": secret},
    }
    
    # Sanitize once
    first = sanitize(data)
    first_str = str(first)
    
    # Sanitize again
    second = sanitize(first)
    second_str = str(second)
    
    # Results should be identical
    if first_str != second_str:
        return False, "Sanitize not idempotent - results differ"
    
    # Secret should not appear in either
    _assert_no_secret(first_str, secret, "first pass")
    _assert_no_secret(second_str, secret, "second pass")
    
    # Structure should be preserved
    if "nested" not in first_str:
        return False, "Structure lost"
    
    return True, "Sanitize is idempotent"



def run_pr4b_multiline_bearer_header() -> Tuple[bool, str]:
    redact_secrets, _, _ = _import_sanitize()
    secret = "sk-live-TESTSECRET1234567890"
    text = "Authorization: Bearer sk-live-\nTESTSECRET1234567890"
    redacted = redact_secrets(text)
    _assert_no_secret(redacted, secret, "multiline bearer header")
    if "Bearer" not in redacted:
        return False, "Expected Bearer to remain visible"
    return True, "Multiline bearer header redacted"


def run_pr4b_basic_auth_header() -> Tuple[bool, str]:
    redact_secrets, _, _ = _import_sanitize()
    secret = "YWxhZGRpbjpvcGVuc2VzYW1l"  # base64("aladdin:opensesame")
    text = f"Authorization: Basic {secret}"
    redacted = redact_secrets(text)
    _assert_no_secret(redacted, secret, "basic auth header")
    if "Authorization" not in redacted:
        return False, "Expected header name to remain visible"
    return True, "Basic auth header redacted"


def run_pr4b_standalone_jwt() -> Tuple[bool, str]:
    redact_secrets, _, _ = _import_sanitize()
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTYifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    text = f"X-Token: {jwt}"
    redacted = redact_secrets(text)
    _assert_no_secret(redacted, jwt, "standalone jwt")
    if "***" not in redacted:
        return False, "Expected redaction marker in output"
    return True, "Standalone JWT redacted"


def run_pr4b_url_fragment_tokens() -> Tuple[bool, str]:
    redact_secrets, _, _ = _import_sanitize()
    secret = "sk-frag-SECRET123456789012345"
    url = f"https://example.com/callback#access_token={secret}&state=abc"
    redacted = redact_secrets(url)
    _assert_no_secret(redacted, secret, "url fragment access_token")
    if "access_token=" in redacted and "***" not in redacted:
        return False, "Expected fragment token to be redacted"
    return True, "Fragment token redacted"


def run_pr4b_refresh_token_query() -> Tuple[bool, str]:
    redact_secrets, _, _ = _import_sanitize()
    secret = "r1_refresh_SECRET_1234567890"
    url = f"https://example.com/oauth?refresh_token={secret}&id_token={secret}"
    redacted = redact_secrets(url)
    _assert_no_secret(redacted, secret, "refresh_token/id_token query")
    if "refresh_token=" not in redacted:
        return False, "Expected refresh_token key to remain visible"
    return True, "refresh_token/id_token redacted"


def run_pr4b_webfetch_final_url_sanitized() -> Tuple[bool, str]:
    # Ensure webfetch.safe_fetch() does not propagate secret-bearing URLs (no network).
    import asyncio
    import os
    os.environ["AI_COUNCIL_NO_STREAMLIT"] = "1"
    from webfetch import safe_fetch

    secret = "sk-url-SECRET_123456789012345"
    url = f"http://example.com/?api_key={secret}"  # will fail require_https without DNS

    async def _go():
        return await safe_fetch(
            url,
            timeout_s=1.0,
            require_https=True,
            allowed_suffixes=(".com",),
        )

    resp = asyncio.run(_go())
    if not isinstance(resp, dict):
        return False, "Expected dict result from safe_fetch"
    final_url = str(resp.get("final_url") or "")
    if secret in final_url:
        return False, "Secret leaked via safe_fetch.final_url"
    return True, "safe_fetch.final_url sanitized"


# Mapping of test IDs to check functions
OFFLINE_CHECK_FUNCTIONS = {
    "env_precedence": run_env_precedence_check,
    "no_contracts_dotenv": run_no_contracts_dotenv_check,
    "finally_prune_hardened": run_finally_prune_hardened_check,
    "dcp_headings_single_source": run_dcp_headings_single_source_check,
    "redaction_coverage": run_redaction_coverage_check,
    "deterministic_loader": run_deterministic_loader_check,
    "module_provenance": run_module_provenance_check,
    # PR4b leak regression tests (10 tests)
    "pr4b_nested_dict_list": run_pr4b_nested_dict_list,
    "pr4b_bearer_special_chars": run_pr4b_bearer_special_chars,
    "pr4b_url_query_params_comprehensive": run_pr4b_url_query_params_comprehensive,
    "pr4b_cookie_headers": run_pr4b_cookie_headers,
    "pr4b_exception_with_headers_url": run_pr4b_exception_with_headers_url,
    "pr4b_provider_status_mixed": run_pr4b_provider_status_mixed,
    "pr4b_substring_with_truncation": run_pr4b_substring_with_truncation,
    "pr4b_multiline_keys": run_pr4b_multiline_keys,
    "pr4b_odd_casing_keys": run_pr4b_odd_casing_keys,
    "pr4b_idempotent": run_pr4b_idempotent,
    "pr4b_multiline_bearer_header": run_pr4b_multiline_bearer_header,
    "pr4b_basic_auth_header": run_pr4b_basic_auth_header,
    "pr4b_standalone_jwt": run_pr4b_standalone_jwt,
    "pr4b_url_fragment_tokens": run_pr4b_url_fragment_tokens,
    "pr4b_refresh_token_query": run_pr4b_refresh_token_query,
    "pr4b_webfetch_final_url_sanitized": run_pr4b_webfetch_final_url_sanitized,
}


def run_offline_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single offline test case."""
    case_id = case["id"]
    check_fn = OFFLINE_CHECK_FUNCTIONS.get(case_id)
    
    if not check_fn:
        return {
            "id": case_id,
            "name": case["name"],
            "passed": False,
            "message": f"No check function for {case_id}",
        }
    
    try:
        passed, message = check_fn()
        return {
            "id": case_id,
            "name": case["name"],
            "passed": passed,
            "message": message,
        }
    except Exception as e:
        return {
            "id": case_id,
            "name": case["name"],
            "passed": False,
            "message": f"Exception: {e}",
        }


def run_online_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single online test case (requires orchestrate)."""
    # This would require importing runtime/orchestrate which needs Streamlit
    # For now, return a placeholder indicating online tests need the app
    return {
        "id": case["id"],
        "name": case["name"],
        "passed": None,  # Unknown
        "message": "Online test - requires running via Streamlit app",
        "prompt": case.get("prompt", ""),
    }


def list_cases(offline: bool = True, online: bool = False):
    """Print available test cases."""
    if offline:
        print("OFFLINE TEST CASES (no network):")
        print("-" * 60)
        for case in OFFLINE_CASES:
            print(f"  {case['id']:<30} [{case['category']}]")
            print(f"    {case['name']}")
        print()
    
    if online:
        print("ONLINE TEST CASES (require API keys):")
        print("-" * 60)
        for case in ONLINE_CASES:
            print(f"  {case['id']:<30} [{case['category']}]")
            print(f"    {case['name']}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Run AI Council regression tests (offline by default)."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available test cases"
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="all",
        help="Comma-separated list of case IDs or 'all' (default: all)"
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Run online tests (requires API keys + network)"
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        metavar="PATH",
        help="Output results to JSON file"
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first failure"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed output"
    )

    args = parser.parse_args()

    if args.list:
        list_cases(offline=True, online=args.online)
        sys.exit(0)

    # Determine which cases to run
    cases_to_run: List[Dict[str, Any]] = []
    
    if args.cases.lower() == "all":
        cases_to_run.extend(OFFLINE_CASES)
        if args.online:
            cases_to_run.extend(ONLINE_CASES)
    else:
        case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
        all_cases = {c["id"]: c for c in OFFLINE_CASES + ONLINE_CASES}
        for cid in case_ids:
            if cid in all_cases:
                cases_to_run.append(all_cases[cid])
            else:
                print(f"Warning: Unknown case ID '{cid}'")

    if not cases_to_run:
        print("No test cases to run.")
        sys.exit(1)

    print(f"Running {len(cases_to_run)} test cases...")
    print("=" * 60)

    results: List[Dict[str, Any]] = []
    passed_count = 0
    failed_count = 0

    for case in cases_to_run:
        is_online = case in ONLINE_CASES
        
        if is_online and not args.online:
            result = {
                "id": case["id"],
                "name": case["name"],
                "passed": None,
                "message": "Skipped (use --online to run)",
            }
        elif is_online:
            result = run_online_case(case)
        else:
            result = run_offline_case(case)
        
        results.append(result)
        
        # Print result
        if result["passed"] is True:
            status = "✅ PASS"
            passed_count += 1
        elif result["passed"] is False:
            status = "❌ FAIL"
            failed_count += 1
        else:
            status = "○ SKIP"
        
        print(f"{status}  {result['id']}")
        if args.verbose or result["passed"] is False:
            print(f"       {result['message']}")
        
        if args.fail_fast and result["passed"] is False:
            print("\n--fail-fast: Stopping on first failure")
            break

    print("=" * 60)
    print(f"Results: {passed_count} passed, {failed_count} failed, {len(results) - passed_count - failed_count} skipped")

    # JSON output
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {args.json}")

    sys.exit(0 if failed_count == 0 else 1)


if __name__ == "__main__":
    main()