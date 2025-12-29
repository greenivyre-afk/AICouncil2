#!/usr/bin/env python3
"""
ping_providers.py — CLI tool for AI Council provider diagnostics.

Usage:
    python ping_providers.py --providers all --timeout 12
    python ping_providers.py -p GROQ,GEMINI --timeout 6 --verbose
    python ping_providers.py --json results.json
    python ping_providers.py -p ROUTER --model "deepseek/deepseek-r1:free" --timeout 15

This tool does NOT import Streamlit and runs outside the app context.

PR0 Diagnostics:
- Always includes: base_url, resolved_model, api_key_env (which env var was used)
- For 4xx/5xx errors: includes redacted response body snippet
- For OpenRouter 404s: runs disambiguation probe to /models/count
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import httpx
from pathlib import Path
from typing import Any, Dict, List, Optional

# Force Streamlit-free imports for CLI execution.
# providers.py / telemetry.py honor AI_COUNCIL_NO_STREAMLIT=1.
os.environ.setdefault("AI_COUNCIL_NO_STREAMLIT", "1")

# --- Secret redaction (copied from telemetry.redact_secrets to keep this tool Streamlit-free) ---
def redact_secrets(text: str) -> str:
    """Redact API keys and secrets from text.
    
    Covers:
    - Query params: ?key=..., &api_key=...
    - Bearer tokens: Bearer sk-...
    - Env var patterns: SERPER_API_KEY=..., OPENAI_KEY=...
    - Header formats: X-API-KEY: ..., Authorization: ...
    - JSON patterns: "api_key": "...", "token": "..."
    - Exception text: api_key=sk-...
    """
    if not text:
        return text
    
    # Query param patterns: ?key=VALUE or &api_key=VALUE
    text = re.sub(r"([?&](?:api[_-]?)?key=)[^&\s\"']+", r"\1***", text, flags=re.I)
    text = re.sub(r"([?&]token=)[^&\s\"']+", r"\1***", text, flags=re.I)
    
    # Bearer tokens
    text = re.sub(r"(Bearer\s+)[A-Za-z0-9_\-\.]+", r"\1***", text, flags=re.I)
    
    # Env var patterns: NAME=VALUE (common key names)
    _key_names = (
        r"SERPER_API_KEY|SERPER_KEY|"
        r"OPENAI_API_KEY|OPENAI_KEY|"
        r"ANTHROPIC_API_KEY|ANTHROPIC_KEY|"
        r"GROQ_API_KEY|GROQ_KEY|"
        r"GEMINI_API_KEY|GEMINI_KEY|"
        r"MISTRAL_API_KEY|MISTRAL_KEY|"
        r"COHERE_API_KEY|COHERE_KEY|"
        r"CLOUDFLARE_API_KEY|CLOUDFLARE_API_TOKEN|CLOUDFLARE_TOKEN|"
        r"HUGGINGFACE_API_KEY|HF_API_KEY|HF_KEY|"
        r"GITHUB_TOKEN|GITHUB_KEY|"
        r"ROUTER_API_KEY|ROUTER_KEY|OPENROUTER_API_KEY|"
        r"CEREBRAS_API_KEY|CEREBRAS_KEY|"
        r"FIREWORKS_API_KEY|FIREWORKS_KEY|"
        r"[A-Z_]*API[_]?KEY|[A-Z_]*TOKEN"
    )
    text = re.sub(rf"({_key_names})(\s*[=:]\s*)([^\s\"',\}}\]]+)", r"\1\2***", text, flags=re.I)
    
    # HTTP header patterns: X-API-KEY: VALUE, Authorization: VALUE
    text = re.sub(r"(X-API-KEY\s*:\s*)[^\s\"',]+", r"\1***", text, flags=re.I)
    text = re.sub(r"(Authorization\s*:\s*)[^\s\"',]+", r"\1***", text, flags=re.I)
    text = re.sub(r"(x-goog-api-key\s*:\s*)[^\s\"',]+", r"\1***", text, flags=re.I)
    
    # JSON patterns: "api_key": "VALUE", "token": "VALUE"
    _json_keys = r"api[_-]?key|apikey|token|secret|password|key|bearer"
    text = re.sub(
        rf'(["\'](?:{_json_keys})["\']\s*:\s*["\'])([^"\']+)(["\'])',
        r"\1***\3",
        text,
        flags=re.I
    )
    
    # Function call / exception patterns: api_key=VALUE, token=VALUE
    text = re.sub(r"(api[_]?key\s*=\s*)(['\"]?)([^'\"\s,\)]+)\2", r"\1\2***\2", text, flags=re.I)
    text = re.sub(r"(token\s*=\s*)(['\"]?)([^'\"\s,\)]+)\2", r"\1\2***\2", text, flags=re.I)
    
    # Common key prefixes that indicate secrets: sk-..., pk-..., xai-...
    text = re.sub(r"\b(sk-)[A-Za-z0-9_\-]{20,}\b", r"\1***", text)
    text = re.sub(r"\b(pk-)[A-Za-z0-9_\-]{20,}\b", r"\1***", text)
    text = re.sub(r"\b(xai-)[A-Za-z0-9_\-]{20,}\b", r"\1***", text)
    text = re.sub(r"\b(sk-or-v1-)[A-Za-z0-9_\-]+\b", r"\1***", text)
    text = re.sub(r"\b(hf_)[A-Za-z0-9_\-]{20,}\b", r"\1***", text)
    
    return text


# Ensure project root is in path
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def force_load_env() -> None:
    """Load dotenv with deterministic precedence: ~/.env first, then local .env (local wins)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for candidate in (os.path.expanduser("~/.env"), str(_HERE / ".env")):
        if os.path.exists(candidate):
            try:
                load_dotenv(dotenv_path=candidate, override=True)
            except Exception:
                pass


force_load_env()

# Now import providers (after env is loaded)
from providers import (
    PROVIDERS,
    ProviderConfig,
    get_api_key,
    safe_api_call,
    get_provider_state,
    refresh_providers_from_env,
)

# Refresh providers to pick up env values
try:
    refresh_providers_from_env()
except Exception:
    pass


def _find_api_key_env_var(cfg: ProviderConfig) -> Optional[str]:
    """Return the name of the first env var that has a non-empty value, or None."""
    if cfg is None:
        return None
    for k in cfg.env_vars:
        v = os.getenv(k)
        if v and v.strip():
            return k
    return None


async def _probe_openrouter_models(base_url: str, api_key: str, timeout_s: float = 6.0) -> Dict[str, Any]:
    """
    Best-effort probe to distinguish 'model/permission' vs 'endpoint/auth' failures for OpenRouter.
    
    Calls GET /models/count (lightweight) to check if the API key is valid.
    Returns:
      - ok: True if 2xx
      - status: HTTP status code
      - body_snip: Redacted response body (max 300 chars)
    """
    result: Dict[str, Any] = {"ok": False, "status": None, "body_snip": "", "endpoint": ""}
    
    if not base_url or "openrouter.ai" not in base_url:
        result["body_snip"] = "not_openrouter"
        return result
    if not api_key:
        result["body_snip"] = "missing_api_key"
        return result
    
    url = base_url.rstrip("/") + "/models/count"
    result["endpoint"] = url
    headers = {"Authorization": f"Bearer {api_key}"}
    
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.get(url, headers=headers)
            result["status"] = r.status_code
            result["ok"] = 200 <= r.status_code < 300
            
            txt = ""
            try:
                txt = r.text or ""
            except Exception:
                try:
                    raw = await r.aread()
                    txt = raw.decode("utf-8", errors="replace")
                except Exception:
                    txt = ""
            
            txt = redact_secrets(txt).strip().replace("\n", " ")
            if len(txt) > 300:
                txt = txt[:300] + "…"
            result["body_snip"] = txt
            
    except httpx.TimeoutException:
        result["body_snip"] = "timeout"
    except Exception as e:
        result["body_snip"] = redact_secrets(str(e))[:200]
    
    return result


async def _make_direct_request(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_s: float,
) -> Dict[str, Any]:
    """
    Make a direct HTTP POST request and return structured result.
    Used to get detailed error info that safe_api_call might not expose.
    """
    result: Dict[str, Any] = {
        "ok": False,
        "status": None,
        "body_snip": "",
        "latency_s": None,
    }
    
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(url, headers=headers, json=payload)
            result["status"] = r.status_code
            result["latency_s"] = round(time.perf_counter() - t0, 3)
            result["ok"] = 200 <= r.status_code < 300
            
            txt = ""
            try:
                txt = r.text or ""
            except Exception:
                try:
                    raw = await r.aread()
                    txt = raw.decode("utf-8", errors="replace")
                except Exception:
                    txt = ""
            
            txt = redact_secrets(txt).strip().replace("\n", " ")
            if len(txt) > 500:
                txt = txt[:500] + "…"
            result["body_snip"] = txt
            
            if result["ok"]:
                # Try to parse and get the actual response
                try:
                    data = r.json()
                    choices = data.get("choices", [])
                    if choices:
                        content = choices[0].get("message", {}).get("content", "")
                        result["response_text"] = content[:200]
                except Exception:
                    pass
                    
    except httpx.TimeoutException:
        result["latency_s"] = round(time.perf_counter() - t0, 3)
        result["body_snip"] = "TIMEOUT"
    except httpx.ConnectError as e:
        result["latency_s"] = round(time.perf_counter() - t0, 3)
        result["body_snip"] = f"CONNECT_ERROR: {redact_secrets(str(e))[:200]}"
    except Exception as e:
        result["latency_s"] = round(time.perf_counter() - t0, 3)
        result["body_snip"] = f"ERROR: {redact_secrets(str(e))[:200]}"
    
    return result


async def ping_provider(pkey: str, timeout_s: float = 6.0, model_override: Optional[str] = None) -> Dict[str, Any]:
    """
    Ping a single provider and return detailed results.
    
    Semantics:
      - ok == True  => request succeeded (connectivity/auth/model reachable)
      - compliant == True => response matched expectation ("pong")
    
    Always includes diagnostic fields:
      - base_url: The provider's base URL
      - model: The resolved model name
      - api_key_env: Which env var provided the API key (or None)
      - error_detail: For failures, additional context
      - openrouter_probe: For OpenRouter failures, disambiguation probe result
    """
    cfg = PROVIDERS.get(pkey)
    
    # Base result structure with diagnostics
    base_result: Dict[str, Any] = {
        "provider": pkey,
        "ok": False,
        "compliant": False,
        "error": None,
        "latency_s": None,
        "model": None,
        "base_url": cfg.base_url if cfg else None,
        "api_key_env": None,
    }
    
    if not cfg:
        base_result["error"] = "not_configured"
        return base_result

    api_key_env = _find_api_key_env_var(cfg)
    base_result["api_key_env"] = api_key_env
    
    api_key = get_api_key(cfg.env_vars)
    if not api_key:
        missing_vars = ", ".join(cfg.env_vars)
        base_result["error"] = f"missing_key (set one of: {missing_vars} in .env)"
        base_result["model"] = cfg.model
        return base_result

    resolved_model = model_override or cfg.ping_model or cfg.model
    base_result["model"] = resolved_model
    
    if not resolved_model:
        model_env = f"{pkey}_MODEL"
        base_result["error"] = f"missing_model (set {model_env} in .env or use --model)"
        return base_result

    state, _detail = get_provider_state(pkey)
    if state == "EXHAUSTED":
        base_result["error"] = "exhausted (quota)"
        return base_result

    # Build the request directly for better error capture
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    
    # Add provider-specific headers
    if "openrouter.ai" in cfg.base_url:
        referer = (os.getenv("OPENROUTER_HTTP_REFERER") or "https://github.com/ai-council").strip()
        title = (os.getenv("OPENROUTER_X_TITLE") or "AI Council").strip()
        headers["HTTP-Referer"] = referer
        headers["X-Title"] = title
    
    if cfg.key == "HUGGINGFACE":
        bill_to = (os.getenv("HF_BILL_TO") or "").strip()
        if bill_to:
            headers["X-HF-Bill-To"] = bill_to

    # Build payload
    if cfg.kind == "gemini":
        # For Gemini, use safe_api_call since it has special handling
        t0 = time.perf_counter()
        try:
            res = await safe_api_call(
                pkey,
                prompt="Ping. Reply with exactly one word: pong",
                timeout_s=timeout_s,
                json_mode=False,
                use_cache=False,
                model_override=resolved_model,
            )
        except Exception as e:
            base_result["latency_s"] = round(time.perf_counter() - t0, 3)
            base_result["error"] = redact_secrets(str(e))
            return base_result
        
        dt = time.perf_counter() - t0
        base_result["latency_s"] = round(dt, 3)
        
        if not res.get("success"):
            base_result["error"] = redact_secrets(str(res.get("error", "unknown")))
            return base_result
        
        txt = (res.get("data") or res.get("text") or "").strip()
    else:
        # For OpenAI-compatible providers, make direct request for better diagnostics
        payload = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": "You must reply with exactly one word: pong (lowercase). No punctuation. No extra text."},
                {"role": "user", "content": "ping"},
            ],
            "temperature": 0.2,
            "max_tokens": 50,
        }
        
        direct_result = await _make_direct_request(url, headers, payload, timeout_s)
        base_result["latency_s"] = direct_result.get("latency_s")
        base_result["http_status"] = direct_result.get("status")
        
        if not direct_result["ok"]:
            status = direct_result.get("status")
            body_snip = direct_result.get("body_snip", "")
            
            # Classify the error
            if status == 404:
                base_result["error"] = f"HTTP 404 Not Found"
                base_result["error_detail"] = body_snip
                base_result["error_class"] = "ENDPOINT_OR_MODEL_NOT_FOUND"
            elif status == 401:
                base_result["error"] = f"HTTP 401 Unauthorized"
                base_result["error_detail"] = body_snip
                base_result["error_class"] = "AUTH_FAILED"
            elif status == 403:
                base_result["error"] = f"HTTP 403 Forbidden"
                base_result["error_detail"] = body_snip
                base_result["error_class"] = "PERMISSION_DENIED"
            elif status == 429:
                base_result["error"] = f"HTTP 429 Rate Limited"
                base_result["error_detail"] = body_snip
                base_result["error_class"] = "RATE_LIMITED"
            elif status and status >= 500:
                base_result["error"] = f"HTTP {status} Server Error"
                base_result["error_detail"] = body_snip
                base_result["error_class"] = "SERVER_ERROR"
            elif "TIMEOUT" in body_snip:
                base_result["error"] = "TIMEOUT"
                base_result["error_class"] = "TIMEOUT"
            elif "CONNECT_ERROR" in body_snip:
                base_result["error"] = body_snip
                base_result["error_class"] = "NETWORK_ERROR"
            else:
                base_result["error"] = body_snip or "unknown_error"
                base_result["error_class"] = "UNKNOWN"
            
            # For OpenRouter 4xx errors, run disambiguation probe
            if "openrouter.ai" in cfg.base_url and status and 400 <= status < 500:
                probe = await _probe_openrouter_models(cfg.base_url, api_key, timeout_s=min(8.0, timeout_s))
                base_result["openrouter_probe"] = probe
                
                # Add interpretation
                if probe.get("ok"):
                    base_result["probe_interpretation"] = "API key valid; issue is model-specific (model may not exist or may require payment)"
                elif probe.get("status") == 401:
                    base_result["probe_interpretation"] = "API key invalid or expired"
                elif probe.get("status") == 403:
                    base_result["probe_interpretation"] = "API key lacks permission"
                else:
                    base_result["probe_interpretation"] = f"Probe status {probe.get('status')}: {probe.get('body_snip', '')[:100]}"
            
            return base_result
        
        # Success - extract response text
        txt = direct_result.get("response_text", direct_result.get("body_snip", ""))
        if not txt and direct_result.get("body_snip"):
            # Try to parse from body_snip
            try:
                data = json.loads(direct_result["body_snip"])
                choices = data.get("choices", [])
                if choices:
                    txt = choices[0].get("message", {}).get("content", "")
            except Exception:
                txt = ""

    # Check compliance
    lower = txt.lower() if txt else ""
    compliant = (
        ("pong" in lower)
        and (len(lower) <= 200)
        and ("error" not in lower)
        and ("forbidden" not in lower)
    )
    preview = txt[:120].replace("\n", " ") if txt else ""

    base_result["ok"] = True
    base_result["compliant"] = bool(compliant)
    base_result["error"] = None if compliant else "unexpected_response"
    base_result["preview"] = preview
    
    return base_result


async def ping_providers(provider_keys: List[str], timeout_s: float = 6.0, model_override: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Ping multiple providers sequentially."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in provider_keys:
        out[p] = await ping_provider(p, timeout_s=timeout_s, model_override=model_override)
    return out


def format_table(results: Dict[str, Dict[str, Any]], verbose: bool = False) -> str:
    """Format results as a readable table."""
    lines = []
    
    if verbose:
        lines.append(f"{'Provider':<15} {'Status':<8} {'Latency':<10} {'Model':<45} {'Message'}")
        lines.append("-" * 130)
    else:
        lines.append(f"{'Provider':<15} {'Status':<8} {'Latency':<10} {'Message'}")
        lines.append("-" * 80)

    for pkey in sorted(results.keys()):
        r = results[pkey]
        if r.get("ok") and r.get("compliant"):
            status = "✅ OK"
        elif r.get("ok"):
            status = "⚠️ WEAK"
        else:
            status = "❌ FAIL"
        
        latency = f"{r.get('latency_s', '—')}s" if r.get('latency_s') is not None else "—"
        
        # Build message
        msg_parts = []
        if r.get("error"):
            msg_parts.append(str(r["error"])[:60])
        elif r.get("preview"):
            msg_parts.append(r["preview"][:40])
        
        # Add error class if present
        if r.get("error_class"):
            msg_parts.append(f"[{r['error_class']}]")
        
        msg = " ".join(msg_parts) or ""
        
        model = redact_secrets(str(r.get("model", "")))[:45] if verbose else ""
        
        if verbose:
            lines.append(f"{pkey:<15} {status:<8} {latency:<10} {model:<45} {msg}")
        else:
            lines.append(f"{pkey:<15} {status:<8} {latency:<10} {msg}")

    return "\n".join(lines)


def format_detailed_error(r: Dict[str, Any]) -> str:
    """Format detailed error info for a single provider result."""
    lines = []
    pkey = r.get("provider", "?")
    lines.append(f"\n{'='*60}")
    lines.append(f"Provider: {pkey}")
    lines.append(f"{'='*60}")
    lines.append(f"  base_url:    {r.get('base_url', 'N/A')}")
    lines.append(f"  model:       {r.get('model', 'N/A')}")
    lines.append(f"  api_key_env: {r.get('api_key_env', 'N/A')}")
    lines.append(f"  http_status: {r.get('http_status', 'N/A')}")
    lines.append(f"  error:       {r.get('error', 'N/A')}")
    
    if r.get("error_class"):
        lines.append(f"  error_class: {r['error_class']}")
    
    if r.get("error_detail"):
        detail = str(r["error_detail"])[:300]
        lines.append(f"  error_detail: {detail}")
    
    if r.get("openrouter_probe"):
        probe = r["openrouter_probe"]
        lines.append(f"  openrouter_probe:")
        lines.append(f"    endpoint:  {probe.get('endpoint', 'N/A')}")
        lines.append(f"    status:    {probe.get('status', 'N/A')}")
        lines.append(f"    ok:        {probe.get('ok', 'N/A')}")
        lines.append(f"    body_snip: {probe.get('body_snip', 'N/A')[:200]}")
    
    if r.get("probe_interpretation"):
        lines.append(f"  interpretation: {r['probe_interpretation']}")
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Ping AI Council providers to check connectivity and auth.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ping_providers.py --providers all --timeout 15
  python ping_providers.py -p ROUTER,COHERE --verbose
  python ping_providers.py -p ROUTER --model "openai/gpt-4o" --timeout 20
  python ping_providers.py --json results.json
        """
    )
    parser.add_argument(
        "-p", "--providers",
        type=str,
        default="all",
        help="Comma-separated list of providers or 'all' (default: all)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=12.0,
        help="Per-request timeout in seconds (default: 12)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Override model for the ping request (applies to all selected providers)"
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Number of attempts per provider (default: 1)"
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        metavar="PATH",
        help="Output results to JSON file"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Include model info in table output"
    )
    parser.add_argument(
        "--detailed-errors",
        action="store_true",
        help="Print detailed error info for failed providers"
    )

    args = parser.parse_args()

    # Determine providers to ping
    if args.providers.lower() == "all":
        provider_keys = sorted(PROVIDERS.keys())
    else:
        provider_keys = [p.strip().upper() for p in args.providers.split(",") if p.strip()]

    if not provider_keys:
        print("No providers specified.")
        sys.exit(1)

    model_str = f", model_override={args.model}" if args.model.strip() else ""
    print(f"Pinging {len(provider_keys)} providers (timeout={args.timeout}s, attempts={args.attempts}{model_str})...")
    print()

    # Run pings
    all_results: Dict[str, Dict[str, Any]] = {}
    for attempt in range(1, args.attempts + 1):
        if args.attempts > 1:
            print(f"--- Attempt {attempt}/{args.attempts} ---")
        
        results = asyncio.run(ping_providers(provider_keys, timeout_s=args.timeout, model_override=(args.model.strip() or None)))
        
        for pkey, r in results.items():
            # Keep best result (ok > not ok, compliant > not compliant)
            prev = all_results.get(pkey)
            if prev is None:
                all_results[pkey] = r
            elif r.get("ok") and r.get("compliant"):
                all_results[pkey] = r
            elif r.get("ok") and not prev.get("ok"):
                all_results[pkey] = r

    # Print table
    print(format_table(all_results, verbose=args.verbose))
    print()

    # Summary
    ok_count = sum(1 for r in all_results.values() if r.get("ok"))
    compliant_count = sum(1 for r in all_results.values() if r.get("ok") and r.get("compliant"))
    print(f"Summary: {ok_count}/{len(all_results)} reachable, {compliant_count}/{len(all_results)} fully compliant")

    # Detailed errors
    if args.detailed_errors:
        failed = [r for r in all_results.values() if not r.get("ok")]
        if failed:
            print("\n" + "="*60)
            print("DETAILED ERROR INFO")
            print("="*60)
            for r in failed:
                print(format_detailed_error(r))

    # JSON output
    if args.json:
        # Ensure all values are JSON-serializable
        json_results = {}
        for k, v in all_results.items():
            json_results[k] = {
                key: val for key, val in v.items()
                if val is None or isinstance(val, (str, int, float, bool, list, dict))
            }
        
        with open(args.json, "w") as f:
            json.dump(json_results, f, indent=2)
        print(f"Results written to {args.json}")

    # Exit code: 0 if all ok, 1 if any failed
    sys.exit(0 if ok_count == len(all_results) else 1)


if __name__ == "__main__":
    main()
