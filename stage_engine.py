from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import inspect as _inspect


@dataclass(frozen=True)
class StageEnv:
    """Dependency bundle for stage execution.

    This is intentionally explicit to avoid import cycles:
    runtime builds a StageEnv after defining providers, health/key functions,
    safe_api_call, telemetry, and JSON helpers.
    """
    providers: Dict[str, Any]
    get_api_key: Callable[[List[str]], Optional[str]]
    is_provider_healthy: Callable[[str], bool]
    is_provider_stage_capable: Callable[[str, str, bool], bool]
    record_stage_parse_failure: Callable[[str, str, bool, Optional[str]], None]
    safe_api_call: Callable[..., Any]
    telem: Callable[..., Any]
    redact_secrets: Callable[[str], str]
    strip_json_fences: Callable[[str], str]
    max_error_len: int


def active_candidates(
    env: StageEnv,
    candidates: List[str],
    *,
    stage_name: Optional[str] = None,
    json_mode: bool = False,
    allow_router_fallback: bool = False,
) -> List[str]:
    """Filter provider keys to the currently-usable set (key present + not in cooldown/exhausted).

    Important: The fallback to ROUTER is *opt-in* via allow_router_fallback to avoid accidentally
    routing stages through a provider they didn't intend to use.
    """
    out: List[str] = []
    for p in candidates:
        if p not in env.providers:
            continue
        cfg = env.providers[p]
        # Require a model to be configured; otherwise we'd fail later inside safe_api_call.
        model = getattr(cfg, "model", None)
        if not isinstance(model, str) or not model.strip():
            continue
        if not env.get_api_key(cfg.env_vars):
            continue
        if not env.is_provider_healthy(p):
            continue
        if json_mode and stage_name:
            try:
                if not env.is_provider_stage_capable(p, stage_name, True):
                    continue
            except Exception:
                pass
        out.append(p)

    if not out and allow_router_fallback and "ROUTER" in env.providers:
        cfg = env.providers["ROUTER"]
        model = getattr(cfg, "model", None)
        if not isinstance(model, str) or not model.strip():
            return out
        if env.get_api_key(cfg.env_vars) and env.is_provider_healthy("ROUTER"):
            if json_mode and stage_name:
                try:
                    if not env.is_provider_stage_capable("ROUTER", stage_name, True):
                        return out
                except Exception:
                    pass

            out.append("ROUTER")

    return out


async def run_stage(
    env: StageEnv,
    *,
    stage_name: str,
    messages: Optional[List[Dict[str, str]]] = None,
    prompt: Optional[str] = None,
    candidates: List[str],
    timeout_s: float,
    json_mode: bool = False,
    use_cache: bool = True,
    allow_router_fallback: bool = False,
    per_provider_attempts: int = 1,
    parser: Optional[Callable[..., Any]] = None,
    call_args_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Tuple[Optional[Any], Optional[str], str]:
    """Unified stage executor.

    Returns: (value, provider_key, error_string). If successful, error_string is "".

    Supports:
    - provider iteration + health/key filtering
    - optional per-provider attempts (for "soft retry" style stages)
    - json fence stripping when json_mode=True
    - parser with flexible signature: parser(text), parser(text, provider), parser(text, provider, attempt)
    - call_args_fn(provider, attempt) -> kwargs to override prompt/messages/timeout/json_mode/use_cache
    """
    active = active_candidates(env, candidates, stage_name=stage_name, json_mode=json_mode, allow_router_fallback=allow_router_fallback)
    if not active:
        return None, None, "no_candidates"

    if call_args_fn is None and messages is None and prompt is None:
        return None, None, "no_call_payload"

    parser_n = 0
    if parser is not None:
        try:
            parser_n = len(_inspect.signature(parser).parameters)
        except Exception:
            parser_n = 1

    call_n = 0
    if call_args_fn is not None:
        try:
            call_n = len(_inspect.signature(call_args_fn).parameters)
        except Exception:
            call_n = 1

    last_err = ""

    for prov in active:
        for attempt in range(max(1, per_provider_attempts)):
            call_kwargs: Dict[str, Any] = {}
            if call_args_fn is not None:
                try:
                    if call_n >= 2:
                        call_kwargs = call_args_fn(prov, attempt) or {}
                    else:
                        call_kwargs = call_args_fn(prov) or {}
                except Exception as e:
                    last_err = f"call_args_failed:{type(e).__name__}:{e}"
                    continue

            # Allow call_args_fn to override the payload; otherwise use provided messages/prompt.
            call_messages = call_kwargs.pop("messages", messages)
            call_prompt = call_kwargs.pop("prompt", prompt)

            call_timeout_s = float(call_kwargs.pop("timeout_s", timeout_s))
            call_json_mode = bool(call_kwargs.pop("json_mode", json_mode))
            call_use_cache = bool(call_kwargs.pop("use_cache", use_cache))

            try:
                res = await env.safe_api_call(
                    prov,
                    messages=call_messages,
                    prompt=call_prompt,
                    **call_kwargs,
                    timeout_s=call_timeout_s,
                    json_mode=call_json_mode,
                    use_cache=call_use_cache,
                )
            except Exception as e:
                last_err = f"call_exception:{type(e).__name__}:{e}"
                continue

            if not res.get("success"):
                last_err = str(res.get("error") or "call_failed")
                continue

            text = (res.get("data") or res.get("text") or "").strip()

            if parser is not None:
                inp = env.strip_json_fences(text) if call_json_mode else text
                try:
                    if parser_n >= 3:
                        val = parser(inp, prov, attempt)
                    elif parser_n == 2:
                        val = parser(inp, prov)
                    else:
                        val = parser(inp)
                    return val, prov, ""
                except Exception as e:
                    last_err = f"parse_failed:{type(e).__name__}:{e}"
                    soft = str(e).startswith("soft_retry:")
                    if call_json_mode and stage_name and not soft:
                        try:
                            env.record_stage_parse_failure(prov, stage_name, True, str(e))
                        except Exception:
                            pass
                    # soft_retry is a special signaling convention used by some stages
                    if not soft:
                        env.telem(
                            f"{stage_name}_PARSE_FAIL",
                            provider=prov,
                            error=env.redact_secrets(str(e))[: env.max_error_len],
                        )
                    continue

            return text, prov, ""

    env.telem(
        f"{stage_name}_FAILED",
        error=env.redact_secrets(last_err)[: env.max_error_len] if last_err else "",
    )
    return None, None, last_err
