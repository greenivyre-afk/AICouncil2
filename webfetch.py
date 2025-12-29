from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from utils import redact_secrets, sanitize_for_output


# --- Fetch reliability knobs ---
# Try at most this many resolved public IPs per hop to avoid timeout multiplication.
MAX_IP_ATTEMPTS = 4
# Keep per-IP attempt timeout from getting too tiny; this is a floor, not a budget.
MIN_PER_IP_TIMEOUT_S = 1.5

def normalize_url(url: str) -> str:
    """
    Normalize common URL forms:
      - Trim whitespace
      - Default scheme to https if missing
      - Preserve path (default "/")
      - Normalize query ordering minimally (stable)
    """
    raw = (url or "").strip()
    if not raw:
        return raw
    if "://" not in raw:
        raw = "https://" + raw
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc
    path = parts.path or "/"
    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    query = urlencode(query_pairs)
    return urlunsplit((scheme, netloc, path, query, ""))


def host_allowed_by_suffix(host: str, allowed_suffixes: Tuple[str, ...]) -> bool:
    """Allowlist check for host suffixes (lowercased).

    Exact match is allowed. Subdomains are allowed only via dot-boundary:
    - allowed: example.com
      allows: example.com, a.example.com
      blocks: badexample.com
    Empty list => allow all.
    """
    if not allowed_suffixes:
        return True
    h = (host or "").strip(".").lower()
    for s in allowed_suffixes:
        s2 = (s or "").strip(".").lower()
        if not s2:
            continue
        if h == s2 or h.endswith("." + s2):
            return True
    return False



def ip_is_private(ip: str) -> bool:
    """Treat any non-public destination as blocked for SSRF defense."""
    try:
        addr = ipaddress.ip_address(ip)
        return bool(
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        )
    except Exception:
        return True


async def resolve_host(host: str, *, timeout_s: float = 5.0) -> List[str]:
    """
    Non-blocking DNS resolution suitable for async event loops.

    Uses asyncio loop.getaddrinfo() to avoid blocking the event loop.
    """
    ips: List[str] = []
    if not host:
        return ips

    try:
        # If it's already an IP literal, avoid DNS entirely.
        try:
            ipaddress.ip_address(host)
            return [host]
        except Exception:
            pass

        loop = asyncio.get_running_loop()
        infos = await asyncio.wait_for(loop.getaddrinfo(host, None), timeout=timeout_s)
        for fam, _, _, _, sockaddr in infos:
            if fam in (socket.AF_INET, socket.AF_INET6):
                ip = sockaddr[0]
                if ip and ip not in ips:
                    ips.append(ip)
    except asyncio.TimeoutError:
        return []
    except Exception:
        return []
    return ips


async def validate_url(
    url: str,
    *,
    require_https: bool,
    allowed_suffixes: Tuple[str, ...],
    dns_timeout_s: float = 5.0,
) -> Tuple[bool, str, str, str, Optional[int], str, List[str]]:
    """
    Validate a URL for SSRF-safe fetching.

    Returns:
      ok, reason, normalized_url, host, port, scheme, resolved_ips
    """
    try:
        norm = normalize_url(url)
        parts = urlsplit(norm)
        scheme = (parts.scheme or "").lower()

        if require_https and scheme != "https":
            return False, "require_https", norm, "", parts.port, scheme, []

        host = (parts.hostname or "").strip().lower()
        if not host or host.endswith(".local"):
            return False, "invalid_host", norm, host, parts.port, scheme, []

        if not host_allowed_by_suffix(host, allowed_suffixes):
            return False, "host_suffix", norm, host, parts.port, scheme, []

        # Literal IPs: block if private without DNS.
        try:
            ipaddress.ip_address(host)
            if ip_is_private(host):
                return False, "private_ip", norm, host, parts.port, scheme, []
            return True, "ok", norm, host, parts.port, scheme, [host]
        except Exception:
            pass

        ips = await resolve_host(host, timeout_s=dns_timeout_s)
        if not ips:
            return False, "dns_failed", norm, host, parts.port, scheme, []

        for ip in ips:
            if ip_is_private(ip):
                return False, "private_ip", norm, host, parts.port, scheme, []

        return True, "ok", norm, host, parts.port, scheme, ips
    except Exception:
        return False, "parse_failed", url, "", None, "", []


async def safe_fetch(
    url: str,
    *,
    timeout_s: float,
    require_https: bool,
    allowed_suffixes: Tuple[str, ...],
    max_redirects: int = 5,
    max_bytes: int = 1_500_000,
    user_agent: str = "AI-Council-WebGrounder/1.0",
) -> Optional[Dict[str, Any]]:
    """
    SSRF-hardened fetch with DNS-rebinding and redirect defense.

    Key defenses:
      - Validate scheme + suffix allowlist per hop
      - Resolve host per hop, reject private/loopback/link-local/etc
      - Pin the TCP destination to a resolved IP (defeats DNS rebinding)
      - Re-validate every redirect target
      - Cap bytes read
    """
    current = normalize_url(url)
    client_timeout = httpx.Timeout(timeout_s)

    async with httpx.AsyncClient(timeout=client_timeout, follow_redirects=False) as client:
        for _hop in range(max_redirects + 1):
            ok, reason, norm, host, port, scheme, ips = await validate_url(
                current,
                require_https=require_https,
                allowed_suffixes=allowed_suffixes,
            )
            if not ok:
                return {
                    "final_url": redact_secrets(norm),
                    "status_code": 0,
                    "headers": {},
                    "content": b"",
                    "blocked_reason": reason,
                }


            # Pin to a validated IP. Prefer IPv4 when available, but try all resolved IPs.
            parts = urlsplit(norm)
            pinned_port = parts.port
            if pinned_port is None:
                pinned_port = 443 if scheme == "https" else 80

            headers = {
                "Host": host,
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            }

            last_err: Optional[Exception] = None
            resp: Optional[httpx.Response] = None

            # getaddrinfo ordering can return IPv6 first; try IPv4 first for better reachability in IPv4-only environments.
            ordered_ips = sorted(ips, key=lambda x: 1 if ":" in x else 0)
            # Only try a small number of IPs per hop to avoid multiplying timeouts on multi-homed domains.
            ips_to_try = []
            for _ip in ordered_ips:
                # Paranoia: validate_url() should have already blocked private IPs.
                if ip_is_private(_ip):
                    continue
                ips_to_try.append(_ip)
                if len(ips_to_try) >= MAX_IP_ATTEMPTS:
                    break

            loop = asyncio.get_running_loop()
            budget_start = loop.time()
            for i, ip in enumerate(ips_to_try):
                # Remaining timeout budget for this hop (best-effort).
                elapsed = loop.time() - budget_start
                remaining = max(0.1, timeout_s - elapsed)
                attempts_left = max(1, len(ips_to_try) - i)
                per_ip_timeout_s = min(remaining, max(MIN_PER_IP_TIMEOUT_S, remaining / attempts_left))

                bracket_ip = f"[{ip}]" if ":" in ip else ip
                pinned_netloc = f"{bracket_ip}:{pinned_port}"
                pinned_url = urlunsplit((scheme, pinned_netloc, parts.path or "/", parts.query, ""))

                try:
                    resp = await client.get(
                        pinned_url,
                        timeout=httpx.Timeout(per_ip_timeout_s),
                        headers=headers,
                        # Preserve TLS SNI for HTTPS even though we connect to an IP.
                        extensions={"sni_hostname": host} if scheme == "https" else None,
                    )
                    break
                except Exception as e:
                    last_err = e
                    resp = None
                    continue

            if resp is None:
                return {
                    "final_url": redact_secrets(norm),
                    "status_code": 0,
                    "headers": {},
                    "content": b"",
                    "blocked_reason": f"fetch_error:{type(last_err).__name__}" if last_err else "fetch_error:unknown",
                }

            status = int(resp.status_code or 0)
            resp_headers = dict(resp.headers or {})

            # Manual redirect handling so each hop is re-validated.
            if status in (301, 302, 303, 307, 308):
                loc = resp_headers.get("Location") or resp_headers.get("location")
                if not loc:
                    return {
                        "final_url": redact_secrets(norm),
                        "status_code": status,
                        "headers": sanitize_for_output(resp_headers, max_len=2000),
                        "content": b"",
                        "blocked_reason": "redirect_missing_location",
                    }
                current = normalize_url(urljoin(norm, loc))
                continue

            # Read body with cap.
            content = bytearray()
            try:
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    content.extend(chunk)
                    if len(content) >= max_bytes:
                        break
            except Exception:
                # Still return what we got; caller can decide.
                pass

            return {
                "final_url": redact_secrets(norm),
                "status_code": status,
                "headers": sanitize_for_output(resp_headers, max_len=2000),
                "content": bytes(content),
            }

    # Too many redirects
    return {
        "final_url": redact_secrets(normalize_url(url)),
        "status_code": 0,
        "headers": {},
        "content": b"",
        "blocked_reason": "too_many_redirects",
    }