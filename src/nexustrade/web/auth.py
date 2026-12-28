"""API authentication helpers for sensitive NexusTrade endpoints.

Security model:
- When ``NEXUSTRADE_API_TOKEN`` is configured, sensitive read, mutating, and
  resource-consuming endpoints require a matching token via
  ``Authorization: Bearer <token>`` or ``X-API-Key: <token>``
  (constant-time comparison via ``hmac.compare_digest``).
- When ``NEXUSTRADE_API_TOKEN`` is unset, endpoints **fail closed** (HTTP 401)
  unless the operator explicitly enables local-only development access with
  ``NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL=1`` (restricted to loopback clients).
- ``GET /config/raw`` remains separately gated behind ``require_raw_config_access``:
  it requires either a valid ``NEXUSTRADE_API_TOKEN`` or an explicit
  ``NEXUSTRADE_ALLOW_RAW_CONFIG=1`` opt-in from a loopback client.
"""

from __future__ import annotations

import hashlib
import hmac
import os

from fastapi import Header, HTTPException, Request

_TRUTHY = {"1", "true", "yes", "on"}
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _is_truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _is_loopback_request(request: Request | None) -> bool:
    if request is None or request.client is None or not request.client.host:
        return False
    return request.client.host.strip().lower() in _LOOPBACK_HOSTS


def _extract_presented_token(
    authorization: str | None,
    x_api_key: str | None,
) -> str | None:
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return None


def _tokens_match(presented: str | None, expected: str) -> bool:
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


async def require_api_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforce bearer/API-key auth; fail closed unless local-only opt-in is set."""
    expected = os.environ.get("NEXUSTRADE_API_TOKEN", "").strip()
    if expected:
        presented = _extract_presented_token(authorization, x_api_key)
        if not _tokens_match(presented, expected):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API authentication token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return

    if _is_truthy_env("NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL"):
        if _is_loopback_request(request):
            return
        raise HTTPException(
            status_code=403,
            detail=(
                "NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL only permits loopback clients. "
                "Configure NEXUSTRADE_API_TOKEN for non-local access."
            ),
        )

    raise HTTPException(
        status_code=401,
        detail=(
            "API authentication is required. Configure NEXUSTRADE_API_TOKEN and pass "
            "Authorization: Bearer <token> or X-API-Key: <token>, or explicitly set "
            "NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL=1 for local loopback development."
        ),
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_authenticated_identity(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> str:
    """Resolve a non-secret, server-verified approver identity from API auth.

    Never reads caller-supplied body metadata or untrusted user-name headers.
    """
    expected = os.environ.get("NEXUSTRADE_API_TOKEN", "").strip()
    if expected:
        presented = _extract_presented_token(authorization, x_api_key)
        if not _tokens_match(presented, expected):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API authentication token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        digest = hashlib.sha256((presented or "").encode("utf-8")).hexdigest()[:12]
        return f"api_token:{digest}"

    if _is_truthy_env("NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL") and _is_loopback_request(request):
        return "local_loopback"

    raise HTTPException(
        status_code=401,
        detail="Authentication required to resolve approver identity.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_raw_config_access(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Fail-closed guard for unredacted ``GET /config/raw``."""
    expected = os.environ.get("NEXUSTRADE_API_TOKEN", "").strip()
    if expected:
        presented = _extract_presented_token(authorization, x_api_key)
        if not _tokens_match(presented, expected):
            raise HTTPException(
                status_code=401,
                detail="Authentication required to access raw configuration.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return

    if _is_truthy_env("NEXUSTRADE_ALLOW_RAW_CONFIG") and _is_loopback_request(request):
        return

    raise HTTPException(
        status_code=403,
        detail=(
            "Raw unredacted configuration is disabled by default. "
            "Set NEXUSTRADE_API_TOKEN (and authenticate) or explicitly set "
            "NEXUSTRADE_ALLOW_RAW_CONFIG=1 on a trusted local loopback host."
        ),
    )
