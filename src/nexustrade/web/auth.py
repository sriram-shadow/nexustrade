"""API authentication helpers for sensitive NexusTrade endpoints.

Backward-compatible by default for local development:
- When ``NEXUSTRADE_API_TOKEN`` is configured, sensitive mutating endpoints and
  ``/config/raw`` require a matching token via ``Authorization: Bearer <token>``
  or ``X-API-Key: <token>`` (constant-time comparison via ``hmac.compare_digest``).
- When ``NEXUSTRADE_API_TOKEN`` is unset:
  - Normal sensitive endpoints remain accessible for local single-user dev.
  - ``GET /config/raw`` fails closed with HTTP 403 unless
    ``NEXUSTRADE_ALLOW_RAW_CONFIG=1`` is explicitly set.
"""

from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException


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
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforce bearer/API-key auth when ``NEXUSTRADE_API_TOKEN`` is configured."""
    expected = os.environ.get("NEXUSTRADE_API_TOKEN", "").strip()
    if not expected:
        return
    presented = _extract_presented_token(authorization, x_api_key)
    if not _tokens_match(presented, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def require_raw_config_access(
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

    allow_raw = os.environ.get("NEXUSTRADE_ALLOW_RAW_CONFIG", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if not allow_raw:
        raise HTTPException(
            status_code=403,
            detail=(
                "Raw unredacted configuration is disabled by default. "
                "Set NEXUSTRADE_API_TOKEN (and authenticate) or explicitly set "
                "NEXUSTRADE_ALLOW_RAW_CONFIG=1 on a trusted local network."
            ),
        )
