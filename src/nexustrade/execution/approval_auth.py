"""Server-side cryptographic manual-approval authorization registry.

Prevents untrusted callers from authorizing external paper-broker orders (such
as ``AlpacaBackend``) by injecting metadata flags like ``manual_approval_confirmed``
or ``approved_by_user``. Only the server-side manual-approval handler can issue
an opaque, single-use, expiring authorization token cryptographically bound to
the exact SHA-256 fingerprint of the approved order.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from nexustrade.core.models import Order

# Metadata keys that callers must never be allowed to inject to simulate approval.
UNTRUSTED_APPROVAL_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "manual_approval_confirmed",
        "approved_by_user",
        "approval_token",
        "_approval_token",
        "approved_by",
        "approved_at",
    }
)


class ApprovalAuthorizationError(RuntimeError):
    """Raised when an external order lacks a valid, unconsumed server-side approval."""


def strip_untrusted_approval_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return a shallow copy of *metadata* with caller-injectable approval keys removed."""
    if not metadata:
        return {}
    return {
        k: v
        for k, v in metadata.items()
        if str(k).strip().lower() not in UNTRUSTED_APPROVAL_METADATA_KEYS
    }


def compute_order_fingerprint(order: Order) -> str:
    """Compute a deterministic SHA-256 fingerprint binding an approval to an exact order."""
    meta = order.metadata or {}
    payload = {
        "symbol": order.symbol.strip().upper(),
        "side": order.side.value.lower(),
        "order_type": order.order_type.value.lower(),
        "quantity": round(float(order.quantity), 8),
        "price": round(float(order.price), 8) if order.price is not None else None,
        "stop_loss": round(float(order.stop_loss), 8) if order.stop_loss is not None else None,
        "take_profit": round(float(order.take_profit), 8)
        if order.take_profit is not None
        else None,
        "time_in_force": (order.time_in_force or "DAY").upper(),
        "client_order_id": str(meta.get("client_order_id"))
        if meta.get("client_order_id")
        else None,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class ApprovalAuthorization:
    """Server-side approval record bound to one exact pending order."""

    token: str
    approval_id: str
    order_fingerprint: str
    symbol: str
    approved_by: str
    approved_at: datetime
    expires_at: datetime
    revoked: bool = False
    revoked_reason: str | None = None
    consumed: bool = False
    consumed_at: datetime | None = None


class ApprovalAuthorizationRegistry:
    """Thread-safe server-side registry issuing single-use order approvals."""

    def __init__(self, *, default_ttl_seconds: float = 120.0) -> None:
        self._lock = threading.RLock()
        self._default_ttl_seconds = max(1.0, float(default_ttl_seconds))
        self._by_token: dict[str, ApprovalAuthorization] = {}
        self._by_approval_id: dict[str, str] = {}
        self._audit: deque[dict[str, Any]] = deque(maxlen=500)

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._audit)

    def _record_audit(
        self, event_type: str, auth: ApprovalAuthorization | None, detail: str
    ) -> None:
        self._audit.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "event_type": event_type,
                "approval_id": auth.approval_id if auth else None,
                "symbol": auth.symbol if auth else None,
                "approved_by": auth.approved_by if auth else None,
                "order_fingerprint": auth.order_fingerprint if auth else None,
                "detail": detail,
            }
        )

    def issue_approval(
        self,
        order: Order,
        *,
        approval_id: str,
        approved_by: str = "authenticated_user",
        ttl_seconds: float | None = None,
        now: datetime | None = None,
    ) -> str:
        """Issue a single-use opaque authorization token bound to *order*'s exact fingerprint."""
        clean_id = (approval_id or "").strip()
        if not clean_id:
            raise ValueError("approval_id must be non-empty")
        ts = (now or datetime.now(UTC)).astimezone(UTC)
        ttl = self._default_ttl_seconds if ttl_seconds is None else max(0.0, float(ttl_seconds))
        token = secrets.token_urlsafe(32)
        fp = compute_order_fingerprint(order)

        with self._lock:
            if clean_id in self._by_approval_id:
                raise ApprovalAuthorizationError(
                    f"Approval ID {clean_id!r} already has an issued authorization token."
                )
            auth = ApprovalAuthorization(
                token=token,
                approval_id=clean_id,
                order_fingerprint=fp,
                symbol=order.symbol.strip().upper(),
                approved_by=(approved_by or "authenticated_user").strip(),
                approved_at=ts,
                expires_at=ts + timedelta(seconds=ttl),
            )
            self._by_token[token] = auth
            self._by_approval_id[clean_id] = token
            self._record_audit((
                "approval_issued"
            ), auth, f"Issued server-side approval for {auth.symbol}")
            return token

    def revoke(
        self,
        *,
        token: str | None = None,
        approval_id: str | None = None,
        reason: str = "Revoked",
    ) -> bool:
        """Revoke an issued approval token so it can no longer authorize submission."""
        with self._lock:
            key = token
            if key is None and approval_id is not None:
                key = self._by_approval_id.get(approval_id)
            if key is None or key not in self._by_token:
                return False
            auth = self._by_token[key]
            auth.revoked = True
            auth.revoked_reason = reason
            self._record_audit("approval_revoked", auth, reason)
            return True

    def verify_and_consume(
        self,
        token: str | None,
        order: Order,
        *,
        now: datetime | None = None,
    ) -> ApprovalAuthorization:
        """Atomically verify and consume *token* for the exact *order* fingerprint."""
        if not token or not isinstance(token, str):
            with self._lock:
                self._record_audit(
                    "approval_rejected",
                    None,
                    f"Missing server-side approval token for {order.symbol}",
                )
            raise ApprovalAuthorizationError(
                "Missing server-side manual approval token; untrusted metadata flags cannot "
                "authorize Alpaca orders."
            )

        ts = (now or datetime.now(UTC)).astimezone(UTC)
        with self._lock:
            auth = self._by_token.get(token)
            if auth is None:
                self._record_audit(
                    "approval_rejected",
                    None,
                    f"Unknown approval token presented for {order.symbol}",
                )
                raise ApprovalAuthorizationError("Invalid or unrecognized manual approval token.")

            if auth.revoked:
                self._record_audit(
                    "approval_rejected",
                    auth,
                    f"Attempted use of revoked approval: {auth.revoked_reason}",
                )
                raise ApprovalAuthorizationError(
                    f"Manual approval {auth.approval_id!r} has been revoked "
                    f"({auth.revoked_reason})."
                )

            if auth.consumed:
                self._record_audit(
                    "approval_rejected",
                    auth,
                    "Attempted reuse of already-consumed approval token",
                )
                raise ApprovalAuthorizationError(
                    f"Manual approval {auth.approval_id!r} has already been consumed and cannot be "
                    "reused."
                )

            if ts > auth.expires_at:
                self._record_audit(
                    "approval_rejected",
                    auth,
                    "Attempted use of expired approval token",
                )
                raise ApprovalAuthorizationError(
                    f"Manual approval {auth.approval_id!r} has expired."
                )

            actual_fp = compute_order_fingerprint(order)
            if actual_fp != auth.order_fingerprint:
                self._record_audit(
                    "approval_rejected",
                    auth,
                    f"Order fingerprint mismatch (expected={auth.order_fingerprint[:12]}, "
                    f"got={actual_fp[:12]})",
                )
                raise ApprovalAuthorizationError(
                    f"Order does not match approved snapshot for {auth.approval_id!r} "
                    "(post-approval modification rejected)."
                )

            auth.consumed = True
            auth.consumed_at = ts
            self._record_audit(
                "approval_consumed",
                auth,
                f"Verified and consumed approval for {auth.symbol}",
            )
            return auth
