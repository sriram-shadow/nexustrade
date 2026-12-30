"""Alpaca Paper Trading broker backend (strictly paper-only).

Uses Alpaca Paper Trading API v2 over ``httpx`` (zero mandatory ``alpaca-py``
dependency). Enforces:
- Paper endpoint ONLY (``https://paper-api.alpaca.markets``); live URLs and
  ``paper=False`` are unconditionally rejected.
- Mandatory manual approval check before order submission.
- Deterministic ``client_order_id`` idempotency.
- Honest fill reporting (never fabricates full fills for open/partial orders).
- Explicit reconciliation against NexusTrade's authoritative internal ledger
  (never creates a competing authoritative paper ledger).
- Secret redaction in all logs, errors, and status output.
"""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from nexustrade.core.interfaces import BrokerBackendInterface
from nexustrade.core.models import Fill, Order, OrderSide, OrderStatus, Position
from nexustrade.execution.approval_auth import (
    ApprovalAuthorization,
    ApprovalAuthorizationError,
    ApprovalAuthorizationRegistry,
)

logger = logging.getLogger(__name__)

_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
_ALLOWED_PAPER_HOSTS = frozenset({"paper-api.alpaca.markets"})


def _redact(text: str, *secrets: str) -> str:
    cleaned = str(text)
    for sec in secrets:
        if sec and len(sec) >= 4:
            cleaned = cleaned.replace(sec, "***REDACTED***")
    return cleaned


def _parse_utc(raw: Any) -> datetime:
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        except ValueError:
            pass
    return datetime.now(UTC)


class AlpacaBackend(BrokerBackendInterface):
    """Optional external Alpaca Paper Trading adapter behind BrokerBackendInterface.

    NexusTrade's SQLite-backed :class:`RealisticPaperTradingEngine` remains the
    single authoritative internal account/risk ledger. This adapter routes only
    explicitly approved paper orders to Alpaca's paper endpoint and exposes
    reconciliation against internal state.
    """

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        paper: bool = True,
        *,
        base_url: str | None = None,
        timeout_seconds: float = 15.0,
        require_manual_approval: bool = True,
        approval_registry: ApprovalAuthorizationRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if paper is not True:
            raise ValueError(
                "AlpacaBackend is strictly paper-trading only; live trading (paper=False) is "
                "prohibited."
            )

        resolved_url = str(base_url or _PAPER_BASE_URL).rstrip("/")
        parsed = urlparse(resolved_url)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _ALLOWED_PAPER_HOSTS:
            raise ValueError(
                f"AlpacaBackend refuses non-paper endpoint {resolved_url!r}; "
                "only https://paper-api.alpaca.markets is allowed."
            )

        if not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
            raise ValueError("timeout_seconds must be a finite positive number")

        self._api_key = str(
            api_key or os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID") or ""
        ).strip()
        self._secret_key = str(
            secret_key or os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or ""
        ).strip()
        self._paper = True
        self._base_url = resolved_url
        self._timeout_seconds = float(timeout_seconds)
        self._require_manual_approval = bool(require_manual_approval)
        self._approval_registry = approval_registry or ApprovalAuthorizationRegistry()
        self._external_client = http_client

        # Bounded local idempotency cache & non-secret audit trail
        self._submitted_by_client_id: dict[str, Fill] = {}
        self._audit_events: deque[dict[str, Any]] = deque(maxlen=500)
        self._last_error: str | None = None

    def __repr__(self) -> str:
        return (
            f"AlpacaBackend(paper=True, base_url={self._base_url!r}, "
            f"configured={self.is_configured})"
        )

    # -- properties ----------------------------------------------------------

    @property
    def name(self) -> str:
        return "alpaca"

    @property
    def is_paper(self) -> bool:
        return True

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity"]

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._secret_key)

    @property
    def approval_registry(self) -> ApprovalAuthorizationRegistry:
        return self._approval_registry

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def audit_events(self) -> list[dict[str, Any]]:
        return list(self._audit_events)

    def status_snapshot(self) -> dict[str, Any]:
        """Return safe non-secret broker status metadata."""
        return {
            "broker": "alpaca",
            "mode": "paper_only",
            "paper": True,
            "endpoint": self._base_url,
            "configured": self.is_configured,
            "supported_markets": self.supported_markets,
            "require_manual_approval": self._require_manual_approval,
            "last_error": self._last_error,
        }

    # -- internals -----------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._secret_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _ensure_credentials(self) -> None:
        if not self.is_configured:
            msg = (
                "Alpaca paper-broker credentials not configured (set ALPACA_API_KEY and "
                "ALPACA_SECRET_KEY)."
            )
            self._last_error = msg
            raise RuntimeError(msg)

    def _record_audit(self, event_type: str, detail: str, **extra: Any) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "broker": "alpaca",
            "paper": True,
            "event_type": event_type,
            "detail": _redact(detail, self._api_key, self._secret_key),
            **extra,
        }
        self._audit_events.append(entry)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        self._ensure_credentials()
        url = f"{self._base_url}{path}"
        try:
            if self._external_client is not None:
                resp = await self._external_client.request(
                    method,
                    url,
                    json=json_body,
                    params=params,
                    headers=self._headers(),
                    timeout=self._timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    resp = await client.request(
                        method,
                        url,
                        json=json_body,
                        params=params,
                        headers=self._headers(),
                    )
            return resp
        except httpx.HTTPError as exc:
            safe_err = _redact(str(exc), self._api_key, self._secret_key)
            self._last_error = f"Alpaca paper-broker network error: {safe_err}"
            self._record_audit("network_error", self._last_error, method=method, path=path)
            raise RuntimeError(self._last_error) from exc

    def _order_response_to_fill(
        self, data: dict[str, Any], fallback_symbol: str, fallback_side: OrderSide
    ) -> Fill:
        raw_status = str(data.get("status") or "pending")
        filled_qty = float(data.get("filled_qty") or 0.0)
        avg_price = float(data.get("filled_avg_price") or 0.0)
        side_str = str(data.get("side") or fallback_side.value).lower()
        side = OrderSide.BUY if side_str == "buy" else OrderSide.SELL
        ts = _parse_utc(data.get("filled_at") or data.get("updated_at") or data.get("submitted_at"))
        return Fill(
            order_id=str(data.get("id") or ""),
            symbol=str(data.get("symbol") or fallback_symbol).upper(),
            side=side,
            filled_qty=filled_qty,
            avg_price=avg_price,
            timestamp=ts,
            broker="alpaca",
            status=self._map_status(raw_status),
            fees=0.0,
            slippage=0.0,
            metadata={
                "alpaca_order_id": str(data.get("id") or ""),
                "client_order_id": data.get("client_order_id"),
                "alpaca_status": raw_status,
                "paper": True,
                "qty_requested": float(data.get("qty") or 0.0),
                "reconciliation_required": True,
            },
        )

    @staticmethod
    def _build_order_payload(order: Order, client_order_id: str | None) -> dict[str, Any]:
        if (
            order.quantity is None
            or not math.isfinite(float(order.quantity))
            or float(order.quantity) <= 0.0
        ):
            raise ValueError("Order quantity must be finite and > 0")
        otype = order.order_type.value.lower()
        tif_map = {"GTC": "gtc", "DAY": "day", "IOC": "ioc", "FOK": "fok"}
        tif = tif_map.get((order.time_in_force or "DAY").upper(), "day")
        payload: dict[str, Any] = {
            "symbol": order.symbol.strip().upper(),
            "qty": str(float(order.quantity)),
            "side": "buy" if order.side == OrderSide.BUY else "sell",
            "type": otype if otype in {"market", "limit", "stop", "stop_limit"} else "market",
            "time_in_force": tif,
        }
        if payload["type"] in {"limit", "stop_limit"}:
            if (
                order.price is None
                or not math.isfinite(float(order.price))
                or float(order.price) <= 0.0
            ):
                raise ValueError(f"{payload['type']} order requires a finite positive limit price")
            payload["limit_price"] = str(float(order.price))
        if payload["type"] in {"stop", "stop_limit"}:
            stop_px = order.stop_loss if order.stop_loss is not None else order.metadata.get(
                "stop_price"
            )
            if stop_px is None or not math.isfinite(float(stop_px)) or float(stop_px) <= 0.0:
                raise ValueError(f"{payload['type']} order requires a finite positive stop_price")
            payload["stop_price"] = str(float(stop_px))
        if client_order_id:
            payload["client_order_id"] = client_order_id[:128]
        return payload

    # -- required interface methods ------------------------------------------

    async def place_order(self, order: Order) -> Fill:
        """Submit an order to Alpaca Paper Trading v2 ONLY with valid server-side approval.

        Caller-supplied metadata flags (such as ``manual_approval_confirmed`` or
        ``approved_by_user``) are NEVER trusted. Only a single-use, unexpired,
        unrevoked authorization token issued by the bound
        :class:`ApprovalAuthorizationRegistry` and matching the exact order
        fingerprint authorizes submission.
        """
        meta = order.metadata or {}
        verified_auth: ApprovalAuthorization | None = None
        if self._require_manual_approval:
            raw_token = meta.get("_approval_token")
            try:
                verified_auth = self._approval_registry.verify_and_consume(
                    raw_token if isinstance(raw_token, str) else None,
                    order,
                )
            except ApprovalAuthorizationError as exc:
                self._record_audit(
                    "order_blocked_unapproved",
                    f"Refused unapproved Alpaca paper order for {order.symbol}: {exc}",
                    symbol=order.symbol,
                )
                raise RuntimeError(
                    f"AlpacaBackend refused order: {exc}"
                ) from exc

        raw_cid = meta.get("client_order_id")
        client_order_id = str(raw_cid).strip()[:128] if raw_cid else None
        if client_order_id and client_order_id in self._submitted_by_client_id:
            self._record_audit(
                "idempotent_replay",
                f"Returned cached Alpaca order for client_order_id={client_order_id}",
                symbol=order.symbol,
                approval_id=verified_auth.approval_id if verified_auth else None,
                approved_by=verified_auth.approved_by if verified_auth else None,
            )
            return self._submitted_by_client_id[client_order_id]

        payload = self._build_order_payload(order, client_order_id)
        resp = await self._request("POST", "/v2/orders", json_body=payload)

        if resp.status_code == 422 and client_order_id:
            # Handle duplicate client_order_id cleanly by fetching existing order.
            if "client_order_id" in resp.text.lower() or "already exists" in resp.text.lower():
                existing = await self.get_order_by_client_id(client_order_id)
                if existing is not None:
                    fill = self._order_response_to_fill(existing, order.symbol, order.side)
                    self._submitted_by_client_id[client_order_id] = fill
                    return fill

        if resp.status_code >= 400:
            safe_body = _redact(resp.text[:300], self._api_key, self._secret_key)
            msg = f"Alpaca paper order rejected (HTTP {resp.status_code}): {safe_body}"
            self._last_error = msg
            self._record_audit(
                "order_rejected",
                msg,
                symbol=order.symbol,
                client_order_id=client_order_id,
                approval_id=verified_auth.approval_id if verified_auth else None,
                approved_by=verified_auth.approved_by if verified_auth else None,
            )
            raise RuntimeError(msg)

        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Alpaca returned a malformed order response")

        self._last_error = None
        fill = self._order_response_to_fill(data, order.symbol, order.side)
        if client_order_id:
            self._submitted_by_client_id[client_order_id] = fill
        audit_extra: dict[str, Any] = {
            "symbol": fill.symbol,
            "order_id": fill.order_id,
            "client_order_id": client_order_id,
            "filled_qty": fill.filled_qty,
        }
        if verified_auth is not None:
            audit_extra.update(
                {
                    "approval_id": verified_auth.approval_id,
                    "approved_by": verified_auth.approved_by,
                    "approved_at": verified_auth.approved_at.isoformat(),
                    "order_fingerprint": verified_auth.order_fingerprint,
                    "consumed_at": verified_auth.consumed_at.isoformat()
                    if verified_auth.consumed_at
                    else None,
                }
            )
        self._record_audit(
            "order_submitted",
            f"Submitted Alpaca paper order {fill.order_id} ({fill.status.value})",
            **audit_extra,
        )
        return fill

    async def get_order(self, order_id: str) -> dict[str, Any] | None:
        resp = await self._request("GET", f"/v2/orders/{order_id}")
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            safe_body = _redact(resp.text[:240], self._api_key, self._secret_key)
            raise RuntimeError(f"Alpaca get_order failed (HTTP {resp.status_code}): {safe_body}")
        return resp.json()

    async def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        resp = await self._request(
            "GET",
            "/v2/orders:by_client_order_id",
            params={"client_order_id": client_order_id},
        )
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            safe_body = _redact(resp.text[:240], self._api_key, self._secret_key)
            raise RuntimeError(
                f"Alpaca get_order_by_client_id failed (HTTP {resp.status_code}): {safe_body}"
            )
        return resp.json()

    async def get_order_history(self, limit: int = 50) -> list[dict[str, Any]]:
        resp = await self._request(
            "GET",
            "/v2/orders",
            params={"status": "all", "limit": max(1, min(int(limit), 500)), "direction": "desc"},
        )
        if resp.status_code >= 400:
            safe_body = _redact(resp.text[:240], self._api_key, self._secret_key)
            raise RuntimeError(
                f"Alpaca get_order_history failed (HTTP {resp.status_code}): {safe_body}"
            )
        data = resp.json()
        return data if isinstance(data, list) else []

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open paper order on Alpaca."""
        resp = await self._request("DELETE", f"/v2/orders/{order_id}")
        if resp.status_code in (200, 204):
            self._record_audit((
                "order_cancelled"
            ), f"Cancelled Alpaca paper order {order_id}", order_id=order_id)
            return True
        if resp.status_code in (404, 422):
            self._record_audit(
                "cancel_failed",
                f"Alpaca order {order_id} could not be cancelled (HTTP {resp.status_code})",
                order_id=order_id,
            )
            return False
        safe_body = _redact(resp.text[:240], self._api_key, self._secret_key)
        self._last_error = f"Alpaca cancel_order failed (HTTP {resp.status_code}): {safe_body}"
        self._record_audit("cancel_error", self._last_error, order_id=order_id)
        return False

    async def get_positions(self) -> list[Position]:
        """Fetch all open paper positions from Alpaca."""
        resp = await self._request("GET", "/v2/positions")
        if resp.status_code >= 400:
            safe_body = _redact(resp.text[:240], self._api_key, self._secret_key)
            raise RuntimeError(
                f"Alpaca get_positions failed (HTTP {resp.status_code}): {safe_body}"
            )
        raw = resp.json()
        positions: list[Position] = []
        for p in raw if isinstance(raw, list) else []:
            positions.append(
                Position(
                    symbol=str(p["symbol"]).upper(),
                    quantity=float(p["qty"]),
                    avg_entry_price=float(p["avg_entry_price"]),
                    current_price=float(p["current_price"]),
                    unrealized_pnl=float(p.get("unrealized_pl", 0.0)),
                    realized_pnl=0.0,
                    broker="alpaca",
                    market="us_equity",
                )
            )
        return positions

    async def get_account(self) -> dict[str, Any]:
        """Return Alpaca Paper Trading account summary."""
        resp = await self._request("GET", "/v2/account")
        if resp.status_code >= 400:
            safe_body = _redact(resp.text[:240], self._api_key, self._secret_key)
            raise RuntimeError(f"Alpaca get_account failed (HTTP {resp.status_code}): {safe_body}")
        acct = resp.json()
        self._last_error = None
        return {
            "cash": float(acct["cash"]),
            "equity": float(acct["equity"]),
            "buying_power": float(acct["buying_power"]),
            "portfolio_value": float(acct["portfolio_value"]),
            "status": str(acct.get("status", "unknown")),
            "trading_blocked": bool(acct.get("trading_blocked", False)),
            "account_blocked": bool(acct.get("account_blocked", False)),
            "broker": "alpaca",
            "paper": True,
            "authoritative": False,
        }

    async def reconcile_account(
        self,
        *,
        internal_cash: float | None = None,
        internal_positions: dict[str, float] | None = None,
        tolerance: float = 1e-4,
    ) -> dict[str, Any]:
        """Compare Alpaca paper account state against NexusTrade's authoritative internal ledger."""
        alpaca_acct = await self.get_account()
        alpaca_pos = {p.symbol: float(p.quantity) for p in await self.get_positions()}
        discrepancies: list[dict[str, Any]] = []

        if (
            internal_cash is not None
            and abs(alpaca_acct["cash"] - float(internal_cash)) > tolerance
        ):
            discrepancies.append(
                {
                    "kind": "cash_mismatch",
                    "internal": float(internal_cash),
                    "alpaca_paper": alpaca_acct["cash"],
                    "delta": round(alpaca_acct["cash"] - float(internal_cash), 6),
                }
            )

        if internal_positions is not None:
            norm_internal = {
                k.strip().upper(): float(v)
                for k, v in internal_positions.items()
                if abs(float(v)) > tolerance
            }
            all_syms = sorted(set(norm_internal.keys()) | set(alpaca_pos.keys()))
            for sym in all_syms:
                i_qty = norm_internal.get(sym, 0.0)
                a_qty = alpaca_pos.get(sym, 0.0)
                if abs(i_qty - a_qty) > tolerance:
                    discrepancies.append(
                        {
                            "kind": "position_mismatch",
                            "symbol": sym,
                            "internal_qty": i_qty,
                            "alpaca_paper_qty": a_qty,
                            "delta": round(a_qty - i_qty, 6),
                        }
                    )

        report = {
            "broker": "alpaca",
            "paper": True,
            "in_sync": len(discrepancies) == 0,
            "alpaca_cash": alpaca_acct["cash"],
            "alpaca_equity": alpaca_acct["equity"],
            "alpaca_positions": alpaca_pos,
            "discrepancies": discrepancies,
            "note": (
                "Read-only reconciliation; NexusTrade internal SQLite ledger remains authoritative."
            ),
        }
        self._record_audit(
            "reconciliation",
            f"Alpaca reconciliation complete (in_sync={report[(
                'in_sync'
            )]}, discrepancies={len(discrepancies)})",
        )
        return report

    async def health_check(self) -> bool:
        """Check Alpaca Paper Trading API reachability without exposing credentials."""
        if not self.is_configured:
            self._last_error = "Alpaca paper-broker credentials not configured"
            return False
        try:
            await self.get_account()
            return True
        except Exception as exc:
            self._last_error = _redact(str(exc), self._api_key, self._secret_key)
            return False

    @staticmethod
    def _map_status(status: str) -> OrderStatus:
        mapping = {
            "filled": OrderStatus.FILLED,
            "partially_filled": OrderStatus.PARTIAL,
            "canceled": OrderStatus.CANCELLED,
            "cancelled": OrderStatus.CANCELLED,
            "expired": OrderStatus.CANCELLED,
            "rejected": OrderStatus.REJECTED,
            "new": OrderStatus.PENDING,
            "accepted": OrderStatus.PENDING,
            "pending_new": OrderStatus.PENDING,
            "accepted_for_bidding": OrderStatus.PENDING,
            "pending_cancel": OrderStatus.PENDING,
            "pending_replace": OrderStatus.PENDING,
        }
        return mapping.get(status.lower(), OrderStatus.PENDING)
