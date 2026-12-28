"""Unit tests for paper-only AlpacaBackend (mocked HTTP; zero live calls)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from nexustrade.core.models import Order, OrderSide, OrderStatus, OrderType
from nexustrade.execution.backends.alpaca import AlpacaBackend

_KEY = "PKPAPERKEY1234567890"
_SEC = "SKPAPERSECRET0987654321"


def _make_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _approve(backend: AlpacaBackend, order: Order, approval_id: str, approved_by: str = "tester") -> Order:
    token = backend.approval_registry.issue_approval(
        order, approval_id=approval_id, approved_by=approved_by
    )
    order.metadata["_approval_token"] = token
    return order


@pytest.mark.unit
def test_paper_only_enforcement_blocks_live_trading() -> None:
    with pytest.raises(ValueError, match="strictly paper-trading only"):
        AlpacaBackend(api_key=_KEY, secret_key=_SEC, paper=False)

    with pytest.raises(ValueError, match="non-paper endpoint"):
        AlpacaBackend(
            api_key=_KEY,
            secret_key=_SEC,
            paper=True,
            base_url="https://api.alpaca.markets",
        )

    with pytest.raises(ValueError, match="non-paper endpoint"):
        AlpacaBackend(
            api_key=_KEY,
            secret_key=_SEC,
            paper=True,
            base_url="http://paper-api.alpaca.markets",
        )

    backend = AlpacaBackend(api_key=_KEY, secret_key=_SEC, paper=True)
    assert backend.is_paper is True
    assert _KEY not in repr(backend) and _SEC not in repr(backend)
    assert _SEC not in json.dumps(backend.status_snapshot())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_manual_approval_mandatory_before_submission() -> None:
    called = False

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    backend = AlpacaBackend(
        api_key=_KEY, secret_key=_SEC, http_client=_make_client(_handler)
    )
    # Neither missing metadata NOR caller-injected flags authorize submission!
    for meta in (
        {},
        {"manual_approval_confirmed": True},
        {"approved_by_user": True},
        {"_approval_token": "forged-token"},
    ):
        unapproved = Order(
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=5.0,
            price=150.0,
            metadata=dict(meta),
        )
        with pytest.raises(RuntimeError, match="approval"):
            await backend.place_order(unapproved)
    assert called is False
    assert any(ev["event_type"] == "order_blocked_unapproved" for ev in backend.audit_events)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_account_positions_and_reconciliation() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "paper-api.alpaca.markets"
        if req.url.path == "/v2/account":
            return httpx.Response(
                200,
                json={
                    "cash": "95000.00",
                    "equity": "100000.00",
                    "buying_power": "190000.00",
                    "portfolio_value": "100000.00",
                    "status": "ACTIVE",
                    "trading_blocked": False,
                    "account_blocked": False,
                },
            )
        if req.url.path == "/v2/positions":
            return httpx.Response(
                200,
                json=[
                    {
                        "symbol": "AAPL",
                        "qty": "50",
                        "avg_entry_price": "100.0",
                        "current_price": "102.0",
                        "unrealized_pl": "100.0",
                    }
                ],
            )
        return httpx.Response(404)

    backend = AlpacaBackend(
        api_key=_KEY, secret_key=_SEC, http_client=_make_client(_handler)
    )
    acct = await backend.get_account()
    assert acct["paper"] is True
    assert acct["authoritative"] is False
    assert acct["cash"] == pytest.approx(95_000.0)
    assert acct["buying_power"] == pytest.approx(190_000.0)

    rec_ok = await backend.reconcile_account(
        internal_cash=95_000.0, internal_positions={"AAPL": 50.0}
    )
    assert rec_ok["in_sync"] is True
    assert rec_ok["discrepancies"] == []

    rec_diff = await backend.reconcile_account(
        internal_cash=90_000.0, internal_positions={"AAPL": 40.0}
    )
    assert rec_diff["in_sync"] is False
    assert len(rec_diff["discrepancies"]) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_partial_fills_idempotency_cancellation_and_rejection() -> None:
    posts = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal posts
        if req.method == "POST" and req.url.path == "/v2/orders":
            posts += 1
            body = json.loads(req.content)
            if body["symbol"] == "BAD":
                return httpx.Response(422, text=f"invalid symbol {_SEC}")
            return httpx.Response(
                200,
                json={
                    "id": "alp_ord_1",
                    "client_order_id": body.get("client_order_id"),
                    "symbol": body["symbol"],
                    "qty": body["qty"],
                    "filled_qty": "3",
                    "filled_avg_price": "150.25",
                    "side": body["side"],
                    "status": "partially_filled",
                    "updated_at": "2026-12-20T15:00:00Z",
                },
            )
        if req.method == "DELETE" and req.url.path == "/v2/orders/alp_ord_1":
            return httpx.Response(204)
        if req.method == "DELETE" and req.url.path == "/v2/orders/missing":
            return httpx.Response(404)
        return httpx.Response(404)

    backend = AlpacaBackend(
        api_key=_KEY, secret_key=_SEC, http_client=_make_client(_handler)
    )
    order1 = _approve(
        backend,
        Order(
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=10.0,
            price=150.5,
            metadata={"client_order_id": "cid-abc-1"},
        ),
        approval_id="appr-1",
        approved_by="operator_alice",
    )
    f1 = await backend.place_order(order1)
    assert f1.status == OrderStatus.PARTIAL
    assert f1.filled_qty == 3.0  # Honest partial fill, NOT fabricated 10.0!
    assert f1.avg_price == 150.25
    assert any(
        ev["event_type"] == "order_submitted"
        and ev.get("approval_id") == "appr-1"
        and ev.get("approved_by") == "operator_alice"
        for ev in backend.audit_events
    )

    # Replaying identical client_order_id with a NEW genuine approval returns cached fill without duplicate POST
    order2 = _approve(
        backend,
        Order(
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=10.0,
            price=150.5,
            metadata={"client_order_id": "cid-abc-1"},
        ),
        approval_id="appr-2",
    )
    f2 = await backend.place_order(order2)
    assert f2.order_id == f1.order_id
    assert posts == 1

    # Cancel open order & missing order
    assert await backend.cancel_order("alp_ord_1") is True
    assert await backend.cancel_order("missing") is False

    # Rejected order redacts secrets from error text and audit log
    bad_order = _approve(
        backend,
        Order(
            symbol="BAD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        ),
        approval_id="appr-bad",
    )
    with pytest.raises(RuntimeError, match="rejected") as exc_info:
        await backend.place_order(bad_order)
    assert _SEC not in str(exc_info.value)
    assert all(_SEC not in json.dumps(ev) for ev in backend.audit_events)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_duplicate_client_order_id_422_recovers_existing_order() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/v2/orders":
            return httpx.Response(422, json={"message": "client_order_id already exists"})
        if req.method == "GET" and req.url.path == "/v2/orders:by_client_order_id":
            return httpx.Response(
                200,
                json={
                    "id": "alp_existing_99",
                    "client_order_id": req.url.params["client_order_id"],
                    "symbol": "MSFT",
                    "qty": "2",
                    "filled_qty": "0",
                    "filled_avg_price": None,
                    "side": "buy",
                    "status": "accepted",
                },
            )
        return httpx.Response(404)

    backend = AlpacaBackend(
        api_key=_KEY, secret_key=_SEC, http_client=_make_client(_handler)
    )
    order = _approve(
        backend,
        Order(
            symbol="MSFT",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=2.0,
            metadata={"client_order_id": "cid-dup-99"},
        ),
        approval_id="appr-dup-99",
    )
    fill = await backend.place_order(order)
    assert fill.order_id == "alp_existing_99"
    assert fill.status == OrderStatus.PENDING
    assert fill.filled_qty == 0.0  # Honest zero fill for accepted order!
