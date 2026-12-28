"""End-to-end integration tests for actual Alpaca US-equity execution routing.

Proves that when Alpaca is enabled and configured, an approved US-equity order
actually traverses PaperTradingLoop -> ExecutionEngine -> AlpacaBackend ->
mocked https://paper-api.alpaca.markets/v2/orders and reconciles confirmed
fills cleanly into RealisticPaperTradingEngine without creating a competing ledger.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from nexustrade.core.config import (
    AgentConfig,
    BrokerEntry,
    ExecutionConfig,
    LLMConfig,
    LLMProviderConfig,
    MarketConfig,
    NexusTradeConfig,
)
from nexustrade.core.models import Order, OrderSide, OrderType, Quote
from nexustrade.execution.approval_auth import ApprovalAuthorizationError
from nexustrade.execution.backends.openalgo import OpenAlgoBackend
from nexustrade.paper_trading import PaperOrderStatus, reset_shared_paper_engine
from nexustrade.runtime import paper_loop as paper_loop_mod
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.runtime.state import reset_runtime_state
from nexustrade.web.app import app

_KEY = "PKROUTINGKEY1234567890"
_SEC = "SKROUTINGSECRET0987654321"
_API_TOKEN = "secret-operator-token-xyz"


def _expected_token_id(token: str) -> str:
    return f"api_token:{hashlib.sha256(token.encode()).hexdigest()[:12]}"


def _build_loop(
    *,
    alpaca_enabled: bool,
    alpaca_cfg: dict[str, Any] | None = None,
    markets: dict[str, MarketConfig] | None = None,
) -> PaperTradingLoop:
    cfg = NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="test"),
            deep=LLMProviderConfig(provider="ollama", model="test"),
        ),
        agents=AgentConfig(enabled=[]),
        execution=ExecutionConfig(
            mode="python",
            brokers=[
                BrokerEntry(name="paper", enabled=True, markets=["us_equity", "india_equity", "forex", "crypto", "commodity"]),
                BrokerEntry(
                    name="alpaca",
                    enabled=alpaca_enabled,
                    markets=["us_equity"],
                    config=dict(alpaca_cfg or {}),
                ),
            ],
        ),
        markets=markets
        or {
            "us_equity": MarketConfig(symbols=["AAPL"]),
            "india_equity": MarketConfig(symbols=["RELIANCE.NS"]),
            "forex": MarketConfig(symbols=["EUR/USD"]),
            "crypto": MarketConfig(symbols=["BTC/USDT"]),
            "commodity": MarketConfig(symbols=["XAUUSD"]),
        },
    )
    loop = PaperTradingLoop(cfg, config_path="routing-test.yaml")
    loop.data_provider = SimpleNamespace(
        get_quote=AsyncMock(
            return_value=Quote(
                symbol="AAPL",
                bid=99.95,
                ask=100.05,
                last=100.0,
                volume=50_000.0,
                timestamp=datetime.now(UTC),
                source="stub",
            )
        )
    )
    loop.risk_engine.assess = AsyncMock(
        return_value=SimpleNamespace(approved=True, position_size=20.0, warnings=[])
    )
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    return loop


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    reset_runtime_state()
    reset_shared_paper_engine()
    monkeypatch.setattr(paper_loop_mod, "_LOOP", None)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    yield
    reset_runtime_state()
    reset_shared_paper_engine()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_approved_us_equity_order_routes_to_alpaca_and_reconciles_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEXUSTRADE_API_TOKEN", _API_TOKEN)
    posts: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "paper-api.alpaca.markets"
        if req.method == "POST" and req.url.path == "/v2/orders":
            body = json.loads(req.content)
            posts.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "alp_live_route_1",
                    "client_order_id": body.get("client_order_id"),
                    "symbol": body["symbol"],
                    "qty": body["qty"],
                    "filled_qty": body["qty"],
                    "filled_avg_price": "100.10",
                    "side": body["side"],
                    "status": "filled",
                    "filled_at": datetime.now(UTC).isoformat(),
                },
            )
        return httpx.Response(404)

    loop = _build_loop(
        alpaca_enabled=True,
        alpaca_cfg={"api_key": _KEY, "secret_key": _SEC, "paper": True},
    )
    assert loop.alpaca_broker is not None
    loop.alpaca_broker._external_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_handler)
    )
    assert loop.execution_engine.get_broker("us_equity").name == "alpaca"
    # Non-US markets remain on internal paper broker!
    assert loop.execution_engine.get_broker("india_equity").name == "paper"
    assert loop.execution_engine.get_broker("forex").name == "paper"
    assert loop.execution_engine.get_broker("crypto").name == "paper"
    assert loop.execution_engine.get_broker("commodity").name == "paper"

    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)
    headers = {"Authorization": f"Bearer {_API_TOKEN}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://nexustrade.test"
    ) as client:
        sub = await client.post(
            "/orders/manual",
            headers=headers,
            json={
                "symbol": "AAPL",
                "side": "buy",
                "quantity": 5,
                "price": 100.0,
                "stop_loss": 95.0,
                "market": "us_equity",
            },
        )
        assert sub.status_code == 200
        approval_id = sub.json()["approval_id"]
        assert len(posts) == 0  # MUST NOT submit before approval!

        app_res = await client.post(
            f"/orders/pending/{approval_id}/approve", headers=headers
        )
        assert app_res.status_code == 200
        body = app_res.json()
        assert len(posts) == 1
        assert body["broker"] == "alpaca"
        assert body["external_order_id"] == "alp_live_route_1"
        assert body["execution_target"] == "external_alpaca_paper"
        assert body["authoritative_ledger"] == "realistic_paper_engine"
        assert body["approved_by"] == _expected_token_id(_API_TOKEN)
        assert _API_TOKEN not in json.dumps(body)
        assert body["filled_qty"] == 5.0
        assert body["avg_price"] == pytest.approx(100.10)

        # Authoritative internal SQLite ledger accurately reconciled!
        assert loop.paper_engine is not None
        assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(100_000.0 - 5 * 100.10)
        pos = {p.symbol: p.quantity for p in loop.paper_engine.list_positions()}
        assert pos["AAPL"] == pytest.approx(5.0)
        rec_order = loop.paper_engine.get_order("ext_alp_live_route_1")
        assert rec_order is not None
        assert rec_order.status == PaperOrderStatus.FILLED
        assert rec_order.metadata["execution_broker"] == "alpaca"
        assert rec_order.metadata["approved_by"] == _expected_token_id(_API_TOKEN)
        assert any(
            ev.get("approved_by") == _expected_token_id(_API_TOKEN)
            for ev in loop.alpaca_broker.audit_events
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_alpaca_disabled_uses_internal_paper_broker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = _build_loop(alpaca_enabled=False)
    assert loop.execution_engine.get_broker("us_equity").name == "paper"
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://nexustrade.test"
    ) as client:
        sub = await client.post(
            "/orders/manual",
            json={"symbol": "AAPL", "side": "buy", "quantity": 2, "price": 100.0, "stop_loss": 95.0},
        )
        aid = sub.json()["approval_id"]
        res = await client.post(f"/orders/pending/{aid}/approve")
        assert res.status_code == 200
        body = res.json()
        assert body["broker"] == "paper"
        assert body["execution_target"] == "internal_paper_ledger"
        assert body["approved_by"] == "local_loopback"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_alpaca_enabled_without_creds_fails_safely_no_silent_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = _build_loop(alpaca_enabled=True, alpaca_cfg={})
    assert loop.alpaca_broker is None
    assert loop._broker_status["alpaca"]["status"] == "unconfigured"
    assert "us_equity" in loop._unavailable_external_markets
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://nexustrade.test"
    ) as client:
        sub = await client.post(
            "/orders/manual",
            json={"symbol": "AAPL", "side": "buy", "quantity": 2, "price": 100.0, "stop_loss": 95.0},
        )
        aid = sub.json()["approval_id"]
        blocked = await client.post(f"/orders/pending/{aid}/approve")
        assert blocked.status_code == 409
        assert "unavailable" in blocked.json()["detail"].lower()
        assert loop.paper_engine is not None
        assert loop.paper_engine.list_executions() == []

    # OpenAlgo/Kite remains independently instantiable & unaffected
    kite = OpenAlgoBackend(host="http://localhost:5000", api_key="k")
    assert kite.name == "openalgo" and "india_equity" in kite.supported_markets


@pytest.mark.integration
@pytest.mark.asyncio
async def test_external_partial_fill_rejection_and_uncertain_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mode = ["partial"]
    post_count = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal post_count
        post_count += 1
        body = json.loads(req.content)
        if mode[0] == "partial":
            return httpx.Response(
                200,
                json={
                    "id": "alp_part_1",
                    "symbol": body["symbol"],
                    "qty": body["qty"],
                    "filled_qty": "2",
                    "filled_avg_price": "100.25",
                    "side": body["side"],
                    "status": "partially_filled",
                },
            )
        if mode[0] == "rejected":
            return httpx.Response(
                200,
                json={
                    "id": "alp_rej_1",
                    "symbol": body["symbol"],
                    "qty": body["qty"],
                    "filled_qty": "0",
                    "filled_avg_price": None,
                    "side": body["side"],
                    "status": "rejected",
                },
            )
        raise httpx.ReadTimeout("Simulated timeout after submit")

    loop = _build_loop(
        alpaca_enabled=True,
        alpaca_cfg={"api_key": _KEY, "secret_key": _SEC, "paper": True},
    )
    assert loop.alpaca_broker is not None
    loop.alpaca_broker._external_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_handler)
    )
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://nexustrade.test"
    ) as client:
        # 1. Partial fill reconciled honestly as 2 of 6 shares
        sub1 = await client.post(
            "/orders/manual",
            json={"symbol": "AAPL", "side": "buy", "quantity": 6, "price": 100.0, "stop_loss": 95.0},
        )
        r1 = await client.post(f"/orders/pending/{sub1.json()['approval_id']}/approve")
        assert r1.status_code == 200
        assert r1.json()["status"] == "partial"
        assert r1.json()["filled_qty"] == 2.0
        assert loop.paper_engine is not None
        assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(100_000.0 - 2 * 100.25)

        # 2. Rejected external order creates NO fabricated internal fill
        mode[0] = "rejected"
        sub2 = await client.post(
            "/orders/manual",
            json={"symbol": "AAPL", "side": "buy", "quantity": 3, "price": 100.0, "stop_loss": 95.0},
        )
        r2 = await client.post(f"/orders/pending/{sub2.json()['approval_id']}/approve")
        assert r2.status_code == 409
        assert "rejected" in r2.json()["detail"].lower()
        assert len(loop.paper_engine.list_executions()) == 1  # Still only partial fill 1!

        # 3. Uncertain timeout submits ONCE (zero duplicate retry) and creates NO fabricated fill
        mode[0] = "timeout"
        before_posts = post_count
        sub3 = await client.post(
            "/orders/manual",
            json={"symbol": "AAPL", "side": "buy", "quantity": 1, "price": 100.0, "stop_loss": 95.0},
        )
        r3 = await client.post(f"/orders/pending/{sub3.json()['approval_id']}/approve")
        assert r3.status_code == 409
        assert "uncertain" in r3.json()["detail"].lower()
        assert post_count == before_posts + 1  # Exactly one submission; no duplicate retry!
        assert len(loop.paper_engine.list_executions()) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_internal_paper_approve_route_stays_distinct_and_records_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEXUSTRADE_API_TOKEN", _API_TOKEN)
    loop = _build_loop(
        alpaca_enabled=True,
        alpaca_cfg={"api_key": _KEY, "secret_key": _SEC, "paper": True},
    )
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)
    headers = {"Authorization": f"Bearer {_API_TOKEN}"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://nexustrade.test"
    ) as client:
        sub = await client.post(
            "/paper-trading/orders",
            headers=headers,
            json={"symbol": "AAPL", "side": "buy", "quantity": 2, "reference_price": 100.0, "stop_loss": 95.0},
        )
        oid = sub.json()["order_id"]
        app_r = await client.post(f"/paper-trading/orders/{oid}/approve", headers=headers)
        assert app_r.status_code == 200
        body = app_r.json()
        assert body["execution_target"] == "internal_paper_ledger"
        assert body["approved_by"] == _expected_token_id(_API_TOKEN)
        assert _API_TOKEN not in json.dumps(body)
        # Did NOT submit anything to Alpaca!
        assert loop.alpaca_broker is not None
        assert loop.alpaca_broker.audit_events == []
