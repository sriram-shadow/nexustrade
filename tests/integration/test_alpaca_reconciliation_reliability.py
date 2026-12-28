"""Integration tests for durable Alpaca pending-order reconciliation & SQLite transaction safety."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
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
from nexustrade.core.models import Quote
from nexustrade.paper_trading import (
    PaperOrderStatus,
    PaperTradingStore,
    RealisticPaperTradingEngine,
    reset_shared_paper_engine,
)
from nexustrade.runtime import paper_loop as paper_loop_mod
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.runtime.state import reset_runtime_state
from nexustrade.web.app import app

_KEY = "PKRECONKEY1234567890"
_SEC = "SKRECONSECRET0987654321"


def _build_loop(db_path: Path, handler: Any) -> PaperTradingLoop:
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
                BrokerEntry(
                    name="paper",
                    enabled=True,
                    markets=["us_equity", "india_equity"],
                    config={"database_path": str(db_path), "initial_cash": 100_000.0},
                ),
                BrokerEntry(
                    name="alpaca",
                    enabled=True,
                    markets=["us_equity"],
                    config={"api_key": _KEY, "secret_key": _SEC, "paper": True},
                ),
            ],
        ),
        markets={
            "us_equity": MarketConfig(symbols=["AAPL"]),
            "india_equity": MarketConfig(symbols=["RELIANCE.NS"]),
        },
    )
    loop = PaperTradingLoop(cfg, config_path="recon-test.yaml")
    assert loop.alpaca_broker is not None
    loop.alpaca_broker._external_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )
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
        return_value=SimpleNamespace(approved=True, position_size=50.0, warnings=[])
    )
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    return loop


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    reset_runtime_state()
    reset_shared_paper_engine()
    monkeypatch.setattr(paper_loop_mod, "_LOOP", None)
    yield
    reset_runtime_state()
    reset_shared_paper_engine()


# ----------------------------------------------------------------------
# Asynchronous Execution, Cumulative Partial Fills & Restart Recovery
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pending_accepted_order_cumulative_partial_fills_and_restart_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "paper_recon.sqlite3"
    broker_state: dict[str, Any] = {
        "id": "alp_async_10",
        "symbol": "AAPL",
        "qty": "10",
        "filled_qty": "0",
        "filled_avg_price": None,
        "side": "buy",
        "status": "accepted",
    }
    poll_calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        if req.method == "POST" and req.url.path == "/v2/orders":
            return httpx.Response(200, json=dict(broker_state))
        if req.method == "GET" and req.url.path == "/v2/orders/alp_async_10":
            poll_calls += 1
            return httpx.Response(200, json=dict(broker_state))
        return httpx.Response(404)

    loop1 = _build_loop(db_path, _handler)
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop1)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://nexustrade.test"
    ) as client:
        sub = await client.post(
            "/orders/manual",
            json={"symbol": "AAPL", "side": "buy", "quantity": 10, "price": 100.0, "stop_loss": 95.0},
        )
        aid = sub.json()["approval_id"]
        app_r = await client.post(f"/orders/pending/{aid}/approve")
        assert app_r.status_code == 200
        assert app_r.json()["status"] == "submitted_pending_external_fill"
        assert app_r.json()["pending_external_reconciliation"] is True
        assert app_r.json()["filled_qty"] == 0.0

    # Verify durable pending record persisted before restart
    assert loop1.paper_engine is not None
    assert len(loop1.paper_engine.list_pending_external_orders(broker="alpaca")) == 1
    assert loop1.paper_engine.list_executions() == []

    # Simulate process shutdown & restart!
    reset_shared_paper_engine()
    loop2 = _build_loop(db_path, _handler)
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop2)
    assert loop2.paper_engine is not None
    assert len(loop2.paper_engine.list_pending_external_orders(broker="alpaca")) == 1

    # Cumulative fill 1: 3 shares @ 100.00 -> incremental 3
    broker_state.update({"status": "partially_filled", "filled_qty": "3", "filled_avg_price": "100.00"})
    s1 = await loop2.reconcile_pending_external_orders(now_mono=100.0)
    assert s1["reconciled_fills"] == 1

    # Repeated identical broker response -> zero duplicate fills!
    s_dup = await loop2.reconcile_pending_external_orders(now_mono=101.0)
    assert s_dup["reconciled_fills"] == 0
    assert s_dup["unchanged"] == 1

    # Cumulative fill 2: 6 shares @ 101.00 -> incremental 3 @ 102.00
    broker_state.update({"status": "partially_filled", "filled_qty": "6", "filled_avg_price": "101.00"})
    s2 = await loop2.reconcile_pending_external_orders(now_mono=102.0)
    assert s2["reconciled_fills"] == 1

    # Cumulative fill 3: 10 shares @ 101.80 -> incremental 4 @ 103.00
    broker_state.update({"status": "filled", "filled_qty": "10", "filled_avg_price": "101.80"})
    s3 = await loop2.reconcile_pending_external_orders(now_mono=103.0)
    assert s3["reconciled_fills"] == 1

    execs = loop2.paper_engine.list_executions()
    assert [e.filled_qty for e in execs] == [3.0, 3.0, 4.0]  # NEVER 3, 6, 10!
    assert sum(e.filled_qty for e in execs) == pytest.approx(10.0)
    assert loop2.paper_engine.get_portfolio_state().cash == pytest.approx(100_000.0 - 10 * 101.80)
    pos = {p.symbol: p.quantity for p in loop2.paper_engine.list_positions()}
    assert pos["AAPL"] == pytest.approx(10.0)
    assert loop2.paper_engine.list_pending_external_orders(broker="alpaca") == []
    final_order = loop2.paper_engine.get_order("ext_alp_async_10")
    assert final_order is not None
    assert final_order.status == PaperOrderStatus.FILLED
    assert final_order.filled_qty == pytest.approx(10.0)
    assert final_order.remaining_qty == pytest.approx(0.0)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_outage_backoff_cancellation_rejection_and_concurrent_workers(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "paper_edge.sqlite3"
    mode = ["outage"]
    order_status: dict[str, Any] = {
        "id": "alp_edge_1",
        "symbol": "AAPL",
        "qty": "5",
        "filled_qty": "0",
        "filled_avg_price": None,
        "side": "buy",
        "status": "accepted",
    }

    async def _slow_handler(req: httpx.Request) -> httpx.Response:
        if mode[0] == "outage":
            return httpx.Response(503, text="Alpaca unavailable")
        if mode[0] == "cancelled":
            return httpx.Response(200, json={**order_status, "status": "canceled"})
        if mode[0] == "rejected":
            return httpx.Response(200, json={**order_status, "status": "rejected"})
        await asyncio.sleep(0.05)
        return httpx.Response(
            200,
            json={**order_status, "status": "filled", "filled_qty": "5", "filled_avg_price": "100.0"},
        )

    loop = _build_loop(db_path, _slow_handler)
    assert loop.paper_engine is not None
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_edge_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=5.0,
        reference_price=100.0,
        stop_loss=95.0,
        client_order_id="nexus:edge1",
    )

    # 1. Broker outage retains pending record and activates exponential backoff
    s_err = await loop.reconcile_pending_external_orders(now_mono=10.0)
    assert s_err["errors"] == 1
    assert len(loop.paper_engine.list_pending_external_orders(broker="alpaca")) == 1
    s_def = await loop.reconcile_pending_external_orders(now_mono=11.0)
    assert s_def["deferred_backoff"] == 1

    # 2. Concurrent workers after backoff expiry -> lock prevents duplicate fill processing
    mode[0] = "fill_slow"
    r1, r2 = await asyncio.gather(
        loop.reconcile_pending_external_orders(now_mono=50.0),
        loop.reconcile_pending_external_orders(now_mono=50.0),
    )
    assert r1["reconciled_fills"] + r2["reconciled_fills"] == 1
    assert r1["skipped_locked"] or r2["skipped_locked"]
    assert len(loop.paper_engine.list_executions()) == 1

    # 3. Cancelled while pending -> zero fabricated fill
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_can_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=5.0,
    )
    order_status["id"] = "alp_can_1"
    mode[0] = "cancelled"
    s_can = await loop.reconcile_pending_external_orders(now_mono=100.0)
    assert s_can["terminal_updates"] == 1
    can_ord = loop.paper_engine.get_order("ext_alp_can_1")
    assert can_ord is not None and can_ord.status == PaperOrderStatus.CANCELLED
    assert can_ord.filled_qty == 0.0

    # 4. Rejected while pending -> zero fabricated fill
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_rej_2",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=5.0,
    )
    order_status["id"] = "alp_rej_2"
    mode[0] = "rejected"
    s_rej = await loop.reconcile_pending_external_orders(now_mono=200.0)
    assert s_rej["terminal_updates"] == 1
    rej_ord = loop.paper_engine.get_order("ext_alp_rej_2")
    assert rej_ord is not None and rej_ord.status == PaperOrderStatus.REJECTED
    assert rej_ord.filled_qty == 0.0
    assert len(loop.paper_engine.list_executions()) == 1  # Still only the 1 genuine fill!


# ----------------------------------------------------------------------
# SQLite Transaction Rollback & Retry Safety
# ----------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("fail_hook", ["_tx_write_execution", "_tx_write_account", "_tx_write_audit"])
def test_external_fill_sqlite_transaction_rolls_back_all_changes_and_retries_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_hook: str
) -> None:
    db_path = tmp_path / f"tx_{fail_hook}.sqlite3"
    store = PaperTradingStore(db_path)
    eng = RealisticPaperTradingEngine(initial_cash=100_000.0, store=store)
    eng.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_tx_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
        reference_price=100.0,
        stop_loss=95.0,
    )

    orig_fn = getattr(store, fail_hook)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError(f"Simulated failure in {fail_hook}")

    monkeypatch.setattr(store, fail_hook, _boom)

    with pytest.raises(sqlite3.OperationalError, match=fail_hook):
        eng.record_external_paper_fill(
            broker="alpaca",
            external_order_id="alp_tx_1",
            symbol="AAPL",
            market="us_equity",
            side="buy",
            requested_qty=10.0,
            cumulative_filled_qty=4.0,
            cumulative_avg_price=100.0,
        )

    # BOTH in-memory state AND SQLite tables rolled back completely!
    assert eng.get_portfolio_state().cash == pytest.approx(100_000.0)
    assert eng.list_positions() == []
    assert eng.list_executions() == []
    ord_after_fail = eng.get_order("ext_alp_tx_1")
    assert ord_after_fail is not None and ord_after_fail.filled_qty == 0.0
    assert store.list_executions() == []
    assert store.list_positions(include_closed=True) == []
    assert store.count_idempotency_keys() == 0

    # Restore DB writer -> retry processes fill EXACTLY ONCE!
    monkeypatch.setattr(store, fail_hook, orig_fn)
    ex = eng.record_external_paper_fill(
        broker="alpaca",
        external_order_id="alp_tx_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
        cumulative_filled_qty=4.0,
        cumulative_avg_price=100.0,
    )
    assert ex is not None and ex.filled_qty == 4.0
    assert eng.get_portfolio_state().cash == pytest.approx(99_600.0)
    assert len(store.list_executions()) == 1

    # Duplicate replay returns None and leaves state untouched
    dup = eng.record_external_paper_fill(
        broker="alpaca",
        external_order_id="alp_tx_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
        cumulative_filled_qty=4.0,
        cumulative_avg_price=100.0,
    )
    assert dup is None
    assert eng.get_portfolio_state().cash == pytest.approx(99_600.0)
    assert len(store.list_executions()) == 1
