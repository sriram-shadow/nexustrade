"""Unit tests for the expanded FastAPI surface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock
from types import SimpleNamespace

from nexustrade.runtime.state import (
    AlertRecord,
    AuditEvent,
    EquityPoint,
    FillTrace,
    OrderTrace,
    ReasoningTrace,
    get_runtime_state,
    reset_runtime_state,
)
from nexustrade.web.app import app


@pytest.fixture(autouse=True)
def _fresh_state():
    reset_runtime_state()
    yield
    reset_runtime_state()


@pytest.fixture
def client():
    return TestClient(app)


def test_root_returns_metadata(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["name"] == "NexusTrade API"


def test_portfolio_empty_when_no_loop(client):
    r = client.get("/portfolio")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "realistic_paper_engine"
    assert body["paper_only"] is True
    assert body["num_positions"] == 0
    assert body["num_trades"] == 0
    assert body["positions"] == []
    assert body["cash"] == pytest.approx(body["initial_cash"])


def test_signals_empty_then_populated(client):
    state = get_runtime_state()
    state.signals.append(ReasoningTrace(
        timestamp="t", symbol="AAPL", agent_name="warren_buffett",
        agent_type="persona", direction="buy", confidence=0.8,
        reasoning="because", metadata={},
    ))
    r = client.get("/signals")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["agent_name"] == "warren_buffett"


def test_signals_by_symbol_filter(client):
    state = get_runtime_state()
    state.signals.append(ReasoningTrace(
        timestamp="t", symbol="AAPL", agent_name="a", agent_type="p",
        direction="buy", confidence=0.8, reasoning="", metadata={},
    ))
    state.signals.append(ReasoningTrace(
        timestamp="t", symbol="MSFT", agent_name="a", agent_type="p",
        direction="sell", confidence=0.8, reasoning="", metadata={},
    ))
    r = client.get("/signals/AAPL")
    assert r.status_code == 200
    assert len(r.json()) == 1
    assert r.json()[0]["symbol"] == "AAPL"


def test_config_get_returns_default(client):
    r = client.get("/config")
    assert r.status_code == 200
    data = r.json()
    assert "llm" in data or "version" in data


def test_config_deep_merge_does_not_clobber(client):
    client.put("/config", json={"config": {
        "llm": {"mode": "local", "provider": "ollama", "model": "llama3:8b"}
    }})
    r = client.put("/config", json={"config": {"llm": {"mode": "cloud"}}})
    assert r.status_code == 200
    data = r.json()
    assert data["llm"]["mode"] == "cloud"
    assert data["llm"]["provider"] == "ollama"  # unchanged
    assert data["llm"]["model"] == "llama3:8b"


def test_config_rejects_sensitive_keys(client):
    r = client.put("/config", json={"config": {"api_key": "x"}})
    assert r.status_code == 400


def test_agents_reasoning_filter(client):
    state = get_runtime_state()
    state.signals.append(ReasoningTrace(
        timestamp="t", symbol="AAPL", agent_name="warren_buffett",
        agent_type="persona", direction="buy", confidence=0.8,
        reasoning="", metadata={},
    ))
    state.signals.append(ReasoningTrace(
        timestamp="t", symbol="AAPL", agent_name="ben_graham",
        agent_type="persona", direction="sell", confidence=0.8,
        reasoning="", metadata={},
    ))
    r = client.get("/agents/reasoning", params={"agent": "warren_buffett"})
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["agent_name"] == "warren_buffett"


def test_orders_endpoints(client):
    # Legacy RuntimeState traces must NOT shadow the authoritative paper engine.
    state = get_runtime_state()
    state.orders.append(OrderTrace(
        timestamp="t", order_id="legacy-o1", symbol="AAPL", side="buy",
        order_type="market", quantity=10, price=100.0,
        status="pending", broker="paper",
    ))
    state.fills.append(FillTrace(
        timestamp="t", order_id="legacy-o1", symbol="AAPL", side="buy",
        filled_qty=10, avg_price=100.0, broker="paper", fees=0.1, slippage=0.1,
    ))
    assert client.get("/orders").json() == []
    assert client.get("/orders/fills").json() == []

    # Orders submitted through the authoritative engine appear in /orders.
    sub = client.post(
        "/paper-trading/orders",
        json={"symbol": "AAPL", "side": "buy", "quantity": 5, "reference_price": 100.0, "stop_loss": 95.0},
    )
    assert sub.status_code == 200
    oid = sub.json()["order_id"]

    r = client.get("/orders")
    assert r.status_code == 200
    assert len(r.json()) == 1
    assert r.json()[0]["order_id"] == oid
    assert r.json()[0]["status"] == "pending_approval"

    r_fills = client.get("/orders/fills")
    assert r_fills.status_code == 200
    assert r_fills.json() == []


def test_manual_order_endpoint_returns_pending_not_filled(client, monkeypatch):
    from nexustrade.web.api import orders as orders_api

    monkeypatch.setattr(
        orders_api, "submit_manual_order",
        AsyncMock(return_value={
            "approval_id": "approval-manual-1",
            "status": "pending",
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 1.0,
            "price": 100.0,
        }),
    )

    response = client.post("/orders/manual", json={
        "symbol": "AAPL", "side": "buy", "quantity": 1,
    })

    assert response.status_code == 200
    assert response.json()["status"] == "pending"
    assert response.json()["approval_id"] == "approval-manual-1"


def test_manual_order_rejected_without_running_loop(client):
    r = client.post("/orders/manual", json={
        "symbol": "AAPL", "side": "buy", "quantity": 1,
    })
    assert r.status_code == 409  # Loop not running


def test_risk_status(client):
    state = get_runtime_state()
    state.set_risk_status({"circuit_breaker_active": True, "circuit_breaker_reason": "test"})
    r = client.get("/risk")
    assert r.status_code == 200
    data = r.json()
    assert data["circuit_breaker_active"] is True


def test_audit_log_and_alerts_feed(client):
    state = get_runtime_state()
    state.audit.append(AuditEvent(
        timestamp="t", category="system", level="info", message="hi",
    ))
    state.alerts.append(AlertRecord(
        timestamp="t", title="fill", message="m", level="info",
        channels=["telegram"], delivered={"telegram": True},
    ))
    r = client.get("/audit/log")
    assert r.status_code == 200
    assert len(r.json()) == 1

    r = client.get("/audit/alerts")
    assert r.status_code == 200
    assert r.json()[0]["title"] == "fill"

    # Equity endpoint
    state.equity_curve.append(EquityPoint(
        timestamp="t", cash=100, positions_value=0, total_value=100,
        daily_pnl=0, total_pnl=0,
    ))
    r = client.get("/audit/equity")
    assert r.status_code == 200
    assert r.json()[0]["total_value"] == 100


def test_runtime_status_and_tick_without_loop(client, monkeypatch):
    from nexustrade.core import config as config_module
    from nexustrade.web.api import runtime as runtime_api

    r = client.get("/runtime")
    assert r.status_code == 200
    data = r.json()
    assert "is_running" in data
    assert data["loop_running"] is False

    summary = SimpleNamespace(
        correlation_id="tick-1",
        symbols=1,
        signals_emitted=0,
        composite_signals=0,
        orders_placed=0,
        orders_blocked=0,
        orders_pending=0,
        duration_ms=1,
        error=None,
    )
    loop = SimpleNamespace(
        is_running=False,
        state=SimpleNamespace(kill_switch_engaged=False, is_paused=False),
        tick_once=AsyncMock(return_value=summary),
    )
    config = object()
    monkeypatch.setattr(config_module, "load_config", lambda path: config)
    monkeypatch.setattr(runtime_api, "get_running_loop", lambda: None)
    create_loop = AsyncMock(return_value=loop)
    monkeypatch.setattr(runtime_api, "get_or_create_loop", create_loop)

    r = client.post("/runtime/tick", json={"config_path": "tests/fixtures/paper.yaml"})

    assert r.status_code == 200
    assert r.json() == {
        "correlation_id": "tick-1",
        "symbols": 1,
        "signals_emitted": 0,
        "composite_signals": 0,
        "orders_placed": 0,
        "orders_blocked": 0,
        "orders_pending": 0,
        "duration_ms": 1,
        "error": None,
    }
    create_loop.assert_awaited_once_with(
        config, config_path="tests/fixtures/paper.yaml"
    )
    loop.tick_once.assert_awaited_once_with()


def test_kill_switch_endpoints(client):
    r = client.post("/runtime/kill-switch", params={"reason": "test"})
    assert r.status_code == 200
    state = get_runtime_state()
    assert state.kill_switch_engaged

    r = client.post("/runtime/kill-switch/release")
    assert r.status_code == 200
    assert not state.kill_switch_engaged


def test_backtest_list_empty(client):
    r = client.get("/backtest")
    assert r.status_code == 200
    assert r.json() == {}


def test_provider_health_endpoint_reports_not_started(client, monkeypatch):
    from nexustrade.runtime import paper_loop

    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    response = client.get("/health/providers")

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_started",
        "provider_count": 0,
        "providers": {},
    }



def test_provider_health_events_endpoint_reports_not_started(client, monkeypatch):
    from nexustrade.runtime import paper_loop

    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    response = client.get("/health/providers/events")

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_started",
        "event_count": 0,
        "events": [],
    }


def test_provider_health_events_endpoint_returns_recent_events(client, monkeypatch):
    from types import SimpleNamespace

    from nexustrade.data.router import DataRouter
    from nexustrade.runtime import paper_loop

    router = DataRouter(provider_failure_threshold=2)
    router._provider_health.record_failure("primary", "network timeout")
    monkeypatch.setattr(
        paper_loop, "get_running_loop",
        lambda: SimpleNamespace(data_provider=router),
    )

    response = client.get("/health/providers/events?limit=1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["event_count"] == 1
    assert payload["events"][0]["provider"] == "primary"
    assert payload["events"][0]["event"] == "failure"


@pytest.mark.parametrize("limit", [0, 201])
def test_provider_health_events_endpoint_rejects_invalid_limit(client, limit):
    response = client.get("/health/providers/events", params={"limit": limit})
    assert response.status_code == 400


@pytest.mark.unit
def test_pending_approval_list_endpoint(client, monkeypatch):
    from nexustrade.web.api import orders as orders_api

    pending = [{"approval_id": "approval-1", "symbol": "AAPL", "side": "buy"}]
    monkeypatch.setattr(
        orders_api, "get_running_loop",
        lambda: SimpleNamespace(list_pending_approvals=lambda: pending),
    )

    response = client.get("/orders/pending")

    assert response.status_code == 200
    assert response.json() == pending


@pytest.mark.unit
def test_pending_approval_endpoint_calls_runtime_gate(client, monkeypatch):
    from nexustrade.web.api import orders as orders_api

    runtime = SimpleNamespace(
        approve_pending_approval=AsyncMock(return_value={
            "approval_id": "approval-1", "status": "filled",
        })
    )
    monkeypatch.setattr(orders_api, "get_running_loop", lambda: runtime)

    response = client.post("/orders/pending/approval-1/approve")

    assert response.status_code == 200
    assert response.json()["status"] == "filled"
    runtime.approve_pending_approval.assert_awaited_once_with(
        "approval-1", approved_by="local_loopback"
    )


@pytest.mark.unit
def test_pending_approval_reject_endpoint_calls_runtime_gate(client, monkeypatch):
    from nexustrade.web.api import orders as orders_api

    runtime = SimpleNamespace(
        reject_pending_approval=AsyncMock(return_value={
            "approval_id": "approval-1", "status": "rejected",
        })
    )
    monkeypatch.setattr(orders_api, "get_running_loop", lambda: runtime)

    response = client.post("/orders/pending/approval-1/reject")

    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    runtime.reject_pending_approval.assert_awaited_once_with("approval-1")



def test_runtime_initialize_constructs_runtime_without_starting_or_ticking(client, monkeypatch):
    from nexustrade.core import config as config_module
    from nexustrade.web.api import runtime as runtime_api

    config = object()
    monkeypatch.setattr(config_module, "load_config", lambda path: config)
    monkeypatch.setattr(runtime_api, "get_running_loop", lambda: None)

    runtime_state = SimpleNamespace()
    runtime_state.update_account = lambda account: setattr(runtime_state, "account", account)
    runtime_state.update_positions = lambda positions: setattr(runtime_state, "positions", positions)
    broker = SimpleNamespace(
        get_account=AsyncMock(return_value={
            "cash": 100000.0, "initial_cash": 100000.0,
            "positions_value": 0.0, "total_value": 100000.0,
            "total_pnl": 0.0, "daily_pnl": 0.0,
            "num_positions": 0, "num_trades": 0,
        }),
        get_positions=AsyncMock(return_value=[]),
    )
    loop = SimpleNamespace(
        config_path="tests/fixtures/paper.yaml",
        is_running=False,
        list_pending_approvals=lambda: [],
        broker=broker,
        state=runtime_state,
    )
    create_loop = AsyncMock(return_value=loop)
    monkeypatch.setattr(runtime_api, "get_or_create_loop", create_loop)

    response = client.post(
        "/runtime/initialize",
        json={"config_path": "tests/fixtures/paper.yaml"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "initialized",
        "config_path": "tests/fixtures/paper.yaml",
        "loop_running": False,
        "pending_approvals": 0,
    }
    create_loop.assert_awaited_once_with(
        config, config_path="tests/fixtures/paper.yaml"
    )
    broker.get_account.assert_awaited_once_with()
    broker.get_positions.assert_awaited_once_with()
    assert runtime_state.account["cash"] == 100000.0
    assert runtime_state.positions == []
    assert not hasattr(loop, "tick_once")


def test_runtime_initialize_reuses_existing_runtime_without_starting_it(client, monkeypatch):
    from nexustrade.web.api import runtime as runtime_api

    runtime_state = SimpleNamespace()
    runtime_state.update_account = lambda account: setattr(runtime_state, "account", account)
    runtime_state.update_positions = lambda positions: setattr(runtime_state, "positions", positions)
    broker = SimpleNamespace(
        get_account=AsyncMock(return_value={"cash": 100000.0, "initial_cash": 100000.0}),
        get_positions=AsyncMock(return_value=[]),
    )
    loop = SimpleNamespace(
        config_path="config/demo.yaml",
        is_running=False,
        list_pending_approvals=lambda: [{"approval_id": "approval-1"}],
        broker=broker,
        state=runtime_state,
    )
    monkeypatch.setattr(runtime_api, "get_running_loop", lambda: loop)
    create_loop = AsyncMock()
    monkeypatch.setattr(runtime_api, "get_or_create_loop", create_loop)

    response = client.post("/runtime/initialize")

    assert response.status_code == 200
    assert response.json() == {
        "status": "already_initialized",
        "config_path": "config/demo.yaml",
        "loop_running": False,
        "pending_approvals": 1,
    }
    create_loop.assert_not_awaited()
    broker.get_account.assert_awaited_once_with()
    broker.get_positions.assert_awaited_once_with()
    assert runtime_state.account["cash"] == 100000.0
