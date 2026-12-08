"""Tests for the read-only paper runtime readiness report."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexustrade.web.api import runtime


def _readiness_loop(
    *,
    broker_name: str = "paper",
    paused: bool = False,
    kill_switch: bool = False,
    approval_store: bool = True,
    tmp_path: Path | None = None,
    manual_approval: bool = True,
    supported_markets: list[str] | None = None,
):
    config = SimpleNamespace(
        risk=SimpleNamespace(
            max_position_pct=0.05,
            max_portfolio_risk=0.20,
            circuit_breaker=SimpleNamespace(
                max_daily_loss_pct=0.03,
                max_consecutive_losses=5,
                max_open_positions=10,
            ),
        ),
        markets={
            "us_equity": SimpleNamespace(symbols=["AAPL", "MSFT"]),
        },
        data=SimpleNamespace(
            providers=[SimpleNamespace(name="yahoo", enabled=True)],
        ),
    )
    state = SimpleNamespace(
        is_paused=paused,
        kill_switch_engaged=kill_switch,
    )
    if approval_store and tmp_path is not None:
        database_path = tmp_path / "pending_approvals.sqlite3"
        with sqlite3.connect(database_path) as connection:
            connection.execute(
                "CREATE TABLE pending_approvals "
                "(approval_id TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
    return SimpleNamespace(
        config=config,
        config_path="config/demo.yaml",
        state=state,
        broker=SimpleNamespace(
            name=broker_name,
            is_paper=broker_name in {"paper", "paper_broker"},
        ),
        data_provider=SimpleNamespace(providers={
            "yahoo": SimpleNamespace(
                supported_markets=supported_markets or ["us_equity"]
            )
        }),
        execution_engine=SimpleNamespace(),
        is_running=False,
        manual_approval_required=manual_approval,
        _approval_database_path=(
            tmp_path / "pending_approvals.sqlite3"
            if approval_store and tmp_path is not None
            else None
        ),
        _pending_approvals={"approval-1": object()},
    )


@pytest.mark.asyncio
async def test_readiness_reports_uninitialized_runtime(monkeypatch):
    monkeypatch.setattr(runtime, "get_running_loop", lambda: None)

    result = await runtime.runtime_readiness()

    assert result["status"] == "not_initialized"
    assert result["ready"] is False
    assert result["checks"][0]["name"] == "runtime_initialized"
    assert result["checks"][0]["status"] == "blocked"


@pytest.mark.asyncio
async def test_readiness_reports_paper_guardrails_and_configured_limits(monkeypatch, tmp_path):
    loop = _readiness_loop(tmp_path=tmp_path)
    monkeypatch.setattr(runtime, "get_running_loop", lambda: loop)

    result = await runtime.runtime_readiness()

    assert result["status"] == "ready"
    assert result["ready"] is True
    assert result["execution"] == {
        "effective_broker": "paper",
        "paper_only": True,
        "manual_approval_required": True,
    }
    assert result["risk_limits"]["max_position_pct"] == pytest.approx(0.05)
    assert result["risk_limits"]["max_portfolio_risk"] == pytest.approx(0.20)
    assert result["approvals"] == {
        "pending_count": 1,
        "durable_storage_enabled": True,
    }
    assert result["markets"]["us_equity"]["symbol_count"] == 2
    assert result["data"]["registered_providers"] == ["yahoo"]


@pytest.mark.asyncio
async def test_readiness_blocks_engaged_kill_switch_and_non_paper_broker(monkeypatch, tmp_path):
    loop = _readiness_loop(broker_name="live", kill_switch=True, tmp_path=tmp_path)
    monkeypatch.setattr(runtime, "get_running_loop", lambda: loop)

    result = await runtime.runtime_readiness()

    assert result["status"] == "blocked"
    assert result["ready"] is False
    check_status = {item["name"]: item["status"] for item in result["checks"]}
    assert check_status["paper_execution"] == "blocked"
    assert check_status["kill_switch"] == "blocked"


@pytest.mark.asyncio
async def test_readiness_blocks_when_approval_storage_is_not_durable(monkeypatch):
    loop = _readiness_loop(approval_store=False)
    monkeypatch.setattr(runtime, "get_running_loop", lambda: loop)

    result = await runtime.runtime_readiness()

    assert result["status"] == "blocked"
    assert result["ready"] is False
    assert result["approvals"]["durable_storage_enabled"] is False
    check_status = {item["name"]: item["status"] for item in result["checks"]}
    assert check_status["approval_persistence"] == "blocked"


@pytest.mark.asyncio
async def test_readiness_blocks_when_manual_approval_gate_is_not_confirmed(monkeypatch, tmp_path):
    loop = _readiness_loop(tmp_path=tmp_path, manual_approval=False)
    monkeypatch.setattr(runtime, "get_running_loop", lambda: loop)

    result = await runtime.runtime_readiness()

    assert result["ready"] is False
    assert result["execution"]["manual_approval_required"] is False
    check_status = {item["name"]: item["status"] for item in result["checks"]}
    assert check_status["manual_approval_required"] == "blocked"


@pytest.mark.asyncio
async def test_readiness_blocks_market_without_a_supporting_provider(monkeypatch, tmp_path):
    loop = _readiness_loop(tmp_path=tmp_path, supported_markets=["crypto"])
    monkeypatch.setattr(runtime, "get_running_loop", lambda: loop)

    result = await runtime.runtime_readiness()

    assert result["ready"] is False
    assert result["data"]["uncovered_markets"] == ["us_equity"]
    assert result["markets"]["us_equity"]["covered"] is False
    check_status = {item["name"]: item["status"] for item in result["checks"]}
    assert check_status["market_data"] == "blocked"


@pytest.mark.asyncio
async def test_readiness_blocks_missing_approval_database_table(monkeypatch, tmp_path):
    loop = _readiness_loop(approval_store=False)
    database_path = tmp_path / "broken.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE unrelated (value TEXT)")
    loop._approval_database_path = database_path
    monkeypatch.setattr(runtime, "get_running_loop", lambda: loop)

    result = await runtime.runtime_readiness()

    assert result["ready"] is False
    assert result["approvals"]["durable_storage_enabled"] is False
    check_status = {item["name"]: item["status"] for item in result["checks"]}
    assert check_status["approval_persistence"] == "blocked"
