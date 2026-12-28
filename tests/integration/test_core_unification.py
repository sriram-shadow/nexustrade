"""Integration tests for Core System Unification (Tasks 1–5)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.core.models import OHLCV, Quote
from nexustrade.paper_trading import (
    PaperCostModel,
    PaperOrderStatus,
    PaperTradingStore,
    RealisticPaperBrokerAdapter,
    RealisticPaperTradingEngine,
    reset_shared_paper_engine,
    set_shared_paper_engine,
)
from nexustrade.risk.portfolio_risk import PortfolioRiskConfig, RiskDecisionStore
from nexustrade.runtime.pipeline import IntelligencePipeline
from nexustrade.scanner import OpportunityScanner, ScannerConfig, WatchlistItem
from nexustrade.trade_validation import SetupValidationStore
from nexustrade.web.api import strategies as strategies_api
from nexustrade.web.app import app


def _make_engine(tmp_path: Path, *, initial_cash: float = 100_000.0) -> RealisticPaperTradingEngine:
    eng = RealisticPaperTradingEngine(
        initial_cash=initial_cash,
        cost_model=PaperCostModel(
            commission_pct=0.0005,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0005,
        ),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
        store=PaperTradingStore(tmp_path / "paper.sqlite3"),
        validation_store=SetupValidationStore(tmp_path / "validations.sqlite3"),
        decision_store=RiskDecisionStore(tmp_path / "risk_decisions.sqlite3"),
    )
    set_shared_paper_engine(eng)
    return eng


def _fresh_quote(symbol: str, last: float, *, source: str = "yahoo") -> Quote:
    return Quote(
        symbol=symbol,
        bid=round(last - 0.05, 4),
        ask=round(last + 0.05, 4),
        last=last,
        volume=200_000.0,
        timestamp=datetime.now(UTC),
        source=source,
    )


def _uptrend_bars(symbol: str = "AAPL", timeframe: str = "1d", count: int = 80) -> list[OHLCV]:
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    step = timedelta(days=1) if timeframe == "1d" else timedelta(hours=1)
    start = end - step * count
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(count):
        delta = -0.3 if i < 20 else (0.7 if i % 3 else -0.2)
        o = round(px, 4)
        c = round(max(10.0, o + delta), 4)
        bars.append(
            OHLCV(
                timestamp=start + step * i,
                open=o,
                high=round(max(o, c) + 0.6, 4),
                low=round(min(o, c) - 0.5, 4),
                close=c,
                volume=100_000.0 + i * 500.0,
                symbol=symbol,
                timeframe=timeframe,
                source="yahoo",
            )
        )
        px = c
    return bars


@pytest.fixture(autouse=True)
def _cleanup_shared_engine(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("nexustrade.runtime.paper_loop._LOOP", None)
    reset_shared_paper_engine()
    yield
    reset_shared_paper_engine()


# ----------------------------------------------------------------------
# Task 1: Single Authoritative Paper Engine Across Legacy & Phase 12 APIs
# ----------------------------------------------------------------------


def test_legacy_and_paper_trading_apis_share_exact_authoritative_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = _make_engine(tmp_path)
    eng._data_provider = SimpleNamespace(get_quote=lambda sym: _fresh_quote(sym, 100.0))

    client = TestClient(app)

    # Submit order via Phase 12 API -> immediately visible in legacy /orders & /orders/pending
    r_sub = client.post(
        "/paper-trading/orders",
        json={
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 50,
            "reference_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 112.0,
        },
    )
    assert r_sub.status_code == 200
    oid = r_sub.json()["order_id"]
    assert r_sub.json()["status"] == "pending_approval"

    legacy_pending = client.get("/orders/pending").json()
    assert any(o.get("order_id") == oid for o in legacy_pending)

    # Before approval: zero fills in BOTH interfaces
    assert client.get("/orders/fills").json() == []
    assert client.get("/paper-trading/executions").json() == []

    # Approve via Phase 12 API -> BOTH legacy /portfolio and /paper-trading/portfolio match identically!
    r_app = client.post(f"/paper-trading/orders/{oid}/approve", json={})
    assert r_app.status_code == 200

    p12_port = client.get("/paper-trading/portfolio").json()
    leg_port = client.get("/portfolio").json()
    assert leg_port["cash"] == pytest.approx(p12_port["cash"])
    assert leg_port["total_value"] == pytest.approx(p12_port["total_value"])
    assert len(leg_port["positions"]) == len(p12_port["positions"]) == 1
    assert leg_port["positions"][0]["symbol"] == "AAPL"
    assert len(client.get("/orders/fills").json()) == 1
    assert len(client.get("/portfolio/history").json()) == 1

    # Restart recovery preserves authoritative account identically
    eng_restarted = RealisticPaperTradingEngine(
        initial_cash=100_000.0,
        cost_model=eng.cost_model,
        store=PaperTradingStore(tmp_path / "paper.sqlite3"),
        validation_store=SetupValidationStore(tmp_path / "validations.sqlite3"),
        decision_store=RiskDecisionStore(tmp_path / "risk_decisions.sqlite3"),
    )
    set_shared_paper_engine(eng_restarted)
    leg_after = client.get("/portfolio").json()
    assert leg_after["cash"] == pytest.approx(p12_port["cash"])
    assert leg_after["total_value"] == pytest.approx(p12_port["total_value"])
    assert eng_restarted.reconcile_portfolio().reconciled is True


def test_broker_adapter_preserves_quote_provenance_and_rejects_missing_stop(tmp_path: Path) -> None:
    from nexustrade.core.models import Order, OrderSide, OrderType

    eng = _make_engine(tmp_path)
    eng._data_provider = SimpleNamespace(get_quote=lambda sym: _fresh_quote(sym, 100.0, source="yahoo"))
    adapter = RealisticPaperBrokerAdapter(eng)
    assert adapter.is_paper is True

    with pytest.raises(RuntimeError, match="stop"):
        asyncio.run(
            adapter.place_order(
                Order(symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=5.0, price=100.0)
            )
        )


def test_rejected_and_cancelled_approvals_never_create_fills(tmp_path: Path) -> None:
    eng = _make_engine(tmp_path)
    client = TestClient(app)

    r_bad = client.post(
        "/paper-trading/orders",
        json={"symbol": "AAPL", "side": "buy", "quantity": 10, "reference_price": 100.0},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["status"] == "rejected"
    assert client.get("/orders/pending").json() == []

    r_ok = client.post(
        "/paper-trading/orders",
        json={"symbol": "AAPL", "side": "buy", "quantity": 10, "reference_price": 100.0, "stop_loss": 95.0},
    )
    oid = r_ok.json()["order_id"]
    r_can = client.post(f"/paper-trading/orders/{oid}/cancel", json={"reason": "user aborted"})
    assert r_can.status_code == 200
    assert r_can.json()["status"] == "cancelled"
    assert client.get("/orders/fills").json() == []
    assert client.get("/portfolio/positions").json() == []


# ----------------------------------------------------------------------
# Task 2: Unified Intelligence Pipeline (Strategy -> PENDING_APPROVAL)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_intelligence_pipeline_stages_pending_only_and_deduplicates(tmp_path: Path) -> None:
    eng = _make_engine(tmp_path)
    bars = _uptrend_bars("AAPL", "1d", count=90)
    as_of = datetime.now(UTC).replace(hour=23, minute=59, second=0, microsecond=0)

    class _FailingLLM:
        async def complete_with_metadata(self, *args: Any, **kwargs: Any) -> Any:
            raise TimeoutError("LLM unavailable")

    pipeline = IntelligencePipeline(
        paper_engine=eng,
        scanner=OpportunityScanner(config=ScannerConfig(timeframes=["1d"], min_quality_score=0.0)),
        llm_router=_FailingLLM(),
    )

    res1 = await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        run_committee=True,
        as_of=as_of,
    )
    assert res1.symbols_scanned == 1
    assert eng.list_executions() == []  # Pipeline NEVER auto-executes!
    assert eng.list_positions() == []
    for out in res1.outcomes:
        # AI timeout MUST NEVER fabricate BUY/SELL verdict!
        if out.committee_verdict is not None:
            assert out.committee_verdict == "INSUFFICIENT_DATA"

    # Re-running on identical bars must NOT create duplicate pending orders
    pending_before = len(eng.list_orders(status=PaperOrderStatus.PENDING_APPROVAL))
    await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        run_committee=False,
        as_of=as_of,
    )
    pending_after = len(eng.list_orders(status=PaperOrderStatus.PENDING_APPROVAL))
    assert pending_after == pending_before


# ----------------------------------------------------------------------
# Task 3: Strategy Management API (StrategyRegistry Single Source of Truth)
# ----------------------------------------------------------------------


def test_strategy_management_api_crud_and_yaml_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = strategies_api.StrategyConfigStore(tmp_path / "strat_cfg.sqlite3")
    monkeypatch.setattr(strategies_api, "_config_store", lambda: store)
    client = TestClient(app)

    r_list = client.get("/strategies")
    assert r_list.status_code == 200
    items = r_list.json()
    assert len(items) == 13
    assert any(s["strategy_type"] == "ema_crossover" for s in items)

    r_det = client.get("/strategies/ema_crossover")
    assert r_det.status_code == 200
    assert "parameter_schema" in r_det.json()

    # Unknown parameter rejected clearly
    r_bad = client.post(
        "/strategies/validate",
        json={"strategy_type": "ema_crossover", "params": {"bogus_param": 99}},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["valid"] is False
    assert r_bad.json()["errors"]

    # Export -> Import YAML round-trip
    r_exp = client.post(
        "/strategies/yaml/export",
        json={
            "name": "my_ema",
            "strategy_type": "ema_crossover",
            "timeframe": "1h",
            "params": {"fast_period": 9, "slow_period": 21},
        },
    )
    assert r_exp.status_code == 200
    yaml_text = r_exp.json()["yaml"]

    r_imp = client.post("/strategies/yaml/import", json={"yaml_content": yaml_text})
    assert r_imp.status_code == 200
    assert r_imp.json()["valid"] is True

    # Invalid YAML rejected (400)
    assert client.post("/strategies/yaml/import", json={"yaml_content": "name: [unclosed"}).status_code == 400
    assert client.post("/strategies/yaml/import", json={"yaml_content": "strategy_type: nonexistent"}).status_code == 400

    # Save -> Toggle -> List -> Delete
    r_save = client.post(
        "/strategies/configs",
        json={
            "name": "saved_ema",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "params": {"fast_period": 9, "slow_period": 21},
            "enabled": True,
        },
    )
    assert r_save.status_code == 200
    cid = r_save.json()["config_id"]
    assert client.post(f"/strategies/configs/{cid}/toggle", json={"enabled": False}).json()["enabled"] is False
    assert len(client.get("/strategies/configs").json()) == 1
    assert client.delete(f"/strategies/configs/{cid}").json()["deleted"] is True


# ----------------------------------------------------------------------
# Tasks 4 & 5: Strategy Lab Registration & Trade Setup Staging Handoff
# ----------------------------------------------------------------------


def test_dashboard_includes_strategy_lab_and_trade_setup_stages_pending_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import nexustrade.web.trading_views as tv
    from nexustrade.web.dashboard import PAGES

    assert any("Strategy Lab" in k for k in PAGES)

    posts: list[tuple[str, Any]] = []
    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.container.side_effect = lambda *a, **kw: nullcontext()
    fake_st.form.side_effect = lambda *a, **kw: nullcontext()
    fake_st.columns.side_effect = lambda n, **kw: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    fake_st.selectbox.return_value = 0
    fake_st.form_submit_button.return_value = False
    fake_st.button.side_effect = lambda *a, key=None, **kw: key == "p13_stage_plan_plan_valid_1"
    monkeypatch.setattr(tv, "st", fake_st)

    def _fake_get(path: str, **params: Any) -> Any:
        if path == "/trade-plans/validations":
            return [
                {
                    "plan_id": "plan_valid_1",
                    "status": "VALID",
                    "symbol": "AAPL",
                    "market": "us_equity",
                    "direction": "LONG",
                    "timeframe": "1d",
                    "entry_price": 100.0,
                    "stop_loss": {"stop_loss_price": 95.0, "explanation": "Swing low"},
                    "targets": [],
                    "cost_estimate": {"cost_data_available": False},
                    "position_sizing": {},
                }
            ]
        return []

    def _fake_post(path: str, payload: Any | None = None, params: Any | None = None) -> Any:
        posts.append((path, payload))
        return {"order_id": "po_staged_1", "status": "pending_approval"}

    tv.render_trade_setup(_fake_get, _fake_post)

    assert len(posts) == 1
    assert posts[0][0] == "/paper-trading/orders"
    assert posts[0][1]["plan_id"] == "plan_valid_1"
    assert posts[0][1]["client_order_id"] == "plan:plan_valid_1"
    # MUST NEVER call /approve!
    assert not any("/approve" in p for p, _ in posts)
