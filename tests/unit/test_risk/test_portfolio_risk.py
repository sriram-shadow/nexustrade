"""Unit and integration tests for Phase 9 Risk Management & Position Sizing."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.config import RiskConfig
from nexustrade.core.models import PortfolioState, Position
from nexustrade.risk import (
    CircuitBreaker,
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
    decision_to_pending_approval_payload,
)
from nexustrade.trade_validation import (
    CostEstimate,
    ProfitTarget,
    SetupValidationStatus,
    SetupValidationStore,
    StructuralStopPlan,
    ValidatedTradePlan,
)


def _valid_plan(
    *,
    symbol: str = "AAPL",
    market: str = "us_equity",
    direction: str = "LONG",
    entry: float = 100.0,
    stop: float = 95.0,
    target: float = 112.0,
    status: SetupValidationStatus = SetupValidationStatus.VALID,
    warnings: list[str] | None = None,
) -> ValidatedTradePlan:
    now = datetime.now(UTC)
    dist = abs(entry - stop)
    return ValidatedTradePlan(
        plan_id=f"plan_{symbol}_{direction}".lower(),
        validated_at=now,
        as_of=now,
        status=status,
        symbol=symbol,
        market=market,
        direction=direction,  # type: ignore[arg-type]
        timeframe="1d",
        strategy_name="ema_crossover",
        entry_price=entry,
        entry_zone=(entry * 0.999, entry * 1.001),
        stop_loss=StructuralStopPlan(
            stop_loss_price=stop,
            structure_anchor=stop,
            structure_source="swing_low" if direction == "LONG" else "swing_high",
            volatility_buffer=0.5,
            atr_used=1.5,
            distance=dist,
            risk_pct=dist / entry,
            explanation="Structural pivot stop",
        ),
        targets=[
            ProfitTarget(
                label="T1_clustered_resistance",
                price=target,
                partial_exit_pct=1.0,
                source="clustered_resistance",
                gross_reward=abs(target - entry),
                gross_rr=abs(target - entry) / dist,
                net_reward=abs(target - entry) - 0.2,
                net_rr=(abs(target - entry) - 0.2) / dist,
            )
        ],
        overall_gross_rr=abs(target - entry) / dist,
        overall_net_rr=(abs(target - entry) - 0.2) / dist,
        costs=CostEstimate(
            commission_pct=0.0005,
            spread_pct=0.0005,
            slippage_pct=0.0005,
            cost_data_available=True,
            per_unit_round_trip_cost=0.2,
        ),
        warnings=warnings or [],
        summary="Valid test plan",
    )


def _portfolio(
    *,
    total_value: float = 100_000.0,
    cash: float = 100_000.0,
    daily_pnl: float = 0.0,
    positions: list[Position] | None = None,
    circuit_breaker_active: bool = False,
) -> PortfolioState:
    return PortfolioState(
        cash=cash,
        positions=positions or [],
        total_value=total_value,
        daily_pnl=daily_pnl,
        total_pnl=daily_pnl,
        open_orders=[],
        circuit_breaker_active=circuit_breaker_active,
    )


def _pos(symbol: str, qty: float, price: float) -> Position:
    return Position(
        symbol=symbol,
        quantity=qty,
        avg_entry_price=price,
        current_price=price,
        unrealized_pnl=0.0,
    )


# ---------------------------------------------------------------------------
# 1. Config Compatibility & Risk-Based Sizing Math
# ---------------------------------------------------------------------------


def test_config_compatibility_and_validation():
    compat = PortfolioRiskConfig.from_nexus_risk_config(RiskConfig())
    assert compat.max_position_pct == 0.05
    assert compat.max_portfolio_risk_pct == 0.20
    assert compat.max_total_exposure_pct == 0.50
    assert compat.max_daily_loss_pct == 0.03
    assert compat.max_consecutive_losses == 5
    assert compat.max_open_positions == 10

    with pytest.raises(ValueError):
        PortfolioRiskConfig(max_position_pct=0.20, max_symbol_exposure_pct=0.10)
    with pytest.raises(ValueError):
        MarketConstraints(lot_size=0.0)
    with pytest.raises(ValueError):
        MarketConstraints(tick_size=-0.01)


def test_yaml_config_max_portfolio_risk_and_separate_total_exposure():
    from nexustrade.core.config import load_config

    default_yaml = Path(__file__).resolve().parents[3] / "config" / "default.yaml"
    nexus_cfg = load_config(
        default_yaml,
        overrides={
            "risk": {
                "max_position_pct": 0.15,
                "max_portfolio_risk": 0.04,
                "circuit_breaker": {
                    "max_daily_loss_pct": 0.025,
                    "max_consecutive_losses": 4,
                    "max_open_positions": 6,
                    "cooldown_minutes": 45,
                },
            }
        },
    )
    compat = PortfolioRiskConfig.from_nexus_risk_config(nexus_cfg.risk)
    assert compat.max_position_pct == 0.15
    assert compat.max_portfolio_risk_pct == 0.04
    assert compat.max_total_exposure_pct == 0.50
    assert compat.max_daily_loss_pct == 0.025
    assert compat.max_consecutive_losses == 4
    assert compat.max_open_positions == 6
    assert compat.cooldown_minutes == 45.0

    # Portfolio already has $25,000 gross notional (25% > 4%!) and $3,500 stop-risk (3.5% of $100k).
    # Because max_portfolio_risk governs stop-risk (4%, leaving $500) and NOT total exposure (50%),
    # a 10-point stop trade sizes cleanly down to 50 shares ($5,000 notional -> 30% gross exposure).
    mgr = PortfolioRiskManager(config=compat)
    port = _portfolio(total_value=100_000.0, cash=75_000.0, positions=[_pos("MSFT", 250.0, 100.0)])
    dec = mgr.evaluate(
        _valid_plan(symbol="AAPL", entry=100.0, stop=90.0, target=125.0),
        port,
        open_position_risks={"MSFT": 3_500.0},
        correlation_matrix={("AAPL", "MSFT"): 0.1},
    )
    assert dec.verdict == RiskVerdict.REDUCED
    assert dec.approved_quantity == 50.0
    assert dec.projected_portfolio_risk_pct == pytest.approx(0.04, abs=1e-6)
    assert dec.projected_total_exposure_pct == pytest.approx(0.30, abs=1e-6)


def test_risk_based_sizing_and_approval_exact_calculation(tmp_path: Path):
    # equity=100,000, risk=1% -> budget=1,000; entry=100, stop=90 (dist=10) -> ideal=100 shares
    # notional = 10,000 <= max_position_pct (15% = 15,000) -> APPROVED 100 shares
    store = RiskDecisionStore(tmp_path / "decisions.sqlite3")
    cfg = PortfolioRiskConfig(
        risk_per_trade_pct=0.01,
        max_position_pct=0.15,
        max_symbol_exposure_pct=0.20,
        max_total_exposure_pct=0.50,
    )
    manager = PortfolioRiskManager(config=cfg, store=store)
    plan = _valid_plan(entry=100.0, stop=90.0, target=125.0)
    dec = manager.evaluate(plan, _portfolio(total_value=100_000.0, cash=100_000.0))

    assert dec.verdict == RiskVerdict.APPROVED
    assert dec.approved_quantity == 100.0
    assert dec.estimated_notional == 10_000.0
    assert dec.estimated_risk_amount == 1_000.0
    assert dec.estimated_risk_pct == 0.01
    assert dec.paper_only is True and dec.manual_approval_required is True
    assert dec.orders_created == 0
    assert store.load(dec.decision_id) is not None


# ---------------------------------------------------------------------------
# 2. Exposure, Portfolio Risk, Cash & Correlation Reductions / Rejections
# ---------------------------------------------------------------------------


def test_position_symbol_total_exposure_and_portfolio_risk_limits():
    # entry=100, stop=98 (dist=2) -> 1% risk budget ($1,000) would ask 500 shares ($50,000)!
    # max_position_pct=5% ($5,000) -> caps strictly down to 50 shares -> VERDICT REDUCED!
    cfg = PortfolioRiskConfig(
        risk_per_trade_pct=0.01,
        max_position_pct=0.05,
        max_symbol_exposure_pct=0.08,
        max_portfolio_risk_pct=0.03,
        max_total_exposure_pct=0.20,
    )
    manager = PortfolioRiskManager(config=cfg)
    plan = _valid_plan(symbol="AAPL", entry=100.0, stop=98.0, target=106.0)
    dec_red = manager.evaluate(plan, _portfolio())
    assert dec_red.verdict == RiskVerdict.REDUCED
    assert dec_red.requested_risk_quantity == 500.0
    assert dec_red.approved_quantity == 50.0
    assert dec_red.estimated_risk_amount == 100.0  # Reduced, never increased!

    # Existing AAPL exposure 8% ($8,000) hits max_symbol_exposure_pct=8% -> REJECTED!
    full_sym_port = _portfolio(cash=92_000.0, positions=[_pos("AAPL", 80.0, 100.0)])
    dec_sym_rej = manager.evaluate(plan, full_sym_port)
    assert dec_sym_rej.verdict == RiskVerdict.REJECTED
    assert any("AAPL" in r and "exposure" in r.lower() for r in dec_sym_rej.rejection_reasons)

    # Open portfolio risk already consumes 2.8% out of max 3.0% -> remaining risk=$200
    tight_risk_port = _portfolio(
        cash=90_000.0,
        positions=[_pos("MSFT", 100.0, 100.0)],
    )
    dec_risk_red = manager.evaluate(
        _valid_plan(symbol="NVDA", entry=100.0, stop=90.0, target=120.0),
        tight_risk_port,
        open_position_risks={"MSFT": 2_800.0},
        correlation_matrix={("NVDA", "MSFT"): 0.2},
    )
    # Remaining risk = $200 / stop_dist 10 = 20 shares!
    assert dec_risk_red.verdict == RiskVerdict.REDUCED
    assert dec_risk_red.approved_quantity == 20.0

    # When open_position_risks omits MSFT, manager does not assume zero risk (logs conservative allowance warning)
    dec_unknown_risk = manager.evaluate(
        _valid_plan(symbol="NVDA", entry=100.0, stop=90.0, target=120.0),
        tight_risk_port,
        correlation_matrix={("NVDA", "MSFT"): 0.2},
    )
    assert dec_unknown_risk.verdict == RiskVerdict.REDUCED
    assert dec_unknown_risk.approved_quantity == 50.0
    assert any("Open stop-loss unknown" in w for w in dec_unknown_risk.warnings)


def test_correlation_concentration_and_max_open_positions():
    cfg = PortfolioRiskConfig(
        risk_per_trade_pct=0.02,
        max_position_pct=0.20,
        max_symbol_exposure_pct=0.20,
        max_correlated_exposure_pct=0.15,
        max_total_exposure_pct=0.80,
        max_open_positions=2,
        correlation_threshold=0.70,
    )
    manager = PortfolioRiskManager(config=cfg)

    # Existing MSFT $10,000 (10%), GOOGL $4,000 (4%). Candidate AAPL has corr=0.85 with MSFT (10%):
    # Remaining correlated budget = 15% - 10% = $5,000 -> caps AAPL to 50 shares!
    # Wait: max_open_positions=2 blocks NEW symbol if 2 already open! Let's test both:
    port_2pos = _portfolio(
        cash=86_000.0,
        positions=[
            _pos("MSFT", 100.0, 100.0),
            _pos("GOOGL", 40.0, 100.0),
        ],
    )
    dec_max_pos = manager.evaluate(
        _valid_plan(symbol="AAPL", entry=100.0, stop=95.0, target=115.0),
        port_2pos,
        open_position_risks={"MSFT": 500.0, "GOOGL": 200.0},
        correlation_matrix={("AAPL", "MSFT"): 0.85, ("AAPL", "GOOGL"): 0.20},
    )
    assert dec_max_pos.verdict == RiskVerdict.REJECTED
    assert any("Open positions" in r for r in dec_max_pos.rejection_reasons)

    # Allow 5 open positions and re-test correlation cap directly
    corr_mgr = PortfolioRiskManager(config=cfg.model_copy(update={"max_open_positions": 5}))
    dec_corr = corr_mgr.evaluate(
        _valid_plan(symbol="AAPL", entry=100.0, stop=90.0, target=125.0),
        port_2pos,
        open_position_risks={"MSFT": 500.0, "GOOGL": 200.0},
        correlation_matrix={("AAPL", "MSFT"): 0.85, ("AAPL", "GOOGL"): 0.15},
    )
    assert dec_corr.verdict == RiskVerdict.REDUCED
    assert dec_corr.approved_quantity == 50.0  # $5,000 remaining correlated headroom
    assert dec_corr.projected_correlated_exposure_pct == 0.15


# ---------------------------------------------------------------------------
# 3. Daily Loss, Consecutive Losses & Circuit Breakers
# ---------------------------------------------------------------------------


def test_daily_loss_and_consecutive_loss_circuit_breakers():
    cfg = PortfolioRiskConfig(max_daily_loss_pct=0.03, max_consecutive_losses=3)
    mgr = PortfolioRiskManager(config=cfg)
    plan = _valid_plan(entry=100.0, stop=95.0, target=115.0)

    # 3% daily loss on $100k (-$3,500) -> REJECTED + triggers circuit breaker
    dec_daily = mgr.evaluate(plan, _portfolio(total_value=100_000.0, cash=96_500.0, daily_pnl=-3_500.0))
    assert dec_daily.verdict == RiskVerdict.REJECTED
    assert mgr.circuit_breaker.is_triggered is True

    # Reset and verify consecutive closed-trade losses streak also trips circuit breaker
    mgr.circuit_breaker.reset()
    dec_streak = mgr.evaluate(
        plan,
        _portfolio(total_value=100_000.0, cash=100_000.0, daily_pnl=-500.0),
        recent_trade_pnls=[200.0, -100.0, -150.0, -80.0],
    )
    assert dec_streak.verdict == RiskVerdict.REJECTED
    assert any("Consecutive losses (3)" in r for r in dec_streak.rejection_reasons)
    assert mgr.circuit_breaker.is_triggered is True


# ---------------------------------------------------------------------------
# 4. Market Constraints (Lot Size, Tick Size, Shortability) & Missing Data
# ---------------------------------------------------------------------------


def test_market_constraints_and_missing_invalid_data():
    mgr = PortfolioRiskManager(
        config=PortfolioRiskConfig(risk_per_trade_pct=0.01, max_position_pct=0.50, max_symbol_exposure_pct=0.50)
    )

    # 1. Missing portfolio -> REJECTED cleanly (never zero-fill!)
    assert mgr.evaluate(_valid_plan(), None).verdict == RiskVerdict.REJECTED

    # 2. Zero / non-finite portfolio equity -> REJECTED
    assert mgr.evaluate(_valid_plan(), _portfolio(total_value=0.0, cash=0.0)).verdict == RiskVerdict.REJECTED

    # 3. Phase 8 NEEDS_REVIEW plan -> Risk decision stays NEEDS_REVIEW (not auto-approved!)
    review_plan = _valid_plan(status=SetupValidationStatus.NEEDS_REVIEW, warnings=["Cost profile unavailable"])
    dec_rev = mgr.evaluate(review_plan, _portfolio())
    assert dec_rev.verdict == RiskVerdict.NEEDS_REVIEW

    # 4. Lot size rounding strictly DOWN (never up!) and rejection below minimum_quantity
    # risk budget = $1,000, stop_dist = 10 -> ideal 100 shares, lot_size=60 -> floors strictly to 60!
    fno_dec = mgr.evaluate(
        _valid_plan(symbol="RELIANCE.NS", market="india_equity", entry=100.0, stop=90.0, target=120.0),
        _portfolio(),
        constraints=MarketConstraints(market="india_equity", lot_size=60.0, minimum_quantity=60.0),
    )
    assert fno_dec.verdict == RiskVerdict.REDUCED
    assert fno_dec.approved_quantity == 60.0

    # lot_size=250 -> ideal 100 < 250 minimum -> REJECTED (never forced up to 250!)
    too_small = mgr.evaluate(
        _valid_plan(symbol="RELIANCE", market="india_equity", entry=100.0, stop=90.0, target=120.0),
        _portfolio(),
        constraints=MarketConstraints(market="india_equity", is_fno=True),  # DEFAULT_LOT_SIZES["RELIANCE"] == 250
    )
    assert too_small.verdict == RiskVerdict.REJECTED

    # 5. Tick-size violation rejected cleanly
    off_tick = mgr.evaluate(
        _valid_plan(entry=100.03, stop=95.0, target=115.0),
        _portfolio(),
        constraints=MarketConstraints(market="india_equity", tick_size=0.05),
    )
    assert off_tick.verdict == RiskVerdict.REJECTED
    assert any("tick_size" in r for r in off_tick.rejection_reasons)

    # 6. Short disabled market blocks SHORT setups
    no_short = mgr.evaluate(
        _valid_plan(direction="SHORT", entry=100.0, stop=105.0, target=90.0),
        _portfolio(),
        constraints=MarketConstraints(market="us_equity", shortable=False),
    )
    assert no_short.verdict == RiskVerdict.REJECTED
    assert any("Short selling is disabled" in r for r in no_short.rejection_reasons)


# ---------------------------------------------------------------------------
# 5. Manual Approval Integration & REST API Safeguards
# ---------------------------------------------------------------------------


def test_manual_approval_queue_payload_and_api_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.runtime.state import RuntimeState
    from nexustrade.web.api import risk as risk_api
    from nexustrade.web.app import app

    val_store = SetupValidationStore(tmp_path / "vals.sqlite3")
    dec_store = RiskDecisionStore(tmp_path / "decs.sqlite3")
    monkeypatch.setattr(risk_api, "_validation_store", lambda: val_store)
    monkeypatch.setattr(risk_api, "_decision_store", lambda: dec_store)

    valid_plan = _valid_plan(entry=100.0, stop=95.0, target=115.0)
    review_plan = _valid_plan(symbol="MSFT", status=SetupValidationStatus.NEEDS_REVIEW, warnings=["No costs"])
    val_store.save(valid_plan)
    val_store.save(review_plan)

    # Also verify direct rejection of non-approved decisions before queuing
    rejected_dec = PortfolioRiskManager().evaluate(_valid_plan(status=SetupValidationStatus.INVALID), _portfolio())
    with pytest.raises(ValueError, match="APPROVED or REDUCED"):
        decision_to_pending_approval_payload(rejected_dec, valid_plan)

    # Mock PaperTradingLoop runtime to inspect approval queue without filling anything automatically
    import asyncio

    pending_store: dict[str, dict] = {}
    persisted: list[str] = []

    class FakeLoop:
        config = SimpleNamespace(risk=RiskConfig())
        broker = SimpleNamespace(_shortable_markets=set())
        state = RuntimeState()
        risk_engine = SimpleNamespace(circuit_breaker=CircuitBreaker({}))
        _approval_lock = asyncio.Lock()
        _pending_approvals = pending_store

        async def _portfolio_snapshot(self):
            return _portfolio(total_value=100_000.0, cash=100_000.0)

        async def _validate_order_before_execution(self, order, market_data, correlation_id):
            return True, []

        def _expire_pending_approvals(self):
            pass

        def _find_pending_order(self, symbol, side):
            return None

        def _persist_pending_approval(self, approval_id, item):
            persisted.append(approval_id)

    monkeypatch.setattr(paper_loop_mod, "get_running_loop", lambda: FakeLoop())

    client = TestClient(app)

    # 1. Evaluate VALID plan via API -> returns REDUCED (5% max_position_pct = 50 shares) and 0 orders!
    eval_resp = client.post("/risk/evaluate-plan", json={"plan_id": valid_plan.plan_id})
    assert eval_resp.status_code == 200
    dec_body = eval_resp.json()
    assert dec_body["verdict"] == "reduced"
    assert dec_body["approved_quantity"] == 50.0
    assert dec_body["orders_created"] == 0
    assert dec_body["paper_only"] is True and dec_body["manual_approval_required"] is True

    # 2. Evaluate NEEDS_REVIEW plan -> returns needs_review and CANNOT be queued!
    rev_resp = client.post("/risk/evaluate-plan", json={"plan_id": review_plan.plan_id})
    assert rev_resp.status_code == 200
    assert rev_resp.json()["verdict"] == "needs_review"

    bad_queue = client.post("/risk/queue-plan", json={"decision_id": rev_resp.json()["decision_id"]})
    assert bad_queue.status_code == 400

    # 3. Queue REDUCED decision -> creates PENDING approval ticket only (zero fills/executions!)
    q_resp = client.post("/risk/queue-plan", json={"decision_id": dec_body["decision_id"]})
    assert q_resp.status_code == 200
    q_body = q_resp.json()
    assert q_body["status"] == "pending"
    assert q_body["orders_executed"] == 0
    assert q_body["manual_approval_required"] is True
    assert q_body["paper_only"] is True
    assert q_body["quantity"] == 50.0
    assert len(persisted) == 1 and len(pending_store) == 1

    # 4. Persisted audit decisions list & lookup
    list_resp = client.get("/risk/decisions")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 2

    one_resp = client.get(f"/risk/decisions/{dec_body['decision_id']}")
    assert one_resp.status_code == 200
    assert one_resp.json()["decision_id"] == dec_body["decision_id"]


def test_queue_plan_revalidates_fresh_portfolio_exposure_cash_and_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import asyncio
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.runtime.state import RuntimeState
    from nexustrade.web.api import risk as risk_api
    from nexustrade.web.app import app

    val_store = SetupValidationStore(tmp_path / "vals.sqlite3")
    dec_store = RiskDecisionStore(tmp_path / "decs.sqlite3")
    monkeypatch.setattr(risk_api, "_validation_store", lambda: val_store)
    monkeypatch.setattr(risk_api, "_decision_store", lambda: dec_store)

    plan = _valid_plan(symbol="AAPL", entry=100.0, stop=95.0, target=115.0)
    val_store.save(plan)

    current_portfolio = [_portfolio(total_value=100_000.0, cash=100_000.0)]
    pending_store: dict[str, dict] = {}

    class FakeLoop:
        config = SimpleNamespace(risk=RiskConfig(), markets={})
        broker = SimpleNamespace(_shortable_markets=set())
        state = RuntimeState()
        risk_engine = SimpleNamespace(circuit_breaker=CircuitBreaker({}))
        _approval_lock = asyncio.Lock()
        _pending_approvals = pending_store

        async def _portfolio_snapshot(self):
            return current_portfolio[0]

        async def _validate_order_before_execution(self, order, market_data, correlation_id):
            return True, []

        def _expire_pending_approvals(self):
            pass

        def _find_pending_order(self, symbol, side):
            return None

        def _persist_pending_approval(self, approval_id, item):
            pass

    monkeypatch.setattr(paper_loop_mod, "get_running_loop", lambda: FakeLoop())
    client = TestClient(app)

    # Initial evaluation on full cash portfolio approves 50 shares (capped by 5% max_position_pct)
    eval_resp = client.post("/risk/evaluate-plan", json={"plan_id": plan.plan_id})
    assert eval_resp.status_code == 200
    orig_id = eval_resp.json()["decision_id"]
    assert eval_resp.json()["approved_quantity"] == 50.0

    # 1. Between evaluation and queueing, available cash drops to $2,000 -> safe qty drops to 20!
    current_portfolio[0] = _portfolio(total_value=100_000.0, cash=2_000.0)
    q_resp = client.post("/risk/queue-plan", json={"decision_id": orig_id})
    assert q_resp.status_code == 200
    q_body = q_resp.json()
    assert q_body["quantity"] == 20.0
    assert q_body["manual_approval_required"] is True
    assert q_body["paper_only"] is True
    assert q_body["orders_executed"] == 0
    assert q_body["decision_id"] == orig_id

    persisted_updated = dec_store.load(orig_id)
    assert persisted_updated is not None
    assert persisted_updated.approved_quantity == 20.0
    queued_ticket = next(iter(pending_store.values()))
    assert queued_ticket["order"].quantity == 20.0
    pending_store.clear()

    # 2. Existing exposure reaches per-symbol cap before queueing -> REJECTED (409), nothing queued!
    current_portfolio[0] = _portfolio(total_value=100_000.0, cash=100_000.0)
    eval_exp_id = client.post("/risk/evaluate-plan", json={"plan_id": plan.plan_id}).json()["decision_id"]
    current_portfolio[0] = _portfolio(
        total_value=100_000.0, cash=90_000.0, positions=[_pos("AAPL", 100.0, 100.0)]
    )
    rej_exp = client.post("/risk/queue-plan", json={"decision_id": eval_exp_id})
    assert rej_exp.status_code == 409
    assert len(pending_store) == 0
    assert dec_store.load(eval_exp_id).verdict == RiskVerdict.REJECTED  # type: ignore[union-attr]

    # 3. Circuit breaker trips before queueing -> REJECTED (409), nothing queued!
    current_portfolio[0] = _portfolio(total_value=100_000.0, cash=100_000.0)
    eval_cb_id = client.post("/risk/evaluate-plan", json={"plan_id": plan.plan_id}).json()["decision_id"]
    current_portfolio[0] = _portfolio(
        total_value=100_000.0, cash=96_000.0, daily_pnl=-4_000.0, circuit_breaker_active=True
    )
    rej_cb = client.post("/risk/queue-plan", json={"decision_id": eval_cb_id})
    assert rej_cb.status_code == 409
    assert len(pending_store) == 0
    assert dec_store.load(eval_cb_id).verdict == RiskVerdict.REJECTED  # type: ignore[union-attr]

    # 4. Plan status flips to NEEDS_REVIEW before queueing -> BLOCKED (409), nothing queued!
    FakeLoop.risk_engine.circuit_breaker.reset()
    current_portfolio[0] = _portfolio(total_value=100_000.0, cash=100_000.0)
    eval_rev_id = client.post("/risk/evaluate-plan", json={"plan_id": plan.plan_id}).json()["decision_id"]
    val_store.save(plan.model_copy(update={"status": SetupValidationStatus.NEEDS_REVIEW, "warnings": ["Stale"]}))
    rej_rev = client.post("/risk/queue-plan", json={"decision_id": eval_rev_id})
    assert rej_rev.status_code == 409
    assert len(pending_store) == 0
    assert dec_store.load(eval_rev_id).verdict == RiskVerdict.NEEDS_REVIEW  # type: ignore[union-attr]


def test_indian_fno_configured_lot_sizes_and_below_minimum_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import asyncio
    from nexustrade.core.config import MarketConfig
    from nexustrade.risk.india_rules import IndiaRiskRules
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.runtime.state import RuntimeState
    from nexustrade.web.api import risk as risk_api
    from nexustrade.web.app import app

    val_store = SetupValidationStore(tmp_path / "vals.sqlite3")
    dec_store = RiskDecisionStore(tmp_path / "decs.sqlite3")
    monkeypatch.setattr(risk_api, "_validation_store", lambda: val_store)
    monkeypatch.setattr(risk_api, "_decision_store", lambda: dec_store)

    nifty_plan = _valid_plan(symbol="NIFTY", market="india_fno", entry=100.0, stop=90.0, target=125.0)
    reliance_plan = _valid_plan(symbol="RELIANCE", market="india_equity", entry=100.0, stop=90.0, target=125.0)
    unknown_fno_plan = _valid_plan(symbol="UNKNOWNFNO", market="india_fno", entry=100.0, stop=90.0, target=125.0)
    val_store.save(nifty_plan)
    val_store.save(reliance_plan)
    val_store.save(unknown_fno_plan)

    current_portfolio = [_portfolio(total_value=1_000_000.0, cash=1_000_000.0)]
    pending_store: dict[str, dict] = {}

    class FakeLoop:
        config = SimpleNamespace(
            risk=RiskConfig(max_position_pct=0.05),
            markets={"india_fno": MarketConfig(symbols=["NIFTY", "UNKNOWNFNO"])},
        )
        broker = SimpleNamespace(_shortable_markets=set())
        state = RuntimeState()
        risk_engine = SimpleNamespace(
            circuit_breaker=CircuitBreaker({}),
            pre_trade=SimpleNamespace(
                india_rules=IndiaRiskRules({"lot_sizes": {"NIFTY": 75, "RELIANCE": 250}})
            ),
        )
        _approval_lock = asyncio.Lock()
        _pending_approvals = pending_store

        async def _portfolio_snapshot(self):
            return current_portfolio[0]

        async def _validate_order_before_execution(self, order, market_data, correlation_id):
            return True, []

        def _expire_pending_approvals(self):
            pass

        def _find_pending_order(self, symbol, side):
            return None

        def _persist_pending_approval(self, approval_id, item):
            pass

    monkeypatch.setattr(paper_loop_mod, "get_running_loop", lambda: FakeLoop())
    client = TestClient(app)

    # 1. Configured NIFTY F&O lot_size=75 applies automatically via india_fno + IndiaRiskRules:
    # 5% of $1M = $50k (500 shares) -> floors cleanly to 450 shares (6 lots of 75)
    nifty_resp = client.post("/risk/evaluate-plan", json={"plan_id": nifty_plan.plan_id})
    assert nifty_resp.status_code == 200
    assert nifty_resp.json()["verdict"] == "reduced"
    assert nifty_resp.json()["approved_quantity"] == 450.0
    assert nifty_resp.json()["constraints"]["is_fno"] is True
    assert nifty_resp.json()["constraints"]["lot_size"] == 75.0

    # When cash drops to $16,000 before queueing -> /risk/queue-plan preserves F&O lot_size=75 (queues 150, NOT 160!)
    current_portfolio[0] = _portfolio(total_value=1_000_000.0, cash=16_000.0)
    nifty_q = client.post("/risk/queue-plan", json={"decision_id": nifty_resp.json()["decision_id"]})
    assert nifty_q.status_code == 200
    assert nifty_q.json()["quantity"] == 150.0
    pending_store.clear()

    # 2. RELIANCE on india_equity: equity mode allows 50 shares on $100k, but with is_fno=True it requires lot_size=250 -> REJECTED!
    current_portfolio[0] = _portfolio(total_value=100_000.0, cash=100_000.0)
    rel_eq = client.post("/risk/evaluate-plan", json={"plan_id": reliance_plan.plan_id, "is_fno": False})
    assert rel_eq.status_code == 200
    assert rel_eq.json()["approved_quantity"] == 50.0

    rel_fno = client.post("/risk/evaluate-plan", json={"plan_id": reliance_plan.plan_id, "is_fno": True})
    assert rel_fno.status_code == 200
    assert rel_fno.json()["verdict"] == "rejected"
    assert any("minimum_quantity" in r or "250" in r for r in rel_fno.json()["rejection_reasons"])

    # 3. Unconfigured F&O symbol NEVER guesses or falls back to lot_size=1!
    unk_resp = client.post("/risk/evaluate-plan", json={"plan_id": unknown_fno_plan.plan_id})
    assert unk_resp.status_code == 200
    assert unk_resp.json()["verdict"] == "rejected"
    assert any("not configured" in r.lower() for r in unk_resp.json()["rejection_reasons"])

    # 4. Bypass attempt via is_fno=false on india_fno plan or F&O symbol MUST be rejected cleanly!
    bypass_api = client.post("/risk/evaluate-plan", json={"plan_id": nifty_plan.plan_id, "is_fno": False})
    assert bypass_api.status_code == 400
    assert "contradictory" in bypass_api.json()["detail"].lower()

    # Smaller lot_size=1 override on configured NIFTY india_fno must also be rejected!
    bypass_lot = client.post("/risk/evaluate-plan", json={"plan_id": nifty_plan.plan_id, "lot_size": 1.0})
    assert bypass_lot.status_code == 200
    assert bypass_lot.json()["verdict"] == "rejected"
    assert any("violates configured f&o lot_size" in r.lower() for r in bypass_lot.json()["rejection_reasons"])

    # Direct Python manager bypass with MarketConstraints(market="india_fno", is_fno=False) also rejects!
    direct_bypass = PortfolioRiskManager().evaluate(
        nifty_plan,
        _portfolio(total_value=1_000_000.0, cash=1_000_000.0),
        constraints=MarketConstraints(market="india_fno", is_fno=False),
    )
    assert direct_bypass.verdict == RiskVerdict.REJECTED
    assert any("contradictory" in r.lower() for r in direct_bypass.rejection_reasons)


@pytest.mark.asyncio
async def test_final_approval_revalidates_phase9_and_protects_all_order_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from unittest.mock import AsyncMock
    import httpx
    from nexustrade.core.config import (
        AgentConfig,
        BrokerEntry,
        ExecutionConfig,
        LLMConfig,
        LLMProviderConfig,
        MarketConfig,
        NexusTradeConfig,
    )
    from nexustrade.core.models import CompositeSignal, Quote, SignalDirection
    from nexustrade.risk.india_rules import IndiaRiskRules
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.runtime.paper_loop import PaperTradingLoop, submit_manual_order
    from nexustrade.web.api import risk as risk_api
    from nexustrade.web.app import app

    val_store = SetupValidationStore(tmp_path / "vals.sqlite3")
    dec_store = RiskDecisionStore(tmp_path / "decs.sqlite3")
    monkeypatch.setattr(risk_api, "_validation_store", lambda: val_store)
    monkeypatch.setattr(risk_api, "_decision_store", lambda: dec_store)

    cfg = NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="test"),
            deep=LLMProviderConfig(provider="ollama", model="test"),
        ),
        agents=AgentConfig(enabled=[]),
        execution=ExecutionConfig(
            mode="python",
            brokers=[BrokerEntry(name="paper", enabled=True, markets=["us_equity", "india_fno"])],
        ),
        markets={
            "us_equity": MarketConfig(symbols=["AAPL", "MSFT"]),
            "india_fno": MarketConfig(symbols=["NIFTY"]),
        },
    )
    cfg.risk.max_position_pct = 0.05
    cfg.risk.max_portfolio_risk = 0.20
    cfg.risk.circuit_breaker.max_open_positions = 1

    loop = PaperTradingLoop(cfg, config_path="phase9-approval-test.yaml")
    loop._risk_decision_store = dec_store
    loop._validation_store = val_store
    loop.risk_engine.pre_trade.india_rules = IndiaRiskRules({"lot_sizes": {"NIFTY": 75}})

    async def _get_quote(sym: str) -> Quote:
        return Quote(symbol=sym, bid=99.9, ask=100.1, last=100.0, volume=1000, timestamp=datetime.now(UTC), source="test")

    loop.data_provider = SimpleNamespace(get_quote=_get_quote)
    current_port = [_portfolio(total_value=100_000.0, cash=100_000.0)]

    async def _snap():
        return current_port[0]

    loop._portfolio_snapshot = _snap
    loop.alerts.dispatch = AsyncMock()
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)

    aapl_plan = _valid_plan(symbol="AAPL", entry=100.0, stop=95.0, target=115.0)
    val_store.save(aapl_plan)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://nexustrade.test") as client:
        # 1. Evaluate & queue 50 AAPL shares (max_position_pct=5% = $5,000)
        eval_r = await client.post("/risk/evaluate-plan", json={"plan_id": aapl_plan.plan_id})
        assert eval_r.status_code == 200
        dec_id = eval_r.json()["decision_id"]
        assert eval_r.json()["approved_quantity"] == 50.0

        q_r = await client.post("/risk/queue-plan", json={"decision_id": dec_id})
        assert q_r.status_code == 200
        approval_id = q_r.json()["approval_id"]
        assert q_r.json()["quantity"] == 50.0

        # 2. Before final approval, cash shrinks to $2,000 -> safe qty drops to 20!
        # Approving MUST NOT silently fill 20 or 50; must update ticket to 20 and ask user to re-approve!
        current_port[0] = _portfolio(total_value=100_000.0, cash=2_000.0)
        app_1 = await client.post(f"/orders/pending/{approval_id}/approve")
        assert app_1.status_code == 409
        assert "review the updated order" in app_1.json()["detail"].lower()
        assert (await client.get("/orders/fills")).json() == []
        assert loop.list_pending_approvals()[0]["quantity"] == 20.0
        assert dec_store.load(dec_id).approved_quantity == 20.0  # type: ignore[union-attr]

        # Second explicit approval at stable updated qty=20 executes paper fill once!
        app_2 = await client.post(f"/orders/pending/{approval_id}/approve")
        assert app_2.status_code == 200
        assert app_2.json()["status"] == "filled"
        assert app_2.json()["filled_qty"] == 20.0

        # 3. Stale/INVALID plan at final approval blocks execution cleanly!
        current_port[0] = _portfolio(total_value=100_000.0, cash=100_000.0)
        eval_2 = (await client.post("/risk/evaluate-plan", json={"plan_id": aapl_plan.plan_id})).json()["decision_id"]
        ap_2 = (await client.post("/risk/queue-plan", json={"decision_id": eval_2})).json()["approval_id"]
        val_store.save(aapl_plan.model_copy(update={"status": SetupValidationStatus.INVALID, "warnings": ["Expired"]}))
        app_stale = await client.post(f"/orders/pending/{ap_2}/approve")
        assert app_stale.status_code == 409
        assert len((await client.get("/orders/fills")).json()) == 1  # Still only the 1 fill from above
        await client.post(f"/orders/pending/{ap_2}/reject")

        # 4. Open-position limit breached at final approval blocks execution cleanly!
        val_store.save(aapl_plan)  # restore valid plan
        eval_3 = (await client.post("/risk/evaluate-plan", json={"plan_id": aapl_plan.plan_id})).json()["decision_id"]
        ap_3 = (await client.post("/risk/queue-plan", json={"decision_id": eval_3})).json()["approval_id"]
        current_port[0] = _portfolio(total_value=100_000.0, cash=90_000.0, positions=[_pos("MSFT", 100.0, 100.0)])
        app_open = await client.post(f"/orders/pending/{ap_3}/approve")
        assert app_open.status_code == 409
        assert "open positions" in app_open.json()["detail"].lower()
        await client.post(f"/orders/pending/{ap_3}/reject")

        # 5. Manual order & _maybe_execute protections:
        # 5a. Manual order without stop_loss or plan_id MUST fail closed (no invented ATR!)
        with pytest.raises(ValueError, match="structural stop_loss or validated plan_id"):
            await submit_manual_order("AAPL", "buy", 1, price=100.0)

        # 5b. Manual order with contradictory is_fno=False on india_fno MUST fail!
        with pytest.raises(ValueError, match="Contradictory"):
            await submit_manual_order("NIFTY", "buy", 75, price=100.0, market="india_fno", stop_loss=95.0, is_fno=False)

        # 5c. Manual order honoring open_position limit fails even with explicit stop_loss!
        with pytest.raises(ValueError, match="Open positions"):
            await submit_manual_order("AAPL", "buy", 1, price=100.0, stop_loss=95.0)

        # 5d. Manual order works with valid plan_id when limits allow!
        current_port[0] = _portfolio(total_value=100_000.0, cash=100_000.0)
        man_ok = await submit_manual_order("AAPL", "buy", 10, price=100.0, plan_id=aapl_plan.plan_id)
        assert man_ok["status"] == "pending"

        # 5e. Automatic _maybe_execute without structural stop/plan MUST fail closed (no invented 2% ATR)!
        loop.state.update_quote("AAPL", {"last": 100.0})
        no_stop_sig = CompositeSignal(
            symbol="AAPL",
            direction=SignalDirection.BUY,
            confidence=0.9,
            contributing_signals=[],
            aggregation_mode="test",
            reasoning="no stop signal",
            timestamp=datetime.now(UTC),
        )
        assert await loop._maybe_execute(no_stop_sig, "us_equity", "corr-nostop") is False
        assert loop.state.risk_assessments[-1].approved is False
