"""Comprehensive unit & API tests for Phase 12 Realistic Paper Trading."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexustrade.core.models import OHLCV, Order, OrderSide, OrderType, Quote
from nexustrade.execution.backends.paper import PaperBackend
from nexustrade.paper_trading import (
    OHLCV_FILL_LIMITATION_NOTE,
    PaperCostModel,
    PaperOrderStatus,
    PaperTargetLeg,
    PaperTradingStore,
    RealisticPaperTradingEngine,
)
from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.risk.portfolio_risk import PortfolioRiskConfig, RiskDecisionStore
from nexustrade.trade_validation.models import (
    ProfitTarget,
    SetupValidationStatus,
    StructuralStopPlan,
    ValidatedTradePlan,
)
from nexustrade.trade_validation.validator import SetupValidationStore
from nexustrade.web.app import app


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fresh_quote(
    symbol: str,
    last: float,
    *,
    bid: float | None = None,
    ask: float | None = None,
    volume: float = 100_000.0,
    source: str = "yahoo",
    age_seconds: float = 0.0,
    as_of: datetime | None = None,
) -> Quote:
    ts = (as_of or _utc_now()) - timedelta(seconds=age_seconds)
    return Quote(
        symbol=symbol,
        bid=bid if bid is not None else 0.0,
        ask=ask if ask is not None else 0.0,
        last=last,
        volume=volume,
        timestamp=ts,
        source=source,
    )


def _engine(
    tmp_path: Path,
    *,
    initial_cash: float = 100_000.0,
    cost_model: PaperCostModel | None = None,
    risk_config: PortfolioRiskConfig | None = None,
    shortable_markets: list[str] | None = None,
    india_rules: IndiaRiskRules | None = None,
    data_provider: object | None = None,
) -> RealisticPaperTradingEngine:
    return RealisticPaperTradingEngine(
        initial_cash=initial_cash,
        cost_model=cost_model
        or PaperCostModel(
            commission_pct=0.001,
            exchange_fee_pct=0.0002,
            tax_pct=0.0001,
            spread_pct=0.0004,
            slippage_pct=0.0005,
            latency_ms=42.0,
            max_quote_age_seconds=60.0,
        ),
        risk_config=risk_config
        or PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_daily_loss_pct=0.05,
            max_consecutive_losses=3,
            max_open_positions=5,
        ),
        shortable_markets=shortable_markets,
        store=PaperTradingStore(tmp_path / "paper.sqlite3"),
        validation_store=SetupValidationStore(tmp_path / "validations.sqlite3"),
        decision_store=RiskDecisionStore(tmp_path / "risk_decisions.sqlite3"),
        india_rules=india_rules,
        data_provider=data_provider,
    )


def _seed_valid_plan(
    engine: RealisticPaperTradingEngine,
    *,
    plan_id: str = "plan_aapl_1",
    symbol: str = "AAPL",
    market: str = "us_equity",
    direction: str = "LONG",
    entry: float = 100.0,
    stop: float = 95.0,
    targets: list[ProfitTarget] | None = None,
) -> ValidatedTradePlan:
    now = _utc_now()
    plan = ValidatedTradePlan(
        plan_id=plan_id,
        validated_at=now,
        as_of=now,
        status=SetupValidationStatus.VALID,
        symbol=symbol,
        market=market,
        direction=direction,  # type: ignore[arg-type]
        timeframe="1d",
        strategy_name="ema_crossover",
        entry_price=entry,
        stop_loss=StructuralStopPlan(
            stop_loss_price=stop,
            structure_anchor=stop,
            structure_source="swing_low" if direction == "LONG" else "swing_high",
            volatility_buffer=0.0,
            distance=abs(entry - stop),
            risk_pct=abs(entry - stop) / entry,
            explanation="Swing structure stop.",
        ),
        targets=targets
        or [
            ProfitTarget(
                label="TP1",
                price=110.0 if direction == "LONG" else 90.0,
                partial_exit_pct=0.5,
                source="resistance",
                gross_reward=10.0,
                gross_rr=2.0,
            ),
            ProfitTarget(
                label="TP2",
                price=115.0 if direction == "LONG" else 85.0,
                partial_exit_pct=1.0,
                source="resistance",
                gross_reward=15.0,
                gross_rr=3.0,
            ),
        ],
    )
    assert engine._validation_store is not None
    engine._validation_store.save(plan)
    return plan


# ----------------------------------------------------------------------
# 1. Core Paper Workflow, Manual Approval & Risk Veto
# ----------------------------------------------------------------------


def test_submit_requires_manual_approval_and_never_auto_executes(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    assert eng.paper_only is True
    assert eng.manual_approval_required is True

    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        reference_price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
    )
    assert order.status == PaperOrderStatus.PENDING_APPROVAL
    assert order.paper_only is True
    assert order.manual_approval_required is True
    assert order.filled_qty == 0.0
    assert eng.list_positions() == []
    assert eng.list_executions() == []
    assert eng.get_portfolio_state().cash == 100_000.0


def test_missing_stop_loss_rejected_without_inventing_stop(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=10,
        reference_price=100.0,
    )
    assert order.status == PaperOrderStatus.REJECTED
    assert "stop" in (order.rejection_reason or "").lower()
    assert eng.list_executions() == []


def test_fno_contradictory_flag_rejected(tmp_path: Path) -> None:
    eng = _engine(tmp_path, india_rules=IndiaRiskRules({"lot_sizes": {"NIFTY": 50}}))
    with pytest.raises(ValueError, match="india_fno"):
        eng.submit_order_for_approval(
            symbol="NIFTY",
            side="buy",
            market="india_fno",
            reference_price=22_000.0,
            stop_loss=21_950.0,
            is_fno=False,
        )


def test_market_order_full_economics_and_exact_reconciliation(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        reference_price=100.0,
        stop_loss=95.0,
        take_profit=112.0,
    )
    q = _fresh_quote("AAPL", 100.0, bid=99.90, ask=100.10, source="yahoo")
    approved, ex = eng.approve_and_execute(order.order_id, quote=q)

    assert approved.status == PaperOrderStatus.FILLED
    assert approved.approval_id is not None
    assert approved.provider_source == "yahoo"
    assert ex is not None
    assert ex.reference_price == pytest.approx(100.0)
    # BUY crosses ask=100.10 then adverse slippage 0.05%
    expected_fill = 100.10 * 1.0005
    assert ex.fill_price == pytest.approx(expected_fill)
    assert ex.spread_cost == pytest.approx(0.10 * 100)
    assert ex.slippage_cost == pytest.approx((expected_fill - 100.10) * 100)
    notional = expected_fill * 100
    assert ex.brokerage_fee == pytest.approx(notional * 0.001)
    assert ex.exchange_fee == pytest.approx(notional * 0.0002)
    assert ex.tax_fee == pytest.approx(notional * 0.0001)
    assert ex.latency_ms == pytest.approx(42.0)

    recon = eng.reconcile_portfolio()
    assert recon.reconciled is True
    assert abs(recon.equity_discrepancy) < 1e-3
    assert recon.order_fill_mismatches == []


# ----------------------------------------------------------------------
# 2. Limit, Stop, Stop-Limit, Partial Fills, Cancel & Expiry
# ----------------------------------------------------------------------


def test_limit_order_rests_then_fills_and_partial_fills(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.001,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
            max_quote_age_seconds=60.0,
        ),
    )
    order = eng.submit_order_for_approval(
        symbol="MSFT",
        side="buy",
        quantity=100,
        order_type="limit",
        limit_price=200.0,
        stop_loss=190.0,
    )
    # Market above limit -> approved & rests OPEN without filling
    q_high = _fresh_quote("MSFT", 205.0, bid=204.9, ask=205.1)
    o_open, ex_none = eng.approve_and_execute(order.order_id, quote=q_high)
    assert o_open.status == PaperOrderStatus.OPEN
    assert ex_none is None

    # First marketable quote fills only 40 shares (partial fill)
    q_hit = _fresh_quote("MSFT", 199.5, bid=199.4, ask=199.6)
    execs1 = eng.process_quote("MSFT", q_hit, max_fill_qty=40.0)
    assert len(execs1) == 1
    assert execs1[0].is_partial is True
    assert execs1[0].filled_qty == pytest.approx(40.0)
    assert execs1[0].fill_price == pytest.approx(199.6)  # better than limit 200.0
    o_part = eng.get_order(order.order_id)
    assert o_part is not None and o_part.status == PaperOrderStatus.PARTIALLY_FILLED
    assert o_part.remaining_qty == pytest.approx(60.0)

    # Second quote fills remaining 60 shares at better price 198.0
    q_hit2 = _fresh_quote("MSFT", 198.0, bid=197.9, ask=198.0)
    execs2 = eng.process_quote("MSFT", q_hit2)
    assert len(execs2) == 1
    o_done = eng.get_order(order.order_id)
    assert o_done is not None and o_done.status == PaperOrderStatus.FILLED
    assert o_done.avg_fill_price == pytest.approx((40 * 199.6 + 60 * 198.0) / 100)
    assert eng.reconcile_portfolio().reconciled is True


def test_stop_order_cancel_and_expiry(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    now = _utc_now()
    o_stop = eng.submit_order_for_approval(
        symbol="NVDA",
        side="buy",
        quantity=10,
        order_type="stop",
        stop_price=120.0,
        stop_loss=110.0,
    )
    o_open, ex = eng.approve_and_execute(o_stop.order_id, quote=_fresh_quote("NVDA", 115.0))
    assert o_open.status == PaperOrderStatus.OPEN and ex is None
    cancelled = eng.cancel_order(o_stop.order_id, reason="Setup invalidated")
    assert cancelled.status == PaperOrderStatus.CANCELLED
    assert cancelled.cancel_reason == "Setup invalidated"

    o_exp = eng.submit_order_for_approval(
        symbol="NVDA",
        side="buy",
        quantity=10,
        reference_price=115.0,
        stop_loss=110.0,
        expires_at=now + timedelta(seconds=5),
    )
    with pytest.raises(ValueError, match="expired"):
        eng.approve_and_execute(
            o_exp.order_id,
            quote=_fresh_quote("NVDA", 115.0, as_of=now + timedelta(seconds=10)),
            as_of=now + timedelta(seconds=10),
        )
    assert eng.get_order(o_exp.order_id).status == PaperOrderStatus.EXPIRED  # type: ignore[union-attr]


def test_volume_participation_cap_creates_partial_fill(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.0005,
            spread_pct=0.0,
            slippage_pct=0.0,
            max_volume_participation_pct=0.10,
        ),
    )
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        reference_price=100.0,
        stop_loss=95.0,
    )
    o, ex = eng.approve_and_execute(
        order.order_id,
        quote=_fresh_quote("AAPL", 100.0, volume=300.0),
    )
    assert o.status == PaperOrderStatus.PARTIALLY_FILLED
    assert ex is not None and ex.filled_qty == pytest.approx(30.0)
    assert o.remaining_qty == pytest.approx(70.0)


# ----------------------------------------------------------------------
# 3. Stop-Loss, Multi-Target Partial Exits, Trailing Stop & OHLCV Rules
# ----------------------------------------------------------------------


def test_multi_target_partial_exits_and_trailing_stop(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.0005,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    _seed_valid_plan(eng, plan_id="p_mt", symbol="AAPL", entry=100.0, stop=95.0)
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        plan_id="p_mt",
        trailing_stop_distance=4.0,
    )
    eng.approve_and_execute(order.order_id, quote=_fresh_quote("AAPL", 100.0))

    # Move up to 110 -> TP1 hits (exits 50% = 50 shares), trailing stop ratchets to 106.0
    ex1 = eng.process_quote("AAPL", _fresh_quote("AAPL", 110.0))
    assert len(ex1) == 1
    assert ex1[0].exit_reason == "target_TP1"
    assert ex1[0].filled_qty == pytest.approx(50.0)
    pos = eng.list_positions()[0]
    assert pos.quantity == pytest.approx(50.0)
    assert pos.stop_loss == pytest.approx(106.0)

    # Pull back to 105.5 -> trailing stop triggers and closes remaining 50 shares
    ex2 = eng.process_quote("AAPL", _fresh_quote("AAPL", 105.5))
    assert len(ex2) == 1
    assert ex2[0].exit_reason == "trailing_stop"
    assert eng.list_positions() == []
    assert len(eng.list_closed_trades()) == 2
    assert eng.reconcile_portfolio().reconciled is True


def test_multi_target_initial_fraction_half_half_closes_fully(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        reference_price=100.0,
        stop_loss=95.0,
        targets=[
            PaperTargetLeg(label="T1", price=105.0, exit_pct=0.5),
            PaperTargetLeg(label="T2", price=110.0, exit_pct=0.5),
        ],
    )
    eng.approve_and_execute(order.order_id, quote=_fresh_quote("AAPL", 100.0))

    ex1 = eng.process_quote("AAPL", _fresh_quote("AAPL", 105.0))
    assert len(ex1) == 1 and ex1[0].filled_qty == pytest.approx(50.0)
    assert eng.list_positions()[0].quantity == pytest.approx(50.0)

    ex2 = eng.process_quote("AAPL", _fresh_quote("AAPL", 110.0))
    assert len(ex2) == 1 and ex2[0].filled_qty == pytest.approx(50.0)
    assert eng.list_positions() == []
    assert eng.reconcile_portfolio().reconciled is True


def test_ohlcv_stop_first_and_gap_through_open(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        reference_price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
    )
    eng.approve_and_execute(order.order_id, quote=_fresh_quote("AAPL", 100.0))

    # Ambiguous candle touching both SL=95 and TP=110 -> conservative stop-first!
    ambiguous_bar = OHLCV(
        timestamp=_utc_now(),
        open=100.0,
        high=112.0,
        low=93.0,
        close=108.0,
        volume=50_000.0,
        symbol="AAPL",
        timeframe="1d",
        source="yahoo",
    )
    execs = eng.process_bar(ambiguous_bar)
    assert len(execs) == 1
    assert execs[0].exit_reason == "stop_loss"
    assert execs[0].fill_price == pytest.approx(95.0)
    assert execs[0].simulation_note == OHLCV_FILL_LIMITATION_NOTE

    # Gap-through stop fills at bar open (90.0), not stop level (95.0)
    o2 = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100,
        reference_price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
    )
    eng.approve_and_execute(o2.order_id, quote=_fresh_quote("AAPL", 100.0))
    gap_bar = OHLCV(
        timestamp=_utc_now(),
        open=90.0,
        high=94.0,
        low=88.0,
        close=91.0,
        volume=50_000.0,
        symbol="AAPL",
        timeframe="1d",
        source="yahoo",
    )
    execs_gap = eng.process_bar(gap_bar)
    assert len(execs_gap) == 1
    assert execs_gap[0].exit_reason == "stop_loss_gap"
    assert execs_gap[0].fill_price == pytest.approx(90.0)


# ----------------------------------------------------------------------
# 4. Short Positions, Cash Validation & Risk Revalidation Qty Decrease
# ----------------------------------------------------------------------


def test_short_selling_respects_allowlist_and_reconciles(tmp_path: Path) -> None:
    eng_noshort = _engine(tmp_path / "noshort", shortable_markets=[])
    o_block = eng_noshort.submit_order_for_approval(
        symbol="AAPL",
        side="sell",
        quantity=10,
        reference_price=100.0,
        stop_loss=105.0,
    )
    assert o_block.status == PaperOrderStatus.REJECTED

    eng_short = _engine(
        tmp_path / "short",
        shortable_markets=["us_equity"],
        cost_model=PaperCostModel(
            commission_pct=0.001,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    o_short = eng_short.submit_order_for_approval(
        symbol="AAPL",
        side="sell",
        quantity=50,
        reference_price=100.0,
        stop_loss=110.0,
        take_profit=90.0,
    )
    eng_short.approve_and_execute(o_short.order_id, quote=_fresh_quote("AAPL", 100.0))
    pos = eng_short.list_positions()[0]
    assert pos.side == "SHORT"
    assert pos.quantity == pytest.approx(-50.0)

    # Price drops to 90 -> profit on short
    ex_tp = eng_short.process_quote("AAPL", _fresh_quote("AAPL", 90.0))
    assert len(ex_tp) == 1
    assert ex_tp[0].realized_pnl_gross == pytest.approx(500.0)
    assert eng_short.reconcile_portfolio().reconciled is True


def test_final_approval_qty_decrease_requires_reapproval(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.40,
            max_symbol_exposure_pct=0.40,
            max_portfolio_risk_pct=0.03,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    # Order 1 consumes 2% risk (200 * 10 = 2000)
    o1 = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=200, reference_price=100.0, stop_loss=90.0
    )
    # Order 2 submitted BEFORE o1 filled -> thinks full 2% risk budget is available
    o2 = eng.submit_order_for_approval(
        symbol="MSFT", side="buy", quantity=200, reference_price=100.0, stop_loss=90.0
    )
    assert o1.status == PaperOrderStatus.PENDING_APPROVAL
    assert o2.status == PaperOrderStatus.PENDING_APPROVAL

    # Approve o1 -> consumes 2% of 3% portfolio stop-risk budget (only 1% left = 100 qty!)
    eng.approve_and_execute(o1.order_id, quote=_fresh_quote("AAPL", 100.0))

    # Approve o2 -> must NOT silently fill 200 or 100; must force re-approval!
    with pytest.raises(RuntimeError, match="re-approval"):
        eng.approve_and_execute(o2.order_id, quote=_fresh_quote("MSFT", 100.0))

    o2_updated = eng.get_order(o2.order_id)
    assert o2_updated is not None
    assert o2_updated.status == PaperOrderStatus.PENDING_APPROVAL
    assert o2_updated.reapproval_required is True
    assert o2_updated.remaining_qty == pytest.approx(100.0)
    assert o2_updated.filled_qty == 0.0

    # Explicit second approval at reduced qty succeeds
    o2_done, ex2 = eng.approve_and_execute(o2.order_id, quote=_fresh_quote("MSFT", 100.0))
    assert o2_done.status == PaperOrderStatus.FILLED
    assert ex2 is not None and ex2.filled_qty == pytest.approx(100.0)


# ----------------------------------------------------------------------
# 5. Live Quote Failure Handling, Idempotency & Restart Recovery
# ----------------------------------------------------------------------


class _FailingProvider:
    def get_quote(self, symbol: str) -> Quote:
        raise ConnectionError(f"Feed disconnected for {symbol}")


def test_stale_inverted_missing_quotes_and_provider_outage_fail_closed(tmp_path: Path) -> None:
    eng = _engine(tmp_path, data_provider=_FailingProvider())
    order = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=10, reference_price=100.0, stop_loss=95.0
    )

    with pytest.raises(ValueError, match="Stale"):
        eng.approve_and_execute(order.order_id, quote=_fresh_quote("AAPL", 100.0, age_seconds=120.0))
    with pytest.raises(ValueError, match="Inverted"):
        eng.approve_and_execute(order.order_id, quote=_fresh_quote("AAPL", 100.0, bid=101.0, ask=99.0))
    with pytest.raises(RuntimeError, match="provider failure"):
        eng.approve_and_execute(order.order_id)

    perf = eng.get_performance_summary()
    assert perf.provider_failures_count == 3
    assert eng.list_executions() == []
    assert eng.get_order(order.order_id).status == PaperOrderStatus.PENDING_APPROVAL  # type: ignore[union-attr]


def test_idempotency_and_sqlite_restart_recovery(tmp_path: Path) -> None:
    db_dir = tmp_path / "recover"
    eng1 = _engine(db_dir)
    o1 = eng1.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=50,
        reference_price=100.0,
        stop_loss=95.0,
        client_order_id="cid-123",
    )
    o1_dup = eng1.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=50,
        reference_price=100.0,
        stop_loss=95.0,
        client_order_id="cid-123",
    )
    assert o1_dup.order_id == o1.order_id

    eng1.approve_and_execute(
        o1.order_id,
        quote=_fresh_quote("AAPL", 100.0, bid=99.95, ask=100.05),
        idempotency_key="idem-fill-1",
    )
    # Restart engine from the same SQLite store
    eng2 = _engine(db_dir)
    assert len(eng2.list_positions()) == 1
    assert eng2.list_positions()[0].symbol == "AAPL"
    assert eng2.list_positions()[0].quantity == pytest.approx(50.0)
    assert eng2.reconcile_portfolio().reconciled is True
    assert eng2.get_performance_summary().recovery_events_count == 1

    # Duplicate approval key ignored after restart
    o_again, ex_none = eng2.approve_and_execute(
        o1.order_id,
        quote=_fresh_quote("AAPL", 100.0),
        idempotency_key="idem-fill-1",
    )
    assert ex_none is None
    assert o_again.filled_qty == pytest.approx(50.0)


# ----------------------------------------------------------------------
# 6. Backwards-Compatible PaperBackend Cost Extension
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_paper_backend_optional_cost_fields_preserve_defaults() -> None:
    pb = PaperBackend(
        initial_cash=100_000.0,
        slippage_pct=0.0,
        commission_pct=0.001,
        spread_pct=0.002,
        exchange_fee_pct=0.0005,
        tax_pct=0.0002,
        latency_ms=15.0,
    )
    fill = await pb.place_order(
        Order(
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=10.0,
            price=100.0,
        )
    )
    assert fill.avg_price == pytest.approx(100.1)  # half of 0.2% spread
    assert fill.latency_ms == pytest.approx(15.0)
    assert fill.metadata["exchange_fee"] == pytest.approx(1001.0 * 0.0005)
    assert fill.metadata["tax_fee"] == pytest.approx(1001.0 * 0.0002)


# ----------------------------------------------------------------------
# 7. FastAPI Endpoints End-to-End (Trusted Provider Only)
# ----------------------------------------------------------------------


class _StubTrustedProvider:
    def __init__(self, quotes: dict[str, Quote] | None = None, error: Exception | None = None) -> None:
        self._quotes = dict(quotes or {})
        self._error = error

    async def get_quote(self, symbol: str) -> Quote:
        if self._error is not None:
            raise self._error
        q = self._quotes.get(symbol.strip().upper())
        if q is None:
            raise LookupError(f"No quote for {symbol}")
        return q


def test_paper_trading_api_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import nexustrade.web.api.paper_trading as pt_api

    provider = _StubTrustedProvider(
        {"AAPL": _fresh_quote("AAPL", 100.0, bid=99.95, ask=100.05, source="yahoo")}
    )
    eng = _engine(tmp_path / "api", data_provider=provider)
    monkeypatch.setattr(pt_api, "_paper_engine", lambda: eng)

    client = TestClient(app)
    r_sub = client.post(
        "/paper-trading/orders",
        json={
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 25,
            "reference_price": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
        },
    )
    assert r_sub.status_code == 200
    oid = r_sub.json()["order_id"]
    assert r_sub.json()["status"] == "pending_approval"

    r_app = client.post(f"/paper-trading/orders/{oid}/approve", json={})
    assert r_app.status_code == 200
    assert r_app.json()["order"]["status"] == "filled"
    assert r_app.json()["order"]["provider_source"] == "yahoo"
    assert r_app.json()["paper_only"] is True

    assert client.get("/paper-trading/orders").status_code == 200
    assert client.get(f"/paper-trading/orders/{oid}").status_code == 200
    assert len(client.get("/paper-trading/executions").json()) == 1
    assert len(client.get("/paper-trading/positions").json()) == 1
    assert client.get("/paper-trading/portfolio").json()["paper_only"] is True
    assert client.get("/paper-trading/performance").json()["fills_total"] == 1
    assert client.get("/paper-trading/audit").status_code == 200

    # Update trusted provider quote -> trigger take-profit via symbol-only process-quote
    provider._quotes["AAPL"] = _fresh_quote("AAPL", 110.05, bid=110.0, ask=110.1, source="yahoo")
    r_tp = client.post("/paper-trading/process-quote", json={"symbol": "AAPL"})
    assert r_tp.status_code == 200
    assert r_tp.json()["source"] == "yahoo"
    assert len(r_tp.json()["executions"]) == 1
    assert len(client.get("/paper-trading/trades").json()) == 1

    r_rec = client.post("/paper-trading/reconcile")
    assert r_rec.status_code == 200
    assert r_rec.json()["reconciled"] is True


# ----------------------------------------------------------------------
# 8. Independent Review Regression Tests
# ----------------------------------------------------------------------


def test_api_rejects_caller_supplied_quotes_and_requires_trusted_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nexustrade.runtime.paper_loop as pl_mod
    import nexustrade.web.api.paper_trading as pt_api

    # Ensure no background runtime loop supplies a fallback provider
    monkeypatch.setattr(pl_mod, "get_running_loop", lambda: None)

    eng_no_prov = _engine(tmp_path / "no_prov", data_provider=None)
    monkeypatch.setattr(pt_api, "_paper_engine", lambda: eng_no_prov)
    client = TestClient(app)

    r_sub = client.post(
        "/paper-trading/orders",
        json={
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 10,
            "reference_price": 100.0,
            "stop_loss": 95.0,
        },
    )
    assert r_sub.status_code == 200
    oid = r_sub.json()["order_id"]

    # Fabricated quote injected into /approve MUST be rejected with 422
    r_bad_approve = client.post(
        f"/paper-trading/orders/{oid}/approve",
        json={
            "quote": {
                "symbol": "AAPL",
                "bid": 1.0,
                "ask": 1.0,
                "last": 1.0,
                "volume": 999999,
                "source": "fake_source",
            }
        },
    )
    assert r_bad_approve.status_code == 422
    assert eng_no_prov.get_order(oid).status == PaperOrderStatus.PENDING_APPROVAL  # type: ignore[union-attr]
    assert eng_no_prov.list_executions() == []

    # Fabricated quote injected into /process-quote MUST be rejected with 422
    r_bad_proc = client.post(
        "/paper-trading/process-quote",
        json={
            "quote": {
                "symbol": "AAPL",
                "bid": 1.0,
                "ask": 1.0,
                "last": 1.0,
                "volume": 999999,
                "source": "fake_source",
            }
        },
    )
    assert r_bad_proc.status_code == 422

    # Missing provider MUST fail closed with 503 (no execution)
    r_no_prov = client.post(f"/paper-trading/orders/{oid}/approve", json={})
    assert r_no_prov.status_code == 503
    r_no_prov_proc = client.post("/paper-trading/process-quote", json={"symbol": "AAPL"})
    assert r_no_prov_proc.status_code == 503
    assert eng_no_prov.list_executions() == []

    # Unavailable/failing provider MUST fail closed with 502 (no execution)
    eng_fail = _engine(
        tmp_path / "fail_prov",
        data_provider=_StubTrustedProvider(error=ConnectionError("upstream down")),
    )
    monkeypatch.setattr(pt_api, "_paper_engine", lambda: eng_fail)
    o_fail = eng_fail.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=10, reference_price=100.0, stop_loss=95.0
    )
    r_fail = client.post(f"/paper-trading/orders/{o_fail.order_id}/approve", json={})
    assert r_fail.status_code == 502
    assert eng_fail.list_executions() == []
    assert eng_fail.get_order(o_fail.order_id).status == PaperOrderStatus.PENDING_APPROVAL  # type: ignore[union-attr]


def test_resting_order_revalidated_and_reduced_qty_requires_reapproval(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.40,
            max_symbol_exposure_pct=0.40,
            max_portfolio_risk_pct=0.03,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    # Resting limit order wants 200 MSFT @ 100, SL=90 -> risk 2000 (2% of 100k)
    o_rest = eng.submit_order_for_approval(
        symbol="MSFT",
        side="buy",
        quantity=200,
        order_type="limit",
        limit_price=100.0,
        stop_loss=90.0,
    )
    o_open, ex_none = eng.approve_and_execute(o_rest.order_id, quote=_fresh_quote("MSFT", 105.0))
    assert o_open.status == PaperOrderStatus.OPEN and ex_none is None

    # Separate order consumes 2% of the 3% portfolio risk budget (leaves 1% = 100 MSFT)
    o_other = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=200,
        reference_price=100.0,
        stop_loss=90.0,
    )
    eng.approve_and_execute(o_other.order_id, quote=_fresh_quote("AAPL", 100.0))

    # Now resting MSFT order becomes marketable -> must NOT silently fill 200 or 100; requires re-approval!
    execs = eng.process_quote("MSFT", _fresh_quote("MSFT", 100.0))
    assert execs == []
    o_after = eng.get_order(o_rest.order_id)
    assert o_after is not None
    assert o_after.status == PaperOrderStatus.PENDING_APPROVAL
    assert o_after.reapproval_required is True
    assert o_after.remaining_qty == pytest.approx(100.0)
    assert o_after.filled_qty == 0.0

    # Explicit re-approval at reduced qty executes cleanly
    o_done, ex_done = eng.approve_and_execute(o_rest.order_id, quote=_fresh_quote("MSFT", 100.0))
    assert o_done.status == PaperOrderStatus.FILLED
    assert ex_done is not None and ex_done.filled_qty == pytest.approx(100.0)


def test_partial_fill_revalidated_before_next_fill_and_rejection_blocks(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.40,
            max_symbol_exposure_pct=0.40,
            max_portfolio_risk_pct=0.03,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    o_part = eng.submit_order_for_approval(
        symbol="MSFT",
        side="buy",
        quantity=200,
        order_type="limit",
        limit_price=100.0,
        stop_loss=90.0,
    )
    o_open, _ = eng.approve_and_execute(o_part.order_id, quote=_fresh_quote("MSFT", 105.0))
    assert o_open.status == PaperOrderStatus.OPEN

    # First partial fill executes 100 shares (1% stop-risk used)
    ex1 = eng.process_quote("MSFT", _fresh_quote("MSFT", 100.0), max_fill_qty=100.0)
    assert len(ex1) == 1 and ex1[0].filled_qty == pytest.approx(100.0)
    assert eng.get_order(o_part.order_id).status == PaperOrderStatus.PARTIALLY_FILLED  # type: ignore[union-attr]

    # Another symbol exhausts the remaining 2% portfolio stop-risk budget (total open risk = 3%)
    o_other = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=200,
        reference_price=100.0,
        stop_loss=90.0,
    )
    eng.approve_and_execute(o_other.order_id, quote=_fresh_quote("AAPL", 100.0))

    # Next fill on the partially filled MSFT order MUST be rejected by fresh risk check!
    ex2 = eng.process_quote("MSFT", _fresh_quote("MSFT", 99.5))
    assert ex2 == []
    o_rejected = eng.get_order(o_part.order_id)
    assert o_rejected is not None
    assert o_rejected.status == PaperOrderStatus.REJECTED
    assert o_rejected.filled_qty == pytest.approx(100.0)
    assert "revalidation rejected" in (o_rejected.rejection_reason or "").lower()


def test_circuit_breaker_blocks_resting_entries_but_allows_protective_exits(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    # Open a protected long position on AAPL
    o_entry = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=50,
        reference_price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
    )
    eng.approve_and_execute(o_entry.order_id, quote=_fresh_quote("AAPL", 100.0))

    # Approve a resting stop entry on MSFT before circuit breaker trips
    o_rest = eng.submit_order_for_approval(
        symbol="MSFT",
        side="buy",
        quantity=10,
        order_type="stop",
        stop_price=200.0,
        stop_loss=190.0,
    )
    eng.approve_and_execute(o_rest.order_id, quote=_fresh_quote("MSFT", 195.0))
    assert eng.get_order(o_rest.order_id).status == PaperOrderStatus.OPEN  # type: ignore[union-attr]

    # Trip circuit breaker
    eng.risk_manager.circuit_breaker._trigger("Daily loss limit hit")
    assert eng.get_portfolio_state().circuit_breaker_active is True

    # Resting MSFT stop order triggers via quote AND via bar -> MUST be rejected (blocked)
    ex_msft = eng.process_quote("MSFT", _fresh_quote("MSFT", 205.0))
    assert ex_msft == []
    assert eng.get_order(o_rest.order_id).status == PaperOrderStatus.REJECTED  # type: ignore[union-attr]

    # Protective AAPL stop-loss MUST STILL execute despite active circuit breaker!
    ex_aapl = eng.process_quote("AAPL", _fresh_quote("AAPL", 94.0))
    assert len(ex_aapl) == 1
    assert ex_aapl[0].exit_reason == "stop_loss"
    assert eng.list_positions() == []
    assert eng.reconcile_portfolio().reconciled is True


def test_bar_resting_entry_blocked_by_circuit_breaker_while_stop_exits_work(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0,
        ),
    )
    o_pos = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=50,
        reference_price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
    )
    eng.approve_and_execute(o_pos.order_id, quote=_fresh_quote("AAPL", 100.0))

    o_lim = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=20,
        order_type="limit",
        limit_price=98.0,
        stop_loss=92.0,
    )
    eng.approve_and_execute(o_lim.order_id, quote=_fresh_quote("AAPL", 100.0))

    eng.risk_manager.circuit_breaker._trigger("Manual halt")

    bar = OHLCV(
        timestamp=_utc_now(),
        open=99.0,
        high=100.0,
        low=94.0,
        close=94.5,
        volume=10_000.0,
        symbol="AAPL",
        timeframe="1d",
        source="yahoo",
    )
    execs = eng.process_bar(bar)
    # Only the protective stop-loss exit should execute; resting limit entry is rejected!
    assert len(execs) == 1
    assert execs[0].exit_reason == "stop_loss"
    assert eng.get_order(o_lim.order_id).status == PaperOrderStatus.REJECTED  # type: ignore[union-attr]
    assert eng.list_positions() == []


# ----------------------------------------------------------------------
# 9. Final Risk Pricing Correction Regression Tests
# ----------------------------------------------------------------------


def test_market_buy_and_sell_risk_use_bid_ask_and_slippage(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        shortable_markets=["us_equity"],
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.01,  # 1% adverse slippage
        ),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.80,
            max_symbol_exposure_pct=0.80,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.90,
            max_open_positions=5,
        ),
    )

    # BUY: last=100, ask=101, slip=1% -> projected fill = 102.01, stop=95 -> dist=7.01
    o_buy = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=100, reference_price=100.0, stop_loss=95.0
    )
    q_buy = _fresh_quote("AAPL", 100.0, bid=99.0, ask=101.0)
    approved_buy, ex_buy = eng.approve_and_execute(o_buy.order_id, quote=q_buy)
    assert ex_buy is not None
    expected_buy_px = 101.0 * 1.01
    assert ex_buy.fill_price == pytest.approx(expected_buy_px)
    assert eng._decision_store is not None
    buy_dec = eng._decision_store.load(approved_buy.risk_decision_id)  # type: ignore[arg-type]
    assert buy_dec is not None
    assert buy_dec.entry_price == pytest.approx(expected_buy_px)

    # SELL (short): last=100, bid=99, slip=1% -> projected fill = 98.01, stop=105 -> dist=6.99
    o_sell = eng.submit_order_for_approval(
        symbol="MSFT", side="sell", quantity=100, reference_price=100.0, stop_loss=105.0
    )
    q_sell = _fresh_quote("MSFT", 100.0, bid=99.0, ask=101.0)
    approved_sell, ex_sell = eng.approve_and_execute(o_sell.order_id, quote=q_sell)
    assert ex_sell is not None
    expected_sell_px = 99.0 * 0.99
    assert ex_sell.fill_price == pytest.approx(expected_sell_px)
    sell_dec = eng._decision_store.load(approved_sell.risk_decision_id)  # type: ignore[arg-type]
    assert sell_dec is not None
    assert sell_dec.entry_price == pytest.approx(expected_sell_px)


def test_adverse_slippage_forces_reapproval_instead_of_exceeding_stop_risk(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.02,  # 2% adverse slippage
        ),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.01,  # $1,000 max risk per trade
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
    )
    # At reference 100, SL=90 -> dist=10 -> qty=100 fits $1,000 risk budget.
    o = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=100, reference_price=100.0, stop_loss=90.0
    )
    assert o.status == PaperOrderStatus.PENDING_APPROVAL

    # At ask=100 with 2% slippage -> fill=102.0 -> dist=12.0 -> safe qty=floor(1000/12)=83!
    with pytest.raises(RuntimeError, match="re-approval"):
        eng.approve_and_execute(o.order_id, quote=_fresh_quote("AAPL", 100.0, bid=99.9, ask=100.0))

    o_after = eng.get_order(o.order_id)
    assert o_after is not None
    assert o_after.status == PaperOrderStatus.PENDING_APPROVAL
    assert o_after.reapproval_required is True
    assert o_after.remaining_qty == pytest.approx(83.0)
    assert eng.list_executions() == []


def test_limit_stop_and_stop_limit_risk_use_projected_executable_prices(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        shortable_markets=["us_equity"],
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.01,  # 1% slippage for stop orders
        ),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.20,
            max_total_exposure_pct=0.90,
            max_open_positions=5,
        ),
    )
    assert eng._decision_store is not None

    # Limit BUY: limit=100, market ask=98 -> executable price = 98 (better than limit)
    o_lb = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=50, order_type="limit", limit_price=100.0, stop_loss=90.0
    )
    lb_app, lb_ex = eng.approve_and_execute(
        o_lb.order_id, quote=_fresh_quote("AAPL", 97.9, bid=97.8, ask=98.0)
    )
    assert lb_ex is not None and lb_ex.fill_price == pytest.approx(98.0)
    assert eng._decision_store.load(lb_app.risk_decision_id).entry_price == pytest.approx(98.0)  # type: ignore[union-attr,arg-type]

    # Limit SELL: limit=100, market bid=102 -> executable price = 102 (better than limit)
    o_ls = eng.submit_order_for_approval(
        symbol="MSFT", side="sell", quantity=50, order_type="limit", limit_price=100.0, stop_loss=110.0
    )
    ls_app, ls_ex = eng.approve_and_execute(
        o_ls.order_id, quote=_fresh_quote("MSFT", 102.1, bid=102.0, ask=102.2)
    )
    assert ls_ex is not None and ls_ex.fill_price == pytest.approx(102.0)
    assert eng._decision_store.load(ls_app.risk_decision_id).entry_price == pytest.approx(102.0)  # type: ignore[union-attr,arg-type]

    # Untriggered STOP BUY: market ask=115, stop=120, slip=1% -> projected fill = 120 * 1.01 = 121.2
    o_st = eng.submit_order_for_approval(
        symbol="NVDA", side="buy", quantity=20, order_type="stop", stop_price=120.0, stop_loss=110.0
    )
    st_app, st_ex = eng.approve_and_execute(
        o_st.order_id, quote=_fresh_quote("NVDA", 114.9, bid=114.8, ask=115.0)
    )
    assert st_ex is None and st_app.status == PaperOrderStatus.OPEN
    assert eng._decision_store.load(st_app.risk_decision_id).entry_price == pytest.approx(120.0 * 1.01)  # type: ignore[union-attr,arg-type]

    # Untriggered STOP_LIMIT BUY: market ask=115, stop=120, limit=121 -> projected fill = 120 (clamped <= 121)
    o_sl = eng.submit_order_for_approval(
        symbol="GOOG",
        side="buy",
        quantity=20,
        order_type="stop_limit",
        stop_price=120.0,
        limit_price=121.0,
        stop_loss=110.0,
    )
    sl_app, sl_ex = eng.approve_and_execute(
        o_sl.order_id, quote=_fresh_quote("GOOG", 114.9, bid=114.8, ask=115.0)
    )
    assert sl_ex is None and sl_app.status == PaperOrderStatus.OPEN
    assert eng._decision_store.load(sl_app.risk_decision_id).entry_price == pytest.approx(120.0)  # type: ignore[union-attr,arg-type]

    # Gap to ask=125 (> limit=121) triggers stop without filling above limit protection
    execs_gap = eng.process_quote("GOOG", _fresh_quote("GOOG", 124.9, bid=124.8, ask=125.0))
    assert execs_gap == []
    o_sl_trig = eng.get_order(o_sl.order_id)
    assert o_sl_trig is not None and o_sl_trig.metadata.get("stop_triggered") is True
    assert o_sl_trig.status == PaperOrderStatus.OPEN

    # Pullback to ask=120.8 (<= limit=121) fills at 120.8 and risk-checks at 120.8
    execs_sl = eng.process_quote("GOOG", _fresh_quote("GOOG", 120.7, bid=120.6, ask=120.8))
    assert len(execs_sl) == 1 and execs_sl[0].fill_price == pytest.approx(120.8)
    o_sl_done = eng.get_order(o_sl.order_id)
    assert eng._decision_store.load(o_sl_done.risk_decision_id).entry_price == pytest.approx(120.8)  # type: ignore[union-attr,arg-type]


def test_plan_backed_order_risk_uses_projected_fill_price(tmp_path: Path) -> None:
    eng = _engine(
        tmp_path,
        initial_cash=100_000.0,
        cost_model=PaperCostModel(
            commission_pct=0.0,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.02,
        ),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.01,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
    )
    _seed_valid_plan(eng, plan_id="p_slip", symbol="AAPL", entry=100.0, stop=90.0)
    o = eng.submit_order_for_approval(symbol="AAPL", side="buy", quantity=100, plan_id="p_slip")
    with pytest.raises(RuntimeError, match="re-approval"):
        eng.approve_and_execute(o.order_id, quote=_fresh_quote("AAPL", 100.0, bid=99.9, ask=100.0))

    o_after = eng.get_order(o.order_id)
    assert o_after is not None and o_after.reapproval_required is True
    assert o_after.remaining_qty == pytest.approx(83.0)


def test_plan_without_structural_stop_loss_fails_closed_even_with_caller_stop(
    tmp_path: Path,
) -> None:
    eng = _engine(tmp_path)
    assert eng._validation_store is not None
    now = _utc_now()

    plan_no_stop = ValidatedTradePlan(
        plan_id="p_no_stop",
        validated_at=now,
        as_of=now,
        status=SetupValidationStatus.VALID,
        symbol="AAPL",
        market="us_equity",
        direction="LONG",
        timeframe="1d",
        entry_price=100.0,
        stop_loss=None,
        targets=[],
    )
    eng._validation_store.save(plan_no_stop)

    # Must reject even when caller supplies a valid positive stop_loss.
    with pytest.raises(ValueError, match="missing a structural stop-loss"):
        eng.submit_order_for_approval(
            symbol="AAPL",
            side="buy",
            quantity=10.0,
            market="us_equity",
            timeframe="1d",
            reference_price=100.0,
            stop_loss=95.0,
            plan_id="p_no_stop",
        )
    assert eng.list_orders() == []

    # Invalid / non-finite / non-positive / boolean plan stop-loss values must fail closed.
    bad_stops: list[Any] = [0.0, -5.0, float("nan"), float("inf"), float("-inf"), True]
    for bad_sl in bad_stops:
        bad_plan = plan_no_stop.model_copy(
            update={
                "plan_id": f"p_bad_sl_{bad_sl}",
                "stop_loss": StructuralStopPlan(
                    stop_loss_price=95.0,
                    structure_anchor=95.0,
                    structure_source="swing_low",
                    distance=5.0,
                    risk_pct=0.05,
                    explanation="test",
                ).model_copy(update={"stop_loss_price": bad_sl}),
            }
        )
        # Stub load() to simulate an unvalidated/corrupted persisted stop_loss_price.
        orig_load = eng._validation_store.load
        eng._validation_store.load = lambda pid, _bp=bad_plan: _bp if pid == _bp.plan_id else orig_load(pid)  # type: ignore[method-assign]
        try:
            with pytest.raises(ValueError, match="invalid structural stop_loss"):
                eng.submit_order_for_approval(
                    symbol="AAPL",
                    side="buy",
                    quantity=10.0,
                    market="us_equity",
                    timeframe="1d",
                    reference_price=100.0,
                    stop_loss=95.0,
                    plan_id=bad_plan.plan_id,
                )
        finally:
            eng._validation_store.load = orig_load  # type: ignore[method-assign]
        assert eng.list_orders() == []

    # Valid plan with a structural stop-loss still succeeds when caller omits stop_loss.
    _seed_valid_plan(eng, plan_id="p_valid_derive", symbol="AAPL", entry=100.0, stop=95.0)
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=10.0,
        market="us_equity",
        timeframe="1d",
        reference_price=100.0,
        plan_id="p_valid_derive",
    )
    assert order.status == PaperOrderStatus.PENDING_APPROVAL
    assert order.stop_loss == pytest.approx(95.0)
    assert order.take_profit == pytest.approx(110.0)
    assert len(eng.list_orders()) == 1
