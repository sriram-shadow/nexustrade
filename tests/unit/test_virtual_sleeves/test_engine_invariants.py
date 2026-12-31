"""Risk invariants, independence, opposing positions, trims, pause/resume tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import (
    SEVEN_SLEEVES,
    VirtualOrderStatus,
    VirtualSleeveConfig,
)

pytestmark = pytest.mark.unit

T0 = datetime(2026, 1, 2, 21, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=12)
T2 = T1 + timedelta(days=1)


def _active_engine(tmp_path: Path, **cfg_overrides: object) -> VirtualSevenSleeveEngine:
    cfg = VirtualSleeveConfig(**cfg_overrides)  # type: ignore[arg-type]
    eng = VirtualSevenSleeveEngine(tmp_path / "ledger.sqlite3", cfg, auto_initialize=True)
    eng.resume_portfolio(actor="test", confirm=True, now=T0)
    return eng


def test_starts_paused_by_default_and_blocks_entries(tmp_path: Path) -> None:
    eng = VirtualSevenSleeveEngine(tmp_path / "paused.sqlite3", auto_initialize=True)
    assert eng.portfolio_state.portfolio_paused is True
    assert eng.portfolio_state.signal_processing_active is False

    ord_rec = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=500.0,
        signal_time=T0,
    )
    assert ord_rec.status == VirtualOrderStatus.REJECTED
    assert ord_rec.rejection_reason == "portfolio_paused"

    with pytest.raises(ValueError, match="confirm=True"):
        eng.resume_portfolio(actor="test", confirm=False)


def test_independent_same_symbol_entries_and_opposing_virtual_legs(tmp_path: Path) -> None:
    eng = _active_engine(tmp_path)

    # Three sleeves all request SPY simultaneously: two LONG, one SHORT.
    o1 = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=500.0,
        signal_time=T0,
    )
    o2 = eng.submit_signal_order(
        sleeve_id="connors_double7_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=500.0,
        signal_time=T0,
    )
    o3 = eng.submit_signal_order(
        sleeve_id="nt_supertrend_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_short",
        qty=5,
        reference_price=500.0,
        signal_time=T0,
    )
    assert all(o.status == VirtualOrderStatus.PENDING_APPROVAL for o in (o1, o2, o3))

    for o in (o1, o2, o3):
        eng.approve_order(o.order_id, approved_by="tester", now=T0)
        f = eng.execute_order_fill(o.order_id, market_price=500.0, fill_time=T1)
        assert f is not None
        assert f.execution_source == "SIMULATED_PAPER_FILL"

    # All 3 virtual positions preserved independently; broker nets 10 long - 5 short = +5 net.
    positions = eng.store.load_positions()
    assert len(positions) == 3
    net_rows = eng.broker_netted_exposure()
    assert len(net_rows) == 1
    spy = net_rows[0]
    assert spy.virtual_long_qty == 10.0
    assert spy.virtual_short_qty == 5.0
    assert spy.broker_net_qty == 5.0
    assert spy.has_opposing_virtual_legs is True

    rep = eng.reconcile(now=T1)
    assert rep.all_ok is True
    assert rep.opposing_virtual_symbols == ["SPY"]
    assert rep.trade_ledger_reconcile_err < 1e-4
    assert rep.trading_equity_reconcile_err < 1e-6


def test_cannot_spend_another_sleeves_cash_or_transfer(tmp_path: Path) -> None:
    eng = _active_engine(tmp_path)
    with pytest.raises(PermissionError, match="prohibited"):
        eng.attempt_cross_sleeve_transfer("ibs_1d", "connors_rsi2_1d", 1000.0)

    # One sleeve tries to buy more than its $14,285.71 capital (even though portfolio has $100k).
    oversized = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=40,  # $20,000 > $14,285.71 sleeve equity
        reference_price=500.0,
        signal_time=T0,
    )
    assert oversized.status == VirtualOrderStatus.REJECTED

    # Reserve floor prevents exhausting cash down to $0.01 (default 5% = $714.29).
    near_full = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=28,  # $14,000 leaves ~$285 < $714.29 reserve floor
        reference_price=500.0,
        signal_time=T0,
    )
    assert near_full.status == VirtualOrderStatus.REJECTED


def test_min_free_cash_reserve_enforced_with_multiple_positions(tmp_path: Path) -> None:
    eng = _active_engine(tmp_path, max_symbol_pct_of_sleeve=1.0)
    # Buy $13,000 -> leaves ~$1,285 > $714.29 reserve -> allowed.
    o1 = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=26,
        reference_price=500.0,
        signal_time=T0,
    )
    assert o1.status == VirtualOrderStatus.PENDING_APPROVAL
    eng.approve_order(o1.order_id, approved_by="tester", now=T0)
    eng.execute_order_fill(o1.order_id, market_price=500.0, fill_time=T1)

    # Second buy of $700 would leave ~$580 < $714.29 reserve -> MUST be rejected!
    o2 = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="QQQ",
        market="us_equity",
        intent="enter_long",
        qty=7,
        reference_price=100.0,
        signal_time=T1,
    )
    assert o2.status == VirtualOrderStatus.REJECTED
    assert "reserve" in (o2.rejection_reason or "")


def test_continuous_short_cap_auto_trim_and_separate_cash_interest(tmp_path: Path) -> None:
    # Allow single-symbol short up to 100% of sleeve to test adverse rally > 100% MTM drift!
    eng = _active_engine(tmp_path, max_symbol_pct_of_sleeve=1.0)
    # Short $13,000 of XYZ @ $100 (130 shares) in nt_supertrend_1d (~91% short notional).
    o_short = eng.submit_signal_order(
        sleeve_id="nt_supertrend_1d",
        symbol="XYZ",
        market="us_equity",
        intent="enter_short",
        qty=130,
        reference_price=100.0,
        signal_time=T0,
    )
    assert o_short.status == VirtualOrderStatus.PENDING_APPROVAL
    eng.approve_order(o_short.order_id, approved_by="tester", now=T0)
    eng.execute_order_fill(o_short.order_id, market_price=100.0, fill_time=T1)

    # Adverse rally: XYZ jumps from $100 -> $106.50.
    # Short notional = 130 * 106.5 = $13,845. Sleeve equity drops by ~$845 -> ~$13,430.
    # Pre-trim short exposure = 13,845 / 13,430 = ~103.1% > 100%!
    trims = eng.mark_to_market(
        {"XYZ": 106.50},
        as_of=T2,
        accrue_short_borrow=True,
        tbill_annual_rate=0.05,
    )
    assert len(trims) >= 1
    assert trims[0].sleeve_id == "nt_supertrend_1d"
    assert trims[0].trigger_reason == "short_cap_breach"
    assert trims[0].pre_short_pct > 100.0
    assert trims[0].post_short_pct <= 100.0
    assert trims[0].tx_cost > 0

    # Verify separate cash interest NEVER leaks into trading equity reconciliation!
    rep = eng.reconcile(now=T2)
    assert rep.all_ok is True
    assert rep.short_cap_breach_sleeves == []
    assert rep.negative_cash_sleeves == []
    assert rep.total_cash_interest_separate > 0
    assert rep.trade_ledger_reconcile_err < 1e-4

    # Long-only sleeve refuses short orders.
    bad_short = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="XYZ",
        market="us_equity",
        intent="enter_short",
        qty=5,
        reference_price=100.0,
        signal_time=T2,
    )
    assert bad_short.status == VirtualOrderStatus.REJECTED
    assert "long_only" in (bad_short.rejection_reason or "")


def test_temporary_drawdown_pauses_entries_never_liquidates(tmp_path: Path) -> None:
    eng = _active_engine(
        tmp_path,
        max_symbol_pct_of_sleeve=1.0,
        sleeve_entry_halt_dd_pct=10.0,
    )
    o = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=20,
        reference_price=500.0,
        signal_time=T0,
    )
    eng.approve_order(o.order_id, approved_by="tester", now=T0)
    eng.execute_order_fill(o.order_id, market_price=500.0, fill_time=T1)

    # Drop SPY 25% -> sleeve DD > 10% -> entries paused, position PRESERVED (NOT liquidated!).
    eng.mark_to_market({"SPY": 375.0}, as_of=T2)
    assert len(eng.store.load_positions()) == 1
    ibs_state = eng.store.load_sleeves()["ibs_1d"]
    assert ibs_state.entry_paused is True

    blocked = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="QQQ",
        market="us_equity",
        intent="enter_long",
        qty=2,
        reference_price=100.0,
        signal_time=T2,
    )
    assert blocked.status == VirtualOrderStatus.REJECTED
    assert "sleeve_entry_paused" in (blocked.rejection_reason or "")

    # Other sleeves unaffected!
    other = eng.submit_signal_order(
        sleeve_id="connors_double7_1d",
        symbol="QQQ",
        market="us_equity",
        intent="enter_long",
        qty=2,
        reference_price=100.0,
        signal_time=T2,
    )
    assert other.status == VirtualOrderStatus.PENDING_APPROVAL


def test_kill_switch_cancels_pending_entries_and_blocks_resume(tmp_path: Path) -> None:
    eng = _active_engine(tmp_path)
    o = eng.submit_signal_order(
        sleeve_id="rayner_rsi10_1d",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=200.0,
        signal_time=T0,
    )
    eng.activate_kill_switch("Unexpected volatility spike", actor="risk_ops", now=T1)
    assert eng.portfolio_state.kill_switch_active is True
    assert eng.store.load_orders()[0].status == VirtualOrderStatus.CANCELLED
    assert eng.store.load_orders()[0].order_id == o.order_id

    with pytest.raises(PermissionError, match="kill switch"):
        eng.resume_portfolio(actor="risk_ops", confirm=True, now=T1)

    eng.reset_kill_switch(actor="risk_ops", confirm=True, now=T2)
    assert eng.portfolio_state.portfolio_paused is True  # still paused until manual resume!
    eng.resume_portfolio(actor="risk_ops", confirm=True, now=T2)
    assert eng.portfolio_state.portfolio_paused is False


def test_all_seven_sleeves_present_and_reconcile(tmp_path: Path) -> None:
    eng = _active_engine(tmp_path)
    summaries = eng.sleeve_summaries()
    assert [s["sleeve_id"] for s in summaries] == list(SEVEN_SLEEVES)
    assert all(s["initial_capital"] == 14_285.71 for s in summaries)
    rep = eng.reconcile(now=T0)
    assert rep.all_ok is True
    assert rep.initial_capital == 100_000.0
    assert rep.trading_equity == pytest.approx(100_000.0, abs=1e-6)
    assert rep.rounding_reserve_cash == pytest.approx(0.03, abs=1e-6)
