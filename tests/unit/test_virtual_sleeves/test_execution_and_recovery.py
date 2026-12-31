"""Execution realism (partial fills, gaps, failures), India costs & restart recovery."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import (
    VirtualOrderStatus,
    VirtualSleeveConfig,
)

pytestmark = pytest.mark.unit

T0 = datetime(2026, 2, 1, 21, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=13)
T2 = T1 + timedelta(hours=2)
T3 = T2 + timedelta(days=1)


def _active(db: Path) -> VirtualSevenSleeveEngine:
    eng = VirtualSevenSleeveEngine(db, VirtualSleeveConfig(), auto_initialize=True)
    eng.resume_portfolio(actor="test", confirm=True, now=T0)
    return eng


def test_cannot_fill_at_signal_close_or_without_approval(tmp_path: Path) -> None:
    eng = _active(tmp_path / "ledger.sqlite3")
    o = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=200.0,
        signal_time=T0,
    )
    # Filling without manual approval MUST fail.
    with pytest.raises(PermissionError, match="manual approval"):
        eng.execute_order_fill(o.order_id, market_price=200.0, fill_time=T1)

    eng.approve_order(o.order_id, approved_by="tester", now=T0)
    # Filling at or before signal_time MUST fail (prevents lookahead fill at signal close!).
    with pytest.raises(ValueError, match="strictly after signal_time"):
        eng.execute_order_fill(o.order_id, market_price=200.0, fill_time=T0)


def test_partial_fills_via_volume_cap_and_restart_recovery(tmp_path: Path) -> None:
    db = tmp_path / "recover.sqlite3"
    eng = _active(db)
    o = eng.submit_signal_order(
        sleeve_id="connors_pct_b_1d",
        symbol="MSFT",
        market="us_equity",
        intent="enter_long",
        qty=10,
        reference_price=300.0,
        signal_time=T0,
    )
    eng.approve_order(o.order_id, approved_by="tester", now=T0)

    # First partial fill capped by 5% of volume=80 -> 4 shares!
    f1 = eng.execute_order_fill(
        o.order_id,
        market_price=300.0,
        fill_time=T1,
        available_volume=80,
    )
    assert f1 is not None
    assert f1.qty == 4.0
    assert f1.is_partial is True
    assert f1.remaining_qty_after == 6.0

    # Simulate complete process restart by instantiating a brand-new engine from SQLite.
    restarted = VirtualSevenSleeveEngine(db, auto_initialize=False)
    o_after = restarted.store.load_orders()[0]
    assert o_after.status == VirtualOrderStatus.PARTIALLY_FILLED
    assert o_after.filled_qty == 4.0
    assert o_after.remaining_qty == 6.0

    # Complete remaining 6 shares after restart at a higher price.
    f2 = restarted.execute_order_fill(o.order_id, market_price=302.0, fill_time=T2)
    assert f2 is not None
    assert f2.qty == 6.0
    assert f2.is_partial is False
    o_final = restarted.store.load_orders()[0]
    assert o_final.status == VirtualOrderStatus.FILLED
    assert o_final.filled_qty == 10.0
    assert o_final.first_fill_time == T1
    assert o_final.last_fill_time == T2
    assert restarted.reconcile(now=T2).all_ok is True


def test_simulated_gap_and_execution_failure_and_india_costs(tmp_path: Path) -> None:
    eng = _active(tmp_path / "gap_india.sqlite3")
    o = eng.submit_signal_order(
        sleeve_id="connors_double7_1d",
        symbol="RELIANCE.NS",
        market="india_equity",
        intent="enter_long",
        qty=2,
        reference_price=1000.0,
        signal_time=T0,
    )
    eng.approve_order(o.order_id, approved_by="tester", now=T0)

    # Simulate venue failure — zero cash/position mutation!
    free_before = eng.store.load_sleeves()["connors_double7_1d"].free_cash
    failed = eng.execute_order_fill(
        o.order_id,
        market_price=1000.0,
        fill_time=T1,
        fail_reason="exchange_timeout",
        reject_on_failure=False,
    )
    assert failed is None
    assert eng.store.load_sleeves()["connors_double7_1d"].free_cash == free_before
    assert len(eng.store.load_positions()) == 0

    # Simulate gap-up open fill: fills at bar_open=1050 (NOT signal close 1000!).
    fill = eng.execute_order_fill(
        o.order_id,
        market_price=1000.0,
        fill_time=T2,
        bar_open=1050.0,
        simulate_gap=True,
    )
    assert fill is not None
    assert fill.gap_applied is True
    assert fill.reference_price == 1050.0
    assert fill.fill_price > 1050.0
    assert fill.india_stt_cost > 0
    assert fill.fx_conv_cost > 0
    assert fill.commission_cost > 0

    # Exit and verify exact round-trip trade reconciliation including STT + FX + base costs.
    ex = eng.submit_signal_order(
        sleeve_id="connors_double7_1d",
        symbol="RELIANCE.NS",
        market="india_equity",
        intent="exit_long",
        qty=2,
        reference_price=1080.0,
        signal_time=T2,
    )
    eng.approve_order(ex.order_id, approved_by="tester", now=T2)
    eng.execute_order_fill(ex.order_id, market_price=1080.0, fill_time=T3)
    trades = eng.store.load_closed_trades()
    assert len(trades) == 1
    assert trades[0].india_stt_cost > 0
    assert trades[0].fx_conv_cost > 0
    rep = eng.reconcile(now=T3)
    assert rep.all_ok is True
    assert rep.trade_ledger_reconcile_err < 1e-4
    assert eng.store.integrity_check() is True
