"""Regression tests for V2.3 independent-audit fixes and controlled signal poller."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import VirtualOrderStatus, VirtualSleeveConfig
from nexustrade.virtual_sleeves.poller import ControlledSignalPoller

pytestmark = pytest.mark.unit

T0 = datetime(2026, 5, 1, 21, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=12)
T2 = T1 + timedelta(days=1)


def _active(tmp_path: Path, **overrides: object) -> VirtualSevenSleeveEngine:
    cfg = VirtualSleeveConfig(**overrides)  # type: ignore[arg-type]
    eng = VirtualSevenSleeveEngine(tmp_path / "audit.sqlite3", cfg, auto_initialize=True)
    eng.resume_portfolio(actor="audit_test", confirm=True, now=T0)
    return eng


def _bars_dip(sym: str = "SPY", count: int = 230) -> list[OHLCV]:
    base = datetime(2025, 8, 1, 21, 0, tzinfo=UTC)
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(count):
        px = px * (1.0015 if i < count - 4 else 0.98)
        o = px * 1.004
        hi = px * 1.015
        lo = px * 0.99
        c = px * 0.991 if i == count - 1 else px
        bars.append(
            OHLCV(
                symbol=sym,
                timestamp=base + timedelta(days=i),
                open=o,
                high=max(hi, o, c),
                low=min(lo, o, c),
                close=c,
                volume=1_000_000.0,
                timeframe="1d",
                source="synthetic",
            )
        )
    return bars


def test_audit_rejects_duplicate_same_sleeve_pending_and_invalid_sl_tp(tmp_path: Path) -> None:
    eng = _active(tmp_path)
    o1 = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=4,
        reference_price=500.0,
        signal_time=T0,
    )
    assert o1.status == VirtualOrderStatus.PENDING_APPROVAL

    # Duplicate active entry in SAME sleeve rejected.
    o_dup = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=2,
        reference_price=500.0,
        signal_time=T0,
    )
    assert o_dup.status == VirtualOrderStatus.REJECTED
    assert o_dup.rejection_reason == "same_sleeve_active_order_exists"

    # Same symbol in DIFFERENT sleeve STILL allowed (no cross-strategy suppression!).
    o_other = eng.submit_signal_order(
        sleeve_id="connors_double7_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=4,
        reference_price=500.0,
        signal_time=T0,
    )
    assert o_other.status == VirtualOrderStatus.PENDING_APPROVAL

    # Wrong-side stop_loss / take_profit rejected.
    bad_sl = eng.submit_signal_order(
        sleeve_id="connors_rsi2_1d",
        symbol="QQQ",
        market="us_equity",
        intent="enter_long",
        qty=2,
        reference_price=400.0,
        stop_loss=420.0,
        signal_time=T0,
    )
    assert bad_sl.status == VirtualOrderStatus.REJECTED
    assert bad_sl.rejection_reason == "invalid_stop_loss"

    bad_tp = eng.submit_signal_order(
        sleeve_id="connors_rsi2_1d",
        symbol="QQQ",
        market="us_equity",
        intent="enter_long",
        qty=2,
        reference_price=400.0,
        take_profit=380.0,
        signal_time=T0,
    )
    assert bad_tp.status == VirtualOrderStatus.REJECTED
    assert bad_tp.rejection_reason == "invalid_take_profit"


def test_audit_kill_switch_cancels_partially_filled_entry(tmp_path: Path) -> None:
    eng = _active(tmp_path)
    o = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=6,
        reference_price=500.0,
        signal_time=T0,
    )
    eng.approve_order(o.order_id, approved_by="tester", now=T0)
    fill = eng.execute_order_fill(
        o.order_id, market_price=500.0, fill_time=T1, force_partial_qty=2
    )
    assert fill is not None
    assert eng.store.load_orders()[0].status == VirtualOrderStatus.PARTIALLY_FILLED

    eng.activate_kill_switch("Audit partial-fill test", actor="risk", now=T1)
    assert eng.store.load_orders()[0].status == VirtualOrderStatus.CANCELLED


def test_audit_wipeout_short_rally_trims_all_shorts_and_idempotent_accrual(tmp_path: Path) -> None:
    eng = _active(tmp_path, max_symbol_pct_of_sleeve=1.0)
    o = eng.submit_signal_order(
        sleeve_id="nt_supertrend_1d",
        symbol="XYZ",
        market="us_equity",
        intent="enter_short",
        qty=120,
        reference_price=100.0,
        signal_time=T0,
    )
    eng.approve_order(o.order_id, approved_by="tester", now=T0)
    eng.execute_order_fill(o.order_id, market_price=100.0, fill_time=T1)

    # First MTM of day accrues interest once.
    eng.mark_to_market({"XYZ": 100.0}, as_of=T1, tbill_annual_rate=0.05)
    int_1 = eng.store.load_sleeves()["ibs_1d"].cash_interest_accrued
    assert int_1 > 0

    # Second MTM on SAME date MUST NOT double-accrue interest or borrow fees!
    eng.mark_to_market({"XYZ": 100.0}, as_of=T1, tbill_annual_rate=0.05)
    int_2 = eng.store.load_sleeves()["ibs_1d"].cash_interest_accrued
    assert int_2 == pytest.approx(int_1, abs=1e-9)

    # Extreme wipeout rally (equity <= 0) MUST still trim ALL remaining shorts!
    trims = eng.mark_to_market({"XYZ": 250.0}, as_of=T2, tbill_annual_rate=0.05)
    assert len(trims) >= 1
    assert [p for p in eng.store.load_positions() if p.sleeve_id == "nt_supertrend_1d"] == []


def test_controlled_poller_dry_run_and_idempotent_pending_proposals(tmp_path: Path) -> None:
    eng = _active(tmp_path)
    bars = {"SPY": _bars_dip("SPY", 230)}
    poller = ControlledSignalPoller(eng)

    # 1) Dry-run emits candidate signals with ZERO orders created.
    r_dry = poller.poll_once(bars_by_symbol=bars, submit_proposals=False, run_mtm=False)
    assert r_dry.mode == "dry_run"
    assert r_dry.signals_total >= 1
    assert r_dry.proposals_submitted == 0
    assert len(eng.store.load_orders()) == 0

    # 2) Propose-only creates strictly PENDING_APPROVAL orders (NEVER auto-approves or fills!).
    r1 = poller.poll_once(
        bars_by_symbol=bars,
        submit_proposals=True,
        run_mtm=True,
        tbill_annual_rate=0.04,
    )
    assert r1.mode == "propose_only"
    assert r1.proposals_submitted >= 1
    orders = eng.store.load_orders()
    assert all(
        o.status == VirtualOrderStatus.PENDING_APPROVAL
        for o in orders
        if o.status != VirtualOrderStatus.REJECTED
    )
    assert len(eng.store.load_positions()) == 0  # Zero automatic fills!
    assert r1.reconcile_all_ok is True

    # 3) Re-polling same closed candle is 100% idempotent (0 new duplicate proposals!).
    r2 = poller.poll_once(bars_by_symbol=bars, submit_proposals=True, run_mtm=False)
    assert r2.proposals_submitted == 0
    assert r2.proposals_skipped_duplicate >= r1.proposals_submitted
