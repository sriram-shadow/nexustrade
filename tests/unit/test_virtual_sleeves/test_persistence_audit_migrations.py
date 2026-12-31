"""Tests for SQLite poll/signal persistence, idempotent audit logs & safe migrations."""

from __future__ import annotations

import shutil
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.virtual_sleeves.cli import main as cli_main
from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import (
    DEFAULT_DB_PATH,
    VirtualAuditEvent,
    VirtualOrderStatus,
    VirtualSleeveConfig,
)
from nexustrade.virtual_sleeves.poller import ControlledSignalPoller, SymbolDataHealth
from nexustrade.virtual_sleeves.store import LATEST_SCHEMA_VERSION, VirtualSleeveStore

pytestmark = pytest.mark.unit

T0 = datetime(2026, 6, 1, 21, 0, tzinfo=UTC)
T1 = T0 + timedelta(days=1)


def _bars_dip(sym: str = "SPY", count: int = 230) -> list[OHLCV]:
    base = datetime(2025, 9, 1, 21, 0, tzinfo=UTC)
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


def _create_legacy_v1_db(path: Path) -> None:
    """Create a pre-migration v1 schema DB with real-shaped data and NO migration table."""
    cfg = VirtualSleeveConfig()
    eng = VirtualSevenSleeveEngine(path, cfg, auto_initialize=True)
    eng.mark_to_market({"SPY": 500.0}, as_of=T0, tbill_annual_rate=0.04303)
    # Strip v2 artifacts and migration table to faithfully simulate an older installation.
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP INDEX IF EXISTS idx_vs_audit_idem")
        conn.execute("DROP TABLE IF EXISTS vs_signals")
        conn.execute("DROP TABLE IF EXISTS vs_poll_runs")
        conn.execute("DROP TABLE IF EXISTS vs_schema_migrations")
        conn.execute(
            """
            CREATE TABLE vs_audit_log_v1 (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                sleeve_id TEXT,
                severity TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO vs_audit_log_v1
                (event_id, timestamp, event_type, sleeve_id, severity, payload_json)
            SELECT event_id, timestamp, event_type, sleeve_id, severity, payload_json
            FROM vs_audit_log
            """
        )
        conn.execute("DROP TABLE vs_audit_log")
        conn.execute("ALTER TABLE vs_audit_log_v1 RENAME TO vs_audit_log")
        conn.commit()
    finally:
        conn.close()


def test_dry_run_persists_poll_and_signals_without_creating_orders(tmp_path: Path) -> None:
    db = tmp_path / "dry.sqlite3"
    eng = VirtualSevenSleeveEngine(db, VirtualSleeveConfig(), auto_initialize=True)
    bars = {"SPY": _bars_dip("SPY")}
    report = ControlledSignalPoller(eng).poll_once(
        bars_by_symbol=bars,
        submit_proposals=False,
        run_mtm=True,
        tbill_annual_rate=0.04303,
        now_utc=T0,
        poll_id="poll_dry_fixed",
    )
    assert report.poll_id == "poll_dry_fixed"
    assert report.mode == "dry_run"
    assert report.signals_total >= 1
    assert report.proposals_submitted == 0
    assert len(eng.store.load_orders()) == 0
    assert len(eng.store.load_executions()) == 0

    runs = eng.store.load_poll_runs()
    assert len(runs) == 1
    assert runs[0].poll_id == "poll_dry_fixed"
    assert runs[0].signals_total == report.signals_total
    assert runs[0].proposals_submitted == 0
    assert runs[0].signals_by_sleeve == report.signals_by_sleeve

    sigs = eng.store.load_signals(poll_id="poll_dry_fixed")
    assert len(sigs) == report.signals_total
    assert all(s.auto_submitted is False for s in sigs)
    assert all(s.signal_outcome == "detected_only" for s in sigs)
    assert all(s.proposal_order_id is None for s in sigs)

    # Audit log includes poll_completed, mtm_updated, and cash_interest_accrued!
    aud_types = [a.event_type for a in eng.store.load_audit_log()]
    assert "poll_completed" in aud_types
    assert "mtm_updated" in aud_types
    assert "cash_interest_accrued" in aud_types
    # Verify exact cash-interest accounting unchanged & reconciled!
    rep = eng.reconcile(now=T0)
    assert rep.all_ok is True
    assert rep.trading_equity == pytest.approx(100_000.0, abs=1e-6)
    expected_int = 7 * (14_285.71 * (0.04303 / 252.0))
    assert rep.total_cash_interest_separate == pytest.approx(expected_int, abs=1e-6)


def test_cli_and_shared_persistence_contract_and_signal_to_order_separation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "cli.sqlite3"
    assert cli_main(["--db", str(db), "init"]) == 0
    bars = {"SPY": _bars_dip("SPY")}
    health = [SymbolDataHealth(symbol="SPY", market="us_equity", bars_loaded=len(bars["SPY"]))]

    # CLI dry-run persists via exact same ControlledSignalPoller contract.
    with (
        patch(
            "nexustrade.virtual_sleeves.poller.fetch_closed_daily_bars",
            return_value=(bars, health),
        ),
        patch("nexustrade.virtual_sleeves.poller.fetch_latest_tbill_rate", return_value=0.04),
    ):
        assert cli_main(["--db", str(db), "poll-once", "--skip-mtm"]) == 0
    _ = capsys.readouterr()

    store = VirtualSleeveStore(db)
    cli_runs = store.load_poll_runs()
    assert len(cli_runs) == 1
    assert cli_runs[0].mode == "dry_run"
    assert len(store.load_signals(poll_id=cli_runs[0].poll_id)) == cli_runs[0].signals_total
    assert len(store.load_orders()) == 0

    # Resume and run propose_only -> signals link to PENDING_APPROVAL orders; 0 fills!
    eng = VirtualSevenSleeveEngine(db, auto_initialize=False)
    eng.resume_portfolio(actor="test", confirm=True, now=T0)
    r_prop = ControlledSignalPoller(eng).poll_once(
        bars_by_symbol=bars,
        submit_proposals=True,
        run_mtm=False,
        now_utc=T1,
        poll_id="poll_prop_1",
    )
    assert r_prop.proposals_submitted >= 1
    sigs = store.load_signals(poll_id="poll_prop_1")
    proposed_sigs = [s for s in sigs if s.signal_outcome == "proposed"]
    assert len(proposed_sigs) == r_prop.proposals_submitted
    order_ids = {o.order_id for o in store.load_orders()}
    assert all(s.proposal_order_id in order_ids for s in proposed_sigs)
    assert all(o.status == VirtualOrderStatus.PENDING_APPROVAL for o in store.load_orders())
    assert len(store.load_executions()) == 0


def test_duplicate_audit_and_poll_prevention(tmp_path: Path) -> None:
    db = tmp_path / "dedup.sqlite3"
    eng = VirtualSevenSleeveEngine(db, VirtualSleeveConfig(), auto_initialize=True)
    bars = {"SPY": _bars_dip("SPY")}

    # Same poll_id retried -> ZERO duplicate poll/signal/poll_completed audit rows!
    ControlledSignalPoller(eng).poll_once(
        bars_by_symbol=bars, run_mtm=True, tbill_annual_rate=0.04, now_utc=T0, poll_id="poll_same"
    )
    c_runs_1 = len(eng.store.load_poll_runs())
    c_sigs_1 = len(eng.store.load_signals())
    c_aud_1 = len(eng.store.load_audit_log())
    c_int_1 = eng.store.load_sleeves()["ibs_1d"].cash_interest_accrued

    ControlledSignalPoller(eng).poll_once(
        bars_by_symbol=bars, run_mtm=True, tbill_annual_rate=0.04, now_utc=T0, poll_id="poll_same"
    )
    assert len(eng.store.load_poll_runs()) == c_runs_1
    assert len(eng.store.load_signals()) == c_sigs_1
    assert len(eng.store.load_audit_log(limit=100)) == c_aud_1 + 1  # only 1 new mtm_updated snap
    assert eng.store.load_sleeves()["ibs_1d"].cash_interest_accrued == pytest.approx(c_int_1)

    # Explicit idempotency_key deduplication on save_audit (append-only preserved).
    with eng.store.transaction() as conn:
        first = eng.store.save_audit(
            conn,
            VirtualAuditEvent(
                event_id="aud_dup_1",
                timestamp=T0,
                event_type="manual_check",
                message="first",
                idempotency_key="unique_evt_key",
            ),
        )
        second = eng.store.save_audit(
            conn,
            VirtualAuditEvent(
                event_id="aud_dup_2",
                timestamp=T0,
                event_type="manual_check",
                message="second",
                idempotency_key="unique_evt_key",
            ),
        )
    assert first is True
    assert second is False
    # Count cash_interest_accrued rows for T0 date -> strictly 1!
    ci_rows = [a for a in eng.store.load_audit_log() if a.event_type == "cash_interest_accrued"]
    assert len(ci_rows) == 1


def test_safe_v1_to_v2_migration_preserves_data_and_rolls_back_on_error(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite3"
    _create_legacy_v1_db(db)

    # Capture pre-migration counts.
    conn = sqlite3.connect(db)
    pre_sleeves = conn.execute("SELECT COUNT(*) FROM vs_sleeves").fetchone()[0]
    pre_int = conn.execute("SELECT COUNT(*) FROM vs_cash_interest_log").fetchone()[0]
    pre_aud = conn.execute("SELECT COUNT(*) FROM vs_audit_log").fetchone()[0]
    conn.close()
    assert pre_sleeves == 7
    assert pre_int == 7

    # Simulate failed migration transaction -> must roll back cleanly without losing rows!
    store_fail = VirtualSleeveStore.__new__(VirtualSleeveStore)
    store_fail._db_path = db
    with (
        patch.object(
            store_fail,
            "_migration_v2_polls_signals_audit_idem",
            side_effect=RuntimeError("simulated migration failure"),
        ),
        pytest.raises(RuntimeError, match="simulated migration failure"),
    ):
        store_fail._apply_migrations()

    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM vs_sleeves").fetchone()[0] == 7
    assert conn.execute("SELECT COUNT(*) FROM vs_cash_interest_log").fetchone()[0] == 7
    assert conn.execute("SELECT COUNT(*) FROM vs_audit_log").fetchone()[0] == pre_aud
    # Entire migration transaction rolled back cleanly — even vs_schema_migrations absent!
    tbls = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert "vs_schema_migrations" not in tbls
    assert "vs_poll_runs" not in tbls
    assert "vs_signals" not in tbls
    conn.close()

    # Now run real migration -> upgrades cleanly to v2, preserves all data!
    upgraded = VirtualSevenSleeveEngine(db, auto_initialize=False)
    assert upgraded.store.schema_version() == LATEST_SCHEMA_VERSION
    assert len(upgraded.store.load_sleeves()) == 7
    assert len(upgraded.store.load_cash_interest_log()) == 7
    assert len(upgraded.store.load_audit_log()) == pre_aud
    assert upgraded.reconcile(now=T0).all_ok is True
    assert upgraded.store.integrity_check() is True

    # Opening again is a safe no-op.
    reopened = VirtualSleeveStore(db)
    assert reopened.schema_version() == LATEST_SCHEMA_VERSION
    assert len(reopened.applied_migrations()) == 2


def test_migration_copy_of_real_live_ledger_if_present(tmp_path: Path) -> None:
    if not DEFAULT_DB_PATH.exists():
        pytest.skip("No default local ledger present.")
    copy_path = tmp_path / "live_copy.sqlite3"
    shutil.copy2(DEFAULT_DB_PATH, copy_path)
    eng = VirtualSevenSleeveEngine(copy_path, auto_initialize=False)
    assert eng.store.schema_version() == LATEST_SCHEMA_VERSION
    assert eng.portfolio_state.portfolio_paused is True
    assert eng.reconcile().all_ok is True
    assert eng.reconcile().trading_equity == pytest.approx(100_000.0, abs=1e-6)
    assert len(eng.store.load_cash_interest_log()) == 7
    assert eng.store.integrity_check() is True
