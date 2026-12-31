"""End-to-end lifecycle, concurrency, crash recovery, and dashboard AppTest tests."""

from __future__ import annotations

import concurrent.futures
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.integrated_paper.coordinator import IntegratedPaperCoordinator
from nexustrade.integrated_paper.evaluation import (
    SimulatedTrade,
    combine_equity_curves,
    compute_integration_deltas,
    compute_portfolio_metrics,
    evaluate_committee_increment,
)
from nexustrade.integrated_paper.models import (
    IntegratedCycleRunRecord,
    IntegratedPaperConfig,
    IntegratedProposalStatus,
    ReservationStatus,
)
from nexustrade.integrated_paper.store import IntegratedPaperStore
from nexustrade.news_trading.models import (
    CommitteeReviewRecord,
    EventCategory,
    EventTradeThesis,
    MarketContextSnapshot,
    MarketType,
    NewsEventRecord,
)
from nexustrade.virtual_sleeves.models import CandidateSignal

pytestmark = pytest.mark.unit


def _make_coord(tmp_path: Path) -> IntegratedPaperCoordinator:
    coord = IntegratedPaperCoordinator(
        integrated_db_path=tmp_path / "int.sqlite3",
        v23_db_path=tmp_path / "v23.sqlite3",
        news_db_path=tmp_path / "news.sqlite3",
        config=IntegratedPaperConfig(),
    )
    coord.resume_all(actor="test_operator", confirm=True)
    return coord


def _make_news_bundle(
    now: datetime,
    *,
    event_id: str = "ev_aapl_1",
    symbol: str = "AAPL",
    entry_rec: str = "ENTER_NOW",
    snap_hash: str = "abc123hash",
) -> tuple[NewsEventRecord, EventTradeThesis, CommitteeReviewRecord]:
    ev = NewsEventRecord(
        event_id=event_id,
        content_hash=f"ch_{event_id}",
        dedup_group_id=f"dg_{event_id}",
        source_name="sec_edgar",
        title=f"{symbol} reports strong quarterly earnings surprise",
        summary="Revenue and EPS beat consensus.",
        published_at=now - timedelta(minutes=30),
        ingested_at=now - timedelta(minutes=25),
        category=EventCategory.EARNINGS,
        primary_market=MarketType.US_EQUITY,
        primary_symbol=symbol,
        materiality_score=0.9,
        eps_estimate=1.50,
        eps_reported=1.80,
        numeric_surprise_pct=20.0,
        eps_surprise_quality="valid",
        eps_surprise_reliable=True,
        source_tier="sec_filing",
        license_note="public filing",
        timestamp_quality="exact_exchange_release",
    )
    ctx = MarketContextSnapshot(
        symbol=symbol,
        market=MarketType.US_EQUITY,
        benchmark_symbol="SPY",
        as_of=now - timedelta(minutes=2),
        price=200.0,
        pre_event_close=195.0,
        confirmation_state="strong_confirmed_move",
    )
    th = EventTradeThesis(
        thesis_id=f"th_{event_id}",
        event_id=event_id,
        symbol=symbol,
        category=EventCategory.EARNINGS,
        decision_timestamp=now - timedelta(minutes=2),
        evidence_snapshot_hash=snap_hash,
        direction_decision="long",
        entry_recommendation=entry_rec,  # type: ignore[arg-type]
        confidence=0.72,
        uncertainty=0.28,
        causal_explanation="Verified EPS beat with confirmed intraday continuation.",
        stop_loss_price=188.0,
        take_profit_price=220.0,
        market_context=ctx,
    )
    rev = CommitteeReviewRecord(
        review_id=f"rev_{event_id}",
        event_id=event_id,
        thesis_id=th.thesis_id,
        evidence_snapshot_hash=snap_hash,
        symbol=symbol,
        verdict="BUY",
        recommendation="APPROVE_FOR_MANUAL_REVIEW",
        confidence=0.74,
        consensus_ratio=0.75,
        valid_agents=3,
        failed_agents=0,
        reviewed_at=now - timedelta(minutes=1),
    )
    return ev, th, rev


def test_full_end_to_end_lifecycle_sleeve_and_news(tmp_path: Path) -> None:
    now = datetime(2026, 6, 15, 16, 0, tzinfo=UTC)
    coord = _make_coord(tmp_path)

    # 1) Strategy sleeve signal -> pending approval -> partial fill -> full fill
    sig = CandidateSignal(
        sleeve_id="ibs_1d",
        symbol="AAPL",
        market="us_equity",
        action="enter_long",
        signal_time=now - timedelta(hours=1),
        reference_close=200.0,
        stop_loss=190.0,
        take_profit=220.0,
        reason="ibs=0.10<0.2",
    )
    s_prop = coord.submit_strategy_signal(sig, qty_override=10, now=now)
    assert s_prop.status == IntegratedProposalStatus.PENDING_APPROVAL
    assert s_prop.reservation_id is not None

    # Duplicate signal submission is idempotent
    s_prop_dup = coord.submit_strategy_signal(sig, qty_override=10, now=now)
    assert s_prop_dup.proposal_id == s_prop.proposal_id

    # Execution BEFORE manual approval must fail closed
    with pytest.raises(PermissionError):
        coord.execute_proposal_fill(
            s_prop.proposal_id, market_price=200.0, fill_time=now + timedelta(minutes=5)
        )

    # Manual approval -> partial fill (4) -> remaining fill (6)
    s_app = coord.approve_proposal(s_prop.proposal_id, approved_by="alice", now=now)
    assert s_app.status == IntegratedProposalStatus.APPROVED
    s_part = coord.execute_proposal_fill(
        s_prop.proposal_id,
        market_price=200.0,
        fill_time=now + timedelta(minutes=5),
        force_partial_qty=4,
    )
    assert s_part.status == IntegratedProposalStatus.PARTIALLY_FILLED
    assert s_part.filled_qty == 4
    s_full = coord.execute_proposal_fill(
        s_prop.proposal_id,
        market_price=201.0,
        fill_time=now + timedelta(minutes=10),
    )
    assert s_full.status == IntegratedProposalStatus.FILLED
    assert s_full.filled_qty == 10

    # 2) News ENTER_NOW thesis -> committee approved -> manual approval -> fill
    ev, th, rev = _make_news_bundle(now, event_id="ev_msft_1", symbol="MSFT")
    coord.news_store.insert_event_if_new(ev)
    n_prop = coord.submit_news_thesis_proposal(
        ev, th, rev, qty=5, reference_price=200.0, now=now
    )
    assert n_prop.status == IntegratedProposalStatus.PENDING_APPROVAL
    assert n_prop.event_id == "ev_msft_1"
    assert n_prop.committee_review_id == rev.review_id

    coord.approve_proposal(n_prop.proposal_id, approved_by="alice", now=now)
    n_fill = coord.execute_proposal_fill(
        n_prop.proposal_id, market_price=200.5, fill_time=now + timedelta(minutes=6)
    )
    assert n_fill.status == IntegratedProposalStatus.FILLED

    # 3) Mark-to-market & full cross-ledger reconciliation
    snap = coord.mark_to_market({"AAPL": 205.0, "MSFT": 204.0}, as_of=now + timedelta(hours=1))
    assert snap.open_positions_v23 == 1
    assert snap.open_positions_news == 1
    assert snap.reconcile_all_ok is True
    rec = coord.reconcile(now=now + timedelta(hours=1))
    assert rec.all_ok is True
    assert coord.store.integrity_check() == "ok"


def test_wait_for_confirmation_and_mismatched_snapshot_rejected(tmp_path: Path) -> None:
    now = datetime(2026, 6, 15, 16, 0, tzinfo=UTC)
    coord = _make_coord(tmp_path)

    ev_w, th_w, rev_w = _make_news_bundle(
        now, event_id="ev_wait", entry_rec="WAIT_FOR_CONFIRMATION"
    )
    prop_w = coord.submit_news_thesis_proposal(
        ev_w, th_w, rev_w, qty=5, reference_price=200.0, now=now
    )
    assert prop_w.status == IntegratedProposalStatus.REJECTED
    assert prop_w.reservation_id is None
    assert coord.store.active_reserved_by_origin() == {}

    ev_h, th_h, rev_h = _make_news_bundle(now, event_id="ev_hash", snap_hash="hash_A")
    rev_h.evidence_snapshot_hash = "hash_B"
    prop_h = coord.submit_news_thesis_proposal(
        ev_h, th_h, rev_h, qty=5, reference_price=200.0, now=now
    )
    assert prop_h.status == IntegratedProposalStatus.REJECTED
    assert "evidence_snapshot_hash" in (prop_h.rejection_reason or "")


def test_concurrent_capital_reservations_never_overspend(tmp_path: Path) -> None:
    store = IntegratedPaperStore(tmp_path / "race_res.sqlite3")

    def _try(idx: int) -> bool:
        ok, rec, _ = store.try_reserve_capital(
            idempotency_key=f"race_key_{idx}",
            origin_type="news_trading",
            origin_id="news_trading",
            symbol="AAPL",
            market="us_equity",
            side="buy",
            amount_usd=6_000.0,
            available_cash_usd=10_000.0,
            min_reserve_floor_usd=1_000.0,
        )
        return ok and rec is not None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_try, range(8)))

    assert sum(results) == 1  # Only one $6,000 reservation fits in $9,000 spendable!
    assert store.active_reserved_by_origin()["news_trading"] == 6_000.0


def test_concurrent_manual_approvals_allow_exactly_one_winner(tmp_path: Path) -> None:
    now = datetime(2026, 6, 15, 16, 0, tzinfo=UTC)
    coord = _make_coord(tmp_path)
    sig = CandidateSignal(
        sleeve_id="ibs_1d",
        symbol="AAPL",
        market="us_equity",
        action="enter_long",
        signal_time=now - timedelta(hours=1),
        reference_close=200.0,
        stop_loss=190.0,
        reason="ibs_race",
    )
    prop = coord.submit_strategy_signal(sig, qty_override=5, now=now)

    def _approve(idx: int) -> bool:
        try:
            coord.approve_proposal(prop.proposal_id, approved_by=f"op_{idx}", now=now)
            return True
        except (ValueError, PermissionError):
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_approve, range(8)))

    assert sum(outcomes) == 1


def test_crash_and_restart_recovery_clears_stale_cycles_and_expired_holds(tmp_path: Path) -> None:
    now = datetime(2026, 6, 15, 16, 0, tzinfo=UTC)
    store = IntegratedPaperStore(tmp_path / "int.sqlite3")
    store.save_cycle_run(
        IntegratedCycleRunRecord(
            cycle_id="icyc_crashed",
            started_at=now - timedelta(hours=2),
            status="in_progress",
        )
    )
    ok, res, _ = store.try_reserve_capital(
        idempotency_key="expired_hold_1",
        origin_type="news_trading",
        origin_id="news_trading",
        symbol="TSLA",
        market="us_equity",
        side="buy",
        amount_usd=1_000.0,
        available_cash_usd=11_111.11,
        expires_at=now - timedelta(minutes=10),
        now=now - timedelta(hours=1),
    )
    assert ok and res is not None

    # Restart coordinator -> automatically recovers interrupted cycle & expired reservation
    coord = IntegratedPaperCoordinator(
        integrated_db_path=tmp_path / "int.sqlite3",
        v23_db_path=tmp_path / "v23.sqlite3",
        news_db_path=tmp_path / "news.sqlite3",
    )
    cycles = coord.store.load_cycle_runs()
    assert cycles[0].status == "failed"
    assert "Interrupted" in (cycles[0].error_message or "")
    loaded_res = coord.store.load_reservations()
    assert loaded_res[0].status == ReservationStatus.RELEASED
    assert coord.store.active_reserved_by_origin() == {}


def test_kill_switch_cancels_pending_and_releases_reservations(tmp_path: Path) -> None:
    now = datetime(2026, 6, 15, 16, 0, tzinfo=UTC)
    coord = _make_coord(tmp_path)
    sig = CandidateSignal(
        sleeve_id="ibs_1d",
        symbol="MSFT",
        market="us_equity",
        action="enter_long",
        signal_time=now - timedelta(hours=1),
        reference_close=300.0,
        stop_loss=285.0,
        reason="ibs_ks",
    )
    prop = coord.submit_strategy_signal(sig, qty_override=5, now=now)
    assert prop.status == IntegratedProposalStatus.PENDING_APPROVAL
    assert coord.store.active_reserved_by_origin()["ibs_1d"] == 1_500.0

    ks = coord.activate_kill_switch("risk spike", actor="ops", now=now)
    assert ks["cancelled_proposals"] == 1
    assert ks["released_reservations"] == 1
    assert coord.store.active_reserved_by_origin() == {}
    after = coord.store.load_proposal(prop.proposal_id)
    assert after is not None and after.status == IntegratedProposalStatus.CANCELLED


def test_evaluation_metrics_and_committee_increment_math() -> None:
    c1 = [("2026-01-01", 100_000.0), ("2026-01-02", 101_000.0), ("2026-01-05", 100_500.0)]
    c2 = [("2026-01-01", 10_000.0), ("2026-01-05", 10_300.0)]
    comb = combine_equity_curves([c1, c2], [100_000.0, 10_000.0])
    assert comb[-1] == ("2026-01-05", 110_800.0)

    t1 = SimulatedTrade(
        origin_id="news_trading",
        origin_type="news_trading",
        symbol="AAPL",
        market="us_equity",
        side="long",
        entry_date="2026-01-01",
        exit_date="2026-01-05",
        notional=1_500.0,
        gross_pnl=320.0,
        tx_cost=12.0,
        slippage_cost=8.0,
        net_pnl=300.0,
        event_id="ev1",
    )
    t2 = SimulatedTrade(
        origin_id="news_trading",
        origin_type="news_trading",
        symbol="MSFT",
        market="us_equity",
        side="short",
        entry_date="2026-01-02",
        exit_date="2026-01-05",
        notional=1_500.0,
        gross_pnl=-180.0,
        tx_cost=12.0,
        slippage_cost=8.0,
        net_pnl=-200.0,
        event_id="ev2",
    )
    m_base = compute_portfolio_metrics(
        label="base", starting_capital=10_000.0, equity_curve=c2, trades=[t1, t2]
    )
    assert m_base["total_trades"] == 2
    assert m_base["profit_factor"] == 1.5
    assert m_base["expectancy_usd"] == 50.0

    delta = compute_integration_deltas(m_base, m_base)
    assert delta["incremental_net_profit_usd"] == 0.0

    inc_missing = evaluate_committee_increment([t1, t2], {})
    assert inc_missing["available"] is False

    inc_real = evaluate_committee_increment(
        [t1, t2], {"ev1": "APPROVE_FOR_MANUAL_REVIEW", "ev2": "REJECT"}
    )
    assert inc_real["available"] is True
    assert inc_real["poor_rejected_count"] == 1
    assert inc_real["expectancy_delta"] == 250.0


def test_consolidated_dashboard_apptest_loads_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    int_db = tmp_path / "int.sqlite3"
    v23_db = tmp_path / "v23.sqlite3"
    news_db = tmp_path / "news.sqlite3"
    IntegratedPaperCoordinator(
        integrated_db_path=int_db, v23_db_path=v23_db, news_db_path=news_db
    )
    monkeypatch.setenv("NEXUSTRADE_INTEGRATED_DB", str(int_db))
    monkeypatch.setenv("NEXUSTRADE_INTEGRATED_V23_DB", str(v23_db))
    monkeypatch.setenv("NEXUSTRADE_INTEGRATED_NEWS_DB", str(news_db))

    app_path = (
        Path(__file__).resolve().parents[3] / "src/nexustrade/web/integrated_paper_app.py"
    )
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Integrated paper evaluation" in t.value for t in at.title)
