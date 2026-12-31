"""Supervised paper-trading safety lineage, recovery, and dashboard AppTest."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nexustrade.news_trading.models import (
    AIEventAssessment,
    CommitteeReviewRecord,
    EventCategory,
    EventTradeThesis,
    MarketContextSnapshot,
    MarketType,
    NewsEventRecord,
    NewsPaperOrderStatus,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.store import NewsTradingStore

pytestmark = pytest.mark.unit

APP_PATH = str(
    Path(__file__).resolve().parents[3] / "src" / "nexustrade" / "web" / "news_trading_app.py"
)


def _sample_ev_thesis_review() -> tuple[
    NewsEventRecord, EventTradeThesis, CommitteeReviewRecord, AIEventAssessment
]:
    t0 = datetime(2026, 4, 1, 14, 0, tzinfo=UTC)
    ev = NewsEventRecord(
        event_id="evt_demo_1",
        content_hash="ch_demo_1",
        dedup_group_id="dg_demo_1",
        title="TCS.NS quarterly earnings beat +9.2%",
        source_name="yahoo_earnings_dates",
        source_tier="exchange_earnings",
        license_note="test",
        published_at=t0,
        ingested_at=t0,
        timestamp_quality="exact_exchange_release",
        category=EventCategory.EARNINGS,
        primary_market=MarketType.INDIA_EQUITY,
        primary_symbol="TCS.NS",
        affected_symbols=["TCS.NS"],
        numeric_surprise_pct=9.2,
    )
    thesis = EventTradeThesis(
        thesis_id="th_demo_1",
        event_id=ev.event_id,
        symbol="TCS.NS",
        affected_instruments=["TCS.NS"],
        category=EventCategory.EARNINGS,
        event_facts=["Reported EPS above estimate"],
        causal_explanation="Strong margin expansion supporting forward earnings.",
        directional_assessment="bullish",
        direction_decision="long",
        confidence=0.74,
        uncertainty=0.26,
        entry_recommendation="ENTER_NOW",
        invalidation_conditions=["Close below 3800"],
        stop_loss_price=3800.0,
        take_profit_price=4350.0,
        supporting_evidence=["Historical analogues show positive drift"],
        market_context=MarketContextSnapshot(
            as_of=t0,
            symbol="TCS.NS",
            market=MarketType.INDIA_EQUITY,
            benchmark_symbol="^NSEI",
            data_granularity="intraday_15m",
            price=4000.0,
            pre_event_close=3900.0,
            gap_pct=1.8,
            intraday_change_pct=0.8,
            relative_volume_20d=1.6,
            confirmation_state="strong_confirmed_move",
        ),
        decision_timestamp=t0,
        evidence_snapshot_hash="snap1234",
        tier_used="deep_llm",
        model_used="openai/gpt-oss-120b",
        provider_used="openai",
    )
    review = CommitteeReviewRecord(
        review_id="crev_demo_1",
        event_id=ev.event_id,
        thesis_id=thesis.thesis_id,
        evidence_snapshot_hash=thesis.evidence_snapshot_hash,
        symbol="TCS.NS",
        verdict="BUY",
        recommendation="APPROVE_FOR_MANUAL_REVIEW",
        confidence=0.72,
        consensus_ratio=0.75,
        valid_agents=3,
        failed_agents=1,
        summary="Committee cleared thesis for manual review.",
        reviewed_at=t0,
    )
    legacy_ai = AIEventAssessment(
        assessment_id="ai_demo_1",
        event_id=ev.event_id,
        symbol="TCS.NS",
        category=EventCategory.EARNINGS,
        affected_assets=["TCS.NS"],
        novelty_score=0.7,
        surprise_score=0.46,
        likely_impact="bullish",
        impact_magnitude="medium",
        direction_decision="long",
        confidence=0.74,
        explanation="Legacy rule assessment (must NOT bypass thesis/committee gate).",
        tier_used="fast_rule",
        model_used="deterministic_rule_v1",
        created_at=t0,
    )
    return ev, thesis, review, legacy_ai


def test_supervised_paper_lineage_manual_approval_and_kill_switch(tmp_path: Path) -> None:
    db = tmp_path / "news_paper.sqlite3"
    store = NewsTradingStore(db)
    paper = NewsPaperTradingEngine(store)
    ev, thesis, review, legacy_ai = _sample_ev_thesis_review()
    store.insert_event_if_new(ev)
    store.save_event_thesis(thesis)
    store.save_committee_review(review)
    store.save_ai_assessment(legacy_ai)

    # Starts paused by default; safety invariants locked.
    assert paper.state.paused is True
    assert paper.state.paper_only is True
    assert paper.state.manual_approval_required is True
    assert paper.state.live_execution_enabled is False

    # Legacy assessment-only bypass MUST be blocked unconditionally!
    with pytest.raises(PermissionError, match="legacy AIEventAssessment are disabled"):
        paper.propose_from_assessment(ev, legacy_ai, qty=5, reference_price=4000.0)

    paper.resume(actor="tester", confirm=True)
    order = paper.propose_from_thesis_and_review(
        ev, thesis, review, qty=3, reference_price=4000.0, now_utc=ev.published_at
    )
    assert order.status == NewsPaperOrderStatus.PENDING_APPROVAL
    assert order.event_id == ev.event_id
    assert order.thesis_id == thesis.thesis_id
    assert order.committee_review_id == review.review_id
    assert order.stop_loss == 3800.0
    assert order.take_profit == 4350.0

    # Cannot fill before explicit manual approval!
    with pytest.raises(PermissionError, match="manual approval"):
        paper.fill_approved_order(order.order_id, market_price=4020.0)

    paper.approve_order(order.order_id, approved_by="reviewer")
    filled = paper.fill_approved_order(
        order.order_id,
        market_price=4020.0,
        fill_time=ev.published_at + timedelta(hours=10),
    )
    assert filled.status == NewsPaperOrderStatus.FILLED
    assert filled.tx_cost > 0
    assert paper.reconcile_account()["ok"] is True

    # Complete event -> thesis -> committee -> order -> fill lineage preserved after restart!
    restarted = NewsTradingStore(db)
    audit = restarted.load_paper_audit()
    assert any(
        a.event_type == "thesis_proposal_created" and a.event_id == ev.event_id for a in audit
    )
    assert any(a.event_type == "order_manually_approved" for a in audit)
    assert any(a.event_type == "simulated_paper_fill" for a in audit)
    assert len(restarted.load_paper_positions()) == 1

    # Second distinct event + thesis cancelled cleanly by kill switch.
    ev2 = ev.model_copy(update={"event_id": "evt_demo_2", "content_hash": "ch_demo_2"})
    th2 = thesis.model_copy(update={"thesis_id": "th_demo_2", "event_id": "evt_demo_2"})
    rev2 = review.model_copy(
        update={"review_id": "crev_demo_2", "thesis_id": "th_demo_2", "event_id": "evt_demo_2"}
    )
    store.insert_event_if_new(ev2)
    store.save_event_thesis(th2)
    store.save_committee_review(rev2)
    p2 = paper.propose_from_thesis_and_review(
        ev2, th2, rev2, qty=1, reference_price=4020.0, now_utc=ev2.published_at
    )
    paper.activate_kill_switch("Manual test", actor="reviewer")
    assert next(o for o in restarted.load_paper_orders() if o.order_id == p2.order_id).status == (
        NewsPaperOrderStatus.CANCELLED
    )
    with pytest.raises(PermissionError, match="kill switch"):
        paper.resume(actor="reviewer", confirm=True)


def test_news_dashboard_apptest_all_views(tmp_path: Path, monkeypatch: object) -> None:
    db = tmp_path / "dash.sqlite3"
    store = NewsTradingStore(db)
    paper = NewsPaperTradingEngine(store)
    ev, thesis, review, legacy_ai = _sample_ev_thesis_review()
    store.insert_event_if_new(ev)
    store.save_event_thesis(thesis)
    store.save_committee_review(review)
    store.save_ai_assessment(legacy_ai)
    paper.resume(actor="test", confirm=True)
    paper.propose_from_thesis_and_review(
        ev, thesis, review, qty=2, reference_price=4000.0, now_utc=ev.published_at
    )

    monkeypatch.setenv("NEXUSTRADE_NEWS_DB", str(db))  # type: ignore[attr-defined]
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    for view in [
        "Event analysis",
        "AI intelligence",
        "Backtest & OOS",
        "Paper trading & approvals",
        "Data health & controls",
        "News feed & events",
    ]:
        at.segmented_control[0].set_value(view).run()
        assert not at.exception, f"Error on view {view!r}: {at.exception}"
