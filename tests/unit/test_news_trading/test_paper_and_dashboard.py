"""Supervised paper-trading safety lineage, recovery, and dashboard AppTest."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nexustrade.news_trading.models import (
    AIEventAssessment,
    EventCategory,
    MarketType,
    NewsEventRecord,
    NewsPaperOrderStatus,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.store import NewsTradingStore

APP_PATH = str(
    Path(__file__).resolve().parents[3] / "src" / "nexustrade" / "web" / "news_trading_app.py"
)


def _sample_ev_and_ai() -> tuple[NewsEventRecord, AIEventAssessment]:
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
    ai = AIEventAssessment(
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
        explanation="Positive earnings surprise above 2% threshold.",
        tier_used="fast_rule",
        model_used="deterministic_rule_v1",
        created_at=t0,
    )
    return ev, ai


def test_supervised_paper_lineage_manual_approval_and_kill_switch(tmp_path: Path) -> None:
    db = tmp_path / "news_paper.sqlite3"
    store = NewsTradingStore(db)
    paper = NewsPaperTradingEngine(store)
    ev, ai = _sample_ev_and_ai()
    store.insert_event_if_new(ev)
    store.save_ai_assessment(ai)

    # Starts paused by default; safety invariants locked.
    assert paper.state.paused is True
    assert paper.state.paper_only is True
    assert paper.state.manual_approval_required is True
    assert paper.state.live_execution_enabled is False

    paper.resume(actor="tester", confirm=True)
    order = paper.propose_from_assessment(ev, ai, qty=5, reference_price=4000.0)
    assert order.status == NewsPaperOrderStatus.PENDING_APPROVAL
    assert order.event_id == ev.event_id
    assert order.assessment_id == ai.assessment_id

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

    # Complete event -> assessment -> order -> fill lineage preserved after restart!
    restarted = NewsTradingStore(db)
    audit = restarted.load_paper_audit()
    assert any(a.event_type == "proposal_created" and a.event_id == ev.event_id for a in audit)
    assert any(a.event_type == "order_manually_approved" for a in audit)
    assert any(a.event_type == "simulated_paper_fill" for a in audit)
    assert len(restarted.load_paper_positions()) == 1

    # Kill switch cancels pending order and blocks resume.
    p2 = paper.propose_from_assessment(ev, ai, qty=1, reference_price=4020.0)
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
    ev, ai = _sample_ev_and_ai()
    store.insert_event_if_new(ev)
    store.save_ai_assessment(ai)
    paper.resume(actor="test", confirm=True)
    paper.propose_from_assessment(ev, ai, qty=2, reference_price=4000.0)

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
