"""Phase 1 integrity regression tests: leakage, DST/IST sessions, EPS quality."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.analyzer import EventReactionAnalyzer, classify_market_session
from nexustrade.news_trading.ingestion import assess_eps_surprise_quality
from nexustrade.news_trading.models import EventCategory, MarketType, NewsEventRecord
from nexustrade.news_trading.store import NewsTradingStore

pytestmark = pytest.mark.unit


def _bars(sym: str, n: int = 30, start: datetime | None = None) -> list[OHLCV]:
    base = start or datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    out: list[OHLCV] = []
    px = 100.0
    for i in range(n):
        # Sharp jump strictly AFTER bar 15 to verify pre-event cross-market context excludes it!
        mult = 1.15 if i == 16 else 1.002
        o = px
        c = px * mult
        px = c
        out.append(
            OHLCV(
                symbol=sym,
                timestamp=base + timedelta(days=i),
                open=o,
                high=max(o, c) * 1.005,
                low=min(o, c) * 0.995,
                close=c,
                volume=10_000.0,
                timeframe="1d",
                source="synthetic",
            )
        )
    return out


def _mk_event(dt: datetime, market: MarketType, sym: str) -> NewsEventRecord:
    return NewsEventRecord(
        event_id="evt_p1",
        content_hash="ch_p1",
        dedup_group_id="dg_p1",
        title=f"{sym} earnings beat +12%",
        source_name="yahoo_earnings_dates",
        source_tier="exchange_earnings",
        license_note="test",
        published_at=dt,
        ingested_at=dt,
        timestamp_quality="exact_exchange_release",
        category=EventCategory.EARNINGS,
        primary_market=market,
        primary_symbol=sym,
        affected_symbols=[sym],
        eps_estimate=2.0,
        eps_reported=2.24,
        numeric_surprise_pct=12.0,
    )


def test_exchange_aware_session_alignment_nse_and_us_dst() -> None:
    # NSE (IST = UTC+5:30): open 09:15 (03:45 UTC), close 15:30 (10:00 UTC)
    assert classify_market_session(
        datetime(2026, 7, 15, 3, 30, tzinfo=UTC), MarketType.INDIA_EQUITY
    ) == ("pre_market", date(2026, 7, 15), False)
    assert classify_market_session(
        datetime(2026, 7, 15, 9, 59, tzinfo=UTC), MarketType.INDIA_EQUITY
    ) == ("regular_session", date(2026, 7, 15), False)
    assert classify_market_session(
        datetime(2026, 7, 15, 10, 0, tzinfo=UTC), MarketType.INDIA_EQUITY
    ) == ("after_market", date(2026, 7, 15), True)
    assert classify_market_session(
        datetime(2026, 7, 15, 12, 0, tzinfo=UTC), MarketType.INDIA_EQUITY
    ) == ("after_market", date(2026, 7, 15), True)

    # US winter (EST = UTC-5): close 16:00 EST = 21:00 UTC
    assert classify_market_session(
        datetime(2026, 1, 15, 14, 0, tzinfo=UTC), MarketType.US_EQUITY
    ) == ("pre_market", date(2026, 1, 15), False)
    assert classify_market_session(
        datetime(2026, 1, 15, 20, 59, tzinfo=UTC), MarketType.US_EQUITY
    ) == ("regular_session", date(2026, 1, 15), False)
    assert classify_market_session(
        datetime(2026, 1, 15, 21, 0, tzinfo=UTC), MarketType.US_EQUITY
    ) == ("after_market", date(2026, 1, 15), True)

    # US summer DST (EDT = UTC-4): close 16:00 EDT = 20:00 UTC
    assert classify_market_session(
        datetime(2026, 7, 15, 19, 59, tzinfo=UTC), MarketType.US_EQUITY
    ) == ("regular_session", date(2026, 7, 15), False)
    assert classify_market_session(
        datetime(2026, 7, 15, 20, 0, tzinfo=UTC), MarketType.US_EQUITY
    ) == ("after_market", date(2026, 7, 15), True)
    assert classify_market_session(
        datetime(2026, 7, 15, 20, 30, tzinfo=UTC), MarketType.US_EQUITY
    ) == ("after_market", date(2026, 7, 15), True)

    # Naive UTC timestamp handled safely.
    assert classify_market_session(datetime(2026, 7, 15, 10, 0), MarketType.INDIA_EQUITY) == (
        "after_market",
        date(2026, 7, 15),
        True,
    )


def test_cross_market_pre_moves_exclude_post_event_spike() -> None:
    aapl_bars = _bars("AAPL")
    spy_bars = _bars("SPY")
    # Event occurs at 2026-07-16 15:00 UTC = 11:00 EDT (regular session bar idx=15, BEFORE idx=16).
    ev = _mk_event(datetime(2026, 7, 16, 15, 0, tzinfo=UTC), MarketType.US_EQUITY, "AAPL")
    rxn = EventReactionAnalyzer({"AAPL": aapl_bars, "SPY": spy_bars}).analyze_event(ev)
    assert rxn is not None
    assert rxn.session_phase == "regular_session"
    # Pre-event SPY 5d move ends at idx=14 -> must be small (~+1.0%), NOT including +15% at idx=16!
    assert rxn.cross_market_pre_moves_5d["SPY"] < 2.0
    # Post-event SPY 5d move includes idx=16 -> much larger (>15%)!
    assert rxn.cross_market_moves_5d["SPY"] > 15.0


def test_ai_rejects_future_keys_and_logs_only_pre_event_context(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "ai_p1.sqlite3")
    ev = _mk_event(datetime(2026, 7, 16, 12, 0, tzinfo=UTC), MarketType.US_EQUITY, "AAPL")

    def stub_caller(model: str, prompt: str, snap: dict[str, object]) -> tuple[str, float]:
        assert "POINT-IN-TIME MARKET CONTEXT" in prompt
        assert "cross_market_moves_5d" not in prompt
        assert "analogue_outcomes_count" in snap
        return (
            json.dumps(
                {
                    "event_facts": ["EPS beat reported"],
                    "causal_explanation": "Causal pre-event context only.",
                    "directional_assessment": "bullish",
                    "direction_decision": "long",
                    "entry_recommendation": "WAIT_FOR_CONFIRMATION",
                    "confidence": 0.72,
                    "supporting_evidence": ["Positive EPS surprise with causal context"],
                    "invalidation_conditions": ["Break below pre-event close"],
                    "abstain_reason": None,
                }
            ),
            20.0,
        )

    eng = AINewsIntelligenceEngine(store=store, enable_llm=True, llm_caller=stub_caller)
    with pytest.raises(ValueError, match="Forbidden future-derived key"):
        eng.assess_event(ev, [ev], cross_market_context={"SPY_post_5d": 12.0})

    res = eng.assess_event(ev, [ev], cross_market_context={"SPY": 1.0}, pre_event_drift_5d=0.8)
    assert res.valid_for_evaluation is True
    assert res.direction_decision == "long"
    assert store.load_ai_audit()[0].valid_for_evaluation is True


def test_eps_surprise_quality_flags_preserve_legitimate_extremes() -> None:
    # Zero estimate -> undefined %, flagged unreliable
    s, q, rel, _ = assess_eps_surprise_quality(0.0, 0.25, None)
    assert s is None and q == "zero_estimate" and rel is False

    # Near-zero estimate -> retained, flagged unreliable
    s, q, rel, _ = assess_eps_surprise_quality(0.02, 0.12, 500.0)
    assert s == 500.0 and q == "near_zero_estimate" and rel is False

    # Negative estimate -> retained, flagged unreliable
    s, q, rel, _ = assess_eps_surprise_quality(-0.50, -0.25, None)
    assert s == pytest.approx(50.0) and q == "negative_estimate" and rel is False

    # Missing estimate -> flagged unreliable
    s, q, rel, _ = assess_eps_surprise_quality(None, 1.50, None)
    assert s is None and q == "missing_estimate" and rel is False

    # Extreme legitimate surprise (>100%) -> RETAINED AND reliable=True, just flagged!
    s, q, rel, _ = assess_eps_surprise_quality(1.82, 5.75, 215.14)
    assert s == 215.14 and q == "extreme_pct_flagged" and rel is True

    # Normal valid surprise
    s, q, rel, _ = assess_eps_surprise_quality(2.00, 2.20, 10.0)
    assert s == 10.0 and q == "valid" and rel is True
