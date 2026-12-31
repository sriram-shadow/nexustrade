"""Tests for event reaction analysis, causal analogues, and selective AI intelligence."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.analyzer import (
    EventReactionAnalyzer,
    classify_reaction,
    find_historical_analogues,
)
from nexustrade.news_trading.models import EventCategory, MarketType, NewsEventRecord
from nexustrade.news_trading.store import NewsTradingStore

pytestmark = pytest.mark.unit


def _bars(sym: str, n: int = 50, spike_idx: int = 30, mode: str = "cont") -> list[OHLCV]:
    base = datetime(2026, 1, 1, 21, 0, tzinfo=UTC)
    out: list[OHLCV] = []
    px = 100.0
    for i in range(n):
        if i == spike_idx:
            o = px * 1.015
            c = px * 1.02
        elif i > spike_idx and i <= spike_idx + 5:
            o = px
            c = px * (1.006 if mode == "cont" else 0.992)
        else:
            o = px
            c = px * 1.001
        px = c
        out.append(
            OHLCV(
                symbol=sym,
                timestamp=base + timedelta(days=i),
                open=o,
                high=max(o, c) * 1.005,
                low=min(o, c) * 0.995,
                close=c,
                volume=1000.0 if i != spike_idx else 3500.0,
                timeframe="1d",
                source="synthetic",
            )
        )
    return out


def _ev(
    eid: str, dt: datetime, surp: float | None = 5.0, cat: EventCategory = EventCategory.EARNINGS
) -> NewsEventRecord:
    return NewsEventRecord(
        event_id=eid,
        content_hash=f"h_{eid}",
        dedup_group_id=f"g_{eid}",
        title=f"Event {eid}",
        source_name="test",
        source_tier="fixture",
        license_note="test",
        published_at=dt,
        ingested_at=dt,
        timestamp_quality="exact_exchange_release",
        category=cat,
        primary_market=MarketType.US_EQUITY,
        primary_symbol="AAPL",
        affected_symbols=["AAPL"],
        numeric_surprise_pct=surp,
    )


def test_reaction_classification_and_vol_ratio() -> None:
    assert classify_reaction(0.5, 1.5, 4.0) == "continuation"
    assert classify_reaction(0.5, 1.5, -1.0) == "reversal"
    assert classify_reaction(5.0, 0.2, -0.3) == "already_priced_in"
    assert classify_reaction(0.2, 0.1, 0.4) == "muted"

    bars = _bars("AAPL", mode="cont")
    analyzer = EventReactionAnalyzer({"AAPL": bars, "SPY": _bars("SPY", spike_idx=999)})
    rxn = analyzer.analyze_event(_ev("e1", bars[30].timestamp - timedelta(hours=4)))
    assert rxn is not None
    assert rxn.reaction_type == "continuation"
    assert rxn.volume_ratio_20d is not None and rxn.volume_ratio_20d > 2.5
    assert rxn.abnormal_ret_5d_pct is not None
    assert "not proven causation" in rxn.correlation_note


def test_analogues_strictly_exclude_future_events() -> None:
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    past = _ev("past", t0 - timedelta(days=90))
    target = _ev("tgt", t0)
    future = _ev("fut", t0 + timedelta(days=90))
    anas = find_historical_analogues(target, [past, target, future])
    ids = [a.event_id for a in anas]
    assert "past" in ids
    assert "fut" not in ids
    assert "tgt" not in ids


def test_selective_ai_routing_audit_and_failure_abstention(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "ai.sqlite3")
    t0 = datetime(2026, 2, 1, tzinfo=UTC)
    high_ev = _ev("hi", t0, surp=12.0)
    mod_ev = _ev("mod", t0, surp=4.0)
    weak_ev = _ev("wk", t0, surp=0.4)
    cb_ev = _ev("cb", t0, surp=None, cat=EventCategory.CENTRAL_BANK)

    def ok_caller(model: str, prompt: str, snap: dict[str, object]) -> tuple[str, float]:
        assert "Analyze this market event strictly" in prompt
        return (
            json.dumps(
                {
                    "event_facts": ["EPS beat"],
                    "causal_explanation": f"Assessed by {model}",
                    "directional_assessment": "bullish",
                    "direction_decision": "long",
                    "entry_recommendation": "WAIT_FOR_CONFIRMATION",
                    "confidence": 0.78,
                    "supporting_evidence": ["Prior analogues confirm beat"],
                    "invalidation_conditions": ["Break below pre-event close"],
                    "abstain_reason": None,
                }
            ),
            42.5,
        )

    eng = AINewsIntelligenceEngine(store=store, enable_llm=True, llm_caller=ok_caller)
    assert eng.select_tier(high_ev) == "deep_llm"
    assert eng.select_tier(cb_ev) == "deep_llm"
    assert eng.select_tier(mod_ev) == "fast_llm"
    assert eng.select_tier(weak_ev) == "tier0_triage"

    res_hi = eng.assess_event(high_ev, [high_ev])
    assert res_hi.tier_used == "deep_llm"
    assert res_hi.direction_decision == "long"
    assert len(store.load_ai_audit()) == 1

    # Malformed LLM response / timeout -> MUST fail closed to abstain and audit the error!
    def bad_caller(model: str, prompt: str, snap: dict[str, object]) -> tuple[str, float]:
        return "not valid json {{{", 12.0

    eng_bad = AINewsIntelligenceEngine(store=store, enable_llm=True, llm_caller=bad_caller)
    res_bad = eng_bad.assess_event(high_ev, [high_ev])
    assert res_bad.direction_decision == "abstain"
    assert res_bad.tier_used == "abstained"
    assert res_bad.error is not None
    assert len(store.load_ai_audit()) == 2
    assert store.load_ai_audit()[0].parsed_ok is False
