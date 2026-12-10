from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.research.xauusd import (
    AgentDecision,
    XAUUSDMarketStateEngine,
    build_agent_context,
    candidate_key,
    detect_breakout_retest,
    detect_sweep_reclaim,
    detect_trend_pullback,
    review_opportunity,
    validate_agent_decision,
)
from nexustrade.research.xauusd.models import (
    DataQuality, MarketLevels, MarketState, Swing, TimeframeState,
)


pytestmark = pytest.mark.unit


def bars_for_sweep() -> list[OHLCV]:
    start = datetime(2026, 10, 1, tzinfo=UTC)
    rows = []
    for index in range(120):
        center = 2600 + index * 0.03
        rows.append(OHLCV(
            timestamp=start + timedelta(minutes=15 * index),
            open=center - 0.2, high=center + 0.8, low=center - 0.8,
            close=center + 0.2, volume=0, symbol="XAUUSD=X",
            timeframe="15m", source="deriv",
            metadata={"quote_type": "single_price", "volume_available": False},
        ))
    last = rows[-1]
    rows[-1] = OHLCV(
        timestamp=last.timestamp, open=100.2, high=102,
        low=99, close=101, volume=0, symbol="XAUUSD=X",
        timeframe="15m", source="deriv",
        metadata={"quote_type": "single_price", "volume_available": False},
    )
    return rows


def test_previous_day_low_sweep_reclaim_emits_long_candidate_not_order():
    bars = bars_for_sweep()
    state = XAUUSDMarketStateEngine().analyze(bars)
    state = replace(state, levels=MarketLevels(
        previous_day_high=108, previous_day_low=100, session="london",
    ))
    candidate = detect_sweep_reclaim(bars, state)
    assert candidate is not None
    assert candidate.side == "long"
    assert candidate.setup == "previous_day_low_sweep_reclaim"
    assert candidate.reference_price == 101
    assert candidate.timestamp == bars[-1].timestamp + timedelta(minutes=15)
    assert candidate.invalidation_price == 99
    assert candidate.reward_risk == pytest.approx(3.5)
    assert candidate.to_agent_payload()["score_warning"].startswith("Confluence score")


def test_sweep_reclaim_does_not_buy_against_bearish_one_hour_state():
    from nexustrade.research.xauusd.models import TimeframeState

    bars = bars_for_sweep()
    state = XAUUSDMarketStateEngine().analyze(bars)
    bearish = TimeframeState(
        timeframe="1h", direction="bearish", structure="lower_highs_lower_lows",
        last_close=100, ema_fast=101, ema_slow=102, atr=1,
    )
    state = replace(state, timeframes={**state.timeframes, "1h": bearish},
                    levels=MarketLevels(previous_day_high=108, previous_day_low=100))
    assert detect_sweep_reclaim(bars, state) is None



def _state_for_setup(timestamp: datetime, *, direction: str = "bullish") -> MarketState:
    swing_low = Swing(5, timestamp - timedelta(hours=5), 95.0, "low")
    swing_high = Swing(8, timestamp - timedelta(hours=2), 100.0, "high")
    timeframes = {
        "15m": TimeframeState(
            "15m", "neutral", "mixed_structure", 100.0, 100.0, 99.0, 1.0,
            latest_swing_high=swing_high, latest_swing_low=swing_low,
            confirmed_swing_highs=(swing_high,), confirmed_swing_lows=(swing_low,),
        ),
        "1h": TimeframeState("1h", direction, "higher_highs_higher_lows", 100, 101, 99, 2),
        "4h": TimeframeState("4h", direction, "higher_highs_higher_lows", 100, 101, 99, 4),
    }
    quality = DataQuality(True, "XAUUSD=X", "15m", 100, 0, False, 0, 0, None, False, "single_price")
    return MarketState(
        "XAUUSD=X", timestamp, 100.0, direction, "trending", 1.0,
        "normal", "bullish", timeframes, MarketLevels(), quality, "test snapshot",
    )


def test_trend_pullback_requires_aligned_higher_timeframes_and_reclaim():
    start = datetime(2026, 10, 3, tzinfo=UTC)
    bars = []
    closes = [100.0] * 23 + [99.8, 101.0]
    for index, close in enumerate(closes):
        bars.append(OHLCV(
            timestamp=start + timedelta(minutes=15 * index),
            open=close - 0.1, high=close + 0.5, low=close - 1.0,
            close=close, volume=0, symbol="XAUUSD=X",
            timeframe="15m", source="deriv",
        ))
    candidate = detect_trend_pullback(bars, _state_for_setup(bars[-1].timestamp))
    assert candidate is not None
    assert candidate.side == "long"
    assert candidate.setup == "trend_pullback_ema20"


def test_breakout_retest_requires_break_then_retest_then_continuation():
    start = datetime(2026, 10, 4, tzinfo=UTC)
    values = [
        (98.0, 99.0, 97.5),  # older context candle; detector uses the latest four
        (99.0, 100.0, 98.0),
        (101.0, 102.0, 100.5),  # breakout close
        (100.2, 101.0, 99.8),  # retest and hold
        (101.5, 102.0, 100.1),  # continuation
    ]
    bars = [
        OHLCV(
            timestamp=start + timedelta(minutes=15 * index),
            open=close - 0.1, high=high, low=low, close=close,
            volume=0, symbol="XAUUSD=X", timeframe="15m", source="deriv",
        )
        for index, (close, high, low) in enumerate(values)
    ]
    candidate = detect_breakout_retest(bars, _state_for_setup(bars[-1].timestamp))
    assert candidate is not None
    assert candidate.side == "long"
    assert candidate.setup == "breakout_retest"



def test_ai_handoff_is_json_ready_and_only_accepts_risk_approved_candidates():
    import json

    bars = bars_for_sweep()
    state = XAUUSDMarketStateEngine().analyze(bars)
    state = replace(state, levels=MarketLevels(
        previous_day_high=108, previous_day_low=100, session="london",
    ))
    candidate = detect_sweep_reclaim(bars, state)
    assert candidate is not None
    review = review_opportunity(candidate, equity=100_000)
    assert review.approved_for_consideration
    packet = build_agent_context(state, (candidate,), (review,))
    assert json.dumps(packet)
    decision = AgentDecision(
        action="long", confidence=0.72, rationale="Aligned reclaim setup",
        candidate_key=candidate_key(candidate),
    )
    accepted = validate_agent_decision(decision, (candidate,), (review,))
    assert accepted.accepted
    assert accepted.opportunity == candidate


def test_ai_cannot_invent_candidate_or_override_risk_rejection():
    bars = bars_for_sweep()
    state = XAUUSDMarketStateEngine().analyze(bars)
    state = replace(state, levels=MarketLevels(
        previous_day_high=108, previous_day_low=100,
    ))
    candidate = detect_sweep_reclaim(bars, state)
    assert candidate is not None
    review = review_opportunity(candidate, equity=100_000)
    invented = AgentDecision("long", 0.8, "Invented", "not-a-real-candidate")
    assert not validate_agent_decision(invented, (candidate,), (review,)).accepted
    rejected_review = replace(review, approved_for_consideration=False,
                              reasons=("Risk veto",))
    selected = AgentDecision(
        "long", 0.8, "I still want it", candidate_key(candidate),
    )
    validation = validate_agent_decision(selected, (candidate,), (rejected_review,))
    assert not validation.accepted
    assert validation.action == "no_trade"


def test_ai_no_trade_is_a_valid_decision():
    decision = AgentDecision("no_trade", 0.9, "No clean setup")
    result = validate_agent_decision(decision, (), ())
    assert result.accepted
    assert result.action == "no_trade"
