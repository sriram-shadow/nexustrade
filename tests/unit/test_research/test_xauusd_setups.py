from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.research.xauusd import XAUUSDMarketStateEngine, detect_sweep_reclaim
from nexustrade.research.xauusd.models import MarketLevels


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
        timestamp=last.timestamp, open=last.close, high=last.close + 1,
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
