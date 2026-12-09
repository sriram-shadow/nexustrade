from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.backtest.gold_market_structure import (
    analyze_market_structure,
    run_market_structure_backtest,
)
from nexustrade.core.models import OHLCV


pytestmark = pytest.mark.unit


def make_bars(highs, lows, closes=None):
    start = datetime(2026, 11, 1, tzinfo=UTC)
    rows = []
    for index, (high, low) in enumerate(zip(highs, lows)):
        close = closes[index] if closes else (high + low) / 2
        open_price = close
        rows.append(OHLCV(
            timestamp=start + timedelta(minutes=15 * index),
            open=open_price,
            high=max(high, open_price),
            low=min(low, open_price),
            close=close,
            volume=0.0,
            symbol="XAUUSD=X",
            timeframe="15m",
            source="deriv",
            metadata={"quote_type": "single_price", "volume_available": False},
        ))
    return rows


def test_market_structure_detects_higher_highs_and_higher_lows():
    highs = [10, 12, 10, 13, 11, 14, 12, 15, 14]
    lows = [8, 9, 7, 10, 8, 11, 9, 12, 11]
    bars = make_bars(highs, lows)
    snapshot = analyze_market_structure(bars, pivot_left=1, pivot_right=1)
    assert snapshot.direction == "bullish"
    assert [point.price for point in snapshot.swing_highs[-2:]] == [14, 15]
    assert [point.price for point in snapshot.swing_lows[-2:]] == [9, 12]


def test_market_structure_detects_lower_highs_and_lower_lows():
    highs = [21, 22, 20, 21, 19, 20, 18, 19, 18]
    lows = [18, 19, 17, 18, 16, 17, 15, 16, 15]
    bars = make_bars(highs, lows)
    snapshot = analyze_market_structure(bars, pivot_left=1, pivot_right=1)
    assert snapshot.direction == "bearish"
    assert [point.price for point in snapshot.swing_highs[-2:]] == [20, 19]
    assert [point.price for point in snapshot.swing_lows[-2:]] == [16, 15]



def test_bullish_structure_requires_a_fresh_close_break_for_long_entry():
    highs = [10, 12, 10, 13, 11, 14, 12, 15, 14, 16]
    lows = [8, 9, 7, 10, 8, 11, 9, 12, 11, 13]
    closes = [9, 11, 9, 12, 10, 13, 11, 14, 13, 15.5]
    snapshot = analyze_market_structure(
        make_bars(highs, lows, closes), pivot_left=1, pivot_right=1
    )
    assert snapshot.direction == "bullish"
    assert snapshot.breakout == "long"
    assert snapshot.invalidation_price == 11


def test_bearish_structure_requires_a_fresh_close_break_for_short_entry():
    highs = [21, 22, 20, 21, 19, 20, 18, 19, 18, 20]
    lows = [18, 19, 17, 18, 16, 17, 15, 16, 15, 14]
    closes = [20, 21, 19, 20, 18, 19, 17, 18, 17, 14.5]
    snapshot = analyze_market_structure(
        make_bars(highs, lows, closes), pivot_left=1, pivot_right=1
    )
    assert snapshot.direction == "bearish"
    assert snapshot.breakout == "short"
    assert snapshot.invalidation_price == 19


def test_pivots_are_not_confirmed_until_right_side_bars_exist():
    highs = [10, 12, 10, 13]
    lows = [8, 9, 7, 10]
    bars = make_bars(highs, lows)
    snapshot = analyze_market_structure(bars, pivot_left=1, pivot_right=1)
    assert all(point.index < len(bars) - 1 for point in snapshot.swing_highs)
    assert all(point.index < len(bars) - 1 for point in snapshot.swing_lows)


@pytest.mark.parametrize("bad_parameters", [
    {"risk_per_trade": 0.03},
    {"spread_pct": 1.0},
    {"quantity_step": 0.0},
])
def test_backtest_rejects_unsafe_or_invalid_parameters(bad_parameters):
    bars = make_bars([10, 12, 10, 13, 11], [8, 9, 7, 10, 8])
    with pytest.raises(ValueError):
        run_market_structure_backtest(bars, **bad_parameters)


def test_backtest_rejects_non_gold_or_non_15m_bars():
    bars = make_bars([10, 12, 10], [8, 9, 7])
    bars[0] = OHLCV(
        timestamp=bars[0].timestamp, open=9, high=10, low=8, close=9,
        volume=0, symbol="EURUSD=X", timeframe="15m", source="deriv",
    )
    with pytest.raises(ValueError, match="XAUUSD"):
        run_market_structure_backtest(bars)
