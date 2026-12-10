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
    assert [point.price for point in snapshot.swing_lows[-2:]] == [8, 9]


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


@pytest.mark.parametrize(
    ("side", "direction", "stop", "exit_bar", "expected_raw_exit", "expected_gross", "expected_fees"),
    [
        ("long", "bullish", 95.0, (98.0, 100.0, 94.0, 97.0), 95.0, -500.0, 19.5),
        ("short", "bearish", 105.0, (101.0, 106.0, 100.0, 102.0), 105.0, -500.0, 20.5),
        ("long", "bullish", 95.0, (94.0, 96.0, 93.0, 95.0), 94.0, -600.0, 19.4),
        ("short", "bearish", 105.0, (106.0, 107.0, 104.0, 105.0), 106.0, -600.0, 20.6),
    ],
)
def test_simulator_records_next_open_entry_stop_fill_and_fee_ledger(
    monkeypatch, side, direction, stop, exit_bar, expected_raw_exit,
    expected_gross, expected_fees
):
    import nexustrade.backtest.gold_market_structure as strategy

    base = make_bars(
        [101, 101, 101, 101],
        [99, 99, 99, 99],
        closes=[100, 100, 100, 100],
    )
    base[2] = OHLCV(
        timestamp=base[2].timestamp, open=100, high=101, low=99, close=100,
        volume=0, symbol="XAUUSD=X", timeframe="15m", source="deriv",
    )
    base[3] = OHLCV(
        timestamp=base[3].timestamp, open=exit_bar[0], high=exit_bar[1],
        low=exit_bar[2], close=exit_bar[3], volume=0, symbol="XAUUSD=X",
        timeframe="15m", source="deriv",
    )

    def fake_structure(history, **kwargs):
        if len(history) == 2:
            return strategy.StructureSnapshot(
                direction, (), (), side, stop
            )
        return strategy.StructureSnapshot("neutral", (), (), None, None)

    monkeypatch.setattr(strategy, "analyze_market_structure", fake_structure)
    result = strategy.run_market_structure_backtest(
        base, commission_pct=0.001, spread_pct=0, slippage_pct=0,
        quantity_step=0.001, minimum_quantity=0.001,
    )

    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.side == side
    assert trade.signal_timestamp == base[1].timestamp
    assert trade.entry_timestamp == base[2].timestamp
    assert trade.exit_timestamp == base[3].timestamp
    assert trade.entry_index == 2  # signal is known only after bar 1 closes
    assert trade.raw_entry_price == 100
    assert trade.raw_exit_price == expected_raw_exit
    assert trade.exit_reason == "swing_stop"
    assert trade.quantity == pytest.approx(100)
    assert trade.gross_pnl == pytest.approx(expected_gross)
    assert trade.entry_fee + trade.exit_fee == pytest.approx(expected_fees)
    assert trade.pnl == pytest.approx(expected_gross - expected_fees)
    assert trade.r_multiple == pytest.approx(trade.pnl / trade.risk_cash)


def test_simulator_closes_open_position_at_final_close_and_updates_drawdown(monkeypatch):
    import nexustrade.backtest.gold_market_structure as strategy

    bars = make_bars(
        [101, 101, 101, 102],
        [99, 99, 99, 99],
        closes=[100, 100, 101, 100],
    )

    def fake_structure(history, **kwargs):
        if len(history) == 2:
            return strategy.StructureSnapshot("bullish", (), (), "long", 95.0)
        return strategy.StructureSnapshot("neutral", (), (), None, None)

    monkeypatch.setattr(strategy, "analyze_market_structure", fake_structure)
    result = strategy.run_market_structure_backtest(
        bars, commission_pct=0, spread_pct=0, slippage_pct=0,
    )

    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "end_of_data"
    assert result.trades[0].exit_timestamp == bars[-1].timestamp
    assert result.trades[0].raw_exit_price == bars[-1].close
    assert result.max_drawdown > 0


def test_opposite_confirmed_structure_exits_at_next_bar_open(monkeypatch):
    import nexustrade.backtest.gold_market_structure as strategy

    bars = make_bars(
        [101, 101, 102, 103],
        [99, 99, 100, 101],
        closes=[100, 100, 101, 102],
    )
    bars[3] = OHLCV(
        timestamp=bars[3].timestamp, open=102, high=104, low=101, close=103,
        volume=0, symbol="XAUUSD=X", timeframe="15m", source="deriv",
    )

    def fake_structure(history, **kwargs):
        if len(history) == 2:
            return strategy.StructureSnapshot("bullish", (), (), "long", 95.0)
        if len(history) == 3:
            return strategy.StructureSnapshot("bearish", (), (), None, 105.0)
        return strategy.StructureSnapshot("neutral", (), (), None, None)

    monkeypatch.setattr(strategy, "analyze_market_structure", fake_structure)
    result = strategy.run_market_structure_backtest(
        bars, commission_pct=0, spread_pct=0, slippage_pct=0,
    )

    assert result.trade_count == 1
    assert result.trades[0].exit_reason == "opposite_structure"
    assert result.trades[0].raw_exit_price == bars[3].open
