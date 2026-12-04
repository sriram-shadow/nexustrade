from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.backtest.comparison import (
    compare_market_strategy_to_buy_and_hold,
)
from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.models import OHLCV

pytestmark = pytest.mark.unit


def bars(count=8):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        OHLCV(
            timestamp=start + timedelta(hours=i),
            open=100 + i,
            high=103 + i,
            low=99 + i,
            close=101 + i,
            volume=1000,
            symbol="TEST",
            timeframe="1h",
            source="fixture",
        )
        for i in range(count)
    ]


def profile():
    return MarketCostProfile(
        market="us_equity",
        commission_pct=0.001,
        spread_pct=0.002,
        slippage_pct=0.001,
        quantity_step=1.0,
        minimum_quantity=1.0,
    )


def test_identical_buy_and_hold_rules_produce_zero_excess_return():
    result = compare_market_strategy_to_buy_and_hold(
        bars(),
        lambda history, has_position: "buy" if not has_position else None,
        profile(),
        initial_capital=10_000,
    )

    assert result.benchmark_name == "buy_and_hold"
    assert result.excess_return == pytest.approx(0.0)
    assert result.outperformed is False
    assert result.strategy.total_return == pytest.approx(result.benchmark.total_return)


def test_early_exit_is_compared_with_same_cost_matched_benchmark():
    def early_exit(history, has_position):
        if not has_position and len(history) == 1:
            return "buy"
        if has_position and len(history) == 3:
            return "sell"
        return None

    result = compare_market_strategy_to_buy_and_hold(
        bars(),
        early_exit,
        profile(),
        initial_capital=10_000,
    )

    assert result.benchmark.total_return > result.strategy.total_return
    assert result.excess_return < 0
    assert result.outperformed is False


def test_comparison_preserves_market_profile_metadata_on_both_results():
    result = compare_market_strategy_to_buy_and_hold(
        bars(),
        lambda history, has_position: None,
        profile(),
        initial_capital=10_000,
    )

    for item in (result.strategy, result.benchmark):
        assert item.market == "us_equity"
        assert item.quantity_step == 1.0
        assert item.initial_capital == 10_000
