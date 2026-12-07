from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.backtest.research import (
    chronological_split,
    run_next_open_backtest,
    run_walk_forward,
    walk_forward_windows,
)
from nexustrade.core.models import OHLCV

pytestmark = pytest.mark.unit


def bars(count=12):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        OHLCV(
            timestamp=start + timedelta(hours=i),
            open=100 + i, high=102 + i, low=99 + i, close=101 + i,
            volume=1000, symbol="TEST", timeframe="1h", source="fixture",
        )
        for i in range(count)
    ]


def test_chronological_split_preserves_order_and_disjoint_ranges():
    split = chronological_split(bars(20))
    assert split.train[-1].timestamp < split.validation[0].timestamp
    assert split.validation[-1].timestamp < split.test[0].timestamp
    assert len(split.train) + len(split.validation) + len(split.test) == 20


def test_chronological_split_rejects_invalid_fractions():
    with pytest.raises(ValueError):
        chronological_split(bars(), train_fraction=0.8, validation_fraction=0.2)


def test_walk_forward_windows_include_embargo():
    windows = walk_forward_windows(30, train_size=10, test_size=5, step_size=5, embargo_bars=2)
    assert windows[0].train_end == 10
    assert windows[0].test_start == 12
    assert windows[0].test_end == 17
    assert windows[1].test_start == 17


def test_next_open_backtest_fills_after_signal_bar_and_charges_costs():
    observed_lengths = []

    def strategy(history, has_position):
        observed_lengths.append(len(history))
        if not has_position and len(history) == 1:
            return "buy"
        if has_position and len(history) == 2:
            return "sell"
        return None

    result = run_next_open_backtest(
        bars(4), strategy, initial_capital=10_000,
        commission_pct=0.001, slippage_pct=0.001,
    )
    assert observed_lengths[:2] == [1, 2]
    assert result.trade_count == 1
    assert result.trades[0]["index"] == 1
    assert result.trades[0]["price"] == pytest.approx(101 * 1.001)
    assert result.trades[0]["exit_index"] == 2
    assert result.final_value < 10_000 + (result.trades[0]["quantity"] * 1)


def test_strategy_never_receives_current_fill_bar():
    seen = []

    def strategy(history, has_position):
        seen.append(history[-1].timestamp)
        return None

    run_next_open_backtest(bars(5), strategy)
    assert seen == [b.timestamp for b in bars(5)[:-1]]


def test_walk_forward_returns_only_test_window_results():
    results = run_walk_forward(
        bars(30), lambda history, position: None,
        train_size=10, test_size=5, step_size=5, embargo_bars=1,
    )
    assert len(results) == len(walk_forward_windows(
        30, train_size=10, test_size=5, step_size=5, embargo_bars=1
    ))
    assert all(result.trade_count == 0 for result in results)


def test_strategy_callback_cannot_mutate_source_bars():
    data = bars(5)
    data[0].metadata["nested"] = {"value": "original"}

    def mutating_strategy(history, has_position):
        history[0].close = 999
        history[0].metadata["nested"]["value"] = "changed"
        return None

    run_next_open_backtest(data, mutating_strategy)

    assert data[0].close == 101
    assert data[0].metadata["nested"]["value"] == "original"


def test_research_rejects_unsorted_or_duplicate_bars():
    data = bars(4)
    with pytest.raises(ValueError):
        run_next_open_backtest([data[1], data[0], *data[2:]], lambda h, p: None)


def test_spread_is_charged_separately_from_slippage():
    def strategy(history, has_position):
        return "buy" if not has_position else None

    no_spread = run_next_open_backtest(
        bars(5), strategy, commission_pct=0, slippage_pct=0, spread_pct=0
    )
    with_spread = run_next_open_backtest(
        bars(5), strategy, commission_pct=0, slippage_pct=0, spread_pct=0.02
    )
    assert with_spread.final_value < no_spread.final_value


def test_research_rejects_invalid_spread_assumption():
    with pytest.raises(ValueError):
        run_next_open_backtest(
            bars(5), lambda history, position: None, spread_pct=2.0
        )


def test_walk_forward_rejects_overlapping_test_folds():
    with pytest.raises(ValueError, match="overlapping"):
        walk_forward_windows(30, train_size=10, test_size=8, step_size=4)


def test_market_profile_applies_whole_unit_quantity_rounding_and_labels_result():
    from nexustrade.backtest.research import MarketCostProfile, run_market_backtest

    profile = MarketCostProfile(
        market="india_equity",
        commission_pct=0.0,
        spread_pct=0.0,
        slippage_pct=0.0,
        quantity_step=1.0,
        minimum_quantity=1.0,
    )
    result = run_market_backtest(
        bars(4),
        lambda history, has_position: "buy" if not has_position else None,
        profile,
        initial_capital=1_000.0,
    )
    assert result.market == "india_equity"
    assert result.quantity_step == 1.0
    assert result.trades[0]["quantity"] == 9.0
    assert result.trades[0]["quantity"] == int(result.trades[0]["quantity"])


def test_market_profile_supports_fractional_quantity_steps():
    from nexustrade.backtest.research import MarketCostProfile, run_market_backtest

    profile = MarketCostProfile(
        market="crypto",
        commission_pct=0.0,
        spread_pct=0.0,
        slippage_pct=0.0,
        quantity_step=0.001,
        minimum_quantity=0.001,
    )
    result = run_market_backtest(
        bars(4),
        lambda history, has_position: "buy" if not has_position else None,
        profile,
        initial_capital=1_000.0,
    )
    quantity = result.trades[0]["quantity"]
    assert quantity == pytest.approx(round(quantity, 3))
    assert result.market == "crypto"


@pytest.mark.parametrize("market", ["us_equity", "india_equity", "forex", "crypto"])
def test_market_profiles_require_explicit_valid_assumptions(market):
    from nexustrade.backtest.research import MarketCostProfile

    profile = MarketCostProfile(
        market=market,
        commission_pct=0.001,
        spread_pct=0.002,
        slippage_pct=0.001,
        quantity_step=0.01,
        minimum_quantity=0.01,
    )
    assert profile.market == market


def test_market_profile_rejects_unknown_market_and_invalid_quantity():
    from nexustrade.backtest.research import MarketCostProfile

    with pytest.raises(ValueError, match="Unsupported market"):
        MarketCostProfile("options", 0, 0, 0, 1, 1)
    with pytest.raises(ValueError):
        MarketCostProfile("forex", 0, 0, 0, 0, 0)


def test_market_walk_forward_uses_same_profile_and_does_not_replay_callback():
    from nexustrade.backtest.research import MarketCostProfile, run_market_walk_forward

    calls = []

    def strategy(history, has_position):
        calls.append(len(history))
        return "buy" if not has_position else None

    profile = MarketCostProfile(
        market="forex",
        commission_pct=0.0,
        spread_pct=0.0,
        slippage_pct=0.0,
        quantity_step=1000.0,
        minimum_quantity=1000.0,
    )
    results = run_market_walk_forward(
        bars(25), strategy, profile, train_size=10, test_size=5,
    )
    assert len(results) == 3
    assert all(result.market == "forex" for result in results)
    assert all(result.quantity_step == 1000.0 for result in results)
    # Each fold calls the callback only for its own test bars.
    assert len(calls) == sum(len(result.equity_curve) - 1 for result in results)


def test_market_profile_skips_trade_below_minimum_native_quantity():
    from nexustrade.backtest.research import MarketCostProfile, run_market_backtest

    profile = MarketCostProfile(
        market="forex",
        commission_pct=0.0,
        spread_pct=0.0,
        slippage_pct=0.0,
        quantity_step=1000.0,
        minimum_quantity=1000.0,
    )
    result = run_market_backtest(
        bars(4),
        lambda history, has_position: "buy" if not has_position else None,
        profile,
        initial_capital=100.0,
    )
    assert result.trade_count == 0
    assert result.final_value == 100.0
