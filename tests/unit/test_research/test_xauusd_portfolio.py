from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.research.xauusd import (
    CostModel,
    Opportunity,
    XAUUSDMarketStateEngine,
    build_cost_sensitivity_report,
    simulate_sequential_portfolio,
)
from nexustrade.research.xauusd.models import ReplayRecord


pytestmark = pytest.mark.unit


def flat_bars(count: int = 140) -> list[OHLCV]:
    start = datetime(2026, 10, 1, tzinfo=UTC)
    return [
        OHLCV(
            timestamp=start + timedelta(minutes=15 * index),
            open=100.0, high=101.0, low=99.0, close=100.0,
            volume=0.0, symbol="XAUUSD=X", timeframe="15m", source="deriv",
            metadata={"quote_type": "single_price", "volume_available": False},
        )
        for index in range(count)
    ]


def candidate(timestamp: datetime, setup: str = "report_test") -> Opportunity:
    return Opportunity(
        setup=setup, side="long", timestamp=timestamp,
        reference_price=100.0, invalidation_price=98.0, target_price=104.0,
        confluence_score=0.7, rationale=("deterministic test",),
    )


def make_records(bars: list[OHLCV], opportunities: tuple[Opportunity, ...]) -> tuple[ReplayRecord, ...]:
    state = XAUUSDMarketStateEngine().analyze(bars[:60])
    return (ReplayRecord(state.as_of, state, opportunities),)


def test_sequential_replay_allows_one_position_and_rejects_busy_signals():
    bars = flat_bars()
    opportunities = (
        candidate(bars[60].timestamp, "previous_day_low_sweep_reclaim"),
        candidate(bars[61].timestamp, "breakout_retest"),
        candidate(bars[62].timestamp, "trend_pullback_ema20"),
    )
    result = simulate_sequential_portfolio(
        bars, make_records(bars, opportunities), max_holding_bars=2,
    )
    assert result["trade_count"] == 2
    assert result["maximum_simultaneous_positions"] == 1
    assert result["rejected_signals"]["active_position"] == 1
    assert result["trades"][0]["exit_timestamp"] == bars[61].timestamp.isoformat()
    assert result["trades"][1]["signal_timestamp"] == bars[62].timestamp.isoformat()


def test_costs_reduce_flat_market_result_and_are_charged_on_both_sides():
    bars = flat_bars()
    opportunities = (candidate(bars[60].timestamp),)
    records = make_records(bars, opportunities)
    zero = simulate_sequential_portfolio(bars, records, max_holding_bars=2)
    charged = simulate_sequential_portfolio(
        bars, records, max_holding_bars=2,
        cost=CostModel(spread_pct=0.001, slippage_pct=0.001, commission_pct=0.0005),
    )
    assert zero["net_pnl"] == pytest.approx(0.0)
    assert charged["net_pnl"] < 0
    assert charged["total_spread_slippage_cost"] > 0
    assert charged["total_commission_cost"] > 0
    assert charged["trades"][0]["net_r"] < 0


def test_cost_sensitivity_has_zero_configured_and_double_stress_scenarios():
    bars = flat_bars()
    records = make_records(bars, (candidate(bars[60].timestamp),))
    report = build_cost_sensitivity_report(
        bars, records,
        configured_cost=CostModel(spread_pct=0.001, slippage_pct=0.001, commission_pct=0.0005),
        max_holding_bars=2,
    )
    assert [item["scenario"] for item in report["scenarios"]] == [
        "zero_cost_diagnostic", "configured_cost", "double_cost_stress",
    ]
    summaries = [item["summary"] for item in report["scenarios"]]
    assert summaries[0]["net_pnl"] > summaries[1]["net_pnl"] > summaries[2]["net_pnl"]
    assert report["warning"].startswith("Cost inputs are hypothetical")


def test_cost_model_rejects_invalid_values():
    with pytest.raises(ValueError, match="Cost percentages"):
        CostModel(spread_pct=-0.001)
    with pytest.raises(ValueError, match="Cost percentages"):
        CostModel(commission_pct=float("nan"))

def test_same_timestamp_uses_stable_detector_priority():
    bars = flat_bars()
    signal_time = bars[60].timestamp
    opportunities = (
        candidate(signal_time, "breakout_retest"),
        candidate(signal_time, "previous_day_low_sweep_reclaim"),
        candidate(signal_time, "trend_pullback_ema20"),
    )
    result = simulate_sequential_portfolio(
        bars, make_records(bars, opportunities), max_holding_bars=2,
    )
    assert result["trade_count"] == 1
    assert result["trades"][0]["setup"] == "trend_pullback_ema20"
    assert result["rejected_signals"]["active_position"] == 2
