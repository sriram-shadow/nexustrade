"""Comparable benchmark evaluation for the isolated research backtester.

The benchmark is a buy-and-hold strategy evaluated by the same next-open
simulator and the same caller-supplied market cost profile as the candidate.
This module is research-only and never creates broker orders.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from nexustrade.backtest.research import (
    MarketCostProfile,
    ResearchResult,
    StrategyCallback,
    run_market_backtest,
)
from nexustrade.core.models import OHLCV


@dataclass(frozen=True)
class ResearchComparison:
    """Side-by-side results using identical data, capital, and cost assumptions."""

    strategy: ResearchResult
    benchmark: ResearchResult
    benchmark_name: str
    excess_return: float
    outperformed: bool


def compare_market_strategy_to_buy_and_hold(
    data: Sequence[OHLCV],
    strategy: StrategyCallback,
    profile: MarketCostProfile,
    *,
    initial_capital: float = 100_000.0,
) -> ResearchComparison:
    """Compare a strategy with buy-and-hold under identical market assumptions.

    Both simulations use the same input bars, initial capital, next-open fill
    convention, commission, spread, slippage, quantity step, and minimum
    quantity. The benchmark buys at the first eligible next open and holds
    until the simulator's final-bar liquidation.

    excess_return is the candidate's total return minus the benchmark's total
    return, expressed as a decimal fraction. It is not risk-adjusted alpha and
    does not establish future profitability.
    """
    bars = list(data)
    strategy_result = run_market_backtest(
        bars, strategy, profile, initial_capital=initial_capital
    )

    def buy_and_hold(history: Sequence[OHLCV], has_position: bool) -> str | None:
        return "buy" if not has_position else None

    benchmark_result = run_market_backtest(
        bars, buy_and_hold, profile, initial_capital=initial_capital
    )
    excess_return = strategy_result.total_return - benchmark_result.total_return
    return ResearchComparison(
        strategy=strategy_result,
        benchmark=benchmark_result,
        benchmark_name="buy_and_hold",
        excess_return=excess_return,
        outperformed=excess_return > 0,
    )
