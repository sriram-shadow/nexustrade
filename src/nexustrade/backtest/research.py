"""Leakage-resistant next-open backtesting and chronological walk-forward splits.

Signals are evaluated with bars available through the previous close and filled
at the next bar open. This is intentionally a research harness, not an order
execution component.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Sequence

from nexustrade.core.models import OHLCV


@dataclass(frozen=True)
class ChronologicalSplit:
    train: tuple[OHLCV, ...]
    validation: tuple[OHLCV, ...]
    test: tuple[OHLCV, ...]


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass
class ResearchResult:
    initial_capital: float
    final_value: float
    total_return: float
    max_drawdown: float
    trade_count: int
    win_rate: float
    profit_factor: float
    equity_curve: list[float]
    trades: list[dict[str, float | str | int]]
    start_index: int
    end_index: int


StrategyCallback = Callable[[Sequence[OHLCV], bool], str | None]


def chronological_split(
    data: Sequence[OHLCV],
    *,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> ChronologicalSplit:
    """Split ordered bars without shuffling or allowing overlapping samples."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train + validation fractions must be less than 1")
    if len(data) < 5:
        raise ValueError("At least five bars are required for a three-way split")
    ordered = list(data)
    _validate_bars(ordered)
    train_end = int(len(ordered) * train_fraction)
    validation_end = train_end + int(len(ordered) * validation_fraction)
    if train_end < 2 or validation_end <= train_end or validation_end >= len(ordered):
        raise ValueError("Dataset is too small for the requested split fractions")
    return ChronologicalSplit(
        tuple(ordered[:train_end]),
        tuple(ordered[train_end:validation_end]),
        tuple(ordered[validation_end:]),
    )


def walk_forward_windows(
    n_bars: int,
    *,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    embargo_bars: int = 0,
) -> list[WalkForwardWindow]:
    """Create expanding/rolling-compatible chronological folds with an embargo."""
    if min(n_bars, train_size, test_size) <= 0 or embargo_bars < 0:
        raise ValueError("Bar counts must be positive and embargo non-negative")
    step = test_size if step_size is None else step_size
    if step < test_size:
        raise ValueError("step_size must be at least test_size to avoid overlapping test folds")
    windows: list[WalkForwardWindow] = []
    train_start = 0
    train_end = train_size
    while train_end + embargo_bars + test_size <= n_bars:
        test_start = train_end + embargo_bars
        windows.append(WalkForwardWindow(
            train_start, train_end, test_start, test_start + test_size
        ))
        train_end += step
    if not windows:
        raise ValueError("Not enough bars to create a walk-forward window")
    return windows


def run_next_open_backtest(
    data: Sequence[OHLCV],
    strategy: StrategyCallback,
    *,
    initial_capital: float = 100_000.0,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.001,
    spread_pct: float = 0.0,
    start_index: int = 1,
    end_index: int | None = None,
) -> ResearchResult:
    """Run a long-only simulation with next-open fills and explicit costs.

    strategy(history, has_position) is called before bar i opens and receives
    only data[:i]. It must return 'buy', 'sell', or None. Positions are sized
    with available cash; shorting and leverage are deliberately unsupported.
    """
    _validate_costs(initial_capital, commission_pct, slippage_pct, spread_pct)
    bars = list(data)
    _validate_bars(bars)
    stop = len(bars) if end_index is None else end_index
    if start_index < 1 or stop > len(bars) or stop <= start_index:
        raise ValueError("Invalid simulation index range")
    cash = float(initial_capital)
    quantity = 0.0
    entry_price = 0.0
    entry_fee = 0.0
    trades: list[dict[str, float | str | int]] = []
    equity = [cash]

    for index in range(start_index, stop):
        # Give callbacks isolated snapshots: OHLCV is mutable, so a strategy
        # must not be able to alter the source bars used by later iterations.
        history = deepcopy(bars[:index])
        action = strategy(history, quantity > 0)
        if action not in (None, "buy", "sell"):
            raise ValueError("Strategy must return buy, sell, or None")
        open_price = bars[index].open
        if action == "buy" and quantity == 0:
            fill = open_price * (1 + spread_pct / 2 + slippage_pct)
            quantity = cash / (fill * (1 + commission_pct))
            if quantity > 0:
                notional = quantity * fill
                entry_fee = notional * commission_pct
                cash -= notional + entry_fee
                entry_price = fill
                trades.append({
                    "side": "buy", "index": index, "price": fill,
                    "quantity": quantity, "commission": entry_fee,
                })
        elif action == "sell" and quantity > 0:
            fill = open_price * (1 - spread_pct / 2 - slippage_pct)
            proceeds = quantity * fill
            fee = proceeds * commission_pct
            pnl = proceeds - fee - quantity * entry_price - entry_fee
            cash += proceeds - fee
            trades[-1].update({
                "exit_index": index, "exit_price": fill,
                "exit_commission": fee, "pnl": pnl,
            })
            quantity = 0.0
            entry_price = 0.0
            entry_fee = 0.0
        equity.append(cash + quantity * bars[index].close)

    if quantity > 0:
        final_bar = bars[stop - 1]
        fill = final_bar.close * (1 - spread_pct / 2 - slippage_pct)
        proceeds = quantity * fill
        fee = proceeds * commission_pct
        pnl = proceeds - fee - quantity * entry_price - entry_fee
        cash += proceeds - fee
        trades[-1].update({
            "exit_index": stop - 1, "exit_price": fill,
            "exit_commission": fee, "pnl": pnl,
        })
        quantity = 0.0
        equity[-1] = cash

    completed = [t for t in trades if "pnl" in t]
    pnls = [float(t["pnl"]) for t in completed]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    peak = equity[0]
    drawdown = 0.0
    for value in equity:
        peak = max(peak, value)
        if peak > 0:
            drawdown = max(drawdown, (peak - value) / peak)
    gross_loss = abs(sum(losses))
    return ResearchResult(
        initial_capital=initial_capital,
        final_value=cash,
        total_return=(cash - initial_capital) / initial_capital,
        max_drawdown=drawdown,
        trade_count=len(completed),
        win_rate=len(wins) / len(completed) if completed else 0.0,
        profit_factor=sum(wins) / gross_loss if gross_loss else (math.inf if wins else 0.0),
        equity_curve=equity,
        trades=completed,
        start_index=start_index,
        end_index=stop,
    )


def run_walk_forward(
    data: Sequence[OHLCV],
    strategy: StrategyCallback,
    *,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    embargo_bars: int = 0,
    initial_capital: float = 100_000.0,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.001,
    spread_pct: float = 0.0,
) -> list[ResearchResult]:
    """Evaluate fixed strategy rules on non-overlapping chronological test folds."""
    bars = list(data)
    _validate_bars(bars)
    windows = walk_forward_windows(
        len(bars), train_size=train_size, test_size=test_size,
        step_size=step_size, embargo_bars=embargo_bars,
    )
    results = []
    for window in windows:
        # Include only past bars as warm-up; execution begins at the test open.
        fold = run_next_open_backtest(
            bars[:window.test_end], strategy,
            initial_capital=initial_capital,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            spread_pct=spread_pct,
            start_index=window.test_start,
            end_index=window.test_end,
        )
        results.append(fold)
    return results


def _validate_costs(
    capital: float, commission: float, slippage: float, spread: float
) -> None:
    if not all(math.isfinite(v) for v in (capital, commission, slippage, spread)):
        raise ValueError("Capital and cost assumptions must be finite")
    if (
        capital <= 0 or commission < 0 or not 0 <= slippage < 1
        or not 0 <= spread < 1 or spread / 2 + slippage >= 1
    ):
        raise ValueError("Invalid capital, commission, spread, or slippage assumption")


def _validate_bars(data: list[OHLCV]) -> None:
    if len(data) < 2:
        raise ValueError("At least two bars are required")
    symbols = {bar.symbol for bar in data}
    if len(symbols) != 1:
        raise ValueError("Research run must contain one symbol")
    timestamps = [bar.timestamp for bar in data]
    if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("Bars must be strictly chronological with unique timestamps")
    for index, bar in enumerate(data):
        values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Bar {index} contains non-finite values")
        if min(bar.open, bar.high, bar.low, bar.close) <= 0 or bar.volume < 0:
            raise ValueError(f"Bar {index} contains invalid price/volume")
        if bar.high < max(bar.open, bar.close, bar.low):
            raise ValueError(f"Bar {index} has invalid high")
        if bar.low > min(bar.open, bar.close, bar.high):
            raise ValueError(f"Bar {index} has invalid low")
