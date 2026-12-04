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


SUPPORTED_MARKETS = frozenset({"us_equity", "india_equity", "forex", "crypto"})


@dataclass(frozen=True)
class MarketCostProfile:
    """Caller-supplied research assumptions; no market defaults are implied.

    Percentage fields are decimal fractions (0.001 means 0.1%). quantity_step
    and minimum_quantity use the instrument's native units. For example, a
    user may choose whole shares, a crypto increment, or a broker-specific FX
    unit increment. These are simulation settings, not exchange rule discovery.
    """

    market: str
    commission_pct: float
    spread_pct: float
    slippage_pct: float
    quantity_step: float
    minimum_quantity: float

    def __post_init__(self) -> None:
        if self.market not in SUPPORTED_MARKETS:
            raise ValueError(f"Unsupported market: {self.market}")
        values = (
            self.commission_pct, self.spread_pct, self.slippage_pct,
            self.quantity_step, self.minimum_quantity,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Market cost profile values must be finite")
        if (
            self.commission_pct < 0
            or not 0 <= self.spread_pct < 1
            or not 0 <= self.slippage_pct < 1
            or self.spread_pct / 2 + self.slippage_pct >= 1
            or self.quantity_step <= 0
            or self.minimum_quantity <= 0
        ):
            raise ValueError("Invalid market cost profile values")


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
    market: str | None = None
    quantity_step: float = 0.0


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
    quantity_step: float = 0.0,
    minimum_quantity: float = 0.0,
    start_index: int = 1,
    end_index: int | None = None,
) -> ResearchResult:
    """Run a long-only simulation with next-open fills and explicit costs.

    strategy(history, has_position) is called before bar i opens and receives
    only data[:i]. It must return 'buy', 'sell', or None. Positions are sized
    with available cash; shorting and leverage are deliberately unsupported.
    A zero quantity_step preserves the legacy fractional-quantity behavior.
    """
    _validate_costs(
        initial_capital, commission_pct, slippage_pct, spread_pct,
        quantity_step, minimum_quantity,
    )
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
        history = deepcopy(bars[:index])
        action = strategy(history, quantity > 0)
        if action not in (None, "buy", "sell"):
            raise ValueError("Strategy must return buy, sell, or None")
        open_price = bars[index].open
        if action == "buy" and quantity == 0:
            fill = open_price * (1 + spread_pct / 2 + slippage_pct)
            raw_quantity = cash / (fill * (1 + commission_pct))
            quantity = _round_quantity(raw_quantity, quantity_step)
            if quantity >= minimum_quantity and quantity > 0:
                notional = quantity * fill
                entry_fee = notional * commission_pct
                cash -= notional + entry_fee
                entry_price = fill
                trades.append({
                    "side": "buy", "index": index, "price": fill,
                    "quantity": quantity, "commission": entry_fee,
                })
            else:
                quantity = 0.0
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


def run_market_backtest(
    data: Sequence[OHLCV],
    strategy: StrategyCallback,
    profile: MarketCostProfile,
    *,
    initial_capital: float = 100_000.0,
) -> ResearchResult:
    """Run research using an explicit market cost and native quantity profile.

    No fees, spreads, lot sizes, or minimum quantities are guessed. The caller
    must supply assumptions appropriate to the data source and instrument.
    """
    result = run_next_open_backtest(
        data, strategy,
        initial_capital=initial_capital,
        commission_pct=profile.commission_pct,
        slippage_pct=profile.slippage_pct,
        spread_pct=profile.spread_pct,
        quantity_step=profile.quantity_step,
        minimum_quantity=profile.minimum_quantity,
    )
    result.market = profile.market
    result.quantity_step = profile.quantity_step
    return result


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


def run_market_walk_forward(
    data: Sequence[OHLCV],
    strategy: StrategyCallback,
    profile: MarketCostProfile,
    *,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    embargo_bars: int = 0,
    initial_capital: float = 100_000.0,
) -> list[ResearchResult]:
    """Run chronological folds with the same explicit market profile per fold."""
    results = run_walk_forward(
        data, strategy,
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        embargo_bars=embargo_bars,
        initial_capital=initial_capital,
        commission_pct=profile.commission_pct,
        slippage_pct=profile.slippage_pct,
        spread_pct=profile.spread_pct,
    )
    for result in results:
        result.market = profile.market
        result.quantity_step = profile.quantity_step
    # Apply native quantity rounding consistently in each fold by rerunning
    # through the low-level harness with the same fold boundaries.
    bars = list(data)
    windows = walk_forward_windows(
        len(bars), train_size=train_size, test_size=test_size,
        step_size=step_size, embargo_bars=embargo_bars,
    )
    rounded_results = []
    for window in windows:
        fold = run_next_open_backtest(
            bars[:window.test_end], strategy,
            initial_capital=initial_capital,
            commission_pct=profile.commission_pct,
            slippage_pct=profile.slippage_pct,
            spread_pct=profile.spread_pct,
            quantity_step=profile.quantity_step,
            minimum_quantity=profile.minimum_quantity,
            start_index=window.test_start,
            end_index=window.test_end,
        )
        fold.market = profile.market
        fold.quantity_step = profile.quantity_step
        rounded_results.append(fold)
    return rounded_results


def _round_quantity(quantity: float, step: float) -> float:
    if step == 0:
        return quantity
    # A tiny tolerance avoids losing a whole increment to binary float noise.
    return math.floor(quantity / step + 1e-12) * step


def _validate_costs(
    capital: float, commission: float, slippage: float, spread: float,
    quantity_step: float = 0.0, minimum_quantity: float = 0.0,
) -> None:
    values = (capital, commission, slippage, spread, quantity_step, minimum_quantity)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Capital, costs, and quantity assumptions must be finite")
    if (
        capital <= 0 or commission < 0 or not 0 <= slippage < 1
        or not 0 <= spread < 1 or spread / 2 + slippage >= 1
        or quantity_step < 0 or minimum_quantity < 0
        or (quantity_step == 0 and minimum_quantity > 0)
        or (quantity_step > 0 and minimum_quantity == 0)
    ):
        raise ValueError("Invalid capital, commission, spread, slippage, or quantity assumption")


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
