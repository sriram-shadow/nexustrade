"""Research-only XAUUSD market-structure continuation strategy.

Uses confirmed swing pivots (no future bars at decision time), trades both
long and short, enters on the next bar open after a confirmed structure break,
and sizes positions from a fixed equity-risk fraction. This module is isolated
from the paper-trading and broker execution paths.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Literal, Sequence

from nexustrade.core.models import OHLCV


Direction = Literal["bullish", "bearish", "neutral"]
Side = Literal["long", "short"]


@dataclass(frozen=True)
class SwingPoint:
    index: int
    price: float


@dataclass(frozen=True)
class StructureSnapshot:
    direction: Direction
    swing_highs: tuple[SwingPoint, ...]
    swing_lows: tuple[SwingPoint, ...]
    breakout: Side | None
    invalidation_price: float | None


@dataclass(frozen=True)
class StructureTrade:
    side: Side
    signal_timestamp: datetime
    entry_timestamp: datetime
    exit_timestamp: datetime
    entry_index: int
    exit_index: int
    raw_entry_price: float
    raw_exit_price: float
    entry_price: float
    exit_price: float
    stop_price: float
    quantity: float
    gross_pnl: float
    entry_fee: float
    exit_fee: float
    pnl: float
    risk_cash: float
    pnl_pct: float
    exit_reason: str

    @property
    def r_multiple(self) -> float:
        """Net trade result expressed as a multiple of initial cash risk."""
        return self.pnl_pct


@dataclass(frozen=True)
class StructureBacktestResult:
    initial_capital: float
    final_equity: float
    total_return: float
    max_drawdown: float
    trade_count: int
    win_rate: float
    profit_factor: float
    trades: tuple[StructureTrade, ...]


def _validate_bars(bars: Sequence[OHLCV]) -> None:
    if len(bars) < 2:
        raise ValueError("At least two XAUUSD bars are required")
    timestamps = [bar.timestamp for bar in bars]
    if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("Bars must be chronological and unique")
    for index, bar in enumerate(bars):
        if bar.symbol != "XAUUSD=X" or bar.timeframe != "15m":
            raise ValueError("Market-structure research requires XAUUSD=X 15m bars")
        values = (bar.open, bar.high, bar.low, bar.close)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(f"Bar {index} has invalid prices")
        if bar.high < max(bar.open, bar.close, bar.low) or bar.low > min(bar.open, bar.close, bar.high):
            raise ValueError(f"Bar {index} has invalid OHLC relationships")


def _confirmed_pivots(
    bars: Sequence[OHLCV], *, left: int, right: int
) -> tuple[list[SwingPoint], list[SwingPoint]]:
    """Return pivots confirmed using only bars already present in bars."""
    highs: list[SwingPoint] = []
    lows: list[SwingPoint] = []
    last_confirmable = len(bars) - right
    for pivot_index in range(left, last_confirmable):
        window = bars[pivot_index - left : pivot_index + right + 1]
        # Do not let a pivot confirmation window bridge a session/weekend gap.
        if any(
            window[offset].timestamp - window[offset - 1].timestamp != timedelta(minutes=15)
            for offset in range(1, len(window))
        ):
            continue
        candidate = bars[pivot_index]
        if candidate.high == max(item.high for item in window) and sum(
            item.high == candidate.high for item in window
        ) == 1:
            highs.append(SwingPoint(pivot_index, candidate.high))
        if candidate.low == min(item.low for item in window) and sum(
            item.low == candidate.low for item in window
        ) == 1:
            lows.append(SwingPoint(pivot_index, candidate.low))
    return highs, lows


def analyze_market_structure(
    history: Sequence[OHLCV], *, pivot_left: int = 3, pivot_right: int = 3
) -> StructureSnapshot:
    """Classify HH/HL or LH/LL and detect a confirmed close beyond structure."""
    if pivot_left < 1 or pivot_right < 1:
        raise ValueError("Pivot left/right confirmation widths must be positive")
    if len(history) < pivot_left + pivot_right + 5:
        return StructureSnapshot("neutral", (), (), None, None)
    highs, lows = _confirmed_pivots(history, left=pivot_left, right=pivot_right)
    if len(highs) < 2 or len(lows) < 2:
        return StructureSnapshot("neutral", tuple(highs), tuple(lows), None, None)

    higher_highs = highs[-1].price > highs[-2].price
    higher_lows = lows[-1].price > lows[-2].price
    lower_highs = highs[-1].price < highs[-2].price
    lower_lows = lows[-1].price < lows[-2].price
    direction: Direction = "neutral"
    breakout: Side | None = None
    invalidation: float | None = None
    close = history[-1].close

    if higher_highs and higher_lows:
        direction = "bullish"
        invalidation = lows[-1].price
        previous_close = history[-2].close
        if previous_close <= highs[-1].price < close:
            breakout = "long"
    elif lower_highs and lower_lows:
        direction = "bearish"
        invalidation = highs[-1].price
        previous_close = history[-2].close
        if previous_close >= lows[-1].price > close:
            breakout = "short"

    return StructureSnapshot(direction, tuple(highs), tuple(lows), breakout, invalidation)


def run_market_structure_backtest(
    bars: Sequence[OHLCV],
    *,
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.005,
    commission_pct: float = 0.0,
    spread_pct: float = 0.001,
    slippage_pct: float = 0.001,
    quantity_step: float = 0.001,
    minimum_quantity: float = 0.001,
    pivot_left: int = 3,
    pivot_right: int = 3,
) -> StructureBacktestResult:
    """Simulate confirmed structure-break entries and swing-anchored stops.

    Signals use bars through the prior close and fill at the next open. Stops
    are checked against each completed bar; a gap through a stop fills at that
    bar's open. Quantity is capped to unlevered notional and rounded down.
    """
    _validate_bars(bars)
    values = (initial_capital, risk_per_trade, commission_pct, spread_pct,
              slippage_pct, quantity_step, minimum_quantity)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Backtest parameters must be finite")
    if (initial_capital <= 0 or not 0 < risk_per_trade <= 0.02
            or commission_pct < 0 or not 0 <= spread_pct < 1
            or not 0 <= slippage_pct < 1 or spread_pct / 2 + slippage_pct >= 1
            or quantity_step <= 0 or minimum_quantity <= 0):
        raise ValueError("Invalid capital, risk, cost, or quantity parameters")

    equity = initial_capital
    peak = equity
    max_drawdown = 0.0
    trades: list[StructureTrade] = []
    position: dict | None = None

    def execution_price(price: float, side: Side, entering: bool) -> float:
        adverse = spread_pct / 2 + slippage_pct
        buy = (side == "long") == entering
        return price * (1 + adverse if buy else 1 - adverse)

    for index in range(1, len(bars)):
        bar = bars[index]
        history = bars[:index]
        snapshot = analyze_market_structure(
            history, pivot_left=pivot_left, pivot_right=pivot_right
        )

        if position is not None:
            side: Side = position["side"]
            stop = position["stop"]
            stop_hit = bar.low <= stop if side == "long" else bar.high >= stop
            opposite_structure = (
                (side == "long" and snapshot.direction == "bearish")
                or (side == "short" and snapshot.direction == "bullish")
            )
            if stop_hit or opposite_structure:
                raw_exit = (min(bar.open, stop) if side == "long" else
                            max(bar.open, stop)) if stop_hit else bar.open
                fill = execution_price(raw_exit, side, entering=False)
                gross = (fill - position["entry"]) * position["quantity"]
                if side == "short":
                    gross = (position["entry"] - fill) * position["quantity"]
                exit_fee = abs(fill * position["quantity"]) * commission_pct
                pnl = gross - position["entry_fee"] - exit_fee
                equity += gross - exit_fee
                trades.append(StructureTrade(
                    side=side,
                    signal_timestamp=position["signal_timestamp"],
                    entry_timestamp=bars[position["entry_index"]].timestamp,
                    exit_timestamp=bar.timestamp,
                    entry_index=position["entry_index"],
                    exit_index=index,
                    raw_entry_price=position["raw_entry"],
                    raw_exit_price=raw_exit,
                    entry_price=position["entry"],
                    exit_price=fill,
                    stop_price=stop,
                    quantity=position["quantity"],
                    gross_pnl=gross,
                    entry_fee=position["entry_fee"],
                    exit_fee=exit_fee,
                    pnl=pnl,
                    risk_cash=position["risk_cash"],
                    pnl_pct=pnl / position["risk_cash"] if position["risk_cash"] else 0.0,
                    exit_reason="swing_stop" if stop_hit else "opposite_structure",
                ))
                position = None

        if position is None and snapshot.breakout and snapshot.invalidation_price:
            side = snapshot.breakout
            raw_entry = bar.open
            entry = execution_price(raw_entry, side, entering=True)
            stop = snapshot.invalidation_price
            risk_per_unit = entry - stop if side == "long" else stop - entry
            if risk_per_unit > 0:
                risk_cash = equity * risk_per_trade
                raw_qty = min(risk_cash / risk_per_unit, equity / entry)
                quantity = math.floor(raw_qty / quantity_step + 1e-12) * quantity_step
                if quantity >= minimum_quantity:
                    entry_fee = entry * quantity * commission_pct
                    equity -= entry_fee
                    position = {
                        "side": side, "entry": entry, "raw_entry": raw_entry,
                        "stop": stop, "quantity": quantity, "entry_index": index,
                        "signal_timestamp": history[-1].timestamp,
                        "entry_fee": entry_fee, "risk_cash": risk_cash,
                    }

        marked_equity = equity
        if position is not None:
            side = position["side"]
            unrealized = (
                (bar.close - position["entry"]) if side == "long"
                else (position["entry"] - bar.close)
            ) * position["quantity"]
            marked_equity += unrealized
        peak = max(peak, marked_equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - marked_equity) / peak)

    if position is not None:
        last = bars[-1]
        side = position["side"]
        fill = execution_price(last.close, side, entering=False)
        gross = ((fill - position["entry"]) if side == "long"
                 else (position["entry"] - fill)) * position["quantity"]
        exit_fee = abs(fill * position["quantity"]) * commission_pct
        pnl = gross - position["entry_fee"] - exit_fee
        equity += gross - exit_fee
        trades.append(StructureTrade(
            side=side,
            signal_timestamp=position["signal_timestamp"],
            entry_timestamp=bars[position["entry_index"]].timestamp,
            exit_timestamp=last.timestamp,
            entry_index=position["entry_index"],
            exit_index=len(bars) - 1,
            raw_entry_price=position["raw_entry"],
            raw_exit_price=last.close,
            entry_price=position["entry"],
            exit_price=fill,
            stop_price=position["stop"],
            quantity=position["quantity"],
            gross_pnl=gross,
            entry_fee=position["entry_fee"],
            exit_fee=exit_fee,
            pnl=pnl,
            risk_cash=position["risk_cash"],
            pnl_pct=pnl / position["risk_cash"] if position["risk_cash"] else 0.0,
            exit_reason="end_of_data",
        ))
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)

    pnls = [trade.pnl for trade in trades]
    wins = [value for value in pnls if value > 0]
    losses = [value for value in pnls if value < 0]
    loss_total = abs(sum(losses))
    return StructureBacktestResult(
        initial_capital, equity, (equity - initial_capital) / initial_capital,
        max_drawdown, len(trades), len(wins) / len(trades) if trades else 0.0,
        sum(wins) / loss_total if loss_total else (math.inf if wins else 0.0),
        tuple(trades),
    )
