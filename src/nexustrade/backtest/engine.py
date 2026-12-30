"""Backtest engine — historical replay with explicit trading-cost accounting."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from nexustrade.backtest.metrics import BacktestMetrics, compute_metrics
from nexustrade.core.models import OHLCV, PortfolioState, Position


@dataclass(frozen=True)
class BacktestSignal:
    """Strategy decision with optional absolute protective levels for a long."""
    action: str
    stop_loss_price: float | None = None
    take_profit_price: float | None = None

    def __post_init__(self) -> None:
        if self.action not in {"buy", "sell"}:
            raise ValueError("BacktestSignal action must be buy or sell")
        for name, value in (
            ("stop_loss_price", self.stop_loss_price),
            ("take_profit_price", self.take_profit_price),
        ):
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive price")


@dataclass
class BacktestResult:
    """Result of a backtest run."""

    strategy_name: str
    symbol: str
    start_date: str
    end_date: str
    initial_capital: float
    final_value: float
    metrics: BacktestMetrics
    equity_curve: list[float]
    trades: list[dict[str, Any]]
    signals: list[dict[str, Any]] = field(default_factory=list)


class BacktestEngine:
    """Replay one symbol with next-bar-open fills, fees, spread, and slippage.

    Strategy callbacks observe each completed bar and may return buy, sell,
    or None. Signals fill at the following bar's open, never at the close
    that generated the signal. Remaining exposure is liquidated at the final
    close, with exit costs reflected in final equity.
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.001,
        spread_pct: float = 0.0,
    ) -> None:
        values = {
            "initial_capital": initial_capital,
            "commission_pct": commission_pct,
            "slippage_pct": slippage_pct,
            "spread_pct": spread_pct,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if commission_pct < 0:
            raise ValueError("commission_pct cannot be negative")
        if not 0 <= slippage_pct < 1:
            raise ValueError("slippage_pct must be between 0 and 1")
        if spread_pct < 0 or spread_pct >= 1 or spread_pct / 2 + slippage_pct >= 1:
            raise ValueError(
                "spread_pct must be non-negative and combined half-spread plus slippage must be "
                "below 1"
            )
        self._initial_capital = float(initial_capital)
        self._commission_pct = float(commission_pct)
        self._slippage_pct = float(slippage_pct)
        self._spread_pct = float(spread_pct)

    @staticmethod
    def _validate_data(data: list[OHLCV]) -> None:
        """Reject malformed bars before they can corrupt accounting."""
        if len({bar.symbol for bar in data}) != 1:
            raise ValueError("A backtest run must contain exactly one symbol")
        if len({bar.timeframe for bar in data}) != 1:
            raise ValueError("A backtest run must contain exactly one timeframe")
        timestamp_awareness = {
            bar.timestamp.tzinfo is not None and bar.timestamp.utcoffset() is not None
            for bar in data
        }
        if len(timestamp_awareness) > 1:
            raise ValueError("Bar timestamps cannot mix timezone-aware and naive values")
        for index in range(1, len(data)):
            if data[index].timestamp <= data[index - 1].timestamp:
                raise ValueError(
                    "Bar timestamps must be strictly increasing and unique"
                )
        for index, bar in enumerate(data):
            for field_name in ("open", "high", "low", "close", "volume"):
                if not math.isfinite(getattr(bar, field_name)):
                    raise ValueError(f"Bar {index} has non-finite {field_name}")
            if min(bar.open, bar.high, bar.low, bar.close) <= 0:
                raise ValueError(f"Bar {index} has a non-positive price")
            if bar.volume < 0:
                raise ValueError(f"Bar {index} has negative volume")
            if bar.high < max(bar.open, bar.close, bar.low):
                raise ValueError(f"Bar {index} has an invalid high")
            if bar.low > min(bar.open, bar.close, bar.high):
                raise ValueError(f"Bar {index} has an invalid low")

    def run(
        self,
        data: list[OHLCV],
        strategy_fn: Any = None,
        strategy_name: str = "backtest",
        *,
        timeframe: str | None = None,
        market: str | None = None,
        periods_per_year: float | None = None,
        risk_free_rate: float = 0.04,
        benchmark_return: float | None = None,
    ) -> BacktestResult:
        """Run a backtest on historical OHLCV bars for a single symbol."""
        if not data:
            return self._empty_result(
                strategy_name,
                timeframe=timeframe or "1d",
                market=market,
                periods_per_year=periods_per_year,
                risk_free_rate=risk_free_rate,
                benchmark_return=benchmark_return,
            )

        timestamp_awareness = {
            bar.timestamp.tzinfo is not None and bar.timestamp.utcoffset() is not None
            for bar in data
        }
        if len(timestamp_awareness) > 1:
            raise ValueError("Bar timestamps cannot mix timezone-aware and naive values")
        data = sorted(data, key=lambda bar: bar.timestamp)
        self._validate_data(data)
        symbol = data[0].symbol
        bar_timeframe = data[0].timeframe
        if timeframe is not None and timeframe != bar_timeframe:
            raise ValueError(
                f"Requested timeframe {timeframe!r} does not match bar timeframe {bar_timeframe!r}"
            )
        effective_timeframe = bar_timeframe
        if effective_timeframe == "4h":
            self._validate_4h_bar_cadence(data)

        cash = self._initial_capital
        position: Position | None = None
        equity_curve = [self._initial_capital]
        trades: list[dict[str, Any]] = []
        # A signal formed from bar i is not executable until bar i+1. This
        # avoids filling against a close that was only known after the bar ended.
        pending_action: tuple[BacktestSignal, Any, int] | None = None
        active_stop_loss: float | None = None
        active_take_profit: float | None = None

        for i, bar in enumerate(data):
            if pending_action is not None:
                signal, signal_timestamp, signal_index = pending_action
                action = signal.action
                if action == "buy" and position is None:
                    execution_price = bar.open * (1 + self._spread_pct / 2 + self._slippage_pct)
                    max_qty = (cash * 0.95) / (
                        execution_price * (1 + self._commission_pct)
                    )
                    quantity = int(max_qty)
                    if quantity > 0:
                        notional = quantity * execution_price
                        entry_commission = notional * self._commission_pct
                        cash -= notional + entry_commission
                        position = Position(
                            symbol=symbol, quantity=quantity,
                            avg_entry_price=execution_price, current_price=bar.open,
                            unrealized_pnl=0.0, broker="backtest", market="",
                        )
                        active_stop_loss = signal.stop_loss_price
                        active_take_profit = signal.take_profit_price
                        trades.append({
                            "type": "buy", "price": execution_price, "qty": quantity,
                            "commission": entry_commission,
                            "stop_loss_price": active_stop_loss,
                            "take_profit_price": active_take_profit,
                            "signal_date": signal_timestamp.isoformat(),
                            "entry_date": bar.timestamp.isoformat(),
                            "signal_bar_index": signal_index, "bar_index": i,
                            "entry_reference": "next_bar_open",
                        })
                elif action == "sell" and position is not None:
                    cash, position = self._close_position(
                        cash, position, bar, trades,
                        reference_price=bar.open,
                        signal_timestamp=signal_timestamp,
                    )
                    active_stop_loss = active_take_profit = None
                pending_action = None

            if position is not None and (
                active_stop_loss is not None or active_take_profit is not None
            ):
                exit_reference, exit_reason = self._protective_exit(
                    bar, active_stop_loss, active_take_profit
                )
                if exit_reference is not None:
                    cash, position = self._close_position(
                        cash, position, bar, trades,
                        reference_price=exit_reference,
                        signal_timestamp=None,
                        exit_reason=exit_reason,
                    )
                    active_stop_loss = active_take_profit = None

            # Mark the portfolio at the current close before asking the strategy
            # for its next decision. That decision can only fill on a later bar.
            if position is not None:
                position.current_price = bar.close
                position.unrealized_pnl = (
                    bar.close - position.avg_entry_price
                ) * position.quantity

            if strategy_fn is not None:
                portfolio = PortfolioState(
                    cash=cash,
                    positions=[position] if position else [],
                    total_value=cash + (position.quantity * bar.close if position else 0.0),
                    daily_pnl=0.0, total_pnl=0.0, open_orders=[],
                )
                action = strategy_fn(bar, position, portfolio)
                if action is None:
                    signal = None
                elif isinstance(action, str) and action in {"buy", "sell"}:
                    signal = BacktestSignal(action)
                elif isinstance(action, BacktestSignal):
                    signal = action
                else:
                    raise ValueError(
                        "strategy_fn must return buy, sell, BacktestSignal, or None; "
                        f"got {action!r}"
                    )
                if signal is not None:
                    if signal.action == "buy":
                        if (
                            signal.stop_loss_price is not None
                            and signal.stop_loss_price >= bar.close
                        ):
                            raise ValueError("Long stop-loss must be below the signal bar close")
                        if (
                            signal.take_profit_price is not None
                            and signal.take_profit_price <= bar.close
                        ):
                            raise ValueError("Long take-profit must be above the signal bar close")
                    elif signal.stop_loss_price is not None or signal.take_profit_price is not None:
                        raise ValueError("Exit levels may only be supplied with a buy signal")
                    pending_action = (signal, bar.timestamp, i)

            portfolio_value = cash
            if position is not None:
                portfolio_value += position.quantity * bar.close
            equity_curve.append(portfolio_value)

        # Liquidate remaining exposure at the final close with exit costs.
        if position is not None:
            cash, position = self._close_position(
                cash, position, data[-1], trades,
                reference_price=data[-1].close,
                signal_timestamp=None,
                exit_reason="end_of_data",
            )
            equity_curve[-1] = cash

        completed_trades = [trade for trade in trades if "pnl" in trade]
        metrics = compute_metrics(
            equity_curve,
            completed_trades,
            self._initial_capital,
            risk_free_rate=risk_free_rate,
            timeframe=effective_timeframe,
            market=market,
            periods_per_year=periods_per_year,
            benchmark_return=benchmark_return,
        )
        return BacktestResult(
            strategy_name=strategy_name, symbol=symbol,
            start_date=data[0].timestamp.isoformat(),
            end_date=data[-1].timestamp.isoformat(),
            initial_capital=self._initial_capital, final_value=cash,
            metrics=metrics, equity_curve=equity_curve, trades=completed_trades,
        )

    @staticmethod
    def _protective_exit(
        bar: OHLCV, stop_loss: float | None, take_profit: float | None
    ) -> tuple[float | None, str | None]:
        """Resolve protective fills conservatively from OHLC data."""
        if stop_loss is not None and bar.open <= stop_loss:
            return bar.open, "stop_loss_gap"
        if take_profit is not None and bar.open >= take_profit:
            return bar.open, "take_profit_gap"
        stop_hit = stop_loss is not None and bar.low <= stop_loss
        target_hit = take_profit is not None and bar.high >= take_profit
        if stop_hit:
            return stop_loss, "stop_loss_ambiguous_bar" if target_hit else "stop_loss"
        if target_hit:
            return take_profit, "take_profit"
        return None, None

    def _close_position(
        self,
        cash: float,
        position: Position,
        bar: OHLCV,
        trades: list[dict[str, Any]],
        *,
        reference_price: float,
        signal_timestamp: Any = None,
        exit_reason: str = "strategy_signal",
    ) -> tuple[float, None]:
        """Close a long position with sell-side slippage and both commissions."""
        execution_price = reference_price * (1 - self._spread_pct / 2 - self._slippage_pct)
        revenue = position.quantity * execution_price
        exit_commission = revenue * self._commission_pct
        entry_notional = position.quantity * position.avg_entry_price
        cash += revenue - exit_commission
        for trade in reversed(trades):
            if trade["type"] == "buy" and "pnl" not in trade:
                trade.update({
                    "exit_signal_date": (
                        signal_timestamp.isoformat() if signal_timestamp else None
                    ),
                    "exit_date": bar.timestamp.isoformat(),
                    "exit_price": execution_price,
                    "exit_reference": (
                        "next_bar_open" if exit_reason == "strategy_signal"
                        else "bar_open_gap" if exit_reason.endswith("_gap")
                        else "intrabar" if exit_reason in {
                            "stop_loss", "take_profit", "stop_loss_ambiguous_bar"
                        }
                        else "final_bar_close"
                    ),
                    "exit_reason": exit_reason,
                    "exit_commission": exit_commission,
                    "pnl": (
                        revenue - exit_commission - entry_notional
                        - trade["commission"]
                    ),
                })
                break
        return cash, None

    def run_buy_and_hold(
        self,
        data: list[OHLCV],
        strategy_name: str = "buy_and_hold",
        *,
        timeframe: str | None = None,
        market: str | None = None,
        periods_per_year: float | None = None,
        risk_free_rate: float = 0.04,
    ) -> BacktestResult:
        """Buy after the first completed bar and liquidate at the final close."""
        def strategy(bar, position, portfolio):
            return "buy" if position is None else None
        return self.run(
            data,
            strategy_fn=strategy,
            strategy_name=strategy_name,
            timeframe=timeframe,
            market=market,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )

    @staticmethod
    def _validate_4h_bar_cadence(data: list[OHLCV]) -> None:
        """Verify bars labelled '4h' have actual ~4h within-session cadence.

        Runs independently of periods_per_year so an annualization override can
        never mask incorrect bar intervals or insufficient timestamp evidence,
        while ignoring normal overnight, session, and weekend gaps (> 12h).
        """
        deltas = [
            (data[i].timestamp - data[i - 1].timestamp).total_seconds()
            for i in range(1, len(data))
            if data[i].timestamp > data[i - 1].timestamp
        ]
        if not deltas:
            raise ValueError(
                f"Bars tagged timeframe='4h' (source={data[0].source!r}) have "
                "insufficient timestamp evidence to verify 4h cadence (need at least "
                "one within-session ~4h interval)."
            )

        # Exclude overnight (~18-20h) and weekend (~48-68h) closures.
        intraday_deltas = [d for d in deltas if d <= 43200]
        if not intraday_deltas:
            raise ValueError(
                f"Bars tagged timeframe='4h' (source={data[0].source!r}) have "
                f"insufficient timestamp evidence to verify 4h cadence (min spacing "
                f"{min(deltas) / 3600.0:.2f}h, no within-session ~4h intervals)."
            )

        median_intraday = statistics.median(intraday_deltas)
        if median_intraday < 13500 or median_intraday > 15300:
            raise ValueError(
                f"Bars tagged timeframe='4h' (source={data[0].source!r}) have "
                f"within-session spacing {median_intraday / 3600.0:.2f}h rather than 4h."
            )

    def _empty_result(
        self,
        name: str,
        *,
        timeframe: str = "1d",
        market: str | None = None,
        periods_per_year: float | None = None,
        risk_free_rate: float = 0.04,
        benchmark_return: float | None = None,
    ) -> BacktestResult:
        metrics = compute_metrics(
            [],
            [],
            self._initial_capital,
            risk_free_rate=risk_free_rate,
            timeframe=timeframe,
            market=market,
            periods_per_year=periods_per_year,
            benchmark_return=benchmark_return,
        )
        return BacktestResult(
            strategy_name=name, symbol="", start_date="", end_date="",
            initial_capital=self._initial_capital, final_value=self._initial_capital,
            metrics=metrics, equity_curve=[], trades=[],
        )
