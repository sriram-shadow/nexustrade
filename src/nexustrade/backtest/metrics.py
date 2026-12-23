"""Canonical backtest performance metrics and timeframe-aware annualization.

All internal fractional metrics (returns, drawdown, volatility, win rate,
average trade return) are stored as decimal fractions (for example, ``0.10``
means ``10%``). Percentage convenience properties and serialized ``*_pct``
fields are derived strictly from those decimal fields.

Undefined ratios (for example, Sharpe when volatility is zero, Sortino when
downside deviation is zero, Calmar when drawdown is zero, Profit Factor when
winning trades have zero losses, or annualized metrics when fewer than two
return periods are observed) are represented explicitly as ``None`` rather than
``inf``, ``nan``, or misleading zeros.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

# Supported timeframe durations in minutes (exchange-agnostic canonical bar sizes).
_TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "2m": 2,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
}

# Market session conventions: (trading_days_per_year, trading_minutes_per_day).
# Note: Only continuous 24h markets (1440 min/day) divide cleanly into 4h bars
# (6 bars/day = 1560/yr for 24/5, 2190/yr for 24/7). Exchange-session equity
# markets (375m NSE, 390m US) do not divide evenly by 240m and providers
# disagree (for example, TradingView emits 2 session-aligned bars/day with a
# partial closing bar, Yahoo returns unresampled 1h bars, and OpenBB returns
# daily bars), so session/unspecified 4h requires an explicit periods_per_year.
_MARKET_CONVENTIONS: dict[str, tuple[float, float]] = {
    "us_equity": (252.0, 390.0),      # 09:30-16:00 ET (6.5h)
    "options": (252.0, 390.0),
    "india_equity": (252.0, 375.0),   # 09:15-15:30 IST (6.25h)
    "india_fno": (252.0, 375.0),
    "forex": (260.0, 1440.0),         # ~24/5 continuous market (6 * 4h/day = 1560/yr)
    "precious_metals": (260.0, 1440.0),
    "commodity": (260.0, 1440.0),
    "crypto": (365.0, 1440.0),        # 24/7 continuous market (6 * 4h/day = 2190/yr)
}

_CONTINUOUS_24H_MARKETS = frozenset({
    "forex",
    "precious_metals",
    "commodity",
    "crypto",
})

# Conservative fallback when market is unspecified: 252 trading days, 6.5h/day.
_DEFAULT_MARKET_CONVENTION: tuple[float, float] = (252.0, 390.0)

_MIN_ANNUALIZATION_PERIODS = 2


def resolve_annualization_periods(
    timeframe: str = "1d",
    market: str | None = None,
    periods_per_year: float | None = None,
) -> tuple[float, float]:
    """Return ``(periods_per_year, bars_per_day)`` for a timeframe and market.

    If ``periods_per_year`` is explicitly supplied, it takes precedence and
    ``bars_per_day`` is derived against the market's trading-days-per-year
    convention (or ``252`` if market is omitted).
    """
    norm_market = market.strip().lower() if isinstance(market, str) and market.strip() else None
    days_per_year, minutes_per_day = _MARKET_CONVENTIONS.get(
        norm_market or "", _DEFAULT_MARKET_CONVENTION
    )

    if periods_per_year is not None:
        if (
            isinstance(periods_per_year, bool)
            or not isinstance(periods_per_year, (int, float))
            or not math.isfinite(float(periods_per_year))
            or float(periods_per_year) <= 0
        ):
            raise ValueError("periods_per_year must be a finite positive number")
        ppy = float(periods_per_year)
        return ppy, ppy / days_per_year

    tf = timeframe.strip()
    if tf == "1d":
        return days_per_year, 1.0
    if tf in {"1w", "1wk"}:
        return 52.0, 52.0 / days_per_year
    if tf == "1M":
        return 12.0, 12.0 / days_per_year
    if tf in _TIMEFRAME_MINUTES:
        tf_minutes = _TIMEFRAME_MINUTES[tf]
        if tf == "4h" and (norm_market is None or norm_market not in _CONTINUOUS_24H_MARKETS):
            raise ValueError(
                f"Automatic '4h' annualization is unsupported for market={market!r}: "
                "exchange equity sessions (375m NSE / 390m US) do not divide evenly "
                "into 240m bars and providers emit incompatible cadences (e.g. 2 "
                "session-aligned bars/day = 504/yr with a partial close vs unresampled "
                "1h or daily bars). Pass an explicit periods_per_year."
            )
        bars_per_day = minutes_per_day / tf_minutes
        return bars_per_day * days_per_year, bars_per_day

    raise ValueError(
        f"Unsupported timeframe {timeframe!r} for automatic annualization; "
        "pass an explicit periods_per_year"
    )


@dataclass
class BacktestMetrics:
    """Canonical backtest performance metrics (single source of truth).

    Fractional metrics use decimal units (``0.10`` == ``10%``).
    """

    total_return: float = 0.0
    annualized_return: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    max_drawdown: float = 0.0
    max_drawdown_duration_bars: int = 0
    max_drawdown_duration_days: float = 0.0
    volatility: float = 0.0
    expectancy: float = 0.0
    avg_trade_return: float | None = 0.0
    profit_factor: float | None = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    avg_holding_period_days: float = 0.0
    trade_frequency_per_year: float | None = None
    benchmark_return: float | None = None
    excess_return: float | None = None
    timeframe: str = "1d"
    market: str | None = None
    periods_per_year: float = 252.0
    risk_free_rate: float = 0.04
    initial_capital: float | None = None
    observation_periods: int = 0
    years_covered: float = 0.0

    # -- Convenience compatibility & percentage properties -----------------

    @property
    def total_return_pct(self) -> float:
        return self.total_return * 100.0

    @property
    def annualized_return_pct(self) -> float | None:
        return (
            self.annualized_return * 100.0
            if self.annualized_return is not None
            else None
        )

    @property
    def max_drawdown_pct(self) -> float:
        return self.max_drawdown * 100.0

    @property
    def volatility_pct(self) -> float:
        return self.volatility * 100.0

    @property
    def win_rate_pct(self) -> float:
        return self.win_rate * 100.0

    @property
    def avg_trade_pct(self) -> float | None:
        return (
            self.avg_trade_return * 100.0
            if self.avg_trade_return is not None
            else None
        )

    @property
    def expectancy_pct(self) -> float | None:
        """Monetary expectancy per trade expressed as a percentage of initial_capital."""
        if self.total_trades == 0:
            return 0.0
        if self.initial_capital is None or self.initial_capital <= 0:
            return None
        return (self.expectancy / self.initial_capital) * 100.0

    @property
    def benchmark_return_pct(self) -> float | None:
        return (
            self.benchmark_return * 100.0
            if self.benchmark_return is not None
            else None
        )

    @property
    def excess_return_pct(self) -> float | None:
        return (
            self.excess_return * 100.0
            if self.excess_return is not None
            else None
        )

    @property
    def num_trades(self) -> int:
        return self.total_trades

    def to_dict(self) -> dict[str, Any]:
        """Serialize canonical fields plus derived percentage/compat fields."""
        data = asdict(self)
        data.update({
            "total_return_pct": self.total_return_pct,
            "annualized_return_pct": self.annualized_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "volatility_pct": self.volatility_pct,
            "win_rate_pct": self.win_rate_pct,
            "avg_trade_pct": self.avg_trade_pct,
            "expectancy_pct": self.expectancy_pct,
            "benchmark_return_pct": self.benchmark_return_pct,
            "excess_return_pct": self.excess_return_pct,
            "num_trades": self.num_trades,
        })
        return data


def _validate_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def compute_metrics(
    equity_curve: list[float],
    trades: list[dict[str, Any]],
    initial_capital: float = 100000.0,
    trading_days_per_year: int | None = None,
    risk_free_rate: float = 0.04,
    *,
    timeframe: str = "1d",
    market: str | None = None,
    periods_per_year: float | None = None,
    benchmark_return: float | None = None,
) -> BacktestMetrics:
    """Compute canonical metrics from an equity curve and completed trade list.

    Parameters
    ----------
    equity_curve:
        Portfolio values starting with initial equity (``len >= 2`` yields
        ``len - 1`` return periods).
    trades:
        Completed trade dicts containing ``pnl`` (and optionally ``qty``,
        ``price``, ``commission``, ``entry_date``, ``exit_date``).
    initial_capital:
        Starting portfolio value (must be finite and positive).
    trading_days_per_year:
        Legacy explicit override for periods per year (used if ``periods_per_year``
        is omitted). Prefer ``timeframe`` + ``market`` or ``periods_per_year``.
    risk_free_rate:
        Annualized risk-free rate as a decimal fraction (default ``0.04``).
    timeframe:
        Bar timeframe (``"1m"``, ``"5m"``, ``"15m"``, ``"30m"``, ``"1h"``,
        ``"4h"``, ``"1d"``, ``"1w"``, ``"1wk"``, ``"1M"``).
    market:
        Optional market identifier (``"india_equity"``, ``"us_equity"``,
        ``"forex"``, ``"precious_metals"``, ``"crypto"``, etc.).
    periods_per_year:
        Explicit annualization periods per year (overrides ``timeframe``/``market``).
    benchmark_return:
        Optional buy-and-hold total return (decimal) over the same period.
    """
    cap = _validate_finite_number(initial_capital, "initial_capital")
    if cap <= 0:
        raise ValueError("initial_capital must be positive")
    rf_annual = _validate_finite_number(risk_free_rate, "risk_free_rate")

    explicit_ppy = periods_per_year
    if explicit_ppy is None and trading_days_per_year is not None:
        explicit_ppy = float(trading_days_per_year)
    resolved_ppy, bars_per_day = resolve_annualization_periods(
        timeframe=timeframe,
        market=market,
        periods_per_year=explicit_ppy,
    )

    validated_curve = [
        _validate_finite_number(v, f"equity_curve[{idx}]")
        for idx, v in enumerate(equity_curve)
    ]

    metrics = BacktestMetrics(
        timeframe=timeframe,
        market=market,
        periods_per_year=resolved_ppy,
        risk_free_rate=rf_annual,
        initial_capital=cap,
    )

    if benchmark_return is not None:
        bench = _validate_finite_number(benchmark_return, "benchmark_return")
        metrics.benchmark_return = bench

    # Trade metrics are computed even if equity curve is short, provided trades
    # are valid, or empty when no trades occurred.
    _populate_trade_metrics(metrics, trades)

    if len(validated_curve) < 2:
        if metrics.benchmark_return is not None:
            metrics.excess_return = metrics.total_return - metrics.benchmark_return
        return metrics

    n_periods = len(validated_curve) - 1
    years_covered = n_periods / resolved_ppy
    metrics.observation_periods = n_periods
    metrics.years_covered = years_covered

    final_equity = validated_curve[-1]
    metrics.total_return = (final_equity - cap) / cap

    if metrics.benchmark_return is not None:
        metrics.excess_return = metrics.total_return - metrics.benchmark_return

    # Running peak drawdown and contiguous underwater bar duration.
    peak = validated_curve[0]
    max_dd = 0.0
    max_dd_bars = 0
    current_dd_start = 0

    for i, value in enumerate(validated_curve):
        if value >= peak:
            peak = value
            current_dd_start = i
        else:
            duration = i - current_dd_start
            if duration > max_dd_bars:
                max_dd_bars = duration
        if peak > 0:
            dd = max(0.0, (peak - value) / peak)
            if dd > max_dd:
                max_dd = dd

    metrics.max_drawdown = max_dd
    metrics.max_drawdown_duration_bars = max_dd_bars
    metrics.max_drawdown_duration_days = (
        max_dd_bars / bars_per_day if bars_per_day > 0 else 0.0
    )

    # Annualization requires at least 2 return observations.
    if n_periods < _MIN_ANNUALIZATION_PERIODS:
        return metrics

    if years_covered > 0:
        metrics.trade_frequency_per_year = metrics.total_trades / years_covered

    # Annualized return (guarded against non-positive terminal equity & overflow).
    if final_equity <= 0:
        metrics.annualized_return = -1.0
    elif years_covered > 0:
        ratio = final_equity / cap
        exponent = 1.0 / years_covered
        try:
            ann = math.pow(ratio, exponent) - 1.0
            if math.isfinite(ann):
                metrics.annualized_return = ann
        except OverflowError:
            metrics.annualized_return = None

    # Period returns for volatility, Sharpe, and Sortino.
    period_returns = [
        (validated_curve[i] - validated_curve[i - 1]) / validated_curve[i - 1]
        for i in range(1, len(validated_curve))
        if validated_curve[i - 1] > 0
    ]

    if len(period_returns) >= _MIN_ANNUALIZATION_PERIODS:
        n_ret = len(period_returns)
        mean_return = sum(period_returns) / n_ret
        variance = sum((r - mean_return) ** 2 for r in period_returns) / (n_ret - 1)
        period_vol = math.sqrt(variance)
        metrics.volatility = period_vol * math.sqrt(resolved_ppy)

        period_rf = rf_annual / resolved_ppy
        if period_vol > 0:
            sharpe = ((mean_return - period_rf) / period_vol) * math.sqrt(resolved_ppy)
            if math.isfinite(sharpe):
                metrics.sharpe_ratio = sharpe

        # Sortino ratio uses full-period target downside deviation (MAR = period_rf)
        # independently of total return volatility: constant below-MAR return streams
        # have zero total volatility (Sharpe=None) yet positive downside deviation.
        downside_sq = [min(0.0, r - period_rf) ** 2 for r in period_returns]
        downside_dev = math.sqrt(sum(downside_sq) / n_ret)
        if downside_dev > 0:
            sortino = ((mean_return - period_rf) / downside_dev) * math.sqrt(resolved_ppy)
            if math.isfinite(sortino):
                metrics.sortino_ratio = sortino

    # Calmar ratio: annualized_return / max_drawdown (when drawdown > 0).
    if metrics.annualized_return is not None and max_dd > 0:
        calmar = metrics.annualized_return / max_dd
        if math.isfinite(calmar):
            metrics.calmar_ratio = calmar

    return metrics


def _populate_trade_metrics(
    metrics: BacktestMetrics,
    trades: list[dict[str, Any]],
) -> None:
    if not trades:
        metrics.profit_factor = 0.0
        metrics.avg_trade_return = 0.0
        return

    pnls: list[float] = []
    trade_returns: list[float] = []
    all_have_basis = True
    holding_days: list[float] = []

    for idx, t in enumerate(trades):
        if "pnl" not in t or t["pnl"] is None:
            raise ValueError(f"Trade {idx} is missing finite pnl")
        pnl = _validate_finite_number(t["pnl"], f"trades[{idx}].pnl")
        pnls.append(pnl)

        # Require deployed-capital entry details on every trade before computing
        # avg_trade_return; never mix denominators or invent initial_capital.
        qty = t.get("qty")
        price = t.get("price")
        entry_comm = t.get("commission") or 0.0
        if (
            qty is not None
            and price is not None
            and not isinstance(qty, bool)
            and not isinstance(price, bool)
        ):
            qty_f = _validate_finite_number(qty, f"trades[{idx}].qty")
            price_f = _validate_finite_number(price, f"trades[{idx}].price")
            comm_f = _validate_finite_number(entry_comm, f"trades[{idx}].commission")
            if qty_f <= 0 or price_f <= 0 or comm_f < 0:
                raise ValueError(
                    f"trades[{idx}] must have positive qty and price and non-negative commission"
                )
            basis = qty_f * price_f + comm_f
            trade_returns.append(pnl / basis)
        else:
            all_have_basis = False

        if "entry_date" in t and "exit_date" in t and t["entry_date"] and t["exit_date"]:
            try:
                entry_dt = datetime.fromisoformat(str(t["entry_date"]))
                exit_dt = datetime.fromisoformat(str(t["exit_date"]))
                holding_days.append(max(0.0, (exit_dt - entry_dt).total_seconds() / 86400.0))
            except (TypeError, ValueError):
                pass

    total = len(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]

    metrics.total_trades = total
    metrics.winning_trades = len(wins)
    metrics.losing_trades = len(losses)
    metrics.win_rate = len(wins) / total
    metrics.expectancy = sum(pnls) / total
    metrics.avg_trade_return = (
        sum(trade_returns) / total if all_have_basis and len(trade_returns) == total else None
    )

    if wins:
        metrics.avg_win = sum(wins) / len(wins)
        metrics.best_trade = max(wins)

    if losses:
        metrics.avg_loss = sum(losses) / len(losses)
        metrics.worst_trade = min(losses)

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    if gross_loss > 0:
        metrics.profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        # Undefined when there are winning trades and zero losses.
        metrics.profit_factor = None
    else:
        metrics.profit_factor = 0.0

    if holding_days:
        metrics.avg_holding_period_days = sum(holding_days) / len(holding_days)
