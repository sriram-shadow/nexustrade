"""Backtest report generation.

Formats canonical BacktestMetrics without duplicating calculations.
"""

from __future__ import annotations

from nexustrade.backtest.engine import BacktestResult


def _fmt_ratio(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def _fmt_pct(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}%"


def format_report(result: BacktestResult) -> str:
    """Format a backtest result into a human-readable text report."""
    m = result.metrics
    market_label = m.market or "unspecified (252d baseline)"
    lines = [
        f"{'=' * 60}",
        f"Backtest Report: {result.strategy_name}",
        f"{'=' * 60}",
        f"Symbol:           {result.symbol}",
        f"Timeframe/Market: {m.timeframe} / {market_label} ({m.periods_per_year:g} periods/yr, Rf "
        f"{m.risk_free_rate * 100.0:.2f}%)",
        f"Period:           {result.start_date[:10]} to {result.end_date[:10]}",
        f"Initial Capital:  ${result.initial_capital:,.2f}",
        f"Final Value:      ${result.final_value:,.2f}",
        "",
        "--- Performance ---",
        f"Total Return:     {_fmt_pct(m.total_return_pct)}",
        f"Annual Return:    {_fmt_pct(m.annualized_return_pct)}",
        f"Sharpe Ratio:     {_fmt_ratio(m.sharpe_ratio)}",
        f"Sortino Ratio:    {_fmt_ratio(m.sortino_ratio)}",
        f"Calmar Ratio:     {_fmt_ratio(m.calmar_ratio)}",
        f"Max Drawdown:     {_fmt_pct(m.max_drawdown_pct)}",
        f"Volatility:       {_fmt_pct(m.volatility_pct)}",
        "",
        "--- Trading ---",
        f"Total Trades:     {m.total_trades}",
        f"Trade Freq / Yr:  {_fmt_ratio(m.trade_frequency_per_year, 1)}",
        f"Win Rate:         {_fmt_pct(m.win_rate_pct)}",
        f"Expectancy/Trade: ${m.expectancy:,.2f} ({_fmt_pct(m.expectancy_pct)} of initial cap)",
        f"Avg Trade Return: {_fmt_pct(m.avg_trade_pct)}",
        f"Profit Factor:    {_fmt_ratio(m.profit_factor)}",
        f"Avg Win:          ${m.avg_win:,.2f}",
        f"Avg Loss:         ${m.avg_loss:,.2f}",
        f"Best Trade:       ${m.best_trade:,.2f}",
        f"Worst Trade:      ${m.worst_trade:,.2f}",
        f"Avg Holding:      {m.avg_holding_period_days:.1f} days",
    ]
    if m.benchmark_return is not None:
        lines.extend([
            "",
            "--- Benchmark (Buy & Hold) ---",
            f"Benchmark Return: {_fmt_pct(m.benchmark_return_pct)}",
            f"Excess Return:    {_fmt_pct(m.excess_return_pct)}",
        ])
    lines.append(f"{'=' * 60}")
    return "\n".join(lines)
