"""Deterministic Phase 10 Strategy Evaluation & Multi-Strategy Comparison Engine.

Reuses Phase 1 BacktestEngine (next-bar-open simulation with explicit fees,
slippage, spread, and protective exits), Phase 3 IndicatorEngine, Phase 4
StrategyRegistry/YAML strategies, and Phase 6 MarketContextAnalyzer thresholds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.backtest.engine import BacktestEngine, BacktestResult
from nexustrade.backtest.metrics import resolve_annualization_periods
from nexustrade.context.analyzer import CONTEXT_SPECS
from nexustrade.context.models import ContextConfig
from nexustrade.core.models import OHLCV
from nexustrade.evaluation.models import (
    BenchmarkCaseSummary,
    EvaluationCostConfig,
    EvaluationMetricsSummary,
    RankedStrategyEntry,
    RankingCriteria,
    RegimePerformance,
    StrategyComparisonReport,
    StrategyEvaluationRecord,
    StrategySpec,
)
from nexustrade.evaluation.store import EvaluationStore
from nexustrade.indicators import IndicatorEngine
from nexustrade.runtime.backtest_runner import make_yaml_strategy_fn
from nexustrade.strategy.base import BaseStrategy, StrategyConfig
from nexustrade.strategy.engine import YAMLStrategy
from nexustrade.strategy.parser import parse_strategy, parse_strategy_from_dict
from nexustrade.strategy.registry import StrategyRegistry


def _dt_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _fingerprint_bars(bars: Sequence[OHLCV]) -> str:
    h = hashlib.sha256()
    for b in bars:
        line = (
            f"{b.symbol}|{b.timeframe}|{b.timestamp.isoformat()}|"
            f"{b.open:.8f}|{b.high:.8f}|{b.low:.8f}|{b.close:.8f}|{b.volume:.8f}\n"
        )
        h.update(line.encode("utf-8"))
    return h.hexdigest()[:16]


def _normalize_bar_utc(bar: OHLCV) -> OHLCV:
    """Return a copy of *bar* with timestamp guaranteed timezone-aware in UTC."""
    ts = bar.timestamp
    ts_utc = _dt_utc(ts)
    if ts is ts_utc or (
        ts.tzinfo is not None
        and ts.utcoffset() == UTC.utcoffset(None)
    ):
        return bar
    if dataclasses.is_dataclass(bar):
        return dataclasses.replace(bar, timestamp=ts_utc)
    return OHLCV(
        timestamp=ts_utc,
        open=bar.open,
        high=bar.high,
        low=bar.low,
        close=bar.close,
        volume=bar.volume,
        symbol=bar.symbol,
        timeframe=bar.timeframe,
        source=bar.source,
        metadata=dict(getattr(bar, "metadata", {}) or {}),
    )


def _filter_and_validate_slice(
    bars: Sequence[OHLCV],
    *,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
) -> list[OHLCV]:
    """Normalize timestamps to UTC, slice causally within [start_date, end_date], and validate."""
    if not bars:
        return []
    awareness = {
        b.timestamp.tzinfo is not None and b.timestamp.utcoffset() is not None
        for b in bars
    }
    if len(awareness) > 1:
        raise ValueError("Bar timestamps cannot mix timezone-aware and naive values")
    normalized = [_normalize_bar_utc(b) for b in bars]
    ordered = sorted(normalized, key=lambda b: b.timestamp)
    start_utc = _dt_utc(start_date) if start_date is not None else None
    end_utc = _dt_utc(end_date) if end_date is not None else None
    if start_utc is not None and end_utc is not None and start_utc > end_utc:
        raise ValueError("start_date cannot be after end_date")

    clipped: list[OHLCV] = []
    for bar in ordered:
        ts_utc = bar.timestamp
        if start_utc is not None and ts_utc < start_utc:
            continue
        if end_utc is not None and ts_utc > end_utc:
            continue
        clipped.append(bar)
    if clipped:
        BacktestEngine._validate_data(clipped)
    return clipped


def _label_bar_regimes(
    bars: Sequence[OHLCV],
    *,
    indicator_engine: IndicatorEngine,
    ctx_config: ContextConfig,
) -> tuple[list[str], list[str], str, str]:
    """Assign causal bar-level trend and volatility regimes using Phase 6 thresholds."""
    if not bars:
        return [], [], "unavailable", "unavailable"
    res = indicator_engine.compute(bars, CONTEXT_SPECS)
    adx_ser = res.series.get("adx", [None] * len(bars))
    ema21_ser = res.series.get("ema_21", [None] * len(bars))
    ema50_ser = res.series.get("ema_50", [None] * len(bars))
    atr_ser = res.series.get("atr", [None] * len(bars))

    trend_labels: list[str] = []
    vol_labels: list[str] = []
    for i, bar in enumerate(bars):
        adx_v = adx_ser[i] if i < len(adx_ser) else None
        e21_v = ema21_ser[i] if i < len(ema21_ser) else None
        e50_v = ema50_ser[i] if i < len(ema50_ser) else None
        atr_v = atr_ser[i] if i < len(atr_ser) else None

        if (
            adx_v is None
            or e21_v is None
            or e50_v is None
            or not (math.isfinite(adx_v) and math.isfinite(e21_v) and math.isfinite(e50_v))
        ):
            trend_labels.append("warmup_unavailable")
        elif adx_v >= ctx_config.adx_trending_threshold:
            trend_labels.append("trending_bullish" if e21_v >= e50_v else "trending_bearish")
        else:
            trend_labels.append("ranging")

        if atr_v is None or not math.isfinite(atr_v) or bar.close <= 0.0:
            vol_labels.append("unavailable")
        else:
            atr_pct = (atr_v / bar.close) * 100.0
            if atr_pct < ctx_config.low_atr_pct:
                vol_labels.append("low")
            elif atr_pct >= ctx_config.high_atr_pct:
                vol_labels.append("high")
            else:
                vol_labels.append("normal")

    non_warm_trend = [lbl for lbl in trend_labels if lbl != "warmup_unavailable"]
    dominant_trend = (
        max(set(non_warm_trend), key=non_warm_trend.count)
        if non_warm_trend
        else "unavailable"
    )
    valid_vols = [lbl for lbl in vol_labels if lbl != "unavailable"]
    dominant_vol = (
        max(set(valid_vols), key=valid_vols.count) if valid_vols else "unavailable"
    )
    return trend_labels, vol_labels, dominant_trend, dominant_vol


def _attribute_trades_by_regime(
    bars: Sequence[OHLCV],
    trades: Sequence[dict[str, Any]],
    bar_regimes: Sequence[str],
    *,
    min_regime_trades: int = 5,
) -> list[RegimePerformance]:
    """Attribute completed trades strictly to their signal bar's causal regime."""
    bar_counts: dict[str, int] = defaultdict(int)
    for lbl in bar_regimes:
        bar_counts[lbl] += 1

    grouped: dict[str, list[float]] = defaultdict(list)
    for trade in trades:
        sig_idx = trade.get("signal_bar_index")
        if not isinstance(sig_idx, int) or not (0 <= sig_idx < len(bar_regimes)):
            sig_idx = trade.get("bar_index")
        regime = (
            bar_regimes[sig_idx]
            if isinstance(sig_idx, int) and 0 <= sig_idx < len(bar_regimes)
            else "unavailable"
        )
        grouped[regime].append(float(trade["pnl"]))

    all_regimes = sorted(
        set(bar_counts.keys()) | set(grouped.keys()),
        key=lambda r: (r == "warmup_unavailable", r == "unavailable", -bar_counts.get(r, 0), r),
    )
    breakdown: list[RegimePerformance] = []
    for regime in all_regimes:
        pnls = grouped.get(regime, [])
        n_trades = len(pnls)
        if n_trades == 0:
            breakdown.append(
                RegimePerformance(
                    regime=regime,
                    bar_count=bar_counts.get(regime, 0),
                    trades=0,
                    insufficient_sample=True,
                )
            )
            continue
        wins = [p for p in pnls if p > 0.0]
        losses = [p for p in pnls if p < 0.0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        pf = round(gross_win / gross_loss, 4) if gross_loss > 0.0 else None
        wr = len(wins) / n_trades
        breakdown.append(
            RegimePerformance(
                regime=regime,
                bar_count=bar_counts.get(regime, 0),
                trades=n_trades,
                winning_trades=len(wins),
                losing_trades=len(losses),
                win_rate=round(wr, 6),
                win_rate_pct=round(wr * 100.0, 2),
                total_pnl=round(sum(pnls), 4),
                profit_factor=pf,
                expectancy=round(sum(pnls) / n_trades, 4),
                insufficient_sample=n_trades < min_regime_trades,
            )
        )
    return breakdown


def _compute_cost_and_exposure(
    bars: Sequence[OHLCV],
    result: BacktestResult,
    cost_config: EvaluationCostConfig,
) -> tuple[
    float, float, float, float | None, float | None, float | None, float | None, float | None
]:
    """
    Derive exact commissions, spread+slippage cost drag, gross return, exposure, holding bars, and
    R-multiple.
    """
    half_cost_rate = cost_config.spread_pct / 2.0 + cost_config.slippage_pct
    total_comm = 0.0
    total_slip_spread = 0.0
    r_multiples: list[float] = []
    all_have_stops = bool(result.trades)

    ts_to_idx = {bar.timestamp.isoformat(): idx for idx, bar in enumerate(bars)}
    exposed_bars: set[int] = set()
    holding_bars_list: list[int] = []

    for trade in result.trades:
        qty = float(trade.get("qty", 0.0))
        entry_px = float(trade.get("price", 0.0))
        exit_px = float(trade.get("exit_price", 0.0))
        entry_comm = float(trade.get("commission", 0.0) or 0.0)
        exit_comm = float(trade.get("exit_commission", 0.0) or 0.0)
        total_comm += entry_comm + exit_comm

        if half_cost_rate > 0.0 and qty > 0.0:
            raw_entry = entry_px / (1.0 + half_cost_rate)
            raw_exit = exit_px / (1.0 - half_cost_rate)
            total_slip_spread += qty * ((entry_px - raw_entry) + (raw_exit - exit_px))

        stop_px = trade.get("stop_loss_price")
        if (
            stop_px is not None
            and not isinstance(stop_px, bool)
            and math.isfinite(float(stop_px))
            and float(stop_px) < entry_px
            and qty > 0.0
        ):
            planned_risk = qty * (entry_px - float(stop_px))
            r_multiples.append(float(trade["pnl"]) / planned_risk)
        else:
            all_have_stops = False

        entry_idx = trade.get("bar_index")
        if not isinstance(entry_idx, int):
            entry_idx = ts_to_idx.get(str(trade.get("entry_date", "")))
        exit_idx = ts_to_idx.get(str(trade.get("exit_date", "")))
        if isinstance(entry_idx, int) and isinstance(exit_idx, int) and bars:
            entry_c = max(0, min(entry_idx, len(bars) - 1))
            exit_c = max(entry_c, min(exit_idx, len(bars) - 1))
            exit_reason = str(trade.get("exit_reason", ""))
            # strategy_signal exits at exit_idx open; intrabar/end_of_data hold through exit_idx
            end_inclusive = exit_c if exit_reason != "strategy_signal" else max(entry_c, exit_c - 1)
            for idx in range(entry_c, end_inclusive + 1):
                exposed_bars.add(idx)
            holding_bars_list.append(max(1, end_inclusive - entry_c + 1))

    total_costs = total_comm + total_slip_spread
    if bars:
        net_pnl_total = result.final_value - cost_config.initial_capital
        gross_return: float | None = (net_pnl_total + total_costs) / cost_config.initial_capital
        exposure_fraction: float | None = len(exposed_bars) / len(bars)
    else:
        gross_return = None
        exposure_fraction = None

    avg_holding_bars = (
        round(sum(holding_bars_list) / len(holding_bars_list), 4)
        if holding_bars_list
        else None
    )
    avg_r = (
        round(sum(r_multiples) / len(r_multiples), 4)
        if all_have_stops and r_multiples
        else None
    )
    return (
        round(total_comm, 6),
        round(total_slip_spread, 6),
        round(total_costs, 6),
        gross_return,
        exposure_fraction,
        avg_holding_bars,
        avg_r,
        round((total_costs / cost_config.initial_capital) * 100.0, 4) if bars else None,
    )


def _build_metrics_summary(
    *,
    bars: Sequence[OHLCV],
    result: BacktestResult,
    cost_config: EvaluationCostConfig,
    criteria: RankingCriteria,
) -> EvaluationMetricsSummary:
    bm = result.metrics
    n_trades = bm.total_trades
    n_bars = len(bars)
    unavailable: list[str] = []
    reasons: dict[str, str] = {}

    (
        total_comm,
        total_slip,
        total_costs,
        gross_ret,
        exp_frac,
        avg_hold_bars,
        avg_r,
        cost_drag_pct,
    ) = _compute_cost_and_exposure(bars, result, cost_config)

    if n_bars < 2:
        unavailable.extend(
            ["net_return", "gross_return", "max_drawdown", "volatility", "annualized_return"]
        )
        reasons["insufficient_bars"] = f"Need at least 2 bars (observed {n_bars})."
        return EvaluationMetricsSummary(
            total_commissions=total_comm,
            total_slippage_and_spread=total_slip,
            total_trading_costs=total_costs,
            bars_evaluated=n_bars,
            periods_per_year=bm.periods_per_year,
            sample_size_sufficient=False,
            min_trades_required=criteria.min_trades_for_significance,
            insufficient_sample_reason=(
                f"Insufficient bars ({n_bars} < {criteria.min_bars_required}) and 0 closed trades."
            ),
            unavailable_metrics=sorted(set(unavailable)),
            unavailable_reasons=reasons,
        )

    win_rate = round(bm.win_rate, 6) if n_trades > 0 else None
    win_rate_pct = round(bm.win_rate_pct, 2) if n_trades > 0 else None
    expectancy = round(bm.expectancy, 4) if n_trades > 0 else None
    expectancy_pct = (
        round(bm.expectancy_pct, 4)
        if (n_trades > 0 and bm.expectancy_pct is not None)
        else None
    )
    avg_win = round(bm.avg_win, 4) if bm.winning_trades > 0 else None
    avg_loss = round(bm.avg_loss, 4) if bm.losing_trades > 0 else None
    profit_factor = (
        round(bm.profit_factor, 4)
        if (n_trades > 0 and bm.profit_factor is not None)
        else None
    )
    avg_rr = (
        round(bm.avg_win / abs(bm.avg_loss), 4)
        if bm.winning_trades > 0 and bm.losing_trades > 0 and abs(bm.avg_loss) > 0
        else None
    )
    avg_hold_days = (
        round(bm.avg_holding_period_days, 4) if n_trades > 0 else None
    )

    # Track unavailable metrics explicitly (never silently replace with zero)
    if n_trades == 0:
        for name in (
            "win_rate",
            "profit_factor",
            "expectancy_per_trade",
            "avg_win",
            "avg_loss",
            "avg_risk_reward",
            "avg_r_multiple",
            "avg_holding_period_days",
            "avg_holding_bars",
        ):
            unavailable.append(name)
            reasons[name] = "Zero completed trades generated."
    else:
        if bm.winning_trades == 0:
            unavailable.append("avg_win")
            reasons["avg_win"] = "No winning trades occurred."
            unavailable.append("avg_risk_reward")
            reasons["avg_risk_reward"] = "Requires at least one winning and one losing trade."
        if bm.losing_trades == 0:
            for name in ("avg_loss", "profit_factor", "avg_risk_reward"):
                unavailable.append(name)
                reasons[name] = "Zero losing trades occurred (ratio undefined without losses)."
        if avg_r is None:
            unavailable.append("avg_r_multiple")
            reasons["avg_r_multiple"] = "Not all trades supplied protective stop-loss levels."

    if bm.sharpe_ratio is None:
        unavailable.append("sharpe_ratio")
        reasons["sharpe_ratio"] = "Zero return volatility or fewer than 2 return periods."
    if bm.sortino_ratio is None:
        unavailable.append("sortino_ratio")
        reasons["sortino_ratio"] = (
            "Zero downside deviation below risk-free threshold or insufficient periods."
        )
    if bm.calmar_ratio is None:
        unavailable.append("calmar_ratio")
        reasons["calmar_ratio"] = "Zero maximum drawdown or insufficient annualized return history."
    if bm.annualized_return is None:
        unavailable.append("annualized_return")
        reasons["annualized_return"] = "Fewer than 2 return observations."

    sample_ok = (
        n_trades >= criteria.min_trades_for_significance
        and n_bars >= criteria.min_bars_required
    )
    sample_reason: str | None = None
    if not sample_ok:
        parts: list[str] = []
        if n_bars < criteria.min_bars_required:
            parts.append(f"bars={n_bars} < required {criteria.min_bars_required}")
        if n_trades < criteria.min_trades_for_significance:
            parts.append(
                f"trades={n_trades} < required {criteria.min_trades_for_significance}"
            )
        sample_reason = "Insufficient statistical sample: " + "; ".join(parts)

    return EvaluationMetricsSummary(
        net_return=round(bm.total_return, 6),
        net_return_pct=round(bm.total_return_pct, 4),
        gross_return=round(gross_ret, 6) if gross_ret is not None else None,
        gross_return_pct=round(gross_ret * 100.0, 4) if gross_ret is not None else None,
        total_commissions=total_comm,
        total_slippage_and_spread=total_slip,
        total_trading_costs=total_costs,
        cost_drag_pct=cost_drag_pct,
        annualized_return=round(bm.annualized_return, 6)
        if bm.annualized_return is not None
        else None,
        annualized_return_pct=round(bm.annualized_return_pct, 4)
        if bm.annualized_return_pct is not None
        else None,
        benchmark_return=round(bm.benchmark_return, 6) if bm.benchmark_return is not None else None,
        benchmark_return_pct=round(bm.benchmark_return_pct, 4)
        if bm.benchmark_return_pct is not None
        else None,
        excess_return=round(bm.excess_return, 6) if bm.excess_return is not None else None,
        excess_return_pct=round(bm.excess_return_pct, 4)
        if bm.excess_return_pct is not None
        else None,
        win_rate=win_rate,
        win_rate_pct=win_rate_pct,
        profit_factor=profit_factor,
        expectancy_per_trade=expectancy,
        expectancy_pct=expectancy_pct,
        avg_win=avg_win,
        avg_loss=avg_loss,
        avg_risk_reward=avg_rr,
        avg_r_multiple=avg_r,
        max_drawdown=round(bm.max_drawdown, 6),
        max_drawdown_pct=round(bm.max_drawdown_pct, 4),
        max_drawdown_duration_bars=bm.max_drawdown_duration_bars,
        max_drawdown_duration_days=round(bm.max_drawdown_duration_days, 2),
        volatility=round(bm.volatility, 6),
        volatility_pct=round(bm.volatility_pct, 4),
        sharpe_ratio=round(bm.sharpe_ratio, 4) if bm.sharpe_ratio is not None else None,
        sortino_ratio=round(bm.sortino_ratio, 4) if bm.sortino_ratio is not None else None,
        calmar_ratio=round(bm.calmar_ratio, 4) if bm.calmar_ratio is not None else None,
        total_trades=n_trades,
        winning_trades=bm.winning_trades,
        losing_trades=bm.losing_trades,
        trade_frequency_per_year=(
            round(bm.trade_frequency_per_year, 2)
            if bm.trade_frequency_per_year is not None
            else None
        ),
        exposure_fraction=round(exp_frac, 6) if exp_frac is not None else None,
        exposure_pct=round(exp_frac * 100.0, 2) if exp_frac is not None else None,
        avg_holding_period_days=avg_hold_days,
        avg_holding_bars=avg_hold_bars,
        bars_evaluated=n_bars,
        periods_per_year=bm.periods_per_year,
        years_covered=round(bm.years_covered, 4),
        sample_size_sufficient=sample_ok,
        min_trades_required=criteria.min_trades_for_significance,
        insufficient_sample_reason=sample_reason,
        unavailable_metrics=sorted(set(unavailable)),
        unavailable_reasons=reasons,
    )


def _build_performance_narrative(
    *,
    strategy_name: str,
    symbol: str,
    timeframe: str,
    metrics: EvaluationMetricsSummary,
    regime_breakdown: Sequence[RegimePerformance],
) -> tuple[str, list[str], list[str]]:
    """Build factual diagnostic summary explaining why the strategy succeeded or failed."""
    strengths: list[str] = []
    weaknesses: list[str] = []

    if metrics.total_trades == 0:
        why = (
            f"{strategy_name} generated 0 closed trades on {symbol} ({timeframe}) across "
            f"{metrics.bars_evaluated} bars; entry conditions were not met."
        )
        weaknesses.append("Zero trades executed; no statistical edge can be established.")
        return why, strengths, weaknesses

    net_pct = metrics.net_return_pct or 0.0
    gross_pct = metrics.gross_return_pct or 0.0
    if net_pct > 0.0:
        strengths.append(
            f"Positive net return ({net_pct:+.2f}%) over {metrics.total_trades} trades."
        )
    else:
        weaknesses.append(
            f"Negative net return ({net_pct:+.2f}%) over {metrics.total_trades} trades."
        )

    if gross_pct > 0.0 and net_pct <= 0.0:
        weaknesses.append(
            f"Positive gross return ({gross_pct:+.2f}%) was erased by trading costs "
            f"({metrics.total_trading_costs:.2f})."
        )
    elif metrics.cost_drag_pct is not None and metrics.cost_drag_pct > 2.0:
        weaknesses.append(
            f"Elevated transaction-cost drag ({metrics.cost_drag_pct:.2f}% of capital across "
            f"{metrics.total_trades} trades)."
        )

    if metrics.excess_return_pct is not None:
        if metrics.excess_return_pct > 0.0:
            strengths.append(
                f"Outperformed buy-and-hold benchmark by {metrics.excess_return_pct:+.2f}% under "
                "identical costs."
            )
        elif metrics.excess_return_pct < 0.0:
            weaknesses.append(
                f"Trailed buy-and-hold benchmark by {metrics.excess_return_pct:+.2f}%."
            )

    if metrics.profit_factor is not None:
        if metrics.profit_factor >= 1.5:
            strengths.append(
                f"Strong profit factor ({metrics.profit_factor:.2f}) with payoff ratio "
                f"{metrics.avg_risk_reward or 'n/a'}."
            )
        elif metrics.profit_factor < 1.0:
            weaknesses.append(f"Unprofitable profit factor ({metrics.profit_factor:.2f} < 1.0).")

    if metrics.sharpe_ratio is not None:
        if metrics.sharpe_ratio >= 1.0:
            strengths.append(f"Favorable Sharpe ratio ({metrics.sharpe_ratio:.2f}).")
        elif metrics.sharpe_ratio < 0.0:
            weaknesses.append(f"Negative risk-adjusted Sharpe ({metrics.sharpe_ratio:.2f}).")

    if metrics.max_drawdown_pct is not None:
        if metrics.max_drawdown_pct <= 10.0:
            strengths.append(f"Contained maximum drawdown ({metrics.max_drawdown_pct:.2f}%).")
        elif metrics.max_drawdown_pct >= 20.0:
            weaknesses.append(f"Large maximum drawdown ({metrics.max_drawdown_pct:.2f}%).")

    active_regimes = [r for r in regime_breakdown if r.trades > 0 and r.total_pnl is not None]
    if active_regimes:
        best_r = max(active_regimes, key=lambda r: float(r.total_pnl or 0.0))
        worst_r = min(active_regimes, key=lambda r: float(r.total_pnl or 0.0))
        if (best_r.total_pnl or 0.0) > 0:
            strengths.append(
                f"Best in '{best_r.regime}' regime ({best_r.trades} trades, PnL "
                f"{best_r.total_pnl:+.2f})."
            )
        if (worst_r.total_pnl or 0.0) < 0:
            weaknesses.append(
                f"Weakest in '{worst_r.regime}' regime ({worst_r.trades} trades, PnL "
                f"{worst_r.total_pnl:+.2f})."
            )

    if not metrics.sample_size_sufficient and metrics.insufficient_sample_reason:
        weaknesses.append(metrics.insufficient_sample_reason)

    pf_txt = f"{metrics.profit_factor:.2f}" if metrics.profit_factor is not None else "n/a"
    sharpe_txt = f"{metrics.sharpe_ratio:.2f}" if metrics.sharpe_ratio is not None else "n/a"
    dd_txt = f"{metrics.max_drawdown_pct:.2f}%" if metrics.max_drawdown_pct is not None else "n/a"
    why = (
        f"{strategy_name} on {symbol} ({timeframe}): net {net_pct:+.2f}% "
        f"(gross {gross_pct:+.2f}%), PF={pf_txt}, Sharpe={sharpe_txt}, "
        f"MaxDD={dd_txt}, trades={metrics.total_trades}."
    )
    if not metrics.sample_size_sufficient:
        why += (
            f" Caution: small sample ({metrics.total_trades} < {metrics.min_trades_required} "
            "trades)."
        )
    return why, strengths, weaknesses


class StrategyEvaluationEngine:
    """Reusable Phase 10 evaluation and multi-strategy comparison orchestrator."""

    def __init__(
        self,
        *,
        registry: StrategyRegistry | None = None,
        indicator_engine: IndicatorEngine | None = None,
        context_config: ContextConfig | None = None,
        store: EvaluationStore | None = None,
        custom_strategies: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._registry = registry or StrategyRegistry.default()
        self._indicator_engine = indicator_engine or IndicatorEngine()
        self._context_config = context_config or ContextConfig()
        self._store = store
        self._custom_strategies = dict(custom_strategies or {})

    def _resolve_strategy(
        self,
        spec: StrategySpec,
        *,
        timeframe: str,
        bars: Sequence[OHLCV],
        htf_bars: Sequence[OHLCV] | None = None,
        market: str | None = None,
    ) -> tuple[str, str, str, str, dict[str, Any], Any]:
        """Resolve StrategySpec into a causal BacktestEngine callback & exact config snapshot."""
        # 1. Explicit custom strategy callback (useful for deterministic unit baselines/tests)
        if spec.strategy_type and spec.strategy_type in self._custom_strategies:
            factory = self._custom_strategies[spec.strategy_type]
            label = spec.name or spec.strategy_type
            cfg_snapshot = {
                "strategy_type": spec.strategy_type,
                "params": dict(spec.params),
                "timeframe": timeframe,
            }
            cb = factory(dict(spec.params)) if spec.params else factory()
            return label, spec.strategy_type, f"custom:{spec.strategy_type}", (
                "1.0"
            ), cfg_snapshot, cb

        # 2. YAML path / inline YAML dict
        if spec.strategy_yaml or spec.yaml_dict is not None:
            definition = (
                parse_strategy_from_dict(spec.yaml_dict)
                if spec.yaml_dict is not None
                else parse_strategy(Path(spec.strategy_yaml))  # type: ignore[arg-type]
            )
            if definition.strategy_type:
                overrides = dict(spec.params)
                strat = self._registry.create_from_definition(definition, **overrides)
                if spec.name:
                    strat._config = strat.config.model_copy(update={"name": spec.name})
                if timeframe != strat.config.primary_timeframe:
                    strat._config = strat.config.model_copy(update={"primary_timeframe": timeframe})
                return (
                    strat.name,
                    strat.strategy_type,
                    strat.strategy_id,
                    strat.version,
                    strat.config.model_dump(mode="json"),
                    strat.to_backtest_fn(
                        higher_timeframe_bars=htf_bars,
                        indicator_engine=self._indicator_engine,
                        market=market,
                    ),
                )
            yaml_strat = YAMLStrategy(definition)
            cfg_snapshot = (
                definition.model_dump(mode="json")
                if hasattr(definition, "model_dump")
                else {
                    "name": definition.name,
                    "version": getattr(definition, "version", "1.0"),
                    "timeframe": timeframe,
                }
            )
            return (
                spec.name or yaml_strat.name,
                "yaml_rules",
                f"yaml:{yaml_strat.name}",
                getattr(definition, "version", "1.0"),
                cfg_snapshot,
                make_yaml_strategy_fn(
                    yaml_strat,
                    indicator_engine=self._indicator_engine,
                    higher_timeframe_bars=htf_bars,
                    higher_timeframe=spec.higher_timeframe,
                ),
            )

        # 3. Built-in Phase 4 strategy_type from StrategyRegistry
        stype = (spec.strategy_type or spec.name or "").strip().lower()
        cls = self._registry.get_class(stype)
        merged_params = dict(cls.default_params())
        merged_params.update(spec.params)
        cfg = StrategyConfig(
            name=spec.name or stype,
            primary_timeframe=timeframe,
            higher_timeframe=spec.higher_timeframe,
            allow_long=spec.allow_long,
            allow_short=spec.allow_short,
            params=merged_params,
        )
        built_strat: BaseStrategy = self._registry.create(stype, config=cfg)
        return (
            built_strat.name,
            built_strat.strategy_type,
            built_strat.strategy_id,
            built_strat.version,
            built_strat.config.model_dump(mode="json"),
            built_strat.to_backtest_fn(
                higher_timeframe_bars=htf_bars,
                indicator_engine=self._indicator_engine,
                market=market,
            ),
        )

    def evaluate_single(
        self,
        spec: StrategySpec,
        bars: Sequence[OHLCV],
        *,
        market: str | None = None,
        timeframe: str | None = None,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        cost_config: EvaluationCostConfig | None = None,
        ranking_criteria: RankingCriteria | None = None,
        benchmark_result: BacktestResult | None = None,
        persist: bool = True,
    ) -> StrategyEvaluationRecord:
        """Evaluate one strategy deterministically on a single historical slice."""
        eff_cost = cost_config or EvaluationCostConfig()
        eff_criteria = ranking_criteria or RankingCriteria()
        clipped_bars = _filter_and_validate_slice(
            bars, start_date=start_date, end_date=end_date
        )
        if not clipped_bars:
            raise ValueError("Cannot evaluate strategy on an empty OHLCV slice")
        tf = timeframe or clipped_bars[0].timeframe
        if tf != clipped_bars[0].timeframe:
            raise ValueError(
                f"Requested timeframe {tf!r} does not match bar timeframe "
                f"{clipped_bars[0].timeframe!r}"
            )
        clipped_htf = (
            _filter_and_validate_slice(
                higher_timeframe_bars,
                start_date=None,
                end_date=clipped_bars[-1].timestamp,
            )
            if higher_timeframe_bars
            else None
        )

        # Validate annualization up front (respects Phase 0.5b equity 4h protections)
        resolve_annualization_periods(
            timeframe=tf,
            market=market,
            periods_per_year=eff_cost.periods_per_year,
        )

        engine = BacktestEngine(
            initial_capital=eff_cost.initial_capital,
            commission_pct=eff_cost.commission_pct,
            slippage_pct=eff_cost.slippage_pct,
            spread_pct=eff_cost.spread_pct,
        )
        bench = benchmark_result or engine.run_buy_and_hold(
            clipped_bars,
            timeframe=tf,
            market=market,
            periods_per_year=eff_cost.periods_per_year,
            risk_free_rate=eff_cost.risk_free_rate,
        )

        s_name, s_type, s_id, s_ver, s_cfg, strat_fn = self._resolve_strategy(
            spec,
            timeframe=tf,
            bars=clipped_bars,
            htf_bars=clipped_htf,
            market=market,
        )

        result = engine.run(
            clipped_bars,
            strategy_fn=strat_fn,
            strategy_name=s_name,
            timeframe=tf,
            market=market,
            periods_per_year=eff_cost.periods_per_year,
            risk_free_rate=eff_cost.risk_free_rate,
            benchmark_return=bench.metrics.total_return,
        )

        summary = _build_metrics_summary(
            bars=clipped_bars,
            result=result,
            cost_config=eff_cost,
            criteria=eff_criteria,
        )
        trend_labels, _, dom_trend, dom_vol = _label_bar_regimes(
            clipped_bars,
            indicator_engine=self._indicator_engine,
            ctx_config=self._context_config,
        )
        regime_breakdown = _attribute_trades_by_regime(
            clipped_bars,
            result.trades,
            trend_labels,
        )
        why, strengths, weaknesses = _build_performance_narrative(
            strategy_name=s_name,
            symbol=clipped_bars[0].symbol,
            timeframe=tf,
            metrics=summary,
            regime_breakdown=regime_breakdown,
        )

        warnings: list[str] = []
        if not summary.sample_size_sufficient and summary.insufficient_sample_reason:
            warnings.append(summary.insufficient_sample_reason)
        if summary.unavailable_metrics:
            warnings.append(
                f"Unavailable metrics kept null (never zeroed): {(
                    ', '
                ).join(summary.unavailable_metrics)}"
            )

        record = StrategyEvaluationRecord(
            evaluation_id=f"eval_{uuid.uuid4().hex[:14]}",
            evaluated_at=datetime.now(UTC),
            strategy_name=s_name,
            strategy_type=s_type,
            strategy_id=s_id,
            strategy_version=s_ver,
            strategy_config=s_cfg,
            symbol=clipped_bars[0].symbol,
            market=market,
            timeframe=tf,
            higher_timeframe=spec.higher_timeframe,
            start_date=clipped_bars[0].timestamp.isoformat(),
            end_date=clipped_bars[-1].timestamp.isoformat(),
            dataset_fingerprint=_fingerprint_bars(clipped_bars),
            cost_config=eff_cost,
            metrics=summary,
            dominant_regime=dom_trend,
            volatility_regime=dom_vol,
            regime_breakdown=regime_breakdown,
            why_summary=why,
            strengths=strengths,
            weaknesses=weaknesses,
            warnings=warnings,
            paper_only=True,
            auto_activate=False,
        )
        if persist and self._store is not None:
            self._store.save_evaluation(record)
        return record

    def compare(
        self,
        strategies: Sequence[StrategySpec],
        datasets: Mapping[tuple[str, str], Sequence[OHLCV]],
        *,
        higher_timeframe_datasets: Mapping[tuple[str, str], Sequence[OHLCV]] | None = None,
        market: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        cost_config: EvaluationCostConfig | None = None,
        ranking_criteria: RankingCriteria | None = None,
        persist: bool = True,
    ) -> StrategyComparisonReport:
        """
        Compare multiple strategies across identical datasets, instruments, timeframes, and costs.
        """
        if not strategies:
            raise ValueError("At least one StrategySpec is required for comparison")
        if not datasets:
            raise ValueError("At least one historical (symbol, timeframe) dataset is required")

        eff_cost = cost_config or EvaluationCostConfig()
        eff_criteria = ranking_criteria or RankingCriteria()
        engine = BacktestEngine(
            initial_capital=eff_cost.initial_capital,
            commission_pct=eff_cost.commission_pct,
            slippage_pct=eff_cost.slippage_pct,
            spread_pct=eff_cost.spread_pct,
        )

        # Prepare validated immutable dataset slices & shared buy-and-hold benchmarks upfront
        prepared: dict[tuple[str, str], list[OHLCV]] = {}
        benchmarks_by_case: dict[tuple[str, str], BacktestResult] = {}
        benchmark_summaries: list[BenchmarkCaseSummary] = []
        fingerprints: dict[str, str] = {}
        symbols_seen: list[str] = []
        tfs_seen: list[str] = []

        for (sym, tf), raw_bars in datasets.items():
            clipped = _filter_and_validate_slice(raw_bars, start_date=start_date, end_date=end_date)
            if not clipped:
                raise ValueError(f"No bars available for ({sym}, {tf}) in requested date range")
            if clipped[0].timeframe != tf:
                raise ValueError(
                    f"Dataset ({sym}, {tf}) contains mismatched bar timeframe "
                    f"{clipped[0].timeframe!r}"
                )
            resolve_annualization_periods(
                timeframe=tf,
                market=market,
                periods_per_year=eff_cost.periods_per_year,
            )
            fp = _fingerprint_bars(clipped)
            key_label = f"{clipped[0].symbol}|{tf}"
            fingerprints[key_label] = fp
            prepared[(sym, tf)] = clipped
            bench = engine.run_buy_and_hold(
                clipped,
                timeframe=tf,
                market=market,
                periods_per_year=eff_cost.periods_per_year,
                risk_free_rate=eff_cost.risk_free_rate,
            )
            benchmarks_by_case[(sym, tf)] = bench
            benchmark_summaries.append(
                BenchmarkCaseSummary(
                    symbol=clipped[0].symbol,
                    timeframe=tf,
                    dataset_fingerprint=fp,
                    start_date=clipped[0].timestamp.isoformat(),
                    end_date=clipped[-1].timestamp.isoformat(),
                    net_return=round(bench.metrics.total_return, 6),
                    net_return_pct=round(bench.metrics.total_return_pct, 4),
                    max_drawdown_pct=round(bench.metrics.max_drawdown_pct, 4),
                    sharpe_ratio=(
                        round(bench.metrics.sharpe_ratio, 4)
                        if bench.metrics.sharpe_ratio is not None
                        else None
                    ),
                    sortino_ratio=(
                        round(bench.metrics.sortino_ratio, 4)
                        if bench.metrics.sortino_ratio is not None
                        else None
                    ),
                )
            )
            if clipped[0].symbol not in symbols_seen:
                symbols_seen.append(clipped[0].symbol)
            if tf not in tfs_seen:
                tfs_seen.append(tf)

        evaluations: list[StrategyEvaluationRecord] = []
        # Key evaluations by strategy variant index so repeated identical strategy_types with
        # different params stay distinct
        grouped_by_variant: list[tuple[StrategySpec, list[StrategyEvaluationRecord]]] = []

        for spec in strategies:
            spec_records: list[StrategyEvaluationRecord] = []
            for (sym, tf), clipped in prepared.items():
                htf_bars = None
                if spec.higher_timeframe and higher_timeframe_datasets:
                    htf_bars = higher_timeframe_datasets.get((sym, spec.higher_timeframe))
                rec = self.evaluate_single(
                    spec,
                    clipped,
                    market=market,
                    timeframe=tf,
                    higher_timeframe_bars=htf_bars,
                    cost_config=eff_cost,
                    ranking_criteria=eff_criteria,
                    benchmark_result=benchmarks_by_case[(sym, tf)],
                    persist=False,
                )
                spec_records.append(rec)
                evaluations.append(rec)
            grouped_by_variant.append((spec, spec_records))

        ranked = self._rank_variants(grouped_by_variant, eff_criteria)
        all_starts = [e.start_date for e in evaluations]
        all_ends = [e.end_date for e in evaluations]
        report_warnings: list[str] = []
        if not any(r.sample_size_sufficient for r in ranked):
            report_warnings.append(
                "No evaluated strategy met minimum sample size "
                f"({eff_criteria.min_trades_for_significance} trades); rankings carry high "
                "uncertainty."
            )

        top = ranked[0]
        comp_summary = (
            f"Evaluated {len(grouped_by_variant)} strategies across {len(prepared)} dataset "
            "slice(s). "
            f"Top ranked: {top.strategy_name} (score={top.aggregate_score:.2f}, "
            f"avg_net={top.avg_net_return_pct if top.avg_net_return_pct is not None else 'n/a'}%, "
            f"trades={top.total_trades}, sufficient_sample={top.sample_size_sufficient})."
        )

        report = StrategyComparisonReport(
            comparison_id=f"cmp_{uuid.uuid4().hex[:14]}",
            created_at=datetime.now(UTC),
            instruments=symbols_seen,
            timeframes=tfs_seen,
            market=market,
            start_date=min(all_starts),
            end_date=max(all_ends),
            dataset_fingerprints=fingerprints,
            cost_config=eff_cost,
            ranking_criteria=eff_criteria,
            evaluations=evaluations,
            ranked_strategies=ranked,
            benchmarks=benchmark_summaries,
            comparison_summary=comp_summary,
            warnings=report_warnings,
            paper_only=True,
            auto_activate=False,
        )
        if persist and self._store is not None:
            self._store.save_comparison(report)
        return report

    @staticmethod
    def _rank_variants(
        grouped: Sequence[tuple[StrategySpec, list[StrategyEvaluationRecord]]],
        criteria: RankingCriteria,
    ) -> list[RankedStrategyEntry]:
        """Compute transparent multi-criteria scores and assign deterministic ranks."""
        total_w = (
            criteria.risk_adjusted_weight
            + criteria.return_weight
            + criteria.drawdown_weight
            + criteria.profit_factor_weight
            + criteria.sample_reliability_weight
        )

        raw_entries: list[dict[str, Any]] = []
        for _spec, recs in grouped:
            first = recs[0]
            nets = [r.metrics.net_return_pct for r in recs if r.metrics.net_return_pct is not None]
            grosses = [
                r.metrics.gross_return_pct for r in recs if r.metrics.gross_return_pct is not None
            ]
            sharpes = [r.metrics.sharpe_ratio for r in recs if r.metrics.sharpe_ratio is not None]
            sortinos = [
                r.metrics.sortino_ratio for r in recs if r.metrics.sortino_ratio is not None
            ]
            dds = [
                r.metrics.max_drawdown_pct for r in recs if r.metrics.max_drawdown_pct is not None
            ]
            wrs = [r.metrics.win_rate_pct for r in recs if r.metrics.win_rate_pct is not None]
            pfs = [r.metrics.profit_factor for r in recs if r.metrics.profit_factor is not None]
            exps = [
                r.metrics.expectancy_per_trade
                for r in recs
                if r.metrics.expectancy_per_trade is not None
            ]
            exposures = [r.metrics.exposure_pct for r in recs if r.metrics.exposure_pct is not None]
            holds = [
                r.metrics.avg_holding_period_days
                for r in recs
                if r.metrics.avg_holding_period_days is not None
            ]

            total_trades = sum(r.metrics.total_trades for r in recs)
            sufficient_cases = sum(1 for r in recs if r.metrics.sample_size_sufficient)
            overall_sufficient = (
                sufficient_cases == len(recs)
                and total_trades >= criteria.min_trades_for_significance
            )

            avg_net = round(sum(nets) / len(nets), 4) if nets else None
            avg_gross = round(sum(grosses) / len(grosses), 4) if grosses else None
            avg_sharpe = round(sum(sharpes) / len(sharpes), 4) if sharpes else None
            avg_sortino = round(sum(sortinos) / len(sortinos), 4) if sortinos else None
            worst_dd = round(max(dds), 4) if dds else None
            avg_wr = round(sum(wrs) / len(wrs), 2) if wrs else None
            avg_pf = round(sum(pfs) / len(pfs), 4) if pfs else None
            avg_exp = round(sum(exps) / len(exps), 4) if exps else None
            avg_expo = round(sum(exposures) / len(exposures), 2) if exposures else None
            avg_hold = round(sum(holds) / len(holds), 2) if holds else None

            notes: list[str] = []

            # 1. Risk-adjusted component [0..100]: combine Sharpe & Sortino when available
            ra_inputs = [x for x in (avg_sharpe, avg_sortino) if x is not None]
            if ra_inputs:
                ra_val = avg_sharpe if avg_sharpe is not None else avg_sortino
                assert ra_val is not None
                ra_score = _clamp(50.0 + ra_val * 25.0)
            else:
                ra_score = 0.0
                notes.append("Sharpe/Sortino unavailable -> 0 risk-adjusted score.")

            # 2. Net return component [0..100]: centered at 50 for 0%, bounded [-25%, +25%]
            ret_score = _clamp(50.0 + avg_net * 2.0) if avg_net is not None else 0.0

            # 3. Drawdown discipline component [0..100]
            if worst_dd is not None:
                dd_score = _clamp(
                    100.0 * (1.0 - worst_dd / max(criteria.max_drawdown_penalty_pct, 1.0))
                )
            else:
                dd_score = 0.0

            # 4. Profit quality component [0..100] (uses PF; fallback mild positive if expectancy >
            # 0 with zero losses)
            if avg_pf is not None:
                pf_score = _clamp((avg_pf / 2.5) * 100.0)
            elif avg_exp is not None and avg_exp > 0 and total_trades > 0:
                pf_score = 65.0
                notes.append(
                    "All winning trades (PF undefined); capped profit quality at 65 pending loss "
                    "sample."
                )
            else:
                pf_score = 0.0

            # 5. Sample reliability component [0..100]
            avg_trades_per_case = total_trades / len(recs)
            sample_score = _clamp(
                (avg_trades_per_case / criteria.min_trades_for_significance) * 100.0
            )
            if not overall_sufficient:
                notes.append(
                    f"Sample size below threshold ({total_trades} trades; "
                    f"{sufficient_cases}/{len(recs)} cases sufficient)."
                )

            agg = (
                ra_score * criteria.risk_adjusted_weight
                + ret_score * criteria.return_weight
                + dd_score * criteria.drawdown_weight
                + pf_score * criteria.profit_factor_weight
                + sample_score * criteria.sample_reliability_weight
            ) / total_w

            raw_entries.append(
                {
                    "first": first,
                    "recs": recs,
                    "aggregate_score": round(agg, 4),
                    "score_components": {
                        "risk_adjusted": round(ra_score, 2),
                        "net_return": round(ret_score, 2),
                        "drawdown_control": round(dd_score, 2),
                        "profit_quality": round(pf_score, 2),
                        "sample_reliability": round(sample_score, 2),
                    },
                    "score_notes": notes,
                    "cases_with_sufficient_sample": sufficient_cases,
                    "sample_size_sufficient": overall_sufficient,
                    "avg_net_return_pct": avg_net,
                    "avg_gross_return_pct": avg_gross,
                    "avg_sharpe": avg_sharpe,
                    "avg_sortino": avg_sortino,
                    "worst_max_drawdown_pct": worst_dd,
                    "avg_win_rate_pct": avg_wr,
                    "avg_profit_factor": avg_pf,
                    "avg_expectancy_per_trade": avg_exp,
                    "total_trades": total_trades,
                    "avg_exposure_pct": avg_expo,
                    "avg_holding_period_days": avg_hold,
                }
            )

        raw_entries.sort(
            key=lambda e: (
                (1 if e["sample_size_sufficient"] else 0)
                if criteria.require_sufficient_sample_for_top_rank
                else 0,
                e["aggregate_score"],
                e["avg_sharpe"] if e["avg_sharpe"] is not None else -999.0,
                -(
                    e["worst_max_drawdown_pct"]
                    if e["worst_max_drawdown_pct"] is not None
                    else 999.0
                ),
            ),
            reverse=True,
        )

        ranked_out: list[RankedStrategyEntry] = []
        for idx, e in enumerate(raw_entries, start=1):
            first = e["first"]
            recs = e["recs"]
            why = (
                recs[0].why_summary
                if len(recs) == 1
                else (
                    f"{first.strategy_name} across {len(recs)} cases: "
                    f"avg_net={e[(
                        'avg_net_return_pct'
                    )] if e['avg_net_return_pct'] is not None else 'n/a'}%, "
                    f"avg_PF={e[(
                        'avg_profit_factor'
                    )] if e['avg_profit_factor'] is not None else 'n/a'}, "
                    f"worst_DD={e[(
                        'worst_max_drawdown_pct'
                    )] if e['worst_max_drawdown_pct'] is not None else 'n/a'}%, "
                    f"trades={e['total_trades']}."
                )
            )
            ranked_out.append(
                RankedStrategyEntry(
                    rank=idx,
                    strategy_name=first.strategy_name,
                    strategy_type=first.strategy_type,
                    strategy_config=first.strategy_config,
                    aggregate_score=e["aggregate_score"],
                    score_components=e["score_components"],
                    score_notes=e["score_notes"],
                    cases_evaluated=len(recs),
                    cases_with_sufficient_sample=e["cases_with_sufficient_sample"],
                    sample_size_sufficient=e["sample_size_sufficient"],
                    avg_net_return_pct=e["avg_net_return_pct"],
                    avg_gross_return_pct=e["avg_gross_return_pct"],
                    avg_sharpe=e["avg_sharpe"],
                    avg_sortino=e["avg_sortino"],
                    worst_max_drawdown_pct=e["worst_max_drawdown_pct"],
                    avg_win_rate_pct=e["avg_win_rate_pct"],
                    avg_profit_factor=e["avg_profit_factor"],
                    avg_expectancy_per_trade=e["avg_expectancy_per_trade"],
                    total_trades=e["total_trades"],
                    avg_exposure_pct=e["avg_exposure_pct"],
                    avg_holding_period_days=e["avg_holding_period_days"],
                    why_summary=why,
                    evaluation_ids=[r.evaluation_id for r in recs],
                )
            )
        return ranked_out
