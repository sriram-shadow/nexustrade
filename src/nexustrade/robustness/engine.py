"""Deterministic Phase 11 Robustness & Out-of-Sample Testing Engine.

Reuses Phase 1 BacktestEngine (via Phase 10 StrategyEvaluationEngine),
Phase 3 IndicatorEngine, Phase 4 StrategyRegistry, and Phase 6 causal
MarketContext thresholds. Zero duplicate backtesting engine, zero shuffling,
strict chronological isolation, and explicit None for unavailable metrics.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from nexustrade.backtest.engine import BacktestEngine, BacktestResult
from nexustrade.backtest.metrics import compute_metrics, resolve_annualization_periods
from nexustrade.context.models import ContextConfig
from nexustrade.core.models import OHLCV
from nexustrade.evaluation.evaluator import (
    StrategyEvaluationEngine,
    _attribute_trades_by_regime,
    _build_metrics_summary,
    _build_performance_narrative,
    _dt_utc,
    _filter_and_validate_slice,
    _fingerprint_bars,
    _label_bar_regimes,
)
from nexustrade.evaluation.models import (
    EvaluationCostConfig,
    EvaluationMetricsSummary,
    RankingCriteria,
    StrategyEvaluationRecord,
    StrategySpec,
)
from nexustrade.indicators import IndicatorEngine
from nexustrade.robustness.models import (
    ConfidenceInterval,
    CostStressConfig,
    CostStressResult,
    CostStressScenario,
    CostStressScenarioResult,
    InSampleOutOfSampleResult,
    MetricDeterioration,
    ParameterSensitivityConfig,
    ParameterSensitivityResult,
    ParameterVariantResult,
    RegimeRobustnessEntry,
    RegimeRobustnessResult,
    RobustnessComparisonEntry,
    RobustnessComparisonReport,
    RobustnessConfig,
    RobustnessReport,
    RobustnessVerdict,
    SplitConfig,
    StatisticalDiagnostics,
    WalkForwardConfig,
    WalkForwardResult,
    WalkForwardWindowResult,
)
from nexustrade.robustness.store import RobustnessStore
from nexustrade.strategy.registry import StrategyRegistry


def _default_cost_scenarios(base: EvaluationCostConfig) -> list[CostStressScenario]:
    def _cap(x: float) -> float:
        return min(0.49, round(max(0.0, x), 6))

    base_spread = base.spread_pct
    return [
        CostStressScenario(
            name="base_1x",
            commission_pct=base.commission_pct,
            slippage_pct=base.slippage_pct,
            spread_pct=base_spread,
        ),
        CostStressScenario(
            name="moderate_1_5x",
            commission_pct=_cap(base.commission_pct * 1.5),
            slippage_pct=_cap(base.slippage_pct * 1.5),
            spread_pct=_cap(max(base_spread * 1.5, 0.0005)),
        ),
        CostStressScenario(
            name="high_2x",
            commission_pct=_cap(base.commission_pct * 2.0),
            slippage_pct=_cap(base.slippage_pct * 2.0),
            spread_pct=_cap(max(base_spread * 2.0, 0.001)),
        ),
        CostStressScenario(
            name="severe_3x",
            commission_pct=_cap(base.commission_pct * 3.0),
            slippage_pct=_cap(base.slippage_pct * 3.0),
            spread_pct=_cap(max(base_spread * 3.0, 0.002)),
        ),
    ]


def _compute_deterioration(
    is_val: float | None,
    oos_val: float | None,
    *,
    higher_is_better: bool = True,
) -> MetricDeterioration:
    if is_val is None or oos_val is None:
        return MetricDeterioration(in_sample_value=is_val, out_of_sample_value=oos_val)
    delta = round(oos_val - is_val, 6)
    rel_drop: float | None = None
    if higher_is_better:
        deteriorated = oos_val < is_val
        if abs(is_val) > 1e-9:
            rel_drop = round(((is_val - oos_val) / abs(is_val)) * 100.0, 2)
    else:
        # E.g. max_drawdown_pct: higher OOS drawdown means deterioration
        deteriorated = oos_val > is_val
        if abs(is_val) > 1e-9:
            rel_drop = round(((oos_val - is_val) / abs(is_val)) * 100.0, 2)
    return MetricDeterioration(
        in_sample_value=round(is_val, 6),
        out_of_sample_value=round(oos_val, 6),
        absolute_delta=delta,
        relative_drop_pct=rel_drop,
        deteriorated=deteriorated,
    )


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence_level: float,
    n_samples: int,
    seed: int,
    metric_name: str,
    min_obs: int = 2,
) -> ConfidenceInterval:
    n = len(values)
    if n == 0:
        return ConfidenceInterval(
            metric=metric_name,
            point_estimate=None,
            lower=None,
            upper=None,
            confidence_level=confidence_level,
            sample_size=0,
            note="No observations available.",
        )
    mean_val = sum(values) / n
    if n < min_obs or n_samples <= 0:
        return ConfidenceInterval(
            metric=metric_name,
            point_estimate=round(mean_val, 6),
            lower=None,
            upper=None,
            confidence_level=confidence_level,
            sample_size=n,
            note=f"Need at least {min_obs} observations and bootstrap_samples > 0 for interval.",
        )
    if len(set(values)) == 1:
        val = round(mean_val, 6)
        return ConfidenceInterval(
            metric=metric_name,
            point_estimate=val,
            lower=val,
            upper=val,
            confidence_level=confidence_level,
            sample_size=n,
            note="All observations identical; interval is degenerate.",
        )

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_samples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = 1.0 - confidence_level
    lo_idx = max(0, min(n_samples - 1, int(math.floor((alpha / 2.0) * (n_samples - 1)))))
    hi_idx = max(0, min(n_samples - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_samples - 1)))))
    return ConfidenceInterval(
        metric=metric_name,
        point_estimate=round(mean_val, 6),
        lower=round(means[lo_idx], 6),
        upper=round(means[hi_idx], 6),
        confidence_level=confidence_level,
        sample_size=n,
        note=(
            "Percentile bootstrap CI (assumes approximate independence; serial correlation may "
            "widen true CI)."
        ),
    )


def _extract_stability_value(metrics: EvaluationMetricsSummary, metric_name: str) -> float | None:
    val = getattr(metrics, metric_name, None)
    if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
        return None
    return float(val)


def _build_regime_robustness(
    record: StrategyEvaluationRecord,
    *,
    min_regime_trades: int,
) -> RegimeRobustnessResult:
    entries: list[RegimeRobustnessEntry] = []
    active: list[str] = []
    profitable: list[str] = []
    weak: list[str] = []
    warnings: list[str] = []

    for rp in record.regime_breakdown:
        is_insuff = rp.trades < min_regime_trades
        consistent_pos: bool | None = None
        if not is_insuff:
            active.append(rp.regime)
            pnl = rp.total_pnl if rp.total_pnl is not None else 0.0
            pf_ok = rp.profit_factor is None or rp.profit_factor >= 1.0
            consistent_pos = pnl > 0.0 and pf_ok
            if consistent_pos:
                profitable.append(rp.regime)
            else:
                weak.append(rp.regime)
        entries.append(
            RegimeRobustnessEntry(
                regime=rp.regime,
                bar_count=rp.bar_count,
                trades=rp.trades,
                win_rate_pct=rp.win_rate_pct,
                total_pnl=rp.total_pnl,
                profit_factor=rp.profit_factor,
                expectancy=rp.expectancy,
                insufficient_sample=is_insuff,
                consistent_positive=consistent_pos,
            )
        )

    under_sampled = [e.regime for e in entries if e.trades > 0 and e.insufficient_sample]
    consistency_ratio = round(len(profitable) / len(active), 4) if active else None
    if not any(e.trades > 0 for e in entries):
        warnings.append("No completed trades could be attributed to a market regime.")
    elif not active:
        warnings.append(
            "Insufficient evidence for regime consistency: no regime met "
            f"min_regime_trades={min_regime_trades} "
            f"(under-sampled: {', '.join(under_sampled)})."
        )
    else:
        if weak:
            warnings.append(
                f"Strategy underperformed in regime(s): {', '.join(weak)}."
            )
        if under_sampled:
            warnings.append(
                f"Excluded under-sampled regime(s) (< {min_regime_trades} trades) from consistency "
                "ratio: "
                f"{', '.join(under_sampled)}."
            )
    if any(r.regime == "warmup_unavailable" and r.trades > 0 for r in entries):
        warnings.append(
            "One or more trades occurred during indicator warm-up before regime classification "
            "stabilized."
        )

    return RegimeRobustnessResult(
        dominant_regime=record.dominant_regime,
        volatility_regime=record.volatility_regime,
        regimes_observed=[r.regime for r in entries],
        active_regimes=active,
        profitable_regimes=profitable,
        weak_regimes=weak,
        consistency_ratio=consistency_ratio,
        regime_entries=entries,
        warnings=warnings,
    )


class RobustnessTester:
    """Reusable Phase 11 robustness, OOS, walk-forward, sensitivity, and cost-stress engine."""

    def __init__(
        self,
        *,
        evaluation_engine: StrategyEvaluationEngine | None = None,
        registry: StrategyRegistry | None = None,
        indicator_engine: IndicatorEngine | None = None,
        context_config: ContextConfig | None = None,
        store: RobustnessStore | None = None,
        custom_strategies: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._registry = registry or StrategyRegistry.default()
        self._indicator_engine = indicator_engine or IndicatorEngine()
        self._context_config = context_config or ContextConfig()
        self._custom_strategies = dict(custom_strategies or {})
        self._eval_engine = evaluation_engine or StrategyEvaluationEngine(
            registry=self._registry,
            indicator_engine=self._indicator_engine,
            context_config=self._context_config,
            custom_strategies=self._custom_strategies,
        )
        self._store = store

    def _run_raw_backtest_for_ci(
        self,
        spec: StrategySpec,
        bars: Sequence[OHLCV],
        *,
        market: str | None,
        timeframe: str,
        htf_bars: Sequence[OHLCV] | None,
        cost_config: EvaluationCostConfig,
    ) -> tuple[list[float], list[float]]:
        """Collect per-trade PnLs and per-bar equity returns using BacktestEngine directly."""
        _, _, _, _, _, strat_fn = self._eval_engine._resolve_strategy(
            spec,
            timeframe=timeframe,
            bars=bars,
            htf_bars=htf_bars,
            market=market,
        )
        bt = BacktestEngine(
            initial_capital=cost_config.initial_capital,
            commission_pct=cost_config.commission_pct,
            slippage_pct=cost_config.slippage_pct,
            spread_pct=cost_config.spread_pct,
        )
        res = bt.run(
            list(bars),
            strategy_fn=strat_fn,
            strategy_name=spec.name or spec.strategy_type or "strategy",
            timeframe=timeframe,
            market=market,
            periods_per_year=cost_config.periods_per_year,
            risk_free_rate=cost_config.risk_free_rate,
        )
        trade_pnls = [float(t[(
            "pnl"
        )]) for t in res.trades if "pnl" in t and math.isfinite(float(t["pnl"]))]
        bar_rets: list[float] = []
        eq = res.equity_curve
        for i in range(1, len(eq)):
            if eq[i - 1] > 0.0:
                r = (eq[i] - eq[i - 1]) / eq[i - 1]
                if math.isfinite(r):
                    bar_rets.append(r)
        return trade_pnls, bar_rets

    def _evaluate_window_with_warmup(
        self,
        spec: StrategySpec,
        *,
        warmup_bars: Sequence[OHLCV],
        test_bars: Sequence[OHLCV],
        market: str | None,
        timeframe: str,
        higher_timeframe_bars: Sequence[OHLCV] | None,
        cost_config: EvaluationCostConfig,
        ranking_criteria: RankingCriteria,
    ) -> StrategyEvaluationRecord:
        """Evaluate *test_bars* with preceding causal *warmup_bars* excluded from scoring.

        Warm-up bars initialize indicators, stateful strategies, and causal regime
        labels, while the gated callback suppresses all warm-up orders so zero
        warm-up trades, PnL, drawdown, or exposure enter the test-window metrics.
        """
        if not warmup_bars:
            return self._eval_engine.evaluate_single(
                spec,
                test_bars,
                market=market,
                timeframe=timeframe,
                higher_timeframe_bars=higher_timeframe_bars,
                cost_config=cost_config,
                ranking_criteria=ranking_criteria,
                persist=False,
            )

        norm_warmup = _filter_and_validate_slice(warmup_bars)
        norm_test = _filter_and_validate_slice(test_bars)
        if not norm_test:
            raise ValueError("test_bars must not be empty")
        if norm_warmup and norm_warmup[-1].timestamp >= norm_test[0].timestamp:
            raise ValueError("warmup_bars must strictly precede test_bars chronologically")

        combined_bars = norm_warmup + norm_test
        warmup_len = len(norm_warmup)

        # Clip higher-timeframe history strictly to end of test window; per-bar closure
        # is enforced causally by BaseStrategy / make_yaml_strategy_fn at every bar.
        htf_combined = (
            _filter_and_validate_slice(higher_timeframe_bars, end_date=norm_test[-1].timestamp)
            if higher_timeframe_bars
            else None
        )

        resolve_annualization_periods(
            timeframe=timeframe,
            market=market,
            periods_per_year=cost_config.periods_per_year,
        )

        bt = BacktestEngine(
            initial_capital=cost_config.initial_capital,
            commission_pct=cost_config.commission_pct,
            slippage_pct=cost_config.slippage_pct,
            spread_pct=cost_config.spread_pct,
        )
        # Benchmark strictly reflects the test window (no warm-up return included).
        bench = bt.run_buy_and_hold(
            norm_test,
            timeframe=timeframe,
            market=market,
            periods_per_year=cost_config.periods_per_year,
            risk_free_rate=cost_config.risk_free_rate,
        )

        s_name, s_type, s_id, s_ver, s_cfg, inner_fn = self._eval_engine._resolve_strategy(
            spec,
            timeframe=timeframe,
            bars=combined_bars,
            htf_bars=htf_combined,
            market=market,
        )

        bar_idx = 0

        def _warmup_gated_fn(bar: OHLCV, position: Any, portfolio: Any) -> Any:
            nonlocal bar_idx
            cur = bar_idx
            bar_idx += 1
            action = inner_fn(bar, position, portfolio)
            if cur < warmup_len:
                # Initialize indicators and stateful strategy context, never trade.
                return None
            return action

        full_res = bt.run(
            combined_bars,
            strategy_fn=_warmup_gated_fn,
            strategy_name=s_name,
            timeframe=timeframe,
            market=market,
            periods_per_year=cost_config.periods_per_year,
            risk_free_rate=cost_config.risk_free_rate,
            benchmark_return=bench.metrics.total_return,
        )

        # Slice equity curve and re-index trades strictly to the test window.
        test_equity_curve = full_res.equity_curve[warmup_len:]
        test_trades: list[dict[str, Any]] = []
        for t in full_res.trades:
            t_adj = dict(t)
            raw_bar_idx = t_adj.get("bar_index")
            raw_sig_idx = t_adj.get("signal_bar_index")
            if isinstance(raw_bar_idx, int):
                if raw_bar_idx < warmup_len:
                    raise RuntimeError("Warm-up invariant violated: trade entered during warm-up")
                t_adj["bar_index"] = raw_bar_idx - warmup_len
            if isinstance(raw_sig_idx, int):
                if raw_sig_idx < warmup_len:
                    raise RuntimeError("Warm-up invariant violated: trade signaled during warm-up")
                t_adj["signal_bar_index"] = raw_sig_idx - warmup_len
            test_trades.append(t_adj)

        test_bt_metrics = compute_metrics(
            test_equity_curve,
            test_trades,
            cost_config.initial_capital,
            risk_free_rate=cost_config.risk_free_rate,
            timeframe=timeframe,
            market=market,
            periods_per_year=cost_config.periods_per_year,
            benchmark_return=bench.metrics.total_return,
        )
        test_result = BacktestResult(
            strategy_name=s_name,
            symbol=norm_test[0].symbol,
            start_date=norm_test[0].timestamp.isoformat(),
            end_date=norm_test[-1].timestamp.isoformat(),
            initial_capital=cost_config.initial_capital,
            final_value=test_equity_curve[-1] if test_equity_curve else cost_config.initial_capital,
            metrics=test_bt_metrics,
            equity_curve=test_equity_curve,
            trades=test_trades,
        )

        summary = _build_metrics_summary(
            bars=norm_test,
            result=test_result,
            cost_config=cost_config,
            criteria=ranking_criteria,
        )

        # Warm up causal regime indicators on combined history, then score ONLY test bars.
        all_trends, all_vols, _, _ = _label_bar_regimes(
            combined_bars,
            indicator_engine=self._indicator_engine,
            ctx_config=self._context_config,
        )
        test_trends = all_trends[warmup_len:]
        test_vols = all_vols[warmup_len:]
        non_warm_trends = [lbl for lbl in test_trends if lbl != "warmup_unavailable"]
        dom_trend = max(set(non_warm_trends), key=non_warm_trends.count) if non_warm_trends else (
            "unavailable"
        )
        valid_vols = [lbl for lbl in test_vols if lbl != "unavailable"]
        dom_vol = max(set(valid_vols), key=valid_vols.count) if valid_vols else "unavailable"

        regime_breakdown = _attribute_trades_by_regime(
            norm_test,
            test_trades,
            test_trends,
        )
        why, strengths, weaknesses = _build_performance_narrative(
            strategy_name=s_name,
            symbol=norm_test[0].symbol,
            timeframe=timeframe,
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

        return StrategyEvaluationRecord(
            evaluation_id=f"eval_{uuid.uuid4().hex[:14]}",
            evaluated_at=datetime.now(UTC),
            strategy_name=s_name,
            strategy_type=s_type,
            strategy_id=s_id,
            strategy_version=s_ver,
            strategy_config=s_cfg,
            symbol=norm_test[0].symbol,
            market=market,
            timeframe=timeframe,
            higher_timeframe=spec.higher_timeframe,
            start_date=norm_test[0].timestamp.isoformat(),
            end_date=norm_test[-1].timestamp.isoformat(),
            dataset_fingerprint=_fingerprint_bars(norm_test),
            cost_config=cost_config,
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

    def _split_chronological(
        self,
        bars: Sequence[OHLCV],
        split_cfg: SplitConfig,
    ) -> tuple[list[OHLCV], list[OHLCV], str, str, bool, list[str]]:
        warnings: list[str] = []
        n = len(bars)
        gap = split_cfg.purge_gap_bars

        if split_cfg.split_date is not None:
            split_mode = "date"
            cutoff = _dt_utc(split_cfg.split_date)
            is_bars = [b for b in bars if b.timestamp <= cutoff]
            post_bars = [b for b in bars if b.timestamp > cutoff]
            oos_bars = post_bars[gap:] if gap < len(post_bars) else []
            split_iso = cutoff.isoformat()
        else:
            split_mode = "ratio"
            split_idx = int(math.floor(n * split_cfg.in_sample_ratio))
            split_idx = max(0, min(n, split_idx))
            is_bars = list(bars[:split_idx])
            oos_bars = list(bars[split_idx + gap :]) if split_idx + gap < n else []
            split_iso = (
                is_bars[-1].timestamp.isoformat()
                if is_bars
                else bars[0].timestamp.isoformat()
            )

        insuff = False
        if len(is_bars) < split_cfg.min_in_sample_bars:
            insuff = True
            warnings.append(
                f"In-sample slice has {len(is_bars)} bars (< required "
                f"{split_cfg.min_in_sample_bars})."
            )
        if len(oos_bars) < split_cfg.min_out_of_sample_bars:
            insuff = True
            warnings.append(
                f"Out-of-sample slice has {len(oos_bars)} bars (< required "
                f"{split_cfg.min_out_of_sample_bars})."
            )
        return is_bars, oos_bars, split_mode, split_iso, insuff, warnings

    def run_is_oos(
        self,
        spec: StrategySpec,
        bars: Sequence[OHLCV],
        *,
        market: str | None = None,
        timeframe: str | None = None,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        split_config: SplitConfig | None = None,
        cost_config: EvaluationCostConfig | None = None,
        ranking_criteria: RankingCriteria | None = None,
    ) -> InSampleOutOfSampleResult:
        """Chronological IS/OOS evaluation with zero shuffling or future leakage."""
        eff_split = split_config or SplitConfig()
        eff_cost = cost_config or EvaluationCostConfig()
        eff_criteria = ranking_criteria or RankingCriteria()
        clipped = _filter_and_validate_slice(bars, start_date=start_date, end_date=end_date)
        if not clipped:
            raise ValueError("Cannot run IS/OOS test on an empty OHLCV slice")
        tf = timeframe or clipped[0].timeframe
        is_bars, oos_bars, split_mode, split_iso, insuff, warnings = self._split_chronological(
            clipped, eff_split
        )
        if len(is_bars) < 2 or len(oos_bars) < 2:
            warnings.append("IS or OOS segment has fewer than 2 bars; metrics unavailable.")
            return InSampleOutOfSampleResult(
                split_mode=split_mode,  # type: ignore[arg-type]
                split_date=split_iso,
                purge_gap_bars=eff_split.purge_gap_bars,
                in_sample_bars=len(is_bars),
                out_of_sample_bars=len(oos_bars),
                insufficient_history=True,
                warnings=warnings,
            )

        htf_is = (
            _filter_and_validate_slice(higher_timeframe_bars, end_date=is_bars[-1].timestamp)
            if higher_timeframe_bars
            else None
        )
        htf_oos = (
            _filter_and_validate_slice(higher_timeframe_bars, end_date=oos_bars[-1].timestamp)
            if higher_timeframe_bars
            else None
        )
        oos_warmup_bars = [b for b in clipped if b.timestamp < oos_bars[0].timestamp]

        # Evaluate IS on IS slice only; evaluate OOS with preceding eligible warm-up
        # bars excluded from scoring so indicators & state start properly initialized.
        is_rec = self._eval_engine.evaluate_single(
            spec,
            is_bars,
            market=market,
            timeframe=tf,
            higher_timeframe_bars=htf_is,
            cost_config=eff_cost,
            ranking_criteria=eff_criteria,
            persist=False,
        )
        oos_rec = self._evaluate_window_with_warmup(
            spec,
            warmup_bars=oos_warmup_bars,
            test_bars=oos_bars,
            market=market,
            timeframe=tf,
            higher_timeframe_bars=htf_oos,
            cost_config=eff_cost,
            ranking_criteria=eff_criteria,
        )

        im, om = is_rec.metrics, oos_rec.metrics
        deterioration = {
            "net_return_pct": _compute_deterioration(im.net_return_pct, om.net_return_pct),
            "sharpe_ratio": _compute_deterioration(im.sharpe_ratio, om.sharpe_ratio),
            "sortino_ratio": _compute_deterioration(im.sortino_ratio, om.sortino_ratio),
            "profit_factor": _compute_deterioration(im.profit_factor, om.profit_factor),
            "win_rate_pct": _compute_deterioration(im.win_rate_pct, om.win_rate_pct),
            "expectancy_per_trade": _compute_deterioration(
                im.expectancy_per_trade, om.expectancy_per_trade
            ),
            "max_drawdown_pct": _compute_deterioration(
                im.max_drawdown_pct, om.max_drawdown_pct, higher_is_better=False
            ),
        }

        retention: float | None = None
        if (
            im.net_return_pct is not None
            and om.net_return_pct is not None
            and im.net_return_pct > 0.0
        ):
            retention = round(om.net_return_pct / im.net_return_pct, 4)

        return InSampleOutOfSampleResult(
            split_mode=split_mode,  # type: ignore[arg-type]
            split_date=split_iso,
            purge_gap_bars=eff_split.purge_gap_bars,
            in_sample_bars=len(is_bars),
            out_of_sample_bars=len(oos_bars),
            insufficient_history=insuff,
            in_sample_record=is_rec,
            out_of_sample_record=oos_rec,
            deterioration=deterioration,
            oos_retention_ratio=retention,
            warnings=warnings,
        )

    def run_walk_forward(
        self,
        spec: StrategySpec,
        bars: Sequence[OHLCV],
        *,
        market: str | None = None,
        timeframe: str | None = None,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        walk_forward_config: WalkForwardConfig | None = None,
        cost_config: EvaluationCostConfig | None = None,
        ranking_criteria: RankingCriteria | None = None,
    ) -> WalkForwardResult:
        """Chronological rolling or expanding walk-forward validation with zero leakage."""
        wf_cfg = walk_forward_config or WalkForwardConfig()
        eff_cost = cost_config or EvaluationCostConfig()
        eff_criteria = ranking_criteria or RankingCriteria()
        clipped = _filter_and_validate_slice(bars, start_date=start_date, end_date=end_date)
        if not clipped:
            raise ValueError("Cannot run walk-forward validation on an empty OHLCV slice")
        tf = timeframe or clipped[0].timeframe
        n = len(clipped)
        step = wf_cfg.step_bars or wf_cfg.test_bars
        gap = wf_cfg.purge_gap_bars
        warnings: list[str] = []

        windows: list[WalkForwardWindowResult] = []
        completed_oos_recs: list[StrategyEvaluationRecord] = []
        offset = 0
        win_idx = 0

        if step < wf_cfg.test_bars:
            warnings.append(
                f"step_bars ({step}) < test_bars ({wf_cfg.test_bars}); OOS test windows overlap."
            )

        while win_idx < wf_cfg.max_windows:
            train_start_idx = 0 if wf_cfg.mode == "expanding" else offset
            train_end_idx = offset + wf_cfg.train_bars
            test_start_idx = train_end_idx + gap
            test_end_idx = test_start_idx + wf_cfg.test_bars

            if train_end_idx > n:
                if win_idx == 0:
                    warnings.append(
                        f"Insufficient history ({n} bars) for first training window "
                        f"({wf_cfg.train_bars} bars)."
                    )
                break

            train_bars = clipped[train_start_idx:train_end_idx]
            if test_start_idx >= n:
                break
            raw_test_bars = clipped[test_start_idx : min(test_end_idx, n)]
            is_complete = len(raw_test_bars) == wf_cfg.test_bars

            if not is_complete:
                windows.append(
                    WalkForwardWindowResult(
                        window_index=win_idx,
                        mode=wf_cfg.mode,
                        train_start=train_bars[0].timestamp.isoformat(),
                        train_end=train_bars[-1].timestamp.isoformat(),
                        train_bars=len(train_bars),
                        train_fingerprint=_fingerprint_bars(train_bars),
                        test_start=raw_test_bars[0].timestamp.isoformat(),
                        test_end=raw_test_bars[-1].timestamp.isoformat(),
                        test_bars=len(raw_test_bars),
                        test_fingerprint=_fingerprint_bars(raw_test_bars),
                        selected_params=dict(spec.params),
                        selection_basis="incomplete_window",
                        complete=False,
                        incomplete_reason=(
                            f"Trailing test slice has {len(raw_test_bars)} bars (< required "
                            f"{wf_cfg.test_bars})."
                        ),
                        warnings=[
                            "Incomplete trailing window excluded from aggregate OOS statistics."
                        ],
                    )
                )
                break

            htf_train = (
                _filter_and_validate_slice(higher_timeframe_bars, end_date=train_bars[-1].timestamp)
                if higher_timeframe_bars
                else None
            )
            htf_test = (
                _filter_and_validate_slice(
                    higher_timeframe_bars, end_date=raw_test_bars[-1].timestamp
                )
                if higher_timeframe_bars
                else None
            )

            win_warnings: list[str] = []
            selected_params = dict(spec.params)
            selection_basis = "fixed_params"
            train_rec: StrategyEvaluationRecord | None = None

            if wf_cfg.candidate_params:
                # Select parameters strictly on TRAIN slice only — NEVER touch raw_test_bars!
                ranked_candidates: list[tuple[StrategySpec, list[StrategyEvaluationRecord]]] = []
                cand_specs: list[StrategySpec] = []
                for pdict in wf_cfg.candidate_params:
                    merged = dict(spec.params)
                    merged.update(pdict)
                    cand_spec = spec.model_copy(update={"params": merged})
                    cand_specs.append(cand_spec)
                    try:
                        c_rec = self._eval_engine.evaluate_single(
                            cand_spec,
                            train_bars,
                            market=market,
                            timeframe=tf,
                            higher_timeframe_bars=htf_train,
                            cost_config=eff_cost,
                            ranking_criteria=eff_criteria,
                            persist=False,
                        )
                        ranked_candidates.append((cand_spec, [c_rec]))
                    except Exception as exc:
                        win_warnings.append(f"Skipped invalid candidate params {pdict}: {exc}")

                if not ranked_candidates:
                    windows.append(
                        WalkForwardWindowResult(
                            window_index=win_idx,
                            mode=wf_cfg.mode,
                            train_start=train_bars[0].timestamp.isoformat(),
                            train_end=train_bars[-1].timestamp.isoformat(),
                            train_bars=len(train_bars),
                            train_fingerprint=_fingerprint_bars(train_bars),
                            test_start=raw_test_bars[0].timestamp.isoformat(),
                            test_end=raw_test_bars[-1].timestamp.isoformat(),
                            test_bars=len(raw_test_bars),
                            test_fingerprint=_fingerprint_bars(raw_test_bars),
                            selected_params=selected_params,
                            selection_basis="candidate_selection_failed",
                            complete=False,
                            incomplete_reason=(
                                "All candidate parameter sets failed during training."
                            ),
                            warnings=win_warnings,
                        )
                    )
                    offset += step
                    win_idx += 1
                    continue

                ranked_list = StrategyEvaluationEngine._rank_variants(
                    ranked_candidates, eff_criteria
                )
                winner_id = ranked_list[0].evaluation_ids[0]
                winner_pair = next(
                    pair for pair in ranked_candidates if pair[1][0].evaluation_id == winner_id
                )
                chosen_spec, train_recs = winner_pair
                train_rec = train_recs[0]
                selected_params = dict(chosen_spec.params)
                selection_basis = "train_multi_criteria_rank"
            else:
                chosen_spec = spec
                train_rec = self._eval_engine.evaluate_single(
                    chosen_spec,
                    train_bars,
                    market=market,
                    timeframe=tf,
                    higher_timeframe_bars=htf_train,
                    cost_config=eff_cost,
                    ranking_criteria=eff_criteria,
                    persist=False,
                )

            if train_rec.metrics.total_trades < wf_cfg.min_train_trades:
                win_warnings.append(
                    f"Low training trade count ({train_rec.metrics.total_trades} < "
                    f"{wf_cfg.min_train_trades})."
                )

            # Evaluate chosen configuration strictly on unseen OOS window, using eligible
            # preceding historical bars for causal indicator & state warm-up only.
            warmup_for_test = clipped[:test_start_idx]
            test_rec = self._evaluate_window_with_warmup(
                chosen_spec,
                warmup_bars=warmup_for_test,
                test_bars=raw_test_bars,
                market=market,
                timeframe=tf,
                higher_timeframe_bars=htf_test,
                cost_config=eff_cost,
                ranking_criteria=eff_criteria,
            )
            completed_oos_recs.append(test_rec)

            drop_pct: float | None = None
            if (
                train_rec.metrics.net_return_pct is not None
                and test_rec.metrics.net_return_pct is not None
            ):
                drop_pct = round(
                    train_rec.metrics.net_return_pct - test_rec.metrics.net_return_pct, 4
                )

            windows.append(
                WalkForwardWindowResult(
                    window_index=win_idx,
                    mode=wf_cfg.mode,
                    train_start=train_bars[0].timestamp.isoformat(),
                    train_end=train_bars[-1].timestamp.isoformat(),
                    train_bars=len(train_bars),
                    train_fingerprint=_fingerprint_bars(train_bars),
                    test_start=raw_test_bars[0].timestamp.isoformat(),
                    test_end=raw_test_bars[-1].timestamp.isoformat(),
                    test_bars=len(raw_test_bars),
                    test_fingerprint=_fingerprint_bars(raw_test_bars),
                    selected_params=selected_params,
                    selection_basis=selection_basis,
                    train_metrics=train_rec.metrics,
                    test_metrics=test_rec.metrics,
                    train_to_test_net_drop_pct=drop_pct,
                    complete=True,
                    warnings=win_warnings,
                )
            )
            offset += step
            win_idx += 1

        completed_count = len(completed_oos_recs)
        incomplete_count = sum(1 for w in windows if not w.complete)

        if completed_count == 0:
            warnings.append("Zero completed walk-forward windows produced.")
            return WalkForwardResult(
                mode=wf_cfg.mode,
                config=wf_cfg,
                total_bars=n,
                completed_windows=0,
                incomplete_windows=incomplete_count,
                windows=windows,
                window_consistency_label="insufficient_data",
                warnings=warnings,
            )

        nets = [
            r.metrics.net_return_pct
            for r in completed_oos_recs
            if r.metrics.net_return_pct is not None
        ]
        sharpes = [
            r.metrics.sharpe_ratio
            for r in completed_oos_recs
            if r.metrics.sharpe_ratio is not None
        ]
        wrs = [
            r.metrics.win_rate_pct
            for r in completed_oos_recs
            if r.metrics.win_rate_pct is not None
        ]
        pfs = [
            r.metrics.profit_factor
            for r in completed_oos_recs
            if r.metrics.profit_factor is not None
        ]
        dds = [
            r.metrics.max_drawdown_pct
            for r in completed_oos_recs
            if r.metrics.max_drawdown_pct is not None
        ]
        total_oos_trades = sum(r.metrics.total_trades for r in completed_oos_recs)

        if step >= wf_cfg.test_bars and nets:
            compounded = 1.0
            for nr in nets:
                compounded *= 1.0 + nr / 100.0
            agg_net = round((compounded - 1.0) * 100.0, 4)
        elif nets:
            agg_net = round(sum(nets) / len(nets), 4)
        else:
            agg_net = None

        prof_ratio = (
            round(sum(1 for nr in nets if nr > 0.0) / len(nets), 4) if nets else None
        )
        ret_std = (
            round(statistics.stdev(nets), 4) if len(nets) >= 2 else None
        )

        if completed_count < 2 or prof_ratio is None:
            consistency_label: Any = "insufficient_data"
        elif prof_ratio >= 0.65 and (agg_net is not None and agg_net > 0.0):
            consistency_label = "consistent"
        elif prof_ratio >= 0.45:
            consistency_label = "mixed"
        else:
            consistency_label = "inconsistent"

        if wf_cfg.candidate_params and len(wf_cfg.candidate_params) > 1:
            warnings.append(
                f"Walk-forward searched {len(wf_cfg.candidate_params)} candidate parameter sets "
                "per window; "
                "mild selection bias remains possible despite strict IS-only selection."
            )

        return WalkForwardResult(
            mode=wf_cfg.mode,
            config=wf_cfg,
            total_bars=n,
            completed_windows=completed_count,
            incomplete_windows=incomplete_count,
            windows=windows,
            aggregate_oos_net_return_pct=agg_net,
            aggregate_oos_sharpe=round(sum(sharpes) / len(sharpes), 4) if sharpes else None,
            aggregate_oos_win_rate_pct=round(sum(wrs) / len(wrs), 2) if wrs else None,
            aggregate_oos_profit_factor=round(sum(pfs) / len(pfs), 4) if pfs else None,
            aggregate_oos_max_drawdown_pct=round(max(dds), 4) if dds else None,
            total_oos_trades=total_oos_trades,
            profitable_window_ratio=prof_ratio,
            window_return_std_pct=ret_std,
            window_consistency_label=consistency_label,
            warnings=warnings,
        )

    def run_parameter_sensitivity(
        self,
        spec: StrategySpec,
        bars: Sequence[OHLCV],
        param_config: ParameterSensitivityConfig,
        *,
        evaluated_on: str = "in_sample",
        market: str | None = None,
        timeframe: str | None = None,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        cost_config: EvaluationCostConfig | None = None,
        ranking_criteria: RankingCriteria | None = None,
    ) -> ParameterSensitivityResult:
        """Evaluate deterministic parameter grid stability without peeking at OOS."""
        eff_cost = cost_config or EvaluationCostConfig()
        eff_criteria = ranking_criteria or RankingCriteria()
        clipped = _filter_and_validate_slice(bars, start_date=start_date, end_date=end_date)
        if not clipped:
            raise ValueError("Cannot run parameter sensitivity on an empty OHLCV slice")
        tf = timeframe or clipped[0].timeframe

        keys = sorted(param_config.param_grid.keys())
        value_lists = [param_config.param_grid[k] for k in keys]
        combos = list(itertools.product(*value_lists))
        if len(combos) > param_config.max_combinations:
            raise ValueError(
                f"Parameter grid yields {len(combos)} combinations (> "
                f"max_combinations={param_config.max_combinations})"
            )

        htf_clipped = (
            _filter_and_validate_slice(higher_timeframe_bars, end_date=clipped[-1].timestamp)
            if higher_timeframe_bars
            else None
        )
        pos_threshold = (
            param_config.positive_threshold
            if param_config.positive_threshold is not None
            else (1.0 if param_config.stability_metric == "profit_factor" else 0.0)
        )

        variants: list[ParameterVariantResult] = []
        valid_scores: list[tuple[dict[str, Any], float]] = []
        warnings: list[str] = []

        for combo in combos:
            combo_params = dict(zip(keys, combo, strict=True))
            merged = dict(spec.params)
            merged.update(combo_params)
            var_spec = spec.model_copy(update={"params": merged})
            try:
                rec = self._eval_engine.evaluate_single(
                    var_spec,
                    clipped,
                    market=market,
                    timeframe=tf,
                    higher_timeframe_bars=htf_clipped,
                    cost_config=eff_cost,
                    ranking_criteria=eff_criteria,
                    persist=False,
                )
                score = _extract_stability_value(rec.metrics, param_config.stability_metric)
                is_pos = (
                    rec.metrics.net_return_pct > 0.0
                    if rec.metrics.net_return_pct is not None
                    else None
                )
                if score is not None:
                    valid_scores.append((combo_params, score))
                variants.append(
                    ParameterVariantResult(
                        params=combo_params,
                        is_valid=True,
                        score=round(score, 4) if score is not None else None,
                        is_positive_net_return=is_pos,
                        metrics=rec.metrics,
                        evaluation_id=rec.evaluation_id,
                    )
                )
            except Exception as exc:
                variants.append(
                    ParameterVariantResult(
                        params=combo_params,
                        is_valid=False,
                        error=str(exc),
                    )
                )

        valid_count = sum(1 for v in variants if v.is_valid)
        failed_count = len(variants) - valid_count

        if len(combos) > 1:
            warnings.append(
                f"Evaluated {len(combos)} parameter combinations on '{evaluated_on}'; "
                "avoid selecting solely the single highest-scoring variant due to overfitting risk."
            )
        if failed_count > 0:
            warnings.append(f"{failed_count} invalid parameter combination(s) failed validation.")

        if not valid_scores:
            warnings.append(
                f"Metric '{param_config.stability_metric}' was unavailable for all valid parameter "
                "combinations."
            )
            return ParameterSensitivityResult(
                param_grid=param_config.param_grid,
                evaluated_on="in_sample" if evaluated_on == "in_sample" else "full_sample",
                dataset_fingerprint=_fingerprint_bars(clipped),
                start_date=clipped[0].timestamp.isoformat(),
                end_date=clipped[-1].timestamp.isoformat(),
                stability_metric=param_config.stability_metric,
                positive_threshold=pos_threshold,
                total_combinations=len(combos),
                valid_combinations=valid_count,
                failed_combinations=failed_count,
                stability_label="insufficient_data",
                variants=variants,
                warnings=warnings,
            )

        scores_only = [s for _, s in valid_scores]
        best_params, best_score = max(valid_scores, key=lambda pair: pair[1])
        median_s = statistics.median(scores_only)
        mean_s = statistics.mean(scores_only)
        std_s = statistics.stdev(scores_only) if len(scores_only) >= 2 else None
        score_range = max(scores_only) - min(scores_only)
        cov = abs(std_s / mean_s) if std_s is not None and abs(mean_s) > 1e-9 else None
        pos_ratio = sum(1 for s in scores_only if s > pos_threshold) / len(scores_only)

        # Stable region: parameter values appearing across combinations at/above median AND >
        # threshold
        region_cutoff = max(median_s, pos_threshold)
        region_combos = [p for p, s in valid_scores if s >= region_cutoff]
        stable_region: dict[str, list[Any]] = {}
        for k in keys:
            vals = []
            for p in region_combos:
                if p[k] not in vals:
                    vals.append(p[k])
            if vals:
                stable_region[k] = vals

        if len(scores_only) < 2:
            stability_label: Any = "insufficient_data"
        elif pos_ratio >= 0.70 and (cov is None or cov <= 0.75):
            stability_label = "stable"
        elif pos_ratio >= 0.45:
            stability_label = "moderate"
        else:
            stability_label = "fragile"

        return ParameterSensitivityResult(
            param_grid=param_config.param_grid,
            evaluated_on="in_sample" if evaluated_on == "in_sample" else "full_sample",
            dataset_fingerprint=_fingerprint_bars(clipped),
            start_date=clipped[0].timestamp.isoformat(),
            end_date=clipped[-1].timestamp.isoformat(),
            stability_metric=param_config.stability_metric,
            positive_threshold=pos_threshold,
            total_combinations=len(combos),
            valid_combinations=valid_count,
            failed_combinations=failed_count,
            best_params=best_params,
            best_score=round(best_score, 4),
            median_score=round(median_s, 4),
            mean_score=round(mean_s, 4),
            score_std=round(std_s, 4) if std_s is not None else None,
            score_range=round(score_range, 4),
            coefficient_of_variation=round(cov, 4) if cov is not None else None,
            positive_variant_ratio=round(pos_ratio, 4),
            stable_region_params=stable_region,
            stability_label=stability_label,
            variants=variants,
            warnings=warnings,
        )

    def run_cost_stress(
        self,
        spec: StrategySpec,
        bars: Sequence[OHLCV],
        *,
        market: str | None = None,
        timeframe: str | None = None,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        base_cost_config: EvaluationCostConfig | None = None,
        cost_stress_config: CostStressConfig | None = None,
        ranking_criteria: RankingCriteria | None = None,
    ) -> CostStressResult:
        """Re-evaluate strategy under progressively higher commission, spread, and slippage."""
        base_cost = base_cost_config or EvaluationCostConfig()
        eff_criteria = ranking_criteria or RankingCriteria()
        clipped = _filter_and_validate_slice(bars, start_date=start_date, end_date=end_date)
        if not clipped:
            raise ValueError("Cannot run cost stress test on an empty OHLCV slice")
        tf = timeframe or clipped[0].timeframe
        htf_clipped = (
            _filter_and_validate_slice(higher_timeframe_bars, end_date=clipped[-1].timestamp)
            if higher_timeframe_bars
            else None
        )

        scenarios = (
            cost_stress_config.scenarios
            if cost_stress_config is not None
            else _default_cost_scenarios(base_cost)
        )
        results: list[CostStressScenarioResult] = []
        warnings: list[str] = []

        for scenario in scenarios:
            sc_cost = EvaluationCostConfig(
                initial_capital=base_cost.initial_capital,
                commission_pct=scenario.commission_pct,
                slippage_pct=scenario.slippage_pct,
                spread_pct=scenario.spread_pct,
                risk_free_rate=base_cost.risk_free_rate,
                periods_per_year=base_cost.periods_per_year,
            )
            rec = self._eval_engine.evaluate_single(
                spec,
                clipped,
                market=market,
                timeframe=tf,
                higher_timeframe_bars=htf_clipped,
                cost_config=sc_cost,
                ranking_criteria=eff_criteria,
                persist=False,
            )
            m = rec.metrics
            prof = (m.net_return_pct > 0.0) if m.net_return_pct is not None else None
            results.append(
                CostStressScenarioResult(
                    scenario=scenario,
                    net_return_pct=m.net_return_pct,
                    gross_return_pct=m.gross_return_pct,
                    total_trading_costs=m.total_trading_costs,
                    cost_drag_pct=m.cost_drag_pct,
                    profit_factor=m.profit_factor,
                    sharpe_ratio=m.sharpe_ratio,
                    max_drawdown_pct=m.max_drawdown_pct,
                    profitable=prof,
                    metrics=m,
                    evaluation_id=rec.evaluation_id,
                )
            )

        base_res = results[0]
        first_unprof: str | None = None
        breached = False
        for sr in results:
            if sr.profitable is False and first_unprof is None:
                first_unprof = sr.scenario.name
                if base_res.profitable is True:
                    breached = True

        drop_pct: float | None = None
        if base_res.net_return_pct is not None and results[-1].net_return_pct is not None:
            drop_pct = round(base_res.net_return_pct - results[-1].net_return_pct, 4)

        if breached and first_unprof:
            warnings.append(
                "Profitability broke even / turned negative under scenario "
                f"'{first_unprofitable_or(first_unprof)}'."
            )
        elif base_res.profitable is False:
            warnings.append("Strategy is already unprofitable under baseline cost assumptions.")

        return CostStressResult(
            dataset_fingerprint=_fingerprint_bars(clipped),
            start_date=clipped[0].timestamp.isoformat(),
            end_date=clipped[-1].timestamp.isoformat(),
            base_scenario_name=base_res.scenario.name,
            scenarios=results,
            break_even_breached=breached,
            first_unprofitable_scenario=first_unprof,
            cost_sensitivity_drop_pct=drop_pct,
            warnings=warnings,
        )

    def evaluate(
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
        robustness_config: RobustnessConfig | None = None,
        persist: bool = True,
    ) -> RobustnessReport:
        """Run full Phase 11 robustness pipeline and persist report."""
        eff_cost = cost_config or EvaluationCostConfig()
        eff_cfg = robustness_config or RobustnessConfig()
        clipped = _filter_and_validate_slice(bars, start_date=start_date, end_date=end_date)
        if not clipped:
            raise ValueError("Cannot evaluate robustness on an empty OHLCV slice")
        tf = timeframe or clipped[0].timeframe
        if tf != clipped[0].timeframe:
            raise ValueError(
                f"Requested timeframe {tf!r} does not match bar timeframe {clipped[0].timeframe!r}"
            )
        htf_clipped = (
            _filter_and_validate_slice(higher_timeframe_bars, end_date=clipped[-1].timestamp)
            if higher_timeframe_bars
            else None
        )

        # Ensure ranking_criteria min_trades aligns with robustness significance threshold
        criteria = eff_cfg.ranking_criteria.model_copy(
            update={"min_trades_for_significance": eff_cfg.min_trades_for_significance}
        )

        full_rec = self._eval_engine.evaluate_single(
            spec,
            clipped,
            market=market,
            timeframe=tf,
            higher_timeframe_bars=htf_clipped,
            cost_config=eff_cost,
            ranking_criteria=criteria,
            persist=False,
        )

        is_oos = self.run_is_oos(
            spec,
            clipped,
            market=market,
            timeframe=tf,
            higher_timeframe_bars=htf_clipped,
            split_config=eff_cfg.split,
            cost_config=eff_cost,
            ranking_criteria=criteria,
        )

        wf_res: WalkForwardResult | None = None
        if eff_cfg.walk_forward is not None:
            wf_res = self.run_walk_forward(
                spec,
                clipped,
                market=market,
                timeframe=tf,
                higher_timeframe_bars=htf_clipped,
                walk_forward_config=eff_cfg.walk_forward,
                cost_config=eff_cost,
                ranking_criteria=criteria,
            )

        ps_res: ParameterSensitivityResult | None = None
        if eff_cfg.parameter_sensitivity is not None:
            ps_cfg = eff_cfg.parameter_sensitivity
            if ps_cfg.use_in_sample_only and is_oos.in_sample_bars >= 2:
                is_bars, _, _, _, _, _ = self._split_chronological(clipped, eff_cfg.split)
                ps_bars = is_bars
                ps_scope = "in_sample"
            else:
                ps_bars = clipped
                ps_scope = "full_sample"
            ps_res = self.run_parameter_sensitivity(
                spec,
                ps_bars,
                ps_cfg,
                evaluated_on=ps_scope,
                market=market,
                timeframe=tf,
                higher_timeframe_bars=htf_clipped,
                cost_config=eff_cost,
                ranking_criteria=criteria,
            )

        cs_res = self.run_cost_stress(
            spec,
            clipped,
            market=market,
            timeframe=tf,
            higher_timeframe_bars=htf_clipped,
            base_cost_config=eff_cost,
            cost_stress_config=eff_cfg.cost_stress,
            ranking_criteria=criteria,
        )

        regime_res = _build_regime_robustness(
            full_rec, min_regime_trades=eff_cfg.min_regime_trades
        )

        # Deterministic bootstrap CIs from BacktestEngine trades & equity curve returns
        trade_pnls, bar_rets = self._run_raw_backtest_for_ci(
            spec,
            clipped,
            market=market,
            timeframe=tf,
            htf_bars=htf_clipped,
            cost_config=eff_cost,
        )
        cis = [
            _bootstrap_mean_ci(
                trade_pnls,
                confidence_level=eff_cfg.confidence_level,
                n_samples=eff_cfg.bootstrap_samples,
                seed=eff_cfg.bootstrap_seed,
                metric_name="expectancy_per_trade",
                min_obs=2,
            ),
            _bootstrap_mean_ci(
                bar_rets,
                confidence_level=eff_cfg.confidence_level,
                n_samples=eff_cfg.bootstrap_samples,
                seed=eff_cfg.bootstrap_seed + 1,
                metric_name="mean_bar_return",
                min_obs=5,
            ),
        ]

        stats_diag = self._build_statistical_diagnostics(
            full_rec=full_rec,
            is_oos=is_oos,
            wf_res=wf_res,
            ps_res=ps_res,
            cs_res=cs_res,
            regime_res=regime_res,
            cis=cis,
            cfg=eff_cfg,
        )

        verdict, verdict_reasons = self._compute_verdict(
            is_oos=is_oos,
            wf_res=wf_res,
            ps_res=ps_res,
            cs_res=cs_res,
            stats_diag=stats_diag,
        )

        all_warnings: list[str] = []
        for src in (
            full_rec.warnings,
            is_oos.warnings,
            wf_res.warnings if wf_res else [],
            ps_res.warnings if ps_res else [],
            cs_res.warnings,
            regime_res.warnings,
            stats_diag.overfitting_signals,
            stats_diag.selection_bias_warnings,
        ):
            all_warnings.extend(src)

        report = RobustnessReport(
            report_id=f"rob_{uuid.uuid4().hex[:14]}",
            created_at=datetime.now(UTC),
            strategy_name=full_rec.strategy_name,
            strategy_type=full_rec.strategy_type,
            strategy_id=full_rec.strategy_id,
            strategy_config=full_rec.strategy_config,
            symbol=full_rec.symbol,
            market=market,
            timeframe=tf,
            higher_timeframe=spec.higher_timeframe,
            start_date=full_rec.start_date,
            end_date=full_rec.end_date,
            dataset_fingerprint=full_rec.dataset_fingerprint,
            cost_config=eff_cost,
            robustness_config=eff_cfg,
            full_sample_record=full_rec,
            is_oos=is_oos,
            walk_forward=wf_res,
            parameter_sensitivity=ps_res,
            cost_stress=cs_res,
            regime_robustness=regime_res,
            statistical_diagnostics=stats_diag,
            verdict=verdict,
            verdict_reasons=verdict_reasons,
            warnings=list(dict.fromkeys(all_warnings)),
            paper_only=True,
            auto_activate=False,
        )
        if persist and self._store is not None:
            self._store.save_report(report)
        return report

    @staticmethod
    def _build_statistical_diagnostics(
        *,
        full_rec: StrategyEvaluationRecord,
        is_oos: InSampleOutOfSampleResult,
        wf_res: WalkForwardResult | None,
        ps_res: ParameterSensitivityResult | None,
        cs_res: CostStressResult,
        regime_res: RegimeRobustnessResult,
        cis: list[ConfidenceInterval],
        cfg: RobustnessConfig,
    ) -> StatisticalDiagnostics:
        total_trades = full_rec.metrics.total_trades
        sample_ok = total_trades >= cfg.min_trades_for_significance
        signals: list[str] = []
        bias_warnings: list[str] = []
        severe_flags = 0
        moderate_flags = 0

        if not sample_ok:
            signals.append(
                f"Small trade sample ({total_trades} < required "
                f"{cfg.min_trades_for_significance}); "
                "metrics are descriptive only, not statistically conclusive."
            )
            moderate_flags += 1

        gap_pct: float | None = None
        net_det = is_oos.deterioration.get("net_return_pct")
        if (
            net_det
            and net_det.in_sample_value is not None
            and net_det.out_of_sample_value is not None
        ):
            gap_pct = round(net_det.in_sample_value - net_det.out_of_sample_value, 4)
            if net_det.in_sample_value > 0.0 and net_det.out_of_sample_value < 0.0:
                signals.append(
                    f"Sign flip from positive IS ({net_det.in_sample_value:+.2f}%) to negative OOS "
                    f"({net_det.out_of_sample_value:+.2f}%)."
                )
                severe_flags += 1
            elif (
                net_det.relative_drop_pct is not None
                and net_det.relative_drop_pct >= cfg.max_acceptable_is_oos_drop_pct
            ):
                signals.append(
                    f"IS-to-OOS net return dropped {net_det.relative_drop_pct:.1f}% (>= threshold "
                    f"{cfg.max_acceptable_is_oos_drop_pct:.1f}%)."
                )
                moderate_flags += 1

        if wf_res is not None:
            if wf_res.window_consistency_label == "inconsistent":
                signals.append(
                    "Walk-forward windows inconsistent (profitable ratio "
                    f"{wf_res.profitable_window_ratio})."
                )
                severe_flags += 1
            elif wf_res.window_consistency_label == "mixed":
                signals.append(
                    "Walk-forward windows show mixed consistency (profitable ratio "
                    f"{wf_res.profitable_window_ratio})."
                )
                moderate_flags += 1
            if wf_res.config.candidate_params and len(wf_res.config.candidate_params) > 1:
                bias_warnings.append(
                    f"Walk-forward selection tested {len(wf_res.config.candidate_params)} "
                    "candidate parameter sets per window."
                )

        if ps_res is not None:
            if ps_res.stability_label == "fragile":
                signals.append(
                    "Parameter landscape is fragile (positive "
                    f"ratio={ps_res.positive_variant_ratio})."
                )
                severe_flags += 1
            elif ps_res.stability_label == "moderate":
                moderate_flags += 1
            if ps_res.total_combinations > 1:
                bias_warnings.append(
                    f"Multiple-testing warning: {ps_res.total_combinations} parameter combinations "
                    "evaluated."
                )

        if cs_res.break_even_breached:
            first_u = cs_res.first_unprofitable_scenario or "higher_cost"
            signals.append(
                f"Cost fragility: strategy turns unprofitable under scenario '{first_u}'."
            )
            if first_u in {"moderate_1_5x", "high_2x"}:
                severe_flags += 1
            else:
                moderate_flags += 1

        if regime_res.consistency_ratio is not None and regime_res.consistency_ratio < 0.5:
            signals.append(
                "Regime inconsistency: only "
                f"{len(regime_res.profitable_regimes)}/{len(regime_res.active_regimes)} active "
                "regimes profitable."
            )
            moderate_flags += 1

        if not sample_ok and severe_flags == 0:
            risk: Any = "indeterminate"
        elif severe_flags >= 1:
            risk = "high"
        elif moderate_flags >= 2:
            risk = "moderate"
        else:
            risk = "low"

        exp_ci = next((c for c in cis if c.metric == "expectancy_per_trade"), None)
        ci_spans_zero = (
            exp_ci is not None
            and exp_ci.lower is not None
            and exp_ci.upper is not None
            and exp_ci.lower <= 0.0 <= exp_ci.upper
        )
        if not sample_ok:
            note = (
                "Insufficient trade count; all figures are descriptive backtest observations, "
                "not statistically significant evidence of a durable edge."
            )
        elif ci_spans_zero:
            note = (
                f"Trade-level expectancy {int(cfg.confidence_level * 100)}% bootstrap CI spans "
                "zero; "
                "edge is not statistically distinguishable from noise on this sample."
            )
        else:
            note = (
                "Descriptive metrics passed sample-size threshold; historical robustness does not "
                "guarantee future live performance."
            )

        return StatisticalDiagnostics(
            total_trades=total_trades,
            sample_size_sufficient=sample_ok,
            min_trades_required=cfg.min_trades_for_significance,
            confidence_intervals=cis,
            is_oos_gap_pct=gap_pct,
            parameter_sensitivity_label=ps_res.stability_label if ps_res else None,
            window_consistency_ratio=wf_res.profitable_window_ratio if wf_res else None,
            window_return_std_pct=wf_res.window_return_std_pct if wf_res else None,
            overfitting_risk=risk,
            overfitting_signals=signals,
            selection_bias_warnings=bias_warnings,
            statistical_conclusion_note=note,
        )

    @staticmethod
    def _compute_verdict(
        *,
        is_oos: InSampleOutOfSampleResult,
        wf_res: WalkForwardResult | None,
        ps_res: ParameterSensitivityResult | None,
        cs_res: CostStressResult,
        stats_diag: StatisticalDiagnostics,
    ) -> tuple[RobustnessVerdict, list[str]]:
        reasons: list[str] = []
        if is_oos.insufficient_history or not stats_diag.sample_size_sufficient:
            reasons.append(
                "Insufficient historical bars or trade sample size for robust classification."
            )
            return RobustnessVerdict.INSUFFICIENT_DATA, reasons
        if wf_res is not None and wf_res.completed_windows < 2:
            reasons.append("Fewer than 2 completed walk-forward windows available.")
            return RobustnessVerdict.INSUFFICIENT_DATA, reasons

        if stats_diag.overfitting_risk == "high":
            reasons.extend(stats_diag.overfitting_signals[:3])
            return RobustnessVerdict.FRAGILE, reasons

        oos_net = (
            is_oos.out_of_sample_record.metrics.net_return_pct
            if is_oos.out_of_sample_record
            else None
        )
        if oos_net is not None and oos_net <= 0.0:
            reasons.append(f"Non-positive out-of-sample net return ({oos_net:+.2f}%).")
            return RobustnessVerdict.FRAGILE, reasons

        wf_ok = wf_res is None or wf_res.window_consistency_label == "consistent"
        ps_ok = ps_res is None or ps_res.stability_label in {"stable", "insufficient_data"}
        cost_ok = not cs_res.break_even_breached

        if stats_diag.overfitting_risk == "low" and wf_ok and ps_ok and cost_ok:
            reasons.append(
                f"Passed sample, OOS ({oos_net:+.2f}%), cost-stress, and overfitting diagnostics."
                if oos_net is not None
                else "Passed sample, cost-stress, and overfitting diagnostics."
            )
            return RobustnessVerdict.ROBUST, reasons

        reasons.append(
            "Mixed robustness signals across OOS, cost stress, regime, or sensitivity checks."
        )
        reasons.extend(stats_diag.overfitting_signals[:2])
        return RobustnessVerdict.MODERATE, reasons

    def compare_reports(
        self,
        reports: Sequence[RobustnessReport],
        *,
        persist: bool = True,
    ) -> RobustnessComparisonReport:
        """Compare multiple persisted RobustnessReport instances transparently."""
        if not reports:
            raise ValueError("At least one RobustnessReport is required for comparison")

        fingerprints = {r.report_id: r.dataset_fingerprint for r in reports}
        same_dataset = len(set(fingerprints.values())) == 1
        cost_keys = {r.cost_config.model_dump_json() for r in reports}
        same_costs = len(cost_keys) == 1
        warnings: list[str] = []
        if not same_dataset:
            warnings.append(
                "Compared reports use different dataset fingerprints; results may not be "
                "apples-to-apples."
            )
        if not same_costs:
            warnings.append(
                "Compared reports use different transaction-cost/capital configs; interpret "
                "carefully."
            )

        verdict_rank = {
            RobustnessVerdict.ROBUST: 3,
            RobustnessVerdict.MODERATE: 2,
            RobustnessVerdict.INSUFFICIENT_DATA: 1,
            RobustnessVerdict.FRAGILE: 0,
        }
        risk_rank = {"low": 3, "moderate": 2, "indeterminate": 1, "high": 0}

        sorted_reports = sorted(
            reports,
            key=lambda r: (
                verdict_rank[r.verdict],
                risk_rank.get(r.statistical_diagnostics.overfitting_risk, 0),
                1 if r.statistical_diagnostics.sample_size_sufficient else 0,
                (
                    r.is_oos.out_of_sample_record.metrics.sharpe_ratio
                    if (
                        r.is_oos
                        and r.is_oos.out_of_sample_record
                        and r.is_oos.out_of_sample_record.metrics.sharpe_ratio is not None
                    )
                    else -999.0
                ),
                (
                    r.is_oos.out_of_sample_record.metrics.net_return_pct
                    if (
                        r.is_oos
                        and r.is_oos.out_of_sample_record
                        and r.is_oos.out_of_sample_record.metrics.net_return_pct is not None
                    )
                    else -999.0
                ),
            ),
            reverse=True,
        )

        entries: list[RobustnessComparisonEntry] = []
        for idx, r in enumerate(sorted_reports, start=1):
            oos_m = (
                r.is_oos.out_of_sample_record.metrics
                if (r.is_oos and r.is_oos.out_of_sample_record)
                else None
            )
            entries.append(
                RobustnessComparisonEntry(
                    rank=idx,
                    report_id=r.report_id,
                    strategy_name=r.strategy_name,
                    strategy_type=r.strategy_type,
                    symbol=r.symbol,
                    timeframe=r.timeframe,
                    dataset_fingerprint=r.dataset_fingerprint,
                    verdict=r.verdict,
                    overfitting_risk=r.statistical_diagnostics.overfitting_risk,
                    total_trades=r.statistical_diagnostics.total_trades,
                    sample_size_sufficient=r.statistical_diagnostics.sample_size_sufficient,
                    oos_net_return_pct=oos_m.net_return_pct if oos_m else None,
                    oos_sharpe=oos_m.sharpe_ratio if oos_m else None,
                    wf_profitable_window_ratio=r.walk_forward.profitable_window_ratio
                    if r.walk_forward
                    else None,
                    parameter_stability_label=r.parameter_sensitivity.stability_label
                    if r.parameter_sensitivity
                    else None,
                    cost_break_even_breached=r.cost_stress.break_even_breached
                    if r.cost_stress
                    else None,
                    regime_consistency_ratio=r.regime_robustness.consistency_ratio
                    if r.regime_robustness
                    else None,
                    summary=(
                        f"{r.strategy_name}: verdict={r.verdict.value}, "
                        f"overfitting_risk={r.statistical_diagnostics.overfitting_risk}, "
                        f"trades={r.statistical_diagnostics.total_trades}"
                    ),
                )
            )

        top = entries[0]
        summary = (
            f"Compared {len(entries)} robustness report(s). Highest-ranked: "
            f"{top.strategy_name} (verdict={top.verdict.value}, "
            f"overfitting_risk={top.overfitting_risk})."
        )
        comp = RobustnessComparisonReport(
            comparison_id=f"rcmp_{uuid.uuid4().hex[:14]}",
            created_at=datetime.now(UTC),
            report_ids=[r.report_id for r in reports],
            same_dataset=same_dataset,
            same_costs=same_costs,
            dataset_fingerprints=fingerprints,
            entries=entries,
            comparison_summary=summary,
            warnings=warnings,
            paper_only=True,
            auto_activate=False,
        )
        if persist and self._store is not None:
            self._store.save_comparison(comp)
        return comp


def first_unprofitable_or(name: str | None) -> str:
    return name or "higher_cost"
