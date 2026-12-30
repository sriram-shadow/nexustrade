"""Backtest runner that wires the agent pipeline + YAML strategy
into the existing :class:`BacktestEngine`.

The base ``BacktestEngine.run()`` accepts a ``strategy_fn(bar, position,
portfolio) -> "buy" | "sell" | None`` callable. This module builds such
a callable from either:

- A :class:`YAMLStrategy` (rule-based on indicators / agent signals)
- A list of agent adapters with a :class:`SignalAggregator`

Results are stored in :class:`RuntimeState.backtests` so the dashboard
can render the equity curve, trade ledger, and metrics.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.agents.aggregator import SignalAggregator
from nexustrade.backtest.engine import BacktestEngine, BacktestResult
from nexustrade.backtest.metrics import compute_metrics, resolve_annualization_periods
from nexustrade.core.interfaces import AgentInterface, DataProviderInterface
from nexustrade.core.models import (
    OHLCV,
    AgentSignal,
    MarketContext,
)
from nexustrade.indicators import (
    DEFAULT_INDICATOR_SPECS,
    IndicatorEngine,
    IndicatorSpec,
)
from nexustrade.runtime.state import RuntimeState, get_runtime_state
from nexustrade.strategy.base import (
    BaseStrategy,
    StrategyConfig,
    closed_higher_timeframe_bars,
    timeframe_duration,
)
from nexustrade.strategy.engine import YAMLStrategy
from nexustrade.strategy.parser import parse_strategy
from nexustrade.strategy.registry import StrategyRegistry

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _result_to_dict(r: BacktestResult) -> dict[str, Any]:
    return {
        "strategy_name": r.strategy_name,
        "symbol": r.symbol,
        "start_date": r.start_date,
        "end_date": r.end_date,
        "initial_capital": r.initial_capital,
        "final_value": r.final_value,
        "metrics": r.metrics.to_dict(),
        "equity_curve": list(r.equity_curve),
        "trades": list(r.trades),
        "signals": list(r.signals),
    }


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


def make_sma_crossover_strategy(short: int = 20, long: int = 50) -> Any:
    """A canonical SMA crossover strategy as the demo default."""

    closes: list[float] = []

    def _strategy(bar, position, portfolio):  # type: ignore[no-untyped-def]
        closes.append(bar.close)
        if len(closes) < long:
            return None
        sma_short = sum(closes[-short:]) / short
        sma_long = sum(closes[-long:]) / long
        if position is None and sma_short > sma_long:
            return "buy"
        if position is not None and sma_short < sma_long:
            return "sell"
        return None

    return _strategy


def _collect_condition_names(conditions: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for cond in conditions:
        ctype = cond.get("type")
        if ctype == "indicator" and isinstance(cond.get("name"), str):
            names.add(cond["name"])
        elif ctype == "price" and isinstance(cond.get("field"), str):
            names.add(cond["field"])
        elif ctype == "composite" and isinstance(cond.get("conditions"), list):
            names.update(_collect_condition_names(cond["conditions"]))
    return names


def _infer_indicator_specs(strategy: YAMLStrategy) -> list[IndicatorSpec]:
    """Start from DEFAULT_INDICATOR_SPECS and add specs referenced by YAML rules."""
    specs = list(DEFAULT_INDICATOR_SPECS)
    seen = {spec.cache_key() for spec in specs}
    referenced: set[str] = set()
    for rule in getattr(strategy, "_rules", []):
        referenced.update(_collect_condition_names(getattr(rule, "entry_conditions", [])))
        referenced.update(_collect_condition_names(getattr(rule, "exit_conditions", [])))

    extra_map: dict[str, IndicatorSpec] = {
        "fib_0": IndicatorSpec("fibonacci"),
        "fib_236": IndicatorSpec("fibonacci"),
        "fib_382": IndicatorSpec("fibonacci"),
        "fib_500": IndicatorSpec("fibonacci"),
        "fib_618": IndicatorSpec("fibonacci"),
        "fib_786": IndicatorSpec("fibonacci"),
        "fib_1000": IndicatorSpec("fibonacci"),
        "supertrend": IndicatorSpec("supertrend"),
        "supertrend_direction": IndicatorSpec("supertrend"),
        "plus_di": IndicatorSpec("adx"),
        "minus_di": IndicatorSpec("adx"),
        "cci": IndicatorSpec("cci"),
        "mfi": IndicatorSpec("mfi"),
        "roc": IndicatorSpec("roc"),
        "momentum": IndicatorSpec("momentum"),
        "cmf": IndicatorSpec("cmf"),
        "psar": IndicatorSpec("parabolic_sar"),
        "psar_direction": IndicatorSpec("parabolic_sar"),
        "stoch_rsi_k": IndicatorSpec("stoch_rsi"),
        "stoch_rsi_d": IndicatorSpec("stoch_rsi"),
        "donchian_upper": IndicatorSpec("donchian_channels"),
        "donchian_middle": IndicatorSpec("donchian_channels"),
        "donchian_lower": IndicatorSpec("donchian_channels"),
        "keltner_upper": IndicatorSpec("keltner_channels"),
        "keltner_middle": IndicatorSpec("keltner_channels"),
        "keltner_lower": IndicatorSpec("keltner_channels"),
        "nearest_support": IndicatorSpec("support_resistance"),
        "nearest_resistance": IndicatorSpec("support_resistance"),
        "pivot_pp": IndicatorSpec("pivot_points"),
        "pivot_r1": IndicatorSpec("pivot_points"),
        "pivot_r2": IndicatorSpec("pivot_points"),
        "pivot_r3": IndicatorSpec("pivot_points"),
        "pivot_s1": IndicatorSpec("pivot_points"),
        "pivot_s2": IndicatorSpec("pivot_points"),
        "pivot_s3": IndicatorSpec("pivot_points"),
    }

    for field_name in sorted(referenced):
        spec = extra_map.get(field_name)
        if spec is None:
            for prefix in ("sma_", "ema_", "wma_", "vwma_", "volume_sma_", "volume_ratio_"):
                if field_name.startswith(prefix):
                    suffix = field_name[len(prefix) :]
                    if suffix.isdigit() and int(suffix) >= 1:
                        spec = IndicatorSpec(prefix[:-1], {"period": int(suffix)})
                    break
        if spec is not None and spec.cache_key() not in seen:
            specs.append(spec)
            seen.add(spec.cache_key())
    return specs


def make_yaml_strategy_fn(
    strategy: YAMLStrategy,
    agents: list[AgentInterface] | None = None,
    aggregator: SignalAggregator | None = None,
    indicator_engine: IndicatorEngine | None = None,
    indicator_specs: Sequence[IndicatorSpec] | None = None,
    higher_timeframe_bars: Sequence[OHLCV] | None = None,
    higher_timeframe: str | None = None,
) -> Any:
    """Build a backtest-compatible callable from a YAMLStrategy.

    On each bar, causal technical indicators are computed strictly from bars
    observed up to that point (``bars_seen``), optional agents run, and YAML
    entry/exit rules evaluate against the resulting context and signals.
    Higher-timeframe bars (when provided) are strictly filtered to closed
    candles using ``closed_higher_timeframe_bars`` so no future bar leaks.
    """

    bars_seen: list[OHLCV] = []
    engine = indicator_engine or IndicatorEngine()
    specs = _infer_indicator_specs(strategy)
    if indicator_specs is not None:
        seen_spec_keys = {spec.cache_key() for spec in specs}
        for spec in indicator_specs:
            if spec.cache_key() not in seen_spec_keys:
                specs.append(spec)
                seen_spec_keys.add(spec.cache_key())

    def _strategy(bar, position, portfolio):  # type: ignore[no-untyped-def]
        bars_seen.append(bar)
        tech = engine.compute_technical_indicators(bars_seen, specs=specs)
        technicals = {bar.timeframe: tech} if tech is not None else {}
        ohlcv_map: dict[str, list[OHLCV]] = {bar.timeframe: list(bars_seen)}

        if higher_timeframe_bars:
            htf = higher_timeframe or higher_timeframe_bars[0].timeframe
            decision_ts = bar.timestamp.astimezone(UTC) + timeframe_duration(bar.timeframe)
            closed_htf = closed_higher_timeframe_bars(
                higher_timeframe_bars, decision_ts, higher_timeframe=htf
            )
            if closed_htf:
                ohlcv_map[htf] = closed_htf
                htf_tech = engine.compute_technical_indicators(closed_htf, specs=specs)
                if htf_tech is not None:
                    technicals[htf] = htf_tech

        context = MarketContext(
            symbol=bar.symbol,
            current_price=bar.close,
            ohlcv=ohlcv_map,
            technicals=technicals,
            news=[],
            fundamentals={},
            sentiment_scores=[],
            factor_signals={},
            recent_signals=[],
            memory=[],
            portfolio=portfolio,
            config={},
        )

        # Optionally execute agents synchronously via asyncio.run
        signals: list[AgentSignal] = []
        if agents:
            try:
                signals = asyncio.run(_run_agents(agents, context))
            except RuntimeError:
                # Already in event loop — skip; rule still works without agents.
                signals = []

        if position is None:
            if strategy.evaluate_entry(context, signals):
                return "buy"
        else:
            if strategy.evaluate_exit(context, signals, position):
                return "sell"
        return None

    return _strategy


async def _run_agents(
    agents: list[AgentInterface], context: MarketContext
) -> list[AgentSignal]:
    results = await asyncio.gather(*(a.analyze(context) for a in agents), return_exceptions=True)
    out: list[AgentSignal] = []
    for r in results:
        if isinstance(r, AgentSignal):
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


async def run_backtest(
    *,
    symbol: str,
    timeframe: str = "1d",
    start: datetime,
    end: datetime,
    data_provider: DataProviderInterface,
    initial_capital: float = 100_000.0,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.001,
    spread_pct: float = 0.0,
    strategy_yaml: str | Path | None = None,
    strategy: str | BaseStrategy | None = None,
    strategy_params: dict[str, Any] | None = None,
    higher_timeframe_bars: Sequence[OHLCV] | None = None,
    indicator_specs: Sequence[IndicatorSpec] | None = None,
    name: str | None = None,
    state: RuntimeState | None = None,
    market: str | None = None,
    periods_per_year: float | None = None,
    risk_free_rate: float = 0.04,
) -> dict[str, Any]:
    """Fetch historical data and run a backtest.

    Parameters
    ----------
    symbol, timeframe, start, end:
        Identify the data slice to fetch.
    data_provider:
        Used to fetch OHLCV bars. Yahoo works without credentials.
    strategy_yaml:
        Optional path to a YAML strategy (declarative rules or ``strategy_type``).
    strategy:
        Optional registered strategy name (e.g. ``"ema_crossover"``) or a
        configured :class:`BaseStrategy` instance.
    strategy_params:
        Optional parameter overrides applied to built-in or ``strategy_type`` strategies.
    higher_timeframe_bars:
        Optional pre-fetched higher-timeframe OHLCV bars for multi-timeframe strategies.
    indicator_specs:
        Additional indicator specifications for YAML rules, combined with inferred defaults.
    name:
        Backtest result name. Defaults to ``f"{strategy_name}-{symbol}"``.
    state:
        Runtime state to write results into. Defaults to the singleton.
    risk_free_rate:
        Annualized risk-free rate as a decimal fraction (default ``0.04``).
    """
    if strategy is not None and strategy_yaml is not None:
        raise ValueError("Specify at most one of 'strategy' or 'strategy_yaml'")

    state = state or get_runtime_state()
    resolve_annualization_periods(
        timeframe=timeframe, market=market, periods_per_year=periods_per_year
    )

    bars = await data_provider.get_ohlcv(symbol, timeframe, start, end)
    if not bars:
        empty_metrics = compute_metrics(
            [],
            [],
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
            timeframe=timeframe,
            market=market,
            periods_per_year=periods_per_year,
        )
        result_dict = {
            "strategy_name": name or "backtest",
            "symbol": symbol,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "initial_capital": initial_capital,
            "final_value": initial_capital,
            "metrics": empty_metrics.to_dict(),
            "equity_curve": [initial_capital],
            "trades": [],
            "signals": [],
            "costs": {
                "commission_pct": commission_pct,
                "spread_pct": spread_pct,
                "slippage_pct": slippage_pct,
            },
            "error": "No bars returned by data provider",
        }
        state.store_backtest_result(name or symbol, result_dict)
        return result_dict

    shared_engine = IndicatorEngine()
    strategy_obj: BaseStrategy | None = None
    if isinstance(strategy, BaseStrategy):
        strategy_obj = strategy
    elif isinstance(strategy, str):
        cfg = StrategyConfig(
            name=strategy,
            primary_timeframe=timeframe,
            params=dict(strategy_params or {}),
        )
        strategy_obj = StrategyRegistry.default().create(strategy, config=cfg)
    elif strategy_yaml is not None:
        definition = parse_strategy(strategy_yaml)
        if definition.strategy_type:
            strategy_obj = StrategyRegistry.default().create_from_definition(
                definition, **(strategy_params or {})
            )
        else:
            yaml_strategy = YAMLStrategy(definition)
            strategy_fn = make_yaml_strategy_fn(
                yaml_strategy,
                indicator_engine=shared_engine,
                indicator_specs=indicator_specs,
                higher_timeframe_bars=higher_timeframe_bars,
                higher_timeframe=definition.higher_timeframe,
            )
            strategy_name = definition.name
    else:
        strategy_fn = make_sma_crossover_strategy()
        strategy_name = name or "sma_crossover_20_50"

    if strategy_obj is not None:
        htf_bars = higher_timeframe_bars
        if htf_bars is None and strategy_obj.config.higher_timeframe is not None:
            htf_bars = await data_provider.get_ohlcv(
                symbol, strategy_obj.config.higher_timeframe, start, end
            )
        strategy_fn = strategy_obj.to_backtest_fn(
            higher_timeframe_bars=htf_bars,
            indicator_engine=shared_engine,
            market=market,
        )
        strategy_name = name or strategy_obj.name

    engine = BacktestEngine(
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
        spread_pct=spread_pct,
    )
    benchmark = engine.run_buy_and_hold(
        bars,
        timeframe=timeframe,
        market=market,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )
    raw = engine.run(
        bars,
        strategy_fn=strategy_fn,
        strategy_name=strategy_name,
        timeframe=timeframe,
        market=market,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
        benchmark_return=benchmark.metrics.total_return,
    )

    result_dict = _result_to_dict(raw)
    result_dict["timeframe"] = timeframe
    result_dict["data_source"] = data_provider.name
    result_dict["costs"] = {
        "commission_pct": commission_pct,
        "spread_pct": spread_pct,
        "slippage_pct": slippage_pct,
    }

    state.store_backtest_result(name or strategy_name, result_dict)
    metrics_summary = result_dict.get("metrics")
    if isinstance(metrics_summary, dict):
        state.record_audit(
            "system",
            "info",
            f"Backtest completed: {strategy_name} on {symbol} → "
            f"{metrics_summary['total_return_pct']:.2f}% return, "
            f"{metrics_summary['total_trades']} trades",
        )
    return result_dict


def run_backtest_sync(**kwargs: Any) -> dict[str, Any]:
    """Synchronous wrapper for use from CLI / Streamlit."""
    return asyncio.run(run_backtest(**kwargs))
