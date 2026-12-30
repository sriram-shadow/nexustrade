"""Core strategy abstractions, configuration, signals, and multi-timeframe safety."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from nexustrade.backtest.engine import BacktestSignal
from nexustrade.core.interfaces import StrategyInterface
from nexustrade.core.models import (
    OHLCV,
    AgentSignal,
    MarketContext,
    Position,
)
from nexustrade.indicators import (
    IndicatorEngine,
    IndicatorResult,
    IndicatorSpec,
)

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "2m": 120,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
    "1wk": 604800,
}


def timeframe_duration(timeframe: str) -> timedelta:
    """Return candle duration for *timeframe*."""
    tf = timeframe.strip()
    if tf not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe for candle alignment: {timeframe!r}")
    return timedelta(seconds=TIMEFRAME_SECONDS[tf])


def closed_higher_timeframe_bars(
    higher_bars: Sequence[OHLCV],
    decision_timestamp: datetime,
    higher_timeframe: str | None = None,
) -> list[OHLCV]:
    """Return only higher-timeframe bars guaranteed closed by ``decision_timestamp``.

    Because OHLCV timestamps mark candle *open* time, a higher-timeframe candle
    is only observable once ``bar.timestamp + duration(htf) <= decision_timestamp``.
    """
    if decision_timestamp.tzinfo is None or decision_timestamp.utcoffset() is None:
        raise ValueError("decision_timestamp must be timezone-aware")
    if not higher_bars:
        return []
    tf = higher_timeframe or higher_bars[0].timeframe
    duration = timeframe_duration(tf)
    cutoff_utc = decision_timestamp.astimezone(UTC)
    return [
        bar
        for bar in higher_bars
        if bar.timestamp.astimezone(UTC) + duration <= cutoff_utc
    ]


class StrategyAction(StrEnum):
    ENTRY_LONG = "entry_long"
    ENTRY_SHORT = "entry_short"
    EXIT_LONG = "exit_long"
    EXIT_SHORT = "exit_short"
    INVALIDATE = "invalidate"
    HOLD = "hold"


class StrategyConfig(BaseModel):
    """Consistent strategy configuration across built-in and YAML strategies."""

    name: str
    strategy_id: str = ""
    version: str = "1.0"
    description: str = ""
    markets: list[str] = Field(
        default_factory=lambda: ["us_equity", "india_equity", "forex", "precious_metals", "crypto"]
    )
    symbols: list[str] = Field(default_factory=list)
    primary_timeframe: str = "1d"
    higher_timeframe: str | None = None
    allow_long: bool = True
    allow_short: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Strategy name must not be empty")
        return value.strip()

    @field_validator("primary_timeframe")
    @classmethod
    def _valid_primary_tf(cls, value: str) -> str:
        if value.strip() not in TIMEFRAME_SECONDS:
            raise ValueError(f"Unsupported primary_timeframe: {value!r}")
        return value.strip()

    @field_validator("higher_timeframe")
    @classmethod
    def _valid_higher_tf(cls, value: str | None) -> str | None:
        if value is None:
            return None
        tf = value.strip()
        if tf not in TIMEFRAME_SECONDS:
            raise ValueError(f"Unsupported higher_timeframe: {value!r}")
        return tf

    def model_post_init(self, __context: Any) -> None:
        if (
            self.higher_timeframe is not None
            and TIMEFRAME_SECONDS[self.higher_timeframe]
            <= TIMEFRAME_SECONDS[self.primary_timeframe]
        ):
            raise ValueError(
                f"higher_timeframe ({self.higher_timeframe}) must be larger than "
                f"primary_timeframe ({self.primary_timeframe})"
            )
        if not self.strategy_id:
            payload = json.dumps(
                {
                    "name": self.name,
                    "version": self.version,
                    "primary_timeframe": self.primary_timeframe,
                    "higher_timeframe": self.higher_timeframe,
                    "params": self.params,
                },
                sort_keys=True,
                default=str,
            )
            digest = hashlib.sha256(payload.encode()).hexdigest()[:10]
            object.__setattr__(self, "strategy_id", f"{self.name}:{self.version}:{digest}")


@dataclass(frozen=True)
class StrategySignal:
    """Deterministic strategy output separated from execution and risk sizing."""

    strategy_id: str
    strategy_name: str
    strategy_version: str
    symbol: str
    timeframe: str
    timestamp: datetime
    action: StrategyAction
    direction: str | None = None
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    invalidation_price: float | None = None
    reasons: tuple[str, ...] = ()
    evidence: dict[str, float | str | None] = field(default_factory=dict)
    setup_key: str = ""

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() != UTC.utcoffset(None):
            raise ValueError(f"StrategySignal timestamp must be UTC, got {self.timestamp!r}")


@dataclass
class StrategyState:
    """Tracks active direction and emitted setup keys to prevent duplicate signals."""

    active_direction: str | None = None
    last_entry_setup_key: str | None = None
    last_signal_bar_ts: datetime | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def is_finite_num(value: float | None) -> bool:
    return value is not None and not isinstance(value, bool) and math.isfinite(float(value))


class BaseStrategy(StrategyInterface, ABC):
    """Base class for deterministic, causal strategies built on NexusTrade indicators."""

    strategy_type: str = "base"

    def __init__(self, config: StrategyConfig | None = None, **param_overrides: Any) -> None:
        if config is None:
            merged = dict(self.default_params())
            merged.update(param_overrides)
            config = StrategyConfig(name=self.strategy_type, params=merged)
        else:
            merged = dict(self.default_params())
            merged.update(config.params)
            merged.update(param_overrides)
            config = config.model_copy(update={"params": merged})
        self._config = config
        self._validate_params()

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        """Sensible, conservative defaults; never claimed as profitable across regimes."""
        return {}

    def _validate_params(self) -> None:
        """Override in subclasses to reject invalid parameter combinations."""

    @property
    def config(self) -> StrategyConfig:
        return self._config

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def version(self) -> str:
        return self._config.version

    def param(self, key: str, default: Any = None) -> Any:
        return self._config.params.get(key, default)

    def supports_symbol(self, symbol: str, market: str | None = None) -> bool:
        if market is not None and market not in self._config.markets:
            return False
        if self._config.symbols:
            return symbol.upper() in {s.upper() for s in self._config.symbols}
        return True

    @abstractmethod
    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        """Declare indicator specs needed on primary and optional higher timeframes."""

    @abstractmethod
    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        """Evaluate entry, exit, or invalidation strictly from completed bars."""

    def _hold_signal(
        self,
        bar: OHLCV,
        reason: str,
        evidence: dict[str, float | str | None] | None = None,
    ) -> StrategySignal:
        return StrategySignal(
            strategy_id=self.strategy_id,
            strategy_name=self.name,
            strategy_version=self.version,
            symbol=bar.symbol,
            timeframe=bar.timeframe,
            timestamp=bar.timestamp,
            action=StrategyAction.HOLD,
            reasons=(reason,),
            evidence=evidence or {},
        )

    def _make_signal(
        self,
        bar: OHLCV,
        action: StrategyAction,
        *,
        direction: str | None = None,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        invalidation_price: float | None = None,
        reasons: Sequence[str] = (),
        evidence: dict[str, float | str | None] | None = None,
        setup_key: str = "",
    ) -> StrategySignal:
        if action == StrategyAction.ENTRY_LONG and not self._config.allow_long:
            return self._hold_signal(bar, "Long signals disabled by strategy config", evidence)
        if action == StrategyAction.ENTRY_SHORT and not self._config.allow_short:
            return self._hold_signal(bar, "Short signals disabled by strategy config", evidence)
        return StrategySignal(
            strategy_id=self.strategy_id,
            strategy_name=self.name,
            strategy_version=self.version,
            symbol=bar.symbol,
            timeframe=bar.timeframe,
            timestamp=bar.timestamp,
            action=action,
            direction=direction,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            invalidation_price=invalidation_price,
            reasons=tuple(reasons),
            evidence=evidence or {},
            setup_key=setup_key,
        )

    def evaluate_bar(
        self,
        bars: Sequence[OHLCV],
        *,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        indicator_engine: IndicatorEngine | None = None,
        state: StrategyState | None = None,
        market: str | None = None,
    ) -> StrategySignal:
        """Evaluate strategy at the latest closed bar in ``bars`` cleanly and causally."""
        if not bars:
            raise ValueError("evaluate_bar requires at least one OHLCV bar")
        last_bar = bars[-1]
        if last_bar.timeframe != self._config.primary_timeframe:
            raise ValueError(
                f"Expected timeframe {self._config.primary_timeframe!r}, got {last_bar.timeframe!r}"
            )
        if not self.supports_symbol(last_bar.symbol, market=market):
            return self._hold_signal(
                last_bar,
                f"Instrument {last_bar.symbol} (market={market}) not enabled for strategy",
            )

        engine = indicator_engine or IndicatorEngine()
        req = self.required_indicators()
        primary_specs = req.get(self._config.primary_timeframe, ())
        primary_result = engine.compute(bars, primary_specs)

        higher_result: IndicatorResult | None = None
        htf = self._config.higher_timeframe
        if htf is not None and higher_timeframe_bars:
            decision_ts = last_bar.timestamp.astimezone(UTC) + timeframe_duration(
                self._config.primary_timeframe
            )
            closed_htf = closed_higher_timeframe_bars(
                higher_timeframe_bars, decision_ts, higher_timeframe=htf
            )
            if closed_htf:
                htf_specs = req.get(htf, ())
                higher_result = engine.compute(closed_htf, htf_specs)

        st = state if state is not None else StrategyState()
        signal = self._evaluate_latest(bars, primary_result, higher_result, st)

        # Duplicate-setup prevention & state synchronization
        if signal.action in {StrategyAction.ENTRY_LONG, StrategyAction.ENTRY_SHORT}:
            new_dir = "long" if signal.action == StrategyAction.ENTRY_LONG else "short"
            if (
                st.active_direction == new_dir
                and signal.setup_key
                and st.last_entry_setup_key == signal.setup_key
            ):
                signal = self._hold_signal(
                    last_bar,
                    f"Duplicate setup suppressed ({signal.setup_key})",
                    signal.evidence,
                )
            elif st.active_direction == new_dir:
                signal = self._hold_signal(
                    last_bar,
                    f"Already in {new_dir} position; suppressing repeated entry",
                    signal.evidence,
                )
            else:
                st.active_direction = new_dir
                st.last_entry_setup_key = signal.setup_key or signal.timestamp.isoformat()
        elif signal.action == StrategyAction.EXIT_LONG and st.active_direction == "long":
            st.active_direction = None
        elif signal.action == StrategyAction.EXIT_SHORT and st.active_direction == "short":
            st.active_direction = None
        elif signal.action == StrategyAction.INVALIDATE:
            st.active_direction = None

        st.last_signal_bar_ts = last_bar.timestamp
        return signal

    def generate_signals(
        self,
        bars: Sequence[OHLCV],
        *,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        indicator_engine: IndicatorEngine | None = None,
        market: str | None = None,
    ) -> list[StrategySignal]:
        """Generate bar-by-bar causal signals across a historical OHLCV slice."""
        if not bars:
            return []
        engine = indicator_engine or IndicatorEngine()
        state = StrategyState()
        out: list[StrategySignal] = []
        for idx in range(len(bars)):
            out.append(
                self.evaluate_bar(
                    bars[: idx + 1],
                    higher_timeframe_bars=higher_timeframe_bars,
                    indicator_engine=engine,
                    state=state,
                    market=market,
                )
            )
        return out

    def to_backtest_fn(
        self,
        *,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        indicator_engine: IndicatorEngine | None = None,
        market: str | None = None,
    ) -> Any:
        """Build a causal ``BacktestEngine.run`` strategy callable.

        Note: BacktestEngine is long-only, so ``ENTRY_LONG`` opens a long with
        any valid protective stop/target, and ``EXIT_LONG`` / ``INVALIDATE`` close it.
        """
        bars_seen: list[OHLCV] = []
        engine = indicator_engine or IndicatorEngine()
        state = StrategyState()

        def _strategy(bar: OHLCV, position: Position | None, portfolio: Any) -> Any:
            bars_seen.append(bar)
            state.active_direction = "long" if position is not None else None
            sig = self.evaluate_bar(
                bars_seen,
                higher_timeframe_bars=higher_timeframe_bars,
                indicator_engine=engine,
                state=state,
                market=market,
            )
            if position is None and sig.action == StrategyAction.ENTRY_LONG:
                sl = (
                    sig.stop_loss_price
                    if is_finite_num(sig.stop_loss_price)
                    and 0.0 < float(sig.stop_loss_price) < bar.close
                    else None
                )
                tp = (
                    sig.take_profit_price
                    if is_finite_num(sig.take_profit_price)
                    and float(sig.take_profit_price) > bar.close
                    else None
                )
                return BacktestSignal("buy", stop_loss_price=sl, take_profit_price=tp)
            if position is not None and sig.action in {
                StrategyAction.EXIT_LONG,
                StrategyAction.INVALIDATE,
                StrategyAction.ENTRY_SHORT,
            }:
                return BacktestSignal("sell")
            return None

        return _strategy

    # -- StrategyInterface async compatibility ----------------------------

    async def evaluate_entry(
        self,
        context: MarketContext,
        signals: list[AgentSignal],
    ) -> bool:
        bars = context.ohlcv.get(self._config.primary_timeframe, [])
        if not bars:
            return False
        htf = (
            context.ohlcv.get(self._config.higher_timeframe, [])
            if self._config.higher_timeframe
            else None
        )
        sig = self.evaluate_bar(bars, higher_timeframe_bars=htf)
        return sig.action in {StrategyAction.ENTRY_LONG, StrategyAction.ENTRY_SHORT}

    async def evaluate_exit(
        self,
        context: MarketContext,
        signals: list[AgentSignal],
        position: Position,
    ) -> bool:
        bars = context.ohlcv.get(self._config.primary_timeframe, [])
        if not bars:
            return False
        htf = (
            context.ohlcv.get(self._config.higher_timeframe, [])
            if self._config.higher_timeframe
            else None
        )
        st = StrategyState(active_direction="long" if position.quantity >= 0 else "short")
        sig = self.evaluate_bar(bars, higher_timeframe_bars=htf, state=st)
        return sig.action in {
            StrategyAction.EXIT_LONG,
            StrategyAction.EXIT_SHORT,
            StrategyAction.INVALIDATE,
        }


def latest_htf_trend(
    higher_result: IndicatorResult | None,
    close_col_or_price: float | None = None,
    *,
    fast_col: str | None = None,
    slow_col: str | None = None,
) -> int | None:
    """Return +1 (bullish), -1 (bearish), or None when higher-TF data is unavailable."""
    if higher_result is None or higher_result.bar_count == 0 or not fast_col or not slow_col:
        return None
    fast_val = higher_result.latest(fast_col)
    slow_val = higher_result.latest(slow_col)
    if not (is_finite_num(fast_val) and is_finite_num(slow_val)):
        return None
    assert fast_val is not None and slow_val is not None
    if fast_val > slow_val:
        return 1
    if fast_val < slow_val:
        return -1
    return 0
