"""Extensible, causal Technical Indicators Engine for NexusTrade."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from nexustrade.core.models import OHLCV, TechnicalIndicators
from nexustrade.data.historical import normalize_ohlcv_bars
from nexustrade.data.sessions import TradingSession
from nexustrade.data.validation import validate_ohlcv_bars
from nexustrade.indicators.levels import (
    rolling_fibonacci_levels,
    rolling_pivot_points,
    support_resistance,
)
from nexustrade.indicators.momentum import (
    cci,
    macd,
    momentum,
    roc,
    rsi,
    stoch_rsi,
    stochastic,
)
from nexustrade.indicators.trend import (
    adx,
    ema,
    parabolic_sar,
    rma,
    sma,
    supertrend,
    vwma,
    wma,
)
from nexustrade.indicators.volatility import (
    atr,
    bollinger_bands,
    donchian_channels,
    keltner_channels,
    true_range,
)
from nexustrade.indicators.volume import (
    anchored_vwap,
    cmf,
    mfi,
    obv,
    volume_ratio,
    volume_sma,
    vwap,
)

IndicatorComputeFn = Callable[[Sequence[OHLCV], dict[str, Any]], dict[str, list[float | None]]]

_TECH_FIELDS = frozenset({
    "rsi",
    "macd",
    "macd_signal",
    "macd_histogram",
    "bb_upper",
    "bb_middle",
    "bb_lower",
    "sma_20",
    "sma_50",
    "sma_200",
    "ema_9",
    "ema_21",
    "atr",
    "adx",
    "stoch_k",
    "stoch_d",
})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, TradingSession):
        return ("TradingSession", value.name, value.timezone, value.open_time, value.close_time)
    if isinstance(value, datetime):
        return ("datetime", value.isoformat())
    if isinstance(value, dict):
        return tuple((k, _freeze_value(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_value(v) for v in value))
    return value


@dataclass(frozen=True)
class IndicatorSpec:
    """Configuration for a single indicator calculation."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    output_prefix: str | None = None

    def __post_init__(self) -> None:
        normalized = self.name.strip().lower()
        if not normalized:
            raise ValueError("IndicatorSpec name must not be empty")
        object.__setattr__(self, "name", normalized)
        object.__setattr__(self, "params", dict(self.params))

    def cache_key(self) -> tuple[Any, ...]:
        """Return a hashable canonical key for caching indicator outputs."""
        return (self.name, _freeze_value(self.params), self.output_prefix)


@dataclass(frozen=True)
class IndicatorDefinition:
    """Registry metadata and execution callback for one indicator family."""

    name: str
    compute_fn: IndicatorComputeFn
    default_params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    category: str = "custom"


@dataclass
class IndicatorResult:
    """Aligned indicator series computed over a validated OHLCV sequence."""

    symbol: str
    timeframe: str
    source: str
    timestamps: list[datetime]
    series: dict[str, list[float | None]]

    @property
    def bar_count(self) -> int:
        return len(self.timestamps)

    def latest(self, column: str) -> float | None:
        """Return the latest bar's value for *column*, or ``None`` if empty/missing."""
        col = self.series.get(column)
        if not col:
            return None
        return col[-1]

    def at(self, index: int, column: str) -> float | None:
        """Return the value at bar *index* for *column*."""
        col = self.series.get(column)
        if col is None:
            raise KeyError(f"Unknown indicator column: {column!r}")
        return col[index]

    def snapshot(self, index: int = -1) -> dict[str, float | None]:
        """Return a flat column map at *index*."""
        if not self.timestamps:
            raise IndexError("Cannot build snapshot from empty IndicatorResult")
        return {col: values[index] for col, values in self.series.items()}

    def to_technical_indicators(self, index: int = -1) -> TechnicalIndicators:
        """Convert bar *index* into canonical :class:`TechnicalIndicators`."""
        if not self.timestamps:
            raise ValueError("Cannot build TechnicalIndicators from empty IndicatorResult")
        values = self.snapshot(index)
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for col, val in values.items():
            if col in _TECH_FIELDS:
                kwargs[col] = val
            else:
                extra[col] = val
        return TechnicalIndicators(
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=self.timestamps[index],
            source=self.source or "indicators_engine",
            extra=extra,
            **kwargs,
        )

    def to_rows(self) -> list[dict[str, Any]]:
        """Convert all aligned bars into row dictionaries for analysis/reporting."""
        rows: list[dict[str, Any]] = []
        for idx, ts in enumerate(self.timestamps):
            row: dict[str, Any] = {"timestamp": ts}
            for col, values in self.series.items():
                row[col] = values[idx]
            rows.append(row)
        return rows


class IndicatorRegistry:
    """Registry of supported indicator definitions; extensible without engine edits."""

    def __init__(self) -> None:
        self._definitions: dict[str, IndicatorDefinition] = {}

    def register(
        self,
        name: str,
        compute_fn: IndicatorComputeFn,
        *,
        default_params: dict[str, Any] | None = None,
        description: str = "",
        category: str = "custom",
    ) -> None:
        norm = name.strip().lower()
        if not norm:
            raise ValueError("Indicator name must not be empty")
        self._definitions[norm] = IndicatorDefinition(
            name=norm,
            compute_fn=compute_fn,
            default_params=dict(default_params or {}),
            description=description,
            category=category,
        )

    def get(self, name: str) -> IndicatorDefinition:
        norm = name.strip().lower()
        if norm not in self._definitions:
            raise ValueError(f"Unknown indicator: {name!r}")
        return self._definitions[norm]

    def list_names(self) -> list[str]:
        return sorted(self._definitions.keys())

    @classmethod
    def default(cls) -> IndicatorRegistry:
        """Build a registry pre-populated with all built-in NexusTrade indicators."""
        reg = cls()

        reg.register(
            "sma",
            lambda bars, p: {
                f"sma_{int(p['period'])}": sma([b.close for b in bars], int(p["period"]))
            },
            default_params={"period": 20},
            description="Simple Moving Average",
            category="trend",
        )
        reg.register(
            "ema",
            lambda bars, p: {
                f"ema_{int(p['period'])}": ema([b.close for b in bars], int(p["period"]))
            },
            default_params={"period": 20},
            description="Exponential Moving Average",
            category="trend",
        )
        reg.register(
            "wma",
            lambda bars, p: {
                f"wma_{int(p['period'])}": wma([b.close for b in bars], int(p["period"]))
            },
            default_params={"period": 20},
            description="Weighted Moving Average",
            category="trend",
        )
        reg.register(
            "rma",
            lambda bars, p: {
                f"rma_{int(p['period'])}": rma([b.close for b in bars], int(p["period"]))
            },
            default_params={"period": 14},
            description="Wilder Moving Average (RMA)",
            category="trend",
        )
        reg.register(
            "vwma",
            lambda bars, p: {
                f"vwma_{int(p['period'])}": vwma(
                    [b.close for b in bars], [b.volume for b in bars], int(p["period"])
                )
            },
            default_params={"period": 20},
            description="Volume-Weighted Moving Average",
            category="trend",
        )
        reg.register(
            "vwap",
            lambda bars, p: {"vwap": vwap(bars, session=p.get("session"))},
            default_params={"session": None},
            description="Session-resetting Volume-Weighted Average Price",
            category="volume",
        )
        reg.register(
            "anchored_vwap",
            lambda bars, p: {"anchored_vwap": anchored_vwap(bars, anchor=p["anchor"])},
            default_params={},
            description="Anchored Volume-Weighted Average Price",
            category="volume",
        )
        reg.register(
            "rsi",
            lambda bars, p: {"rsi": rsi([b.close for b in bars], int(p["period"]))},
            default_params={"period": 14},
            description="Wilder Relative Strength Index",
            category="momentum",
        )
        reg.register(
            "macd",
            lambda bars, p: macd(
                [b.close for b in bars],
                fast=int(p["fast"]),
                slow=int(p["slow"]),
                signal=int(p["signal"]),
            ),
            default_params={"fast": 12, "slow": 26, "signal": 9},
            description="MACD Line, Signal Line, and Histogram",
            category="momentum",
        )
        reg.register(
            "true_range",
            lambda bars, _p: {"true_range": [float(v) for v in true_range(bars)]},
            default_params={},
            description="Wilder True Range",
            category="volatility",
        )
        reg.register(
            "atr",
            lambda bars, p: {"atr": atr(bars, period=int(p["period"]))},
            default_params={"period": 14},
            description="Average True Range",
            category="volatility",
        )
        reg.register(
            "bollinger_bands",
            lambda bars, p: bollinger_bands(
                [b.close for b in bars],
                period=int(p["period"]),
                std_dev=float(p["std_dev"]),
            ),
            default_params={"period": 20, "std_dev": 2.0},
            description="Bollinger Bands (upper, middle, lower, bandwidth, %B)",
            category="volatility",
        )
        reg.register(
            "adx",
            lambda bars, p: adx(bars, period=int(p["period"])),
            default_params={"period": 14},
            description="Average Directional Index (+DI, -DI, ADX)",
            category="trend",
        )
        reg.register(
            "supertrend",
            lambda bars, p: supertrend(
                bars, period=int(p["period"]), multiplier=float(p["multiplier"])
            ),
            default_params={"period": 10, "multiplier": 3.0},
            description="ATR-based Supertrend and trend direction",
            category="trend",
        )
        reg.register(
            "stochastic",
            lambda bars, p: stochastic(
                bars,
                k_period=int(p["k_period"]),
                smooth_k=int(p["smooth_k"]),
                d_period=int(p["d_period"]),
            ),
            default_params={"k_period": 14, "smooth_k": 3, "d_period": 3},
            description="Stochastic Oscillator (%K, %D)",
            category="momentum",
        )
        reg.register(
            "stoch_rsi",
            lambda bars, p: stoch_rsi(
                [b.close for b in bars],
                rsi_period=int(p["rsi_period"]),
                stoch_period=int(p["stoch_period"]),
                smooth_k=int(p["smooth_k"]),
                smooth_d=int(p["smooth_d"]),
            ),
            default_params={"rsi_period": 14, "stoch_period": 14, "smooth_k": 3, "smooth_d": 3},
            description="Stochastic RSI (%K, %D)",
            category="momentum",
        )
        reg.register(
            "obv",
            lambda bars, _p: {"obv": [float(v) for v in obv(bars)]},
            default_params={},
            description="On-Balance Volume",
            category="volume",
        )
        reg.register(
            "mfi",
            lambda bars, p: {"mfi": mfi(bars, period=int(p["period"]))},
            default_params={"period": 14},
            description="Money Flow Index",
            category="volume",
        )
        reg.register(
            "cci",
            lambda bars, p: {"cci": cci(bars, period=int(p["period"]))},
            default_params={"period": 20},
            description="Commodity Channel Index",
            category="momentum",
        )
        reg.register(
            "roc",
            lambda bars, p: {"roc": roc([b.close for b in bars], period=int(p["period"]))},
            default_params={"period": 10},
            description="Percentage Rate of Change",
            category="momentum",
        )
        reg.register(
            "momentum",
            lambda bars, p: {
                "momentum": momentum([b.close for b in bars], period=int(p["period"]))
            },
            default_params={"period": 10},
            description="Absolute Price Momentum",
            category="momentum",
        )
        reg.register(
            "donchian_channels",
            lambda bars, p: donchian_channels(bars, period=int(p["period"])),
            default_params={"period": 20},
            description="Donchian Channels (upper, middle, lower)",
            category="volatility",
        )
        reg.register(
            "keltner_channels",
            lambda bars, p: keltner_channels(
                bars,
                ema_period=int(p["ema_period"]),
                atr_period=int(p["atr_period"]),
                multiplier=float(p["multiplier"]),
            ),
            default_params={"ema_period": 20, "atr_period": 10, "multiplier": 2.0},
            description="Keltner Channels (upper, middle, lower)",
            category="volatility",
        )
        reg.register(
            "parabolic_sar",
            lambda bars, p: parabolic_sar(
                bars, step=float(p["step"]), max_step=float(p["max_step"])
            ),
            default_params={"step": 0.02, "max_step": 0.20},
            description="Parabolic Stop and Reverse (PSAR)",
            category="trend",
        )
        reg.register(
            "cmf",
            lambda bars, p: {"cmf": cmf(bars, period=int(p["period"]))},
            default_params={"period": 20},
            description="Chaikin Money Flow",
            category="volume",
        )
        reg.register(
            "volume_sma",
            lambda bars, p: {f"volume_sma_{int(p['period'])}": volume_sma(bars, int(p["period"]))},
            default_params={"period": 20},
            description="Volume Simple Moving Average",
            category="volume",
        )
        reg.register(
            "volume_ratio",
            lambda bars, p: {
                f"volume_ratio_{int(p['period'])}": volume_ratio(bars, int(p["period"]))
            },
            default_params={"period": 20},
            description="Volume relative to Volume SMA",
            category="volume",
        )
        reg.register(
            "pivot_points",
            lambda bars, p: rolling_pivot_points(bars, method=str(p["method"])),
            default_params={"method": "classic"},
            description="Prior-bar Pivot Points (classic, fibonacci, camarilla)",
            category="levels",
        )
        reg.register(
            "fibonacci",
            lambda bars, p: rolling_fibonacci_levels(bars, lookback=int(p["lookback"])),
            default_params={"lookback": 50},
            description="Rolling causal Fibonacci retracement levels",
            category="levels",
        )
        reg.register(
            "support_resistance",
            lambda bars, p: support_resistance(
                bars,
                lookback=int(p["lookback"]),
                pivot_window=int(p["pivot_window"]),
                cluster_pct=float(p["cluster_pct"]),
            ),
            default_params={"lookback": 50, "pivot_window": 2, "cluster_pct": 0.005},
            description="Causal swing-clustered Support and Resistance levels",
            category="levels",
        )
        return reg


DEFAULT_INDICATOR_SPECS: tuple[IndicatorSpec, ...] = (
    IndicatorSpec("sma", {"period": 20}),
    IndicatorSpec("sma", {"period": 50}),
    IndicatorSpec("sma", {"period": 200}),
    IndicatorSpec("ema", {"period": 9}),
    IndicatorSpec("ema", {"period": 21}),
    IndicatorSpec("rsi", {"period": 14}),
    IndicatorSpec("macd", {"fast": 12, "slow": 26, "signal": 9}),
    IndicatorSpec("atr", {"period": 14}),
    IndicatorSpec("bollinger_bands", {"period": 20, "std_dev": 2.0}),
    IndicatorSpec("adx", {"period": 14}),
    IndicatorSpec("stochastic", {"k_period": 14, "smooth_k": 3, "d_period": 3}),
    IndicatorSpec("vwap"),
    IndicatorSpec("obv"),
)


class IndicatorEngine:
    """Reusable, cached technical indicator engine operating on validated OHLCV data."""

    def __init__(
        self,
        registry: IndicatorRegistry | None = None,
        *,
        max_cache_entries: int = 256,
    ) -> None:
        self._registry = registry or IndicatorRegistry.default()
        self._max_cache_entries = max(0, int(max_cache_entries))
        self._cache: OrderedDict[tuple[Any, ...], dict[str, list[float | None]]] = OrderedDict()

    @property
    def registry(self) -> IndicatorRegistry:
        return self._registry

    def clear_cache(self) -> None:
        """Drop all cached per-series indicator computations."""
        self._cache.clear()

    @staticmethod
    def _validate_input_bars(
        bars: Iterable[OHLCV],
        *,
        deduplicate: bool = False,
    ) -> list[OHLCV]:
        bar_list = normalize_ohlcv_bars(bars, deduplicate=True) if deduplicate else list(bars)
        if not bar_list:
            return []
        symbols = {b.symbol for b in bar_list}
        timeframes = {b.timeframe for b in bar_list}
        if len(symbols) != 1:
            raise ValueError(f"Indicator calculation requires one symbol, got {sorted(symbols)}")
        if len(timeframes) != 1:
            raise ValueError(
                f"Indicator calculation requires one timeframe, got {sorted(timeframes)}"
            )
        symbol = bar_list[0].symbol
        timeframe = bar_list[0].timeframe
        validate_ohlcv_bars(
            bar_list,
            symbol=symbol,
            timeframe=timeframe,
            start=bar_list[0].timestamp,
            end=bar_list[-1].timestamp,
        )
        return bar_list

    @staticmethod
    def _bars_fingerprint(bars: Sequence[OHLCV]) -> tuple[Any, ...]:
        return (
            bars[0].symbol,
            bars[0].timeframe,
            len(bars),
            tuple(
                (b.timestamp, b.open, b.high, b.low, b.close, b.volume)
                for b in bars
            ),
        )

    def _compute_spec(
        self,
        bars: Sequence[OHLCV],
        fingerprint: tuple[Any, ...],
        spec: IndicatorSpec,
    ) -> dict[str, list[float | None]]:
        cache_key = (fingerprint, spec.cache_key())
        if self._max_cache_entries > 0 and cache_key in self._cache:
            cached = self._cache[cache_key]
            self._cache.move_to_end(cache_key)
            return {col: list(vals) for col, vals in cached.items()}

        definition = self._registry.get(spec.name)
        merged_params = dict(definition.default_params)
        merged_params.update(spec.params)
        raw_columns = definition.compute_fn(bars, merged_params)

        if spec.output_prefix:
            prefixed: dict[str, list[float | None]] = {}
            for col, vals in raw_columns.items():
                key = spec.output_prefix if len(raw_columns) == 1 else f"{spec.output_prefix}_{col}"
                prefixed[key] = list(vals)
            raw_columns = prefixed
        else:
            raw_columns = {col: list(vals) for col, vals in raw_columns.items()}

        if self._max_cache_entries > 0:
            self._cache[cache_key] = {col: list(vals) for col, vals in raw_columns.items()}
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)

        return raw_columns

    def compute(
        self,
        bars: Iterable[OHLCV],
        specs: Sequence[IndicatorSpec] | None = None,
        *,
        deduplicate: bool = False,
    ) -> IndicatorResult:
        """Compute all *specs* over validated OHLCV bars in a single causal pass."""
        validated = self._validate_input_bars(bars, deduplicate=deduplicate)
        active_specs = list(specs) if specs is not None else list(DEFAULT_INDICATOR_SPECS)

        if not validated:
            return IndicatorResult(
                symbol="",
                timeframe="",
                source="",
                timestamps=[],
                series={},
            )

        fingerprint = self._bars_fingerprint(validated)
        combined: dict[str, list[float | None]] = {}
        seen_specs: set[tuple[Any, ...]] = set()

        for spec in active_specs:
            skey = spec.cache_key()
            if skey in seen_specs:
                continue
            seen_specs.add(skey)
            cols = self._compute_spec(validated, fingerprint, spec)
            for col, vals in cols.items():
                if col in combined:
                    raise ValueError(
                        f"Duplicate output column {col!r} produced by multiple specs; "
                        "set output_prefix to disambiguate."
                    )
                combined[col] = vals

        return IndicatorResult(
            symbol=validated[0].symbol,
            timeframe=validated[0].timeframe,
            source=validated[0].source,
            timestamps=[b.timestamp for b in validated],
            series=combined,
        )

    def compute_technical_indicators(
        self,
        bars: Iterable[OHLCV],
        specs: Sequence[IndicatorSpec] | None = None,
        *,
        index: int = -1,
        deduplicate: bool = False,
    ) -> TechnicalIndicators | None:
        """Compute indicators and return canonical :class:`TechnicalIndicators` at *index*."""
        result = self.compute(bars, specs=specs, deduplicate=deduplicate)
        if result.bar_count == 0:
            return None
        return result.to_technical_indicators(index=index)

    def compute_multi_timeframe(
        self,
        bars_by_timeframe: dict[str, Iterable[OHLCV]],
        specs: Sequence[IndicatorSpec] | None = None,
        *,
        deduplicate: bool = False,
    ) -> dict[str, TechnicalIndicators]:
        """Compute latest :class:`TechnicalIndicators` for each timeframe slice."""
        out: dict[str, TechnicalIndicators] = {}
        for tf, tf_bars in bars_by_timeframe.items():
            tech = self.compute_technical_indicators(
                tf_bars, specs=specs, deduplicate=deduplicate
            )
            if tech is not None:
                out[tf] = tech
        return out
