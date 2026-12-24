"""NexusTrade Technical Indicators Engine.

Provides causal, deterministic technical indicators built on validated OHLCV
data, designed for backtesting, strategy rules, opportunity scanning, and
paper trading without lookahead bias or silent zero-fill during warm-up.
"""

from __future__ import annotations

from nexustrade.indicators.engine import (
    DEFAULT_INDICATOR_SPECS,
    IndicatorDefinition,
    IndicatorEngine,
    IndicatorRegistry,
    IndicatorResult,
    IndicatorSpec,
)
from nexustrade.indicators.levels import (
    compute_pivot_levels,
    detect_support_resistance_levels,
    fibonacci_retracement,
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

__all__ = [
    "DEFAULT_INDICATOR_SPECS",
    "IndicatorDefinition",
    "IndicatorEngine",
    "IndicatorRegistry",
    "IndicatorResult",
    "IndicatorSpec",
    "adx",
    "anchored_vwap",
    "atr",
    "bollinger_bands",
    "cci",
    "cmf",
    "compute_pivot_levels",
    "detect_support_resistance_levels",
    "donchian_channels",
    "ema",
    "fibonacci_retracement",
    "keltner_channels",
    "macd",
    "mfi",
    "momentum",
    "obv",
    "parabolic_sar",
    "rma",
    "roc",
    "rolling_fibonacci_levels",
    "rolling_pivot_points",
    "rsi",
    "sma",
    "stoch_rsi",
    "stochastic",
    "supertrend",
    "support_resistance",
    "true_range",
    "volume_ratio",
    "volume_sma",
    "vwap",
    "vwma",
    "wma",
]
