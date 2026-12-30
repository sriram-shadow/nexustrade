"""Data models and configuration for Phase 6 Market Context & Regime Detection."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from nexustrade.strategy.base import TIMEFRAME_SECONDS


class MarketTrend(StrEnum):
    """Shared bullish/bearish/sideways trend classification."""

    BULLISH = "bullish"
    BEARISH = "bearish"
    SIDEWAYS = "sideways"


class RejectionReason(StrEnum):
    """Explicit audit codes explaining why a symbol, timeframe, or setup was rejected."""

    EMPTY_DATA = "empty_data"
    DATA_UNAVAILABLE = "data_unavailable"
    INVALID_OHLCV = "invalid_ohlcv"
    NO_CLOSED_CANDLES = "no_closed_candles"
    INSUFFICIENT_CANDLES = "insufficient_candles"
    STALE_DATA = "stale_data"
    MARKET_NOT_SUPPORTED = "market_not_supported"
    NO_STRATEGY_SIGNAL = "no_strategy_signal"
    NON_ENTRY_SIGNAL = "non_entry_signal"
    LOW_QUALITY_SCORE = "low_quality_score"
    LOW_REWARD_RISK = "low_reward_risk"
    DUPLICATE_SETUP = "duplicate_setup"
    FILTER_EXCLUDED = "filter_excluded"
    REGIME_UNSUITABLE = "regime_unsuitable"


DEFAULT_STALE_AGE_SECONDS: dict[str, int] = {
    "1m": 3_600,
    "2m": 3_600,
    "5m": 14_400,
    "15m": 86_400,
    "30m": 86_400,
    "1h": 172_800,
    "2h": 259_200,
    "4h": 345_600,
    "1d": 604_800,
    "1w": 1_209_600,
    "1wk": 1_209_600,
}


class RejectedCandidate(BaseModel):
    """Audit record preserving rejected instruments, data failures, or setups."""

    symbol: str
    market: str
    timeframe: str
    strategy_name: str | None = None
    direction: str | None = None
    market_trend: MarketTrend | None = None
    signal_timestamp: datetime | None = None
    reason_code: RejectionReason
    reason_detail: str
    score: float | None = None
    evidence: dict[str, float | str | None] = Field(default_factory=dict)


class TrendDirection(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    SIDEWAYS = "sideways"


class TrendRegime(StrEnum):
    TRENDING = "trending"
    RANGING = "ranging"


class VolatilityRegime(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    UNAVAILABLE = "unavailable"


class MomentumState(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    UNAVAILABLE = "unavailable"


class VolumeContext(StrEnum):
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    UNAVAILABLE = "unavailable"


class MarketStructureBias(StrEnum):
    HH_HL = "higher_highs_higher_lows"
    LH_LL = "lower_highs_lower_lows"
    CONSOLIDATION = "consolidation"
    MIXED = "mixed"
    INSUFFICIENT_DATA = "insufficient_data"


class MTFAlignmentStatus(StrEnum):
    ALIGNED_BULLISH = "aligned_bullish"
    ALIGNED_BEARISH = "aligned_bearish"
    NEUTRAL = "neutral"
    CONFLICTING = "conflicting"
    SINGLE_TIMEFRAME = "single_timeframe"


class StrategyCategory(StrEnum):
    TREND_FOLLOWING = "trend_following"
    BREAKOUT = "breakout"
    MEAN_REVERSION = "mean_reversion"
    INTRADAY_MOMENTUM = "intraday_momentum"
    SUPPORT_RESISTANCE = "support_resistance"


class ContextConfig(BaseModel):
    """Validated thresholds governing Phase 6 regime & structure classification."""

    min_candles: int = 30
    adx_trending_threshold: float = 22.0
    low_atr_pct: float = 0.4
    high_atr_pct: float = 2.5
    low_vol_ratio: float = 0.7
    high_vol_ratio: float = 1.5
    low_volume_ratio: float = 0.75
    high_volume_ratio: float = 1.4
    structure_lookback: int = 50
    pivot_window: int = 2
    cluster_pct: float = 0.005
    max_stale_age_seconds: dict[str, int] = Field(
        default_factory=lambda: dict(DEFAULT_STALE_AGE_SECONDS)
    )

    @field_validator("min_candles")
    @classmethod
    def _val_min_candles(cls, value: int) -> int:
        if value < 5:
            raise ValueError("min_candles must be >= 5")
        return value

    @field_validator(
        "adx_trending_threshold",
        "low_atr_pct",
        "high_atr_pct",
        "low_vol_ratio",
        "high_vol_ratio",
        "low_volume_ratio",
        "high_volume_ratio",
        "cluster_pct",
    )
    @classmethod
    def _val_positive(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Threshold parameters must be finite positive numbers")
        return float(value)

    @field_validator("structure_lookback")
    @classmethod
    def _val_lookback(cls, value: int) -> int:
        if value < 5:
            raise ValueError("structure_lookback must be >= 5")
        return value

    @field_validator("pivot_window")
    @classmethod
    def _val_pivot(cls, value: int) -> int:
        if value < 1:
            raise ValueError("pivot_window must be >= 1")
        return value

    def model_post_init(self, __context: object) -> None:
        if self.low_atr_pct >= self.high_atr_pct:
            raise ValueError("low_atr_pct must be strictly less than high_atr_pct")
        if self.low_vol_ratio >= self.high_vol_ratio:
            raise ValueError("low_vol_ratio must be strictly less than high_vol_ratio")
        if self.low_volume_ratio >= self.high_volume_ratio:
            raise ValueError("low_volume_ratio must be strictly less than high_volume_ratio")
        for tf, age in self.max_stale_age_seconds.items():
            if tf not in TIMEFRAME_SECONDS:
                raise ValueError(f"Unsupported timeframe in max_stale_age_seconds: {tf!r}")
            if age < 0:
                raise ValueError(f"max_stale_age_seconds[{tf!r}] must be >= 0")


class SwingPoint(BaseModel):
    """A causally confirmed swing high or swing low."""

    index: int
    timestamp: datetime
    price: float
    kind: Literal["high", "low"]


class MarketStructureSummary(BaseModel):
    """Causal swing structure and clustered support/resistance context."""

    bias: MarketStructureBias
    swing_highs: list[SwingPoint] = Field(default_factory=list)
    swing_lows: list[SwingPoint] = Field(default_factory=list)
    support_levels: list[float] = Field(default_factory=list)
    resistance_levels: list[float] = Field(default_factory=list)
    nearest_support: float | None = None
    nearest_resistance: float | None = None
    distance_to_support_pct: float | None = None
    distance_to_resistance_pct: float | None = None


class StrategySuitability(BaseModel):
    """Explainable regime compatibility assessment for one strategy type."""

    strategy_type: str
    category: StrategyCategory
    suitable: bool
    suitability_score: float
    preferred_direction: Literal["long", "short", "both", "none"]
    reasons: tuple[str, ...] = ()


class TimeframeContext(BaseModel):
    """Complete deterministic market context for one symbol and timeframe."""

    symbol: str
    market: str
    timeframe: str
    as_of: datetime
    last_bar_timestamp: datetime
    closed_at: datetime
    closed_candles: int
    close: float
    direction: TrendDirection
    regime: TrendRegime
    volatility: VolatilityRegime
    momentum: MomentumState
    volume_context: VolumeContext
    structure: MarketStructureSummary
    suitability: dict[str, StrategySuitability] = Field(default_factory=dict)
    quality_score: float
    confidence: float
    metrics: dict[str, float | None] = Field(default_factory=dict)
    reasons: tuple[str, ...] = ()

    @property
    def market_trend(self) -> MarketTrend:
        """Bridge cleanly to Phase 5 MarketTrend enum."""
        return MarketTrend(self.direction.value)


class SymbolMarketContext(BaseModel):
    """Multi-timeframe market context and alignment summary for one symbol."""

    symbol: str
    market: str
    as_of: datetime
    timeframe_contexts: dict[str, TimeframeContext] = Field(default_factory=dict)
    rejected_timeframes: dict[str, RejectedCandidate] = Field(default_factory=dict)
    mtf_alignment: MTFAlignmentStatus
    higher_timeframe: str | None = None
    lower_timeframe: str | None = None
    dominant_direction: TrendDirection
    dominant_regime: TrendRegime
    dominant_volatility: VolatilityRegime
    conflicting_timeframes: list[str] = Field(default_factory=list)
    alignment_score: float
    suitable_strategies: dict[str, StrategySuitability] = Field(default_factory=dict)
    summary_reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = (
        "Derived clarity/confidence scores summarize closed-candle indicator alignment, not trade "
        "win probabilities.",
    )


class MultiMarketContextResult(BaseModel):
    """Isolated multi-symbol market context output across an instrument set."""

    generated_at: datetime
    as_of: datetime
    symbols: dict[str, SymbolMarketContext] = Field(default_factory=dict)
    rejected: list[RejectedCandidate] = Field(default_factory=list)
