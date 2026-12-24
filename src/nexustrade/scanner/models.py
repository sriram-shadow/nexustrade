"""Data models and validated configuration for Phase 5 Opportunity Scanner."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from nexustrade.strategy.base import TIMEFRAME_SECONDS


class MarketTrend(StrEnum):
    """Deterministic market trend classification for a symbol/timeframe."""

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


class WatchlistItem(BaseModel):
    """An instrument in a configured watchlist."""

    symbol: str
    market: str = "us_equity"
    timeframes: list[str] = Field(default_factory=list)
    strategies: list[str] = Field(default_factory=list)

    @field_validator("symbol")
    @classmethod
    def _clean_symbol(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Watchlist symbol must not be empty")
        return clean

    @field_validator("market")
    @classmethod
    def _clean_market(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Watchlist market must not be empty")
        return clean

    @field_validator("timeframes")
    @classmethod
    def _valid_tfs(cls, value: list[str]) -> list[str]:
        for tf in value:
            if tf not in TIMEFRAME_SECONDS:
                raise ValueError(f"Unsupported watchlist timeframe: {tf!r}")
        return value


def watchlist_from_config(config: Any) -> list[WatchlistItem]:
    """Build deterministic WatchlistItem entries from NexusTrade config."""
    items: list[WatchlistItem] = []
    seen: set[tuple[str, str]] = set()
    markets = getattr(config, "markets", None) or {}
    for market_name, market_cfg in markets.items():
        symbols = getattr(market_cfg, "symbols", None) or []
        for sym in symbols:
            clean_sym = str(sym).strip()
            clean_mkt = str(market_name).strip()
            if not clean_sym:
                continue
            key = (clean_sym.upper(), clean_mkt)
            if key not in seen:
                seen.add(key)
                items.append(WatchlistItem(symbol=clean_sym, market=clean_mkt))
    return items


class ScannerConfig(BaseModel):
    """Validated configuration governing scanner inputs, quality criteria, and limits."""

    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h", "1d"])
    strategies: list[str] = Field(default_factory=list)
    min_candles: int = 50
    max_stale_age_seconds: dict[str, int] = Field(
        default_factory=lambda: dict(DEFAULT_STALE_AGE_SECONDS)
    )
    min_quality_score: float = 40.0
    min_reward_risk: float | None = None
    max_candidates: int = 20
    deduplicate: bool = True
    allowed_directions: list[Literal["long", "short"]] = Field(
        default_factory=lambda: ["long", "short"]
    )
    allowed_trends: list[MarketTrend] = Field(
        default_factory=lambda: [
            MarketTrend.BULLISH,
            MarketTrend.BEARISH,
            MarketTrend.SIDEWAYS,
        ]
    )
    history_bars_buffer: int = 120

    @field_validator("timeframes")
    @classmethod
    def _validate_timeframes(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Scanner requires at least one timeframe")
        if len(set(value)) != len(value):
            raise ValueError("Scanner timeframes must be unique")
        for tf in value:
            if tf not in TIMEFRAME_SECONDS:
                raise ValueError(f"Unsupported scanner timeframe: {tf!r}")
        return value

    @field_validator("min_candles")
    @classmethod
    def _validate_min_candles(cls, value: int) -> int:
        if value < 2:
            raise ValueError("min_candles must be >= 2")
        return value

    @field_validator("max_candidates")
    @classmethod
    def _validate_max_candidates(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_candidates must be >= 1")
        return value

    @field_validator("min_quality_score")
    @classmethod
    def _validate_min_score(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 <= value <= 100.0):
            raise ValueError("min_quality_score must be in [0, 100]")
        return float(value)

    @field_validator("min_reward_risk")
    @classmethod
    def _validate_min_rr(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("min_reward_risk must be a finite positive number")
        return float(value) if value is not None else None

    @field_validator("max_stale_age_seconds")
    @classmethod
    def _validate_stale_map(cls, value: dict[str, int]) -> dict[str, int]:
        merged = dict(DEFAULT_STALE_AGE_SECONDS)
        for tf, age in value.items():
            if tf not in TIMEFRAME_SECONDS:
                raise ValueError(f"Unsupported timeframe in max_stale_age_seconds: {tf!r}")
            if age < 0:
                raise ValueError(f"max_stale_age_seconds[{tf!r}] must be >= 0")
            merged[tf] = int(age)
        return merged

    @field_validator("allowed_directions")
    @classmethod
    def _validate_directions(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("allowed_directions must not be empty")
        return value


class TrendClassification(BaseModel):
    """Deterministic trend classification for one instrument and timeframe."""

    symbol: str
    market: str
    timeframe: str
    trend: MarketTrend
    close: float
    ema_fast: float | None = None
    ema_slow: float | None = None
    ema_trend: float | None = None
    adx: float | None = None
    atr: float | None = None
    atr_pct: float | None = None
    slope_pct: float | None = None
    as_of: datetime
    reasons: tuple[str, ...] = ()


class ScoreBreakdown(BaseModel):
    """Transparent component breakdown summing to deterministic quality score (0..100).

    This score reflects structural clarity and indicator alignment on closed candles,
    NOT probability of profit or model confidence.
    """

    trend_alignment: float
    indicator_confirmation: float
    setup_clarity: float
    volatility_suitability: float
    mtf_agreement: float
    total_score: float


class OpportunityCandidate(BaseModel):
    """Ranked trade candidate generated from closed-candle strategy evaluation."""

    candidate_id: str
    dedup_key: str
    symbol: str
    market: str
    timeframe: str
    direction: Literal["long", "short"]
    market_trend: MarketTrend
    strategy_id: str
    strategy_name: str
    strategy_version: str
    signal_timestamp: datetime
    closed_at: datetime
    entry_price: float
    entry_zone: tuple[float, float]
    stop_loss_price: float | None = None
    targets: tuple[float, ...] = ()
    reward_risk_ratio: float | None = None
    invalidation_price: float | None = None
    score: float
    score_breakdown: ScoreBreakdown
    reasons: tuple[str, ...] = ()
    evidence: dict[str, float | str | None] = Field(default_factory=dict)
    paper_only: bool = True
    manual_approval_required: bool = True


def build_candidate_id(
    symbol: str,
    timeframe: str,
    strategy_id: str,
    direction: str,
    signal_timestamp: datetime,
) -> str:
    payload = json.dumps(
        {
            "symbol": symbol,
            "timeframe": timeframe,
            "strategy_id": strategy_id,
            "direction": direction,
            "signal_timestamp": signal_timestamp.isoformat(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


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


class ScanResult(BaseModel):
    """Complete output of a multi-instrument Phase 5 opportunity scan."""

    generated_at: datetime
    as_of: datetime
    watchlist_size: int
    instruments_scanned: int
    evaluations_run: int
    trends: dict[str, list[TrendClassification]] = Field(default_factory=dict)
    candidates: list[OpportunityCandidate] = Field(default_factory=list)
    rejected: list[RejectedCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: tuple[str, ...] = (
        "Scores are transparent deterministic quality ranks (0..100), not probabilities or predictions.",
        "Research-only scan: no orders created, manual approval and risk checks remain mandatory.",
    )
    paper_only: bool = True
    manual_approval_required: bool = True
    orders_created: int = 0
