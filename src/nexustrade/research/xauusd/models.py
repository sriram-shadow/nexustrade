"""Typed, serializable contracts for the isolated XAUUSD research add-on."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal


Direction = Literal["bullish", "bearish", "neutral", "unknown"]
Side = Literal["long", "short"]
Regime = Literal["trending", "ranging", "volatile", "transition", "unknown"]


@dataclass(frozen=True)
class Swing:
    index: int
    timestamp: datetime
    price: float
    kind: Literal["high", "low"]


@dataclass(frozen=True)
class TimeframeState:
    timeframe: str
    direction: Direction
    structure: str
    last_close: float | None
    ema_fast: float | None
    ema_slow: float | None
    atr: float | None
    latest_swing_high: Swing | None = None
    latest_swing_low: Swing | None = None
    confirmed_swing_highs: tuple[Swing, ...] = ()
    confirmed_swing_lows: tuple[Swing, ...] = ()
    bars_used: int = 0


@dataclass(frozen=True)
class MarketLevels:
    previous_day_high: float | None = None
    previous_day_low: float | None = None
    asia_high: float | None = None
    asia_low: float | None = None
    session: str = "unknown"


@dataclass(frozen=True)
class DataQuality:
    valid: bool
    symbol: str
    base_timeframe: str
    bars: int
    duplicate_timestamps: int
    out_of_order: bool
    invalid_ohlc: int
    gap_count: int
    latest_gap_minutes: int | None
    volume_available: bool
    price_type: str
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarketState:
    symbol: str
    as_of: datetime
    current_price: float
    direction: Direction
    regime: Regime
    trend_strength: float
    volatility_state: str
    momentum: str
    timeframes: dict[str, TimeframeState]
    levels: MarketLevels
    data_quality: DataQuality
    summary: str
    volatility_ratio: float | None = None
    version: str = "xauusd-market-state-v1"

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    def to_agent_payload(self) -> dict[str, Any]:
        """Compact factual context for an LLM; scores are not win probabilities."""
        return _jsonable({
            "schema_version": self.version,
            "symbol": self.symbol,
            "as_of": self.as_of.isoformat(),
            "current_price": self.current_price,
            "market_direction": self.direction,
            "market_regime": self.regime,
            "trend_confluence_score": self.trend_strength,
            "volatility_state": self.volatility_state,
            "volatility_ratio": self.volatility_ratio,
            "momentum": self.momentum,
            "timeframes": {
                key: {
                    "direction": value.direction,
                    "structure": value.structure,
                    "last_close": value.last_close,
                    "ema_fast": value.ema_fast,
                    "ema_slow": value.ema_slow,
                    "atr": value.atr,
                    "latest_swing_high": (
                        asdict(value.latest_swing_high) if value.latest_swing_high else None
                    ),
                    "latest_swing_low": (
                        asdict(value.latest_swing_low) if value.latest_swing_low else None
                    ),
                    "bars_used": value.bars_used,
                }
                for key, value in self.timeframes.items()
            },
            "levels": asdict(self.levels),
            "data_quality": asdict(self.data_quality),
            "summary": self.summary,
            "instruction": (
                "Treat this as descriptive market evidence, not a trade instruction. "
                "Do not infer a win probability from trend_confluence_score. "
                "If data_quality.valid is false, choose no-trade."
            ),
        })


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class Opportunity:
    setup: str
    side: Side
    timestamp: datetime
    reference_price: float
    invalidation_price: float
    target_price: float | None
    confluence_score: float
    rationale: tuple[str, ...]
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def risk_distance(self) -> float:
        return abs(self.reference_price - self.invalidation_price)

    @property
    def reward_risk(self) -> float | None:
        if self.target_price is None or self.risk_distance <= 0:
            return None
        reward = (
            self.target_price - self.reference_price
            if self.side == "long"
            else self.reference_price - self.target_price
        )
        return reward / self.risk_distance

    def to_agent_payload(self) -> dict[str, Any]:
        return _jsonable({
            "setup": self.setup,
            "side": self.side,
            "signal_timestamp": self.timestamp.isoformat(),
            "reference_price": self.reference_price,
            "invalidation_price": self.invalidation_price,
            "target_price": self.target_price,
            "risk_distance": self.risk_distance,
            "reward_risk": self.reward_risk,
            "confluence_score": self.confluence_score,
            "rationale": list(self.rationale),
            "evidence": self.evidence,
            "score_warning": "Confluence score is not a calibrated probability of profit.",
        })


@dataclass(frozen=True)
class RiskReview:
    approved_for_consideration: bool
    reasons: tuple[str, ...]
    risk_distance: float
    reward_risk: float | None
    risk_cash: float | None = None
    quantity: float | None = None


@dataclass(frozen=True)
class ReplayRecord:
    timestamp: datetime
    state: MarketState
    opportunities: tuple[Opportunity, ...]
