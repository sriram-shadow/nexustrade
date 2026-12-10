"""Deterministic XAUUSD setup detectors and a non-executing risk gate."""
from __future__ import annotations

import math
from datetime import timedelta
from typing import Sequence

from nexustrade.core.models import OHLCV

from .models import MarketState, Opportunity, RiskReview, Side


def _ema(values: Sequence[float], period: int) -> float | None:
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1)
    value = sum(values[:period]) / period
    for item in values[period:]:
        value = alpha * item + (1 - alpha) * value
    return value


def detect_trend_pullback(
    bars: Sequence[OHLCV], state: MarketState, *, target_r: float = 2.0
) -> Opportunity | None:
    """Detect a 15m EMA20 reclaim aligned with confirmed 1H and 4H direction."""
    if len(bars) < 25 or state.direction not in {"bullish", "bearish"}:
        return None
    if (
        state.timeframes["1h"].direction != state.direction
        or state.timeframes["4h"].direction != state.direction
    ):
        return None
    closes = [bar.close for bar in bars]
    current_ema = _ema(closes, 20)
    prior_ema = _ema(closes[:-1], 20)
    if current_ema is None or prior_ema is None:
        return None
    current = bars[-1]
    previous = bars[-2]
    if state.direction == "bullish":
        touched = min(bar.low for bar in bars[-4:-1]) <= prior_ema
        confirmed = touched and previous.close <= prior_ema and current.close > current_ema
        swing = state.timeframes["15m"].latest_swing_low
        if not confirmed or swing is None or swing.price >= current.close:
            return None
        stop = swing.price
        target = current.close + target_r * (current.close - stop)
        side: Side = "long"
    else:
        touched = max(bar.high for bar in bars[-4:-1]) >= prior_ema
        confirmed = touched and previous.close >= prior_ema and current.close < current_ema
        swing = state.timeframes["15m"].latest_swing_high
        if not confirmed or swing is None or swing.price <= current.close:
            return None
        stop = swing.price
        target = current.close - target_r * (stop - current.close)
        side = "short"
    return Opportunity(
        setup="trend_pullback_ema20",
        side=side,
        timestamp=current.timestamp + timedelta(minutes=15),
        reference_price=current.close,
        invalidation_price=stop,
        target_price=target,
        confluence_score=0.75,
        rationale=("4H and 1H direction agree", "15M EMA20 pullback/reclaim confirmed"),
        evidence={"ema20": current_ema, "higher_timeframe_direction": state.direction,
                  "target_r_assumption": target_r},
    )


def detect_sweep_reclaim(bars: Sequence[OHLCV], state: MarketState) -> Opportunity | None:
    """Detect a completed 15m sweep and close back through a prior-day level."""
    if len(bars) < 2:
        return None
    current = bars[-1]
    levels = state.levels
    h1 = state.timeframes["1h"].direction
    if levels.previous_day_low is not None and h1 != "bearish":
        level = levels.previous_day_low
        if current.low < level and current.close > level and current.close > current.open:
            stop = current.low
            target = levels.previous_day_high
            if stop < current.close and (target is None or target <= current.close):
                target = current.close + 2 * (current.close - stop)
            return Opportunity(
                setup="previous_day_low_sweep_reclaim", side="long",
                timestamp=current.timestamp + timedelta(minutes=15), reference_price=current.close,
                invalidation_price=stop, target_price=target,
                confluence_score=0.65,
                rationale=(
                    "Price traded below previous-day low",
                    "15M candle closed back above the level",
                ),
                evidence={"swept_level": level, "higher_timeframe_direction": h1},
            )
    if levels.previous_day_high is not None and h1 != "bullish":
        level = levels.previous_day_high
        if current.high > level and current.close < level and current.close < current.open:
            stop = current.high
            target = levels.previous_day_low
            if stop > current.close and (target is None or target >= current.close):
                target = current.close - 2 * (stop - current.close)
            return Opportunity(
                setup="previous_day_high_sweep_reclaim", side="short",
                timestamp=current.timestamp + timedelta(minutes=15), reference_price=current.close,
                invalidation_price=stop, target_price=target,
                confluence_score=0.65,
                rationale=(
                    "Price traded above previous-day high",
                    "15M candle closed back below the level",
                ),
                evidence={"swept_level": level, "higher_timeframe_direction": h1},
            )
    return None


def detect_breakout_retest(bars: Sequence[OHLCV], state: MarketState) -> Opportunity | None:
    """Detect a close breakout followed by a retest and close back in breakout direction."""
    if len(bars) < 5:
        return None
    current = bars[-1]
    previous = bars[-2]
    m15 = state.timeframes["15m"]
    h1 = state.timeframes["1h"].direction
    highs, lows = m15.confirmed_swing_highs, m15.confirmed_swing_lows
    if h1 != "bearish" and highs:
        level = highs[-1].price
        sequence = bars[-4:]
        break_indices = [
            index for index in range(1, len(sequence) - 1)
            if sequence[index - 1].close <= level and sequence[index].close > level
        ]
        retested = any(
            sequence[index].low <= level and sequence[index].close >= level
            for index in range(
                (break_indices[0] + 1) if break_indices else len(sequence),
                len(sequence) - 1,
            )
        ) if break_indices else False
        fresh_break = bool(break_indices) and current.close > level and previous.close >= level
        swing = lows[-1] if lows else None
        if retested and fresh_break and swing and swing.price < current.close:
            stop = swing.price
            return Opportunity(
                "breakout_retest", "long", current.timestamp + timedelta(minutes=15), current.close, stop,
                current.close + 2 * (current.close - stop), 0.7,
                (
                    "15M close broke above a confirmed swing high",
                    "Price retested and held the breakout level",
                ),
                {"breakout_level": level, "higher_timeframe_direction": h1},
            )
    if h1 != "bullish" and lows:
        level = lows[-1].price
        sequence = bars[-4:]
        break_indices = [
            index for index in range(1, len(sequence) - 1)
            if sequence[index - 1].close >= level and sequence[index].close < level
        ]
        retested = any(
            sequence[index].high >= level and sequence[index].close <= level
            for index in range(
                (break_indices[0] + 1) if break_indices else len(sequence),
                len(sequence) - 1,
            )
        ) if break_indices else False
        fresh_break = bool(break_indices) and current.close < level and previous.close <= level
        swing = highs[-1] if highs else None
        if retested and fresh_break and swing and swing.price > current.close:
            stop = swing.price
            return Opportunity(
                "breakout_retest", "short", current.timestamp + timedelta(minutes=15), current.close, stop,
                current.close - 2 * (stop - current.close), 0.7,
                (
                    "15M close broke below a confirmed swing low",
                    "Price retested and rejected the breakdown level",
                ),
                {"breakout_level": level, "higher_timeframe_direction": h1},
            )
    return None


def detect_opportunities(
    bars: Sequence[OHLCV], state: MarketState
) -> tuple[Opportunity, ...]:
    """Run independent detectors. Multiple signals remain separate, not averaged."""
    candidates = (
        detect_trend_pullback(bars, state),
        detect_sweep_reclaim(bars, state),
        detect_breakout_retest(bars, state),
    )
    return tuple(item for item in candidates if item is not None)


def review_opportunity(
    opportunity: Opportunity,
    *,
    equity: float,
    risk_fraction: float = 0.005,
    minimum_reward_risk: float = 1.5,
    quantity_step: float = 0.001,
    minimum_quantity: float = 0.001,
    maximum_notional_fraction: float = 1.0,
) -> RiskReview:
    """Deterministic research gate; quantity is abstract price units, not broker lots."""
    reasons: list[str] = []
    values = (equity, risk_fraction, minimum_reward_risk, quantity_step,
              minimum_quantity, maximum_notional_fraction)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Risk parameters must be finite")
    if equity <= 0 or not 0 < risk_fraction <= 0.02 or quantity_step <= 0 or minimum_quantity <= 0:
        raise ValueError("Invalid equity, risk fraction, or quantity constraints")
    if minimum_reward_risk <= 0:
        raise ValueError("minimum_reward_risk must be positive")
    if not 0 < maximum_notional_fraction <= 1:
        raise ValueError("maximum_notional_fraction must be in (0, 1]")
    if not math.isfinite(opportunity.reference_price) or opportunity.reference_price <= 0:
        reasons.append("Reference price must be finite and positive")
    if not math.isfinite(opportunity.invalidation_price) or opportunity.invalidation_price <= 0:
        reasons.append("Invalidation price must be finite and positive")
    if opportunity.target_price is not None and (
        not math.isfinite(opportunity.target_price) or opportunity.target_price <= 0
    ):
        reasons.append("Target price must be finite and positive")
    distance = opportunity.risk_distance
    if distance <= 0 or (
        opportunity.side == "long"
        and opportunity.invalidation_price >= opportunity.reference_price
    ) or (
        opportunity.side == "short"
        and opportunity.invalidation_price <= opportunity.reference_price
    ):
        reasons.append("Invalid stop/invalidation placement")
    rr = opportunity.reward_risk
    if rr is None or rr < minimum_reward_risk:
        reasons.append("Target missing or reward/risk below configured minimum")
    if reasons:
        return RiskReview(False, tuple(reasons), distance, rr)
    risk_cash = equity * risk_fraction
    quantity = risk_cash / distance
    quantity = math.floor(quantity / quantity_step) * quantity_step
    notional_cap = equity * maximum_notional_fraction / opportunity.reference_price
    quantity = min(quantity, math.floor(notional_cap / quantity_step) * quantity_step)
    if quantity < minimum_quantity:
        return RiskReview(
            False, ("Calculated quantity is below minimum quantity",),
            distance, rr, risk_cash, quantity,
        )
    return RiskReview(True, (), distance, rr, risk_cash, quantity)
