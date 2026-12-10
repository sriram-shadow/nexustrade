"""XAUUSD-only, research-first market state engine.

Input bars must be completed candles. This module never fetches data, calls an
LLM, creates orders, or starts the paper-trading runtime.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta
from statistics import median
from typing import Sequence

from nexustrade.core.models import OHLCV

from .models import (
    DataQuality, Direction, MarketLevels, MarketState, Regime, Swing, TimeframeState,
)

SYMBOL = "XAUUSD=X"
BASE_TIMEFRAME = "15m"
INTERVAL = timedelta(minutes=15)


def _finite_ohlc(bar: OHLCV) -> bool:
    values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
    return all(math.isfinite(float(value)) for value in values) and (
        min(bar.open, bar.high, bar.low, bar.close) > 0
        and bar.high >= max(bar.open, bar.close, bar.low)
        and bar.low <= min(bar.open, bar.close, bar.high)
        and bar.volume >= 0
    )


def validate_gold_bars(bars: Sequence[OHLCV]) -> DataQuality:
    issues: list[str] = []
    duplicate_count = len(bars) - len({bar.timestamp for bar in bars})
    out_of_order = any(a.timestamp >= b.timestamp for a, b in zip(bars, bars[1:]))
    invalid = sum(not _finite_ohlc(bar) for bar in bars)
    allowed_symbols = {SYMBOL, "XAUUSD", "XAU/USD"}
    wrong_symbol = (
        any(bar.symbol not in allowed_symbols for bar in bars)
        or len({bar.symbol for bar in bars}) > 1
    )
    wrong_tf = any(bar.timeframe != BASE_TIMEFRAME for bar in bars)
    mixed_sources = len({bar.source for bar in bars}) > 1
    misaligned = any(
        bar.timestamp.minute % 15 != 0
        or bar.timestamp.second != 0
        or bar.timestamp.microsecond != 0
        for bar in bars
    )
    if not bars:
        issues.append("No candles supplied")
    if wrong_symbol:
        issues.append("Only XAUUSD candles are supported")
    if wrong_tf:
        issues.append("Base timeframe must be 15m")
    if mixed_sources:
        issues.append("Mixed data providers are not allowed in one snapshot")
    if misaligned:
        issues.append("Candle timestamps must align to UTC 15-minute boundaries")
    if duplicate_count:
        issues.append("Duplicate candle timestamps")
    if out_of_order:
        issues.append("Candles are not strictly chronological")
    if invalid:
        issues.append("Invalid OHLCV values")
    gaps = [
        int((b.timestamp - a.timestamp).total_seconds() // 60) - 15
        for a, b in zip(bars, bars[1:])
        if (b.timestamp - a.timestamp) > INTERVAL
    ]
    latest_gap = gaps[-1] if gaps else None
    if gaps:
        issues.append(f"{len(gaps)} timestamp gap(s); no candles were synthesized")
    volume_available = any(
        bar.volume > 0 or bar.metadata.get("volume_available") is True for bar in bars
    )
    price_types = {
        str(bar.metadata.get("price_type", bar.metadata.get("quote_type", "unknown")))
        for bar in bars
    }
    known_price_types = price_types - {"unknown"}
    mixed_price_types = len(known_price_types) > 1
    unknown_price_type = "unknown" in price_types
    price_type = (
        next(iter(known_price_types))
        if len(known_price_types) == 1
        else "mixed_or_unknown"
    )
    if mixed_price_types:
        issues.append("Mixed price semantics are not allowed in one snapshot")
    if unknown_price_type:
        issues.append("Price semantics are missing from candle metadata")
    return DataQuality(
        valid=not (
            not bars or wrong_symbol or wrong_tf or mixed_sources or misaligned
            or mixed_price_types or unknown_price_type
            or duplicate_count or out_of_order or invalid
        ),
        symbol=bars[-1].symbol if bars else SYMBOL,
        base_timeframe=BASE_TIMEFRAME,
        bars=len(bars),
        duplicate_timestamps=duplicate_count,
        out_of_order=out_of_order,
        invalid_ohlc=invalid,
        gap_count=len(gaps),
        latest_gap_minutes=latest_gap,
        volume_available=volume_available,
        price_type=price_type,
        issues=tuple(issues),
    )


def _ema(values: Sequence[float], period: int) -> float | None:
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1)
    value = sum(values[:period]) / period
    for item in values[period:]:
        value = alpha * item + (1.0 - alpha) * value
    return value


def _atr_series(bars: Sequence[OHLCV], period: int = 14) -> list[float]:
    if len(bars) < period + 1:
        return []
    ranges = [
        max(
            current.high - current.low,
            abs(current.high - previous.close),
            abs(current.low - previous.close),
        )
        for previous, current in zip(bars, bars[1:])
    ]
    if len(ranges) < period:
        return []
    value = sum(ranges[:period]) / period
    result = [value]
    for item in ranges[period:]:
        value = (value * (period - 1) + item) / period
        result.append(value)
    return result


def _atr(bars: Sequence[OHLCV], period: int = 14) -> float | None:
    values = _atr_series(bars, period)
    return values[-1] if values else None


def _confirmed_swings(
    bars: Sequence[OHLCV], left: int = 3, right: int = 3,
    interval: timedelta = INTERVAL,
) -> tuple[tuple[Swing, ...], tuple[Swing, ...]]:
    highs: list[Swing] = []
    lows: list[Swing] = []
    for index in range(left, len(bars) - right):
        window = bars[index - left:index + right + 1]
        # A pivot is not confirmed across a missing 15m interval.
        if any((b.timestamp - a.timestamp) != interval for a, b in zip(window, window[1:])):
            continue
        high, low = bars[index].high, bars[index].low
        if high > max(b.high for j, b in enumerate(window) if j != left):
            highs.append(Swing(index, bars[index].timestamp, high, "high"))
        if low < min(b.low for j, b in enumerate(window) if j != left):
            lows.append(Swing(index, bars[index].timestamp, low, "low"))
    return tuple(highs), tuple(lows)


def _timeframe_state(
    bars: Sequence[OHLCV], timeframe: str, pivot_left: int, pivot_right: int
) -> TimeframeState:
    closes = [bar.close for bar in bars]
    fast, slow = _ema(closes, 20), _ema(closes, 50)
    interval = {"15m": INTERVAL, "1h": timedelta(hours=1), "4h": timedelta(hours=4)}[timeframe]
    highs, lows = _confirmed_swings(bars, pivot_left, pivot_right, interval)
    structure = "insufficient"
    direction: Direction = "unknown"
    if len(highs) >= 2 and len(lows) >= 2:
        hh = highs[-1].price > highs[-2].price
        hl = lows[-1].price > lows[-2].price
        lh = highs[-1].price < highs[-2].price
        ll = lows[-1].price < lows[-2].price
        if hh and hl:
            direction, structure = "bullish", "higher_highs_higher_lows"
        elif lh and ll:
            direction, structure = "bearish", "lower_highs_lower_lows"
        else:
            direction, structure = "neutral", "mixed_structure"
    if fast is not None and slow is not None and direction == "neutral":
        if closes[-1] > fast > slow:
            direction = "bullish"
            structure = "bullish_ema_alignment_mixed_swings"
        elif closes[-1] < fast < slow:
            direction = "bearish"
            structure = "bearish_ema_alignment_mixed_swings"
    return TimeframeState(
        timeframe=timeframe,
        direction=direction,
        structure=structure,
        last_close=closes[-1] if closes else None,
        ema_fast=fast,
        ema_slow=slow,
        atr=_atr(bars),
        latest_swing_high=highs[-1] if highs else None,
        latest_swing_low=lows[-1] if lows else None,
        confirmed_swing_highs=highs,
        confirmed_swing_lows=lows,
        bars_used=len(bars),
    )


def _aggregate_complete(bars: Sequence[OHLCV], hours: int) -> list[OHLCV]:
    span = timedelta(hours=hours)
    buckets: dict[datetime, list[OHLCV]] = defaultdict(list)
    for bar in bars:
        start_hour = (bar.timestamp.hour // hours) * hours
        start = bar.timestamp.replace(hour=start_hour, minute=0, second=0, microsecond=0)
        buckets[start].append(bar)
    aggregated: list[OHLCV] = []
    expected_count = hours * 4
    for start, members in sorted(buckets.items()):
        members.sort(key=lambda item: item.timestamp)
        expected = [start + INTERVAL * index for index in range(expected_count)]
        if len(members) != expected_count or [item.timestamp for item in members] != expected:
            continue
        aggregated.append(OHLCV(
            timestamp=start + span,
            open=members[0].open,
            high=max(item.high for item in members),
            low=min(item.low for item in members),
            close=members[-1].close,
            volume=sum(item.volume for item in members),
            symbol=SYMBOL,
            timeframe=f"{hours}h",
            source=members[-1].source,
            metadata={"aggregated_from": "complete_15m_bars", "volume_available": False},
        ))
    return aggregated


def _levels(bars: Sequence[OHLCV]) -> MarketLevels:
    if not bars:
        return MarketLevels()
    latest_day = bars[-1].timestamp.date()
    previous = [bar for bar in bars if bar.timestamp.date() < latest_day]
    prev_day = max((bar.timestamp.date() for bar in previous), default=None)
    prior_day_bars = [bar for bar in previous if bar.timestamp.date() == prev_day]
    today_asia = [
        bar for bar in bars
        if bar.timestamp.date() == latest_day and 0 <= bar.timestamp.hour < 7
    ]
    close_time = bars[-1].timestamp + INTERVAL
    hour = close_time.hour
    session = (
        "asia" if hour < 7 else "london" if hour < 13
        else "new_york" if hour < 21 else "daily_break"
    )
    return MarketLevels(
        previous_day_high=max((b.high for b in prior_day_bars), default=None),
        previous_day_low=min((b.low for b in prior_day_bars), default=None),
        asia_high=max((b.high for b in today_asia), default=None),
        asia_low=min((b.low for b in today_asia), default=None),
        session=session,
    )


class XAUUSDMarketStateEngine:
    """Build descriptive multi-timeframe state from completed 15m Gold candles."""

    def __init__(self, *, pivot_left: int = 3, pivot_right: int = 3,
                 volatile_atr_ratio: float = 1.8) -> None:
        if pivot_left < 1 or pivot_right < 1:
            raise ValueError("Pivot widths must be positive")
        if not math.isfinite(volatile_atr_ratio) or volatile_atr_ratio <= 1:
            raise ValueError("volatile_atr_ratio must be finite and greater than 1")
        self.pivot_left = pivot_left
        self.pivot_right = pivot_right
        self.volatile_atr_ratio = volatile_atr_ratio

    def analyze(self, bars: Sequence[OHLCV]) -> MarketState:
        quality = validate_gold_bars(bars)
        if not quality.valid:
            raise ValueError("Invalid XAUUSD history: " + "; ".join(quality.issues))
        if len(bars) < 60:
            raise ValueError("At least 60 completed 15m candles are required")
        hourly = _aggregate_complete(bars, 1)
        four_hour = _aggregate_complete(bars, 4)
        states = {
            "15m": _timeframe_state(bars, "15m", self.pivot_left, self.pivot_right),
            "1h": _timeframe_state(hourly, "1h", self.pivot_left, self.pivot_right),
            "4h": _timeframe_state(four_hour, "4h", self.pivot_left, self.pivot_right),
        }
        h1, h4, m15 = states["1h"], states["4h"], states["15m"]
        directional = [s.direction for s in (h4, h1) if s.direction in {"bullish", "bearish"}]
        if len(directional) == 2 and directional[0] == directional[1]:
            direction: Direction = directional[0]  # type: ignore[assignment]
        elif h1.direction in {"bullish", "bearish"} and h4.direction == "unknown":
            direction = h1.direction
        elif h1.direction == h4.direction and h1.direction in {"bullish", "bearish"}:
            direction = h1.direction
        else:
            direction = "neutral" if h1.direction == h4.direction == "neutral" else "unknown"
        confluence = (
            1.0 if h4.direction == h1.direction and direction in {"bullish", "bearish"}
            else 0.5 if direction in {"bullish", "bearish"}
            else 0.0
        )
        atr_history = _atr_series(bars)
        current_atr = atr_history[-1] if atr_history else None
        baseline = median(atr_history[-101:-1]) if len(atr_history) >= 21 else None
        if current_atr is not None and baseline is not None:
            ratio = current_atr / max(baseline, 1e-12)
            volatility = "elevated" if ratio >= self.volatile_atr_ratio else "normal"
        else:
            ratio, volatility = None, "unknown"
        if volatility == "elevated":
            regime: Regime = "volatile"
        elif direction in {"bullish", "bearish"} and confluence == 1.0:
            regime = "trending"
        elif h1.direction == h4.direction == "neutral":
            regime = "ranging"
        else:
            regime = "transition" if direction != "unknown" else "unknown"
        momentum = (
            "bullish"
            if m15.ema_fast and m15.last_close and m15.last_close > m15.ema_fast
            else (
                "bearish"
                if m15.ema_fast and m15.last_close and m15.last_close < m15.ema_fast
                else "neutral"
            )
        )
        as_of = bars[-1].timestamp + INTERVAL
        summary = (
            f"XAUUSD as of {as_of.isoformat()}: {direction} direction, "
            f"{regime} regime; 4H={h4.direction}, 1H={h1.direction}, "
            f"15M={m15.direction}; session={_levels(bars).session}. "
            "This is market description, not a trade signal."
        )
        return MarketState(
            symbol=SYMBOL,
            as_of=as_of,
            current_price=bars[-1].close,
            direction=direction,
            regime=regime,
            trend_strength=confluence,
            volatility_state=volatility,
            momentum=momentum,
            timeframes=states,
            levels=_levels(bars),
            data_quality=quality,
            summary=summary,
            volatility_ratio=ratio,
        )
