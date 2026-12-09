"""Research-only XAUUSD 15-minute trend and pullback strategy research.

The loader accepts Deriv single-price candles only, reports rather than fills
missing bars, and excludes the final candle by default. Strategy signals use
only completed candles and are simulated at the next bar open.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean
from typing import Sequence

from nexustrade.backtest.comparison import (
    ResearchComparison,
    compare_market_strategy_to_buy_and_hold,
)
from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.models import OHLCV

GOLD_SYMBOL = "XAUUSD=X"
GOLD_TIMEFRAME = "15m"
BAR_INTERVAL = timedelta(minutes=15)


@dataclass(frozen=True)
class GoldGap:
    previous_timestamp: datetime
    next_timestamp: datetime
    missing_bars: int
    classification: str


@dataclass(frozen=True)
class GoldHistory:
    bars: tuple[OHLCV, ...]
    excluded_final_bar: bool
    excluded_final_bar_timestamp: datetime | None
    gaps: tuple[GoldGap, ...]


def load_deriv_gold_history(
    path: str | Path,
    *,
    exclude_last_bar: bool = True,
) -> GoldHistory:
    """Load and validate exported Deriv XAUUSD 15m candles."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) < 3:
        raise ValueError("Gold history must be a JSON list containing at least three candles")

    bars: list[OHLCV] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Gold candle {index} must be an object")
        bar = OHLCV.from_dict(item)
        if bar.symbol != GOLD_SYMBOL:
            raise ValueError(f"Unexpected Gold symbol at candle {index}: {bar.symbol}")
        if bar.timeframe != GOLD_TIMEFRAME:
            raise ValueError(f"Unexpected timeframe at candle {index}: {bar.timeframe}")
        if bar.source != "deriv":
            raise ValueError(f"Mixed or unexpected provider at candle {index}: {bar.source}")
        if bar.metadata.get("quote_type") != "single_price":
            raise ValueError(f"Candle {index} is not identified as single-price data")
        if bar.metadata.get("volume_available") is not False or bar.volume != 0:
            raise ValueError(f"Candle {index} has unexpected volume semantics")
        values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Candle {index} contains non-finite values")
        if min(bar.open, bar.high, bar.low, bar.close) <= 0 or bar.volume != 0:
            raise ValueError(f"Candle {index} contains invalid prices or volume")
        if bar.high < max(bar.open, bar.close, bar.low):
            raise ValueError(f"Candle {index} has an invalid high")
        if bar.low > min(bar.open, bar.close, bar.high):
            raise ValueError(f"Candle {index} has an invalid low")
        bars.append(bar)

    timestamps = [bar.timestamp for bar in bars]
    if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("Gold candles must be strictly chronological and unique")

    gaps: list[GoldGap] = []
    for previous, following in zip(bars, bars[1:]):
        elapsed = following.timestamp - previous.timestamp
        interval_count, remainder = divmod(elapsed, BAR_INTERVAL)
        if remainder or interval_count < 1:
            raise ValueError("Gold candle timestamps must align to 15-minute intervals")
        missing = int(interval_count) - 1
        if missing:
            classification = "short_session_gap" if missing <= 8 else "extended_closure"
            gaps.append(GoldGap(previous.timestamp, following.timestamp, missing, classification))

    selected = bars[:-1] if exclude_last_bar else bars
    if len(selected) < 60:
        raise ValueError("At least 60 closed candles are required for Gold research")
    return GoldHistory(
        tuple(selected), exclude_last_bar,
        bars[-1].timestamp if exclude_last_bar else None, tuple(gaps)
    )


def _ema(values: Sequence[float], period: int) -> list[float]:
    """Return EMA values; the first value is the initial seed."""
    if not values:
        return []
    alpha = 2.0 / (period + 1)
    result = [float(values[0])]
    for value in values[1:]:
        result.append(alpha * float(value) + (1.0 - alpha) * result[-1])
    return result


def _completed_hourly_bars(history: Sequence[OHLCV]) -> list[OHLCV]:
    """Aggregate only complete four-candle UTC hours; never fill missing bars."""
    buckets: dict[datetime, list[OHLCV]] = {}
    for bar in history:
        hour = bar.timestamp.replace(minute=0, second=0, microsecond=0)
        buckets.setdefault(hour, []).append(bar)
    result: list[OHLCV] = []
    for hour, members in sorted(buckets.items()):
        members.sort(key=lambda item: item.timestamp)
        expected = [hour + timedelta(minutes=15 * offset) for offset in range(4)]
        if [item.timestamp for item in members] == expected:
            result.append(OHLCV(
                timestamp=hour + timedelta(hours=1),
                open=members[0].open,
                high=max(item.high for item in members),
                low=min(item.low for item in members),
                close=members[-1].close,
                volume=0.0,
                symbol=members[-1].symbol,
                timeframe="1h",
                source=members[-1].source,
                metadata={"aggregated_from": "complete_15m_candles"},
            ))
    return result


def _adx(bars: Sequence[OHLCV], period: int = 14) -> float | None:
    """Calculate Wilder's ADX from completed hourly OHLC bars."""
    if period < 2 or len(bars) < (2 * period + 1):
        return None

    true_ranges: list[float] = []
    positive_dm: list[float] = []
    negative_dm: list[float] = []
    for previous, current in zip(bars, bars[1:]):
        up_move = current.high - previous.high
        down_move = previous.low - current.low
        positive_dm.append(up_move if up_move > down_move and up_move > 0 else 0.0)
        negative_dm.append(down_move if down_move > up_move and down_move > 0 else 0.0)
        true_ranges.append(max(
            current.high - current.low,
            abs(current.high - previous.close),
            abs(current.low - previous.close),
        ))

    smoothed_tr = sum(true_ranges[:period])
    smoothed_positive = sum(positive_dm[:period])
    smoothed_negative = sum(negative_dm[:period])
    dx_values: list[float] = []

    def directional_index(tr: float, plus: float, minus: float) -> float:
        if tr <= 0:
            return 0.0
        plus_di = 100.0 * plus / tr
        minus_di = 100.0 * minus / tr
        denominator = plus_di + minus_di
        return 100.0 * abs(plus_di - minus_di) / denominator if denominator else 0.0

    dx_values.append(directional_index(
        smoothed_tr, smoothed_positive, smoothed_negative
    ))
    for index in range(period, len(true_ranges)):
        smoothed_tr = smoothed_tr - smoothed_tr / period + true_ranges[index]
        smoothed_positive = (
            smoothed_positive - smoothed_positive / period + positive_dm[index]
        )
        smoothed_negative = (
            smoothed_negative - smoothed_negative / period + negative_dm[index]
        )
        dx_values.append(directional_index(
            smoothed_tr, smoothed_positive, smoothed_negative
        ))

    if len(dx_values) < period:
        return None
    adx_value = sum(dx_values[:period]) / period
    for dx in dx_values[period:]:
        adx_value = ((period - 1) * adx_value + dx) / period
    return adx_value


def ema_trend_pullback(history: Sequence[OHLCV], has_position: bool) -> str | None:
    """Long-only 1H EMA50 trend filter + 15m EMA20 pullback/reclaim entry.

    A buy requires an established hourly uptrend and a 15m close crossing back
    above EMA20 after the previous close was at/below its EMA20. An open
    position exits if the hourly trend turns down or the 15m close falls below
    EMA20. The simulator executes the resulting signal at the next bar open.
    """
    if len(history) < 80:
        return None
    closes = [bar.close for bar in history]
    fast_15 = _ema(closes, 20)
    hourly = _completed_hourly_bars(history)
    if len(hourly) < 51:
        return None
    hourly_closes = [bar.close for bar in hourly]
    hourly_ema = _ema(hourly_closes, 50)
    hourly_uptrend = hourly_closes[-1] > hourly_ema[-1]
    hourly_downtrend = hourly_closes[-1] < hourly_ema[-1]

    if has_position:
        if hourly_downtrend or closes[-1] < fast_15[-1]:
            return "sell"
        return None

    reclaimed_ema = closes[-2] <= fast_15[-2] and closes[-1] > fast_15[-1]
    if hourly_uptrend and reclaimed_ema:
        return "buy"
    return None


def ema_trend_pullback_adx(history: Sequence[OHLCV], has_position: bool) -> str | None:
    """EMA pullback candidate gated by hourly Wilder ADX >= 20.

    Entry and exit rules are otherwise identical to ema_trend_pullback.
    ADX measures trend strength, not direction; the existing hourly EMA50
    remains the directional filter. The threshold is a research hypothesis.
    """
    if len(history) < 80:
        return None
    closes = [bar.close for bar in history]
    fast_15 = _ema(closes, 20)
    hourly = _completed_hourly_bars(history)
    if len(hourly) < 51:
        return None
    hourly_closes = [bar.close for bar in hourly]
    hourly_ema = _ema(hourly_closes, 50)
    hourly_uptrend = hourly_closes[-1] > hourly_ema[-1]
    hourly_downtrend = hourly_closes[-1] < hourly_ema[-1]
    trend_strength = _adx(hourly, period=14)
    strong_trend = trend_strength is not None and trend_strength >= 20.0

    if has_position:
        if hourly_downtrend or closes[-1] < fast_15[-1]:
            return "sell"
        return None

    reclaimed_ema = closes[-2] <= fast_15[-2] and closes[-1] > fast_15[-1]
    if hourly_uptrend and strong_trend and reclaimed_ema:
        return "buy"
    return None


def sma_20_50_trend(history: Sequence[OHLCV], has_position: bool) -> str | None:
    """Simple long-only SMA trend baseline retained for comparison."""
    if len(history) < 50:
        return None
    closes = [bar.close for bar in history]
    fast, slow = fmean(closes[-20:]), fmean(closes[-50:])
    if not has_position and fast > slow:
        return "buy"
    if has_position and fast < slow:
        return "sell"
    return None


def run_gold_research(
    bars: Sequence[OHLCV],
    profile: MarketCostProfile,
    *,
    initial_capital: float = 100_000.0,
) -> dict[str, ResearchComparison]:
    """Compare trend/pullback candidate and SMA baseline with buy-and-hold."""
    if profile.market != "precious_metals":
        raise ValueError("Gold research requires a precious_metals cost profile")
    data = list(bars)
    if any(bar.symbol != GOLD_SYMBOL or bar.timeframe != GOLD_TIMEFRAME for bar in data):
        raise ValueError("Gold research requires XAUUSD=X 15m candles")
    return {
        "ema_trend_pullback": compare_market_strategy_to_buy_and_hold(
            data, ema_trend_pullback, profile, initial_capital=initial_capital
        ),
        "ema_trend_pullback_adx": compare_market_strategy_to_buy_and_hold(
            data, ema_trend_pullback_adx, profile, initial_capital=initial_capital
        ),
        "sma_20_50_baseline": compare_market_strategy_to_buy_and_hold(
            data, sma_20_50_trend, profile, initial_capital=initial_capital
        ),
    }
