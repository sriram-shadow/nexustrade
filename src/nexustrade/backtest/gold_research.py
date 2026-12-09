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


def _completed_hourly_closes(history: Sequence[OHLCV]) -> list[tuple[datetime, float]]:
    """Aggregate only complete four-candle UTC hours; never fill missing bars."""
    buckets: dict[datetime, list[OHLCV]] = {}
    for bar in history:
        hour = bar.timestamp.replace(minute=0, second=0, microsecond=0)
        buckets.setdefault(hour, []).append(bar)
    result: list[tuple[datetime, float]] = []
    for hour, members in sorted(buckets.items()):
        members.sort(key=lambda item: item.timestamp)
        expected = [hour + timedelta(minutes=15 * offset) for offset in range(4)]
        if [item.timestamp for item in members] == expected:
            result.append((hour + timedelta(hours=1), members[-1].close))
    return result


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
    hourly = _completed_hourly_closes(history)
    if len(hourly) < 51:
        return None
    hourly_ema = _ema([close for _, close in hourly], 50)
    hourly_uptrend = hourly[-1][1] > hourly_ema[-1]
    hourly_downtrend = hourly[-1][1] < hourly_ema[-1]

    if has_position:
        if hourly_downtrend or closes[-1] < fast_15[-1]:
            return "sell"
        return None

    reclaimed_ema = closes[-2] <= fast_15[-2] and closes[-1] > fast_15[-1]
    if hourly_uptrend and reclaimed_ema:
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
        "sma_20_50_baseline": compare_market_strategy_to_buy_and_hold(
            data, sma_20_50_trend, profile, initial_capital=initial_capital
        ),
    }
