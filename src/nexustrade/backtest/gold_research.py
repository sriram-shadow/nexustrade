"""Research-only XAUUSD 15-minute history preparation and strategy baselines.

The loader is intentionally strict: it accepts Deriv single-price candles only,
does not synthesize missing bars, and excludes the final bar by default because
the capture time is not embedded in the exported JSON.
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
    """Load and validate the exported Deriv XAUUSD 15m JSON file.

    Missing timestamps are reported, not filled. Since the export has no
    capture-time field, the final candle is excluded by default as a
    conservative guard against a possibly unfinished candle.
    """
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
            # This labels gap size only; it does not assert an exchange schedule.
            classification = "short_session_gap" if missing <= 8 else "extended_closure"
            gaps.append(GoldGap(previous.timestamp, following.timestamp, missing, classification))

    excluded = exclude_last_bar
    selected = bars[:-1] if excluded else bars
    if len(selected) < 60:
        raise ValueError("At least 60 closed candles are required for the Gold baselines")
    return GoldHistory(
        tuple(selected), excluded, bars[-1].timestamp if excluded else None, tuple(gaps)
    )


def sma_20_50_trend(history: Sequence[OHLCV], has_position: bool) -> str | None:
    """Long-only trend baseline using only candles closed before the next open."""
    if len(history) < 50:
        return None
    closes = [bar.close for bar in history]
    fast = fmean(closes[-20:])
    slow = fmean(closes[-50:])
    if not has_position and fast > slow:
        return "buy"
    if has_position and fast < slow:
        return "sell"
    return None


def donchian_20_10_breakout(history: Sequence[OHLCV], has_position: bool) -> str | None:
    """Long-only 20-bar breakout with a 10-bar low exit; no volume inputs."""
    if len(history) < 21:
        return None
    latest_close = history[-1].close
    prior_20_high = max(bar.high for bar in history[-21:-1])
    prior_10_low = min(bar.low for bar in history[-11:-1])
    if not has_position and latest_close > prior_20_high:
        return "buy"
    if has_position and latest_close < prior_10_low:
        return "sell"
    return None


def run_gold_research(
    bars: Sequence[OHLCV],
    profile: MarketCostProfile,
    *,
    initial_capital: float = 100_000.0,
) -> dict[str, ResearchComparison]:
    """Compare two fixed Gold baselines with a cost-matched buy-and-hold.

    The caller must supply all costs and native quantity assumptions. The
    simulator's quantities are abstract XAU price units, not Deriv contract
    sizes or broker lots.
    """
    if profile.market != "precious_metals":
        raise ValueError("Gold research requires a precious_metals cost profile")
    data = list(bars)
    if any(bar.symbol != GOLD_SYMBOL or bar.timeframe != GOLD_TIMEFRAME for bar in data):
        raise ValueError("Gold research requires XAUUSD=X 15m candles")
    return {
        "sma_20_50": compare_market_strategy_to_buy_and_hold(
            data, sma_20_50_trend, profile, initial_capital=initial_capital
        ),
        "donchian_20_10": compare_market_strategy_to_buy_and_hold(
            data, donchian_20_10_breakout, profile, initial_capital=initial_capital
        ),
    }
