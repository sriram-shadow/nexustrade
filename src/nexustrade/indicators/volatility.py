"""Volatility and price-channel indicators."""

from __future__ import annotations

import math
from collections.abc import Sequence

from nexustrade.core.models import OHLCV
from nexustrade.indicators._helpers import (
    is_valid_number,
    validate_period,
    validate_positive_float,
)


def true_range(bars: Sequence[OHLCV]) -> list[float]:
    """True Range for each bar (``high - low`` on bar 0)."""
    n = len(bars)
    if n == 0:
        return []
    out = [bars[0].high - bars[0].low]
    for idx in range(1, n):
        curr = bars[idx]
        prev_close = bars[idx - 1].close
        out.append(max(
            curr.high - curr.low,
            abs(curr.high - prev_close),
            abs(curr.low - prev_close),
        ))
    return out


def atr(bars: Sequence[OHLCV], period: int = 14) -> list[float | None]:
    """Average True Range using Wilder smoothing.

    Uses ``TR[1 .. period]`` for the initial mean at index ``period`` so prior-close
    gaps are reflected from the first seeded value.
    """
    validate_period(period, "period")
    n = len(bars)
    out: list[float | None] = [None] * n
    if n <= period:
        return out

    tr_vals = true_range(bars)
    prev_atr = sum(tr_vals[1 : period + 1]) / period
    out[period] = prev_atr
    for idx in range(period + 1, n):
        prev_atr = ((prev_atr * (period - 1)) + tr_vals[idx]) / period
        out[idx] = prev_atr
    return out


def bollinger_bands(
    closes: Sequence[float | None],
    period: int = 20,
    std_dev: float = 2.0,
) -> dict[str, list[float | None]]:
    """Bollinger Bands using SMA and population standard deviation (``ddof=0``)."""
    validate_period(period, "period")
    mult = validate_positive_float(std_dev, "std_dev")
    n = len(closes)
    upper: list[float | None] = [None] * n
    middle: list[float | None] = [None] * n
    lower: list[float | None] = [None] * n
    bandwidth: list[float | None] = [None] * n
    percent_b: list[float | None] = [None] * n
    if n < period:
        return {
            "bb_upper": upper,
            "bb_middle": middle,
            "bb_lower": lower,
            "bb_bandwidth": bandwidth,
            "bb_percent_b": percent_b,
        }

    for idx in range(period - 1, n):
        window = closes[idx - period + 1 : idx + 1]
        if not all(is_valid_number(v) for v in window):
            continue
        vals = [float(v) for v in window if v is not None]
        mean_val = sum(vals) / period
        var = sum((x - mean_val) ** 2 for x in vals) / period
        sigma = math.sqrt(var)
        u = mean_val + mult * sigma
        l_val = mean_val - mult * sigma
        middle[idx] = mean_val
        upper[idx] = u
        lower[idx] = l_val
        bandwidth[idx] = (u - l_val) / mean_val if mean_val > 0.0 else None
        percent_b[idx] = (vals[-1] - l_val) / (u - l_val) if u > l_val else None

    return {
        "bb_upper": upper,
        "bb_middle": middle,
        "bb_lower": lower,
        "bb_bandwidth": bandwidth,
        "bb_percent_b": percent_b,
    }


def donchian_channels(
    bars: Sequence[OHLCV],
    period: int = 20,
) -> dict[str, list[float | None]]:
    """Causal rolling Donchian upper, middle, and lower channels."""
    validate_period(period, "period")
    n = len(bars)
    upper: list[float | None] = [None] * n
    middle: list[float | None] = [None] * n
    lower: list[float | None] = [None] * n
    if n < period:
        return {
            "donchian_upper": upper,
            "donchian_middle": middle,
            "donchian_lower": lower,
        }

    for idx in range(period - 1, n):
        window = bars[idx - period + 1 : idx + 1]
        hi = max(bar.high for bar in window)
        lo = min(bar.low for bar in window)
        upper[idx] = hi
        lower[idx] = lo
        middle[idx] = (hi + lo) / 2.0

    return {
        "donchian_upper": upper,
        "donchian_middle": middle,
        "donchian_lower": lower,
    }


def keltner_channels(
    bars: Sequence[OHLCV],
    ema_period: int = 20,
    atr_period: int = 10,
    multiplier: float = 2.0,
) -> dict[str, list[float | None]]:
    """Keltner Channels built from EMA(close) and ATR."""
    from nexustrade.indicators.trend import ema

    validate_period(ema_period, "ema_period")
    validate_period(atr_period, "atr_period")
    mult = validate_positive_float(multiplier, "multiplier")

    closes = [bar.close for bar in bars]
    mid_vals = ema(closes, ema_period)
    atr_vals = atr(bars, atr_period)
    n = len(bars)
    upper: list[float | None] = [None] * n
    middle: list[float | None] = [None] * n
    lower: list[float | None] = [None] * n

    for idx in range(n):
        m = mid_vals[idx]
        a = atr_vals[idx]
        if m is None or a is None:
            continue
        middle[idx] = m
        upper[idx] = m + mult * a
        lower[idx] = m - mult * a

    return {
        "keltner_upper": upper,
        "keltner_middle": middle,
        "keltner_lower": lower,
    }
