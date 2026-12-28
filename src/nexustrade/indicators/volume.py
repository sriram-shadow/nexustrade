"""Volume-based indicators and session/anchored VWAP."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from nexustrade.core.models import OHLCV
from nexustrade.data.sessions import TradingSession
from nexustrade.indicators._helpers import validate_period


def vwap(
    bars: Sequence[OHLCV],
    *,
    session: TradingSession | None = None,
) -> list[float | None]:
    """Session-resetting Volume-Weighted Average Price using typical price.

    Resets cumulative totals whenever the bar's date changes in ``session.zone``
    (or UTC if ``session`` is omitted). Returns ``None`` when cumulative session
    volume is zero so missing-volume feeds never emit misleading zeros.
    """
    n = len(bars)
    out: list[float | None] = [None] * n
    if n == 0:
        return out

    zone = session.zone if session is not None else UTC
    current_date = None
    cum_pv = 0.0
    cum_vol = 0.0

    for idx, bar in enumerate(bars):
        bar_date = bar.timestamp.astimezone(zone).date()
        if bar_date != current_date:
            current_date = bar_date
            cum_pv = 0.0
            cum_vol = 0.0

        typical_price = (bar.high + bar.low + bar.close) / 3.0
        cum_pv += typical_price * bar.volume
        cum_vol += bar.volume
        if cum_vol > 0.0:
            out[idx] = cum_pv / cum_vol

    return out


def anchored_vwap(
    bars: Sequence[OHLCV],
    anchor: datetime,
) -> list[float | None]:
    """Anchored VWAP starting from the first bar at or after ``anchor``.

    Bars strictly before ``anchor`` return ``None``.
    """
    if anchor.tzinfo is None or anchor.utcoffset() is None:
        raise ValueError("anchor timestamp must be timezone-aware")
    anchor_utc = anchor.astimezone(UTC)

    n = len(bars)
    out: list[float | None] = [None] * n
    cum_pv = 0.0
    cum_vol = 0.0
    started = False

    for idx, bar in enumerate(bars):
        if not started:
            if bar.timestamp.astimezone(UTC) < anchor_utc:
                continue
            started = True

        typical_price = (bar.high + bar.low + bar.close) / 3.0
        cum_pv += typical_price * bar.volume
        cum_vol += bar.volume
        if cum_vol > 0.0:
            out[idx] = cum_pv / cum_vol

    return out


def obv(bars: Sequence[OHLCV]) -> list[float]:
    """On-Balance Volume starting at ``0.0`` on bar 0."""
    n = len(bars)
    if n == 0:
        return []
    out = [0.0] * n
    running = 0.0
    for idx in range(1, n):
        if bars[idx].close > bars[idx - 1].close:
            running += bars[idx].volume
        elif bars[idx].close < bars[idx - 1].close:
            running -= bars[idx].volume
        out[idx] = running
    return out


def mfi(bars: Sequence[OHLCV], period: int = 14) -> list[float | None]:
    """Money Flow Index over *period* typical-price transitions."""
    validate_period(period, "period")
    n = len(bars)
    out: list[float | None] = [None] * n
    if n <= period:
        return out

    tps = [(b.high + b.low + b.close) / 3.0 for b in bars]
    pos_flow = [0.0] * n
    neg_flow = [0.0] * n
    for idx in range(1, n):
        raw_mf = tps[idx] * bars[idx].volume
        if tps[idx] > tps[idx - 1]:
            pos_flow[idx] = raw_mf
        elif tps[idx] < tps[idx - 1]:
            neg_flow[idx] = raw_mf

    for idx in range(period, n):
        pos_sum = sum(pos_flow[idx - period + 1 : idx + 1])
        neg_sum = sum(neg_flow[idx - period + 1 : idx + 1])
        if neg_sum == 0.0:
            out[idx] = 50.0 if pos_sum == 0.0 else 100.0
        else:
            mf_ratio = pos_sum / neg_sum
            out[idx] = 100.0 - (100.0 / (1.0 + mf_ratio))

    return out


def cmf(bars: Sequence[OHLCV], period: int = 20) -> list[float | None]:
    """Chaikin Money Flow over *period* bars.

    Returns ``None`` during warm-up or when rolling cumulative volume is zero.
    """
    validate_period(period, "period")
    n = len(bars)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    mf_volumes: list[float] = []
    for b in bars:
        span = b.high - b.low
        mfm = ((b.close - b.low) - (b.high - b.close)) / span if span > 0.0 else 0.0
        mf_volumes.append(mfm * b.volume)

    for idx in range(period - 1, n):
        vol_sum = sum(b.volume for b in bars[idx - period + 1 : idx + 1])
        if vol_sum > 0.0:
            out[idx] = sum(mf_volumes[idx - period + 1 : idx + 1]) / vol_sum
    return out


def volume_sma(bars: Sequence[OHLCV], period: int = 20) -> list[float | None]:
    """Simple Moving Average of bar volume."""
    from nexustrade.indicators.trend import sma

    return sma([b.volume for b in bars], period)


def volume_ratio(bars: Sequence[OHLCV], period: int = 20) -> list[float | None]:
    """Relative volume: ``volume_t / volume_sma_t`` when average volume > 0."""
    avg_vol = volume_sma(bars, period)
    return [
        (b.volume / v_avg) if (v_avg is not None and v_avg > 0.0) else None
        for b, v_avg in zip(bars, avg_vol)
    ]
