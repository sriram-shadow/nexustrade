"""Momentum and oscillator indicators."""

from __future__ import annotations

from collections.abc import Sequence

from nexustrade.core.models import OHLCV
from nexustrade.indicators._helpers import is_valid_number, validate_period
from nexustrade.indicators.trend import ema, sma


def rsi(closes: Sequence[float | None], period: int = 14) -> list[float | None]:
    """Relative Strength Index using Wilder's smoothing.

    Values start at index ``period`` (``None`` during warm-up). Returns
    ``50.0`` if both smoothed gain and loss are zero, and ``100.0`` if loss is zero.
    """
    validate_period(period, "period")
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out

    gains: list[float] = []
    losses: list[float] = []
    for idx in range(1, period + 1):
        curr = closes[idx]
        prev = closes[idx - 1]
        if not (is_valid_number(curr) and is_valid_number(prev)):
            return out
        assert curr is not None and prev is not None
        diff = float(curr) - float(prev)
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    def _to_rsi(g: float, loss_val: float) -> float:
        if loss_val == 0.0:
            return 50.0 if g == 0.0 else 100.0
        rs = g / loss_val
        return 100.0 - (100.0 / (1.0 + rs))

    out[period] = _to_rsi(avg_gain, avg_loss)
    for idx in range(period + 1, n):
        curr = closes[idx]
        prev = closes[idx - 1]
        if not (is_valid_number(curr) and is_valid_number(prev)):
            continue
        assert curr is not None and prev is not None
        diff = float(curr) - float(prev)
        gain = max(diff, 0.0)
        loss = max(-diff, 0.0)
        avg_gain = ((avg_gain * (period - 1)) + gain) / period
        avg_loss = ((avg_loss * (period - 1)) + loss) / period
        out[idx] = _to_rsi(avg_gain, avg_loss)

    return out


def macd(
    closes: Sequence[float | None],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, list[float | None]]:
    """Moving Average Convergence Divergence (MACD line, Signal EMA, Histogram)."""
    validate_period(fast, "fast")
    validate_period(slow, "slow")
    validate_period(signal, "signal")
    if fast >= slow:
        raise ValueError(f"fast period ({fast}) must be smaller than slow period ({slow})")

    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    n = len(closes)
    macd_line: list[float | None] = [
        (f - s) if (f is not None and s is not None) else None
        for f, s in zip(ema_fast, ema_slow)
    ]
    signal_line = ema(macd_line, signal)
    histogram: list[float | None] = [
        (m - sig) if (m is not None and sig is not None) else None
        for m, sig in zip(macd_line, signal_line)
    ]
    assert len(histogram) == n
    return {
        "macd": macd_line,
        "macd_signal": signal_line,
        "macd_histogram": histogram,
    }


def stochastic(
    bars: Sequence[OHLCV],
    k_period: int = 14,
    smooth_k: int = 3,
    d_period: int = 3,
) -> dict[str, list[float | None]]:
    """Slow Stochastic Oscillator (``%K`` smoothed with ``smooth_k``, ``%D`` SMA)."""
    validate_period(k_period, "k_period")
    validate_period(smooth_k, "smooth_k")
    validate_period(d_period, "d_period")

    n = len(bars)
    raw_k: list[float | None] = [None] * n
    for idx in range(k_period - 1, n):
        window = bars[idx - k_period + 1 : idx + 1]
        hi = max(b.high for b in window)
        lo = min(b.low for b in window)
        span = hi - lo
        raw_k[idx] = 100.0 * (bars[idx].close - lo) / span if span > 0.0 else 50.0

    k_line = sma(raw_k, smooth_k) if smooth_k > 1 else raw_k
    d_line = sma(k_line, d_period)
    return {"stoch_k": k_line, "stoch_d": d_line}


def stoch_rsi(
    closes: Sequence[float | None],
    rsi_period: int = 14,
    stoch_period: int = 14,
    smooth_k: int = 3,
    smooth_d: int = 3,
) -> dict[str, list[float | None]]:
    """Stochastic RSI computed over the causal RSI series."""
    validate_period(rsi_period, "rsi_period")
    validate_period(stoch_period, "stoch_period")
    validate_period(smooth_k, "smooth_k")
    validate_period(smooth_d, "smooth_d")

    rsi_vals = rsi(closes, period=rsi_period)
    n = len(closes)
    raw_k: list[float | None] = [None] * n
    for idx in range(stoch_period - 1, n):
        window = rsi_vals[idx - stoch_period + 1 : idx + 1]
        if any(v is None for v in window):
            continue
        vals = [float(v) for v in window if v is not None]
        hi = max(vals)
        lo = min(vals)
        span = hi - lo
        raw_k[idx] = 100.0 * (vals[-1] - lo) / span if span > 0.0 else 50.0

    k_line = sma(raw_k, smooth_k) if smooth_k > 1 else raw_k
    d_line = sma(k_line, smooth_d)
    return {"stoch_rsi_k": k_line, "stoch_rsi_d": d_line}


def cci(bars: Sequence[OHLCV], period: int = 20) -> list[float | None]:
    """Commodity Channel Index using Lambert's ``0.015`` scaling constant."""
    validate_period(period, "period")
    n = len(bars)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    tps = [(b.high + b.low + b.close) / 3.0 for b in bars]
    for idx in range(period - 1, n):
        window = tps[idx - period + 1 : idx + 1]
        mean_tp = sum(window) / period
        mad = sum(abs(x - mean_tp) for x in window) / period
        out[idx] = (tps[idx] - mean_tp) / (0.015 * mad) if mad > 0.0 else 0.0
    return out


def roc(closes: Sequence[float | None], period: int = 10) -> list[float | None]:
    """Percentage Rate of Change: ``((close_t - close_{t-n}) / close_{t-n}) * 100``."""
    validate_period(period, "period")
    n = len(closes)
    out: list[float | None] = [None] * n
    for idx in range(period, n):
        curr = closes[idx]
        prev = closes[idx - period]
        if not (is_valid_number(curr) and is_valid_number(prev)):
            continue
        assert curr is not None and prev is not None
        if prev != 0.0:
            out[idx] = ((float(curr) - float(prev)) / float(prev)) * 100.0
    return out


def momentum(closes: Sequence[float | None], period: int = 10) -> list[float | None]:
    """Absolute Price Momentum: ``close_t - close_{t-n}``."""
    validate_period(period, "period")
    n = len(closes)
    out: list[float | None] = [None] * n
    for idx in range(period, n):
        curr = closes[idx]
        prev = closes[idx - period]
        if is_valid_number(curr) and is_valid_number(prev):
            assert curr is not None and prev is not None
            out[idx] = float(curr) - float(prev)
    return out
