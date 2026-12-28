"""Trend and moving-average indicators."""

from __future__ import annotations

from collections.abc import Sequence

from nexustrade.core.models import OHLCV
from nexustrade.indicators._helpers import (
    is_valid_number,
    validate_period,
    validate_positive_float,
    wilder_smooth,
)
from nexustrade.indicators.volatility import atr


def sma(values: Sequence[float | None], period: int = 20) -> list[float | None]:
    """Simple Moving Average over *period* samples.

    Returns ``None`` during warm-up (indices ``< period - 1``) or whenever a
    window contains missing/non-finite entries.
    """
    validate_period(period, "period")
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    window_sum = 0.0
    valid_count = 0
    for idx, val in enumerate(values):
        if is_valid_number(val):
            assert val is not None
            window_sum += float(val)
            valid_count += 1
        else:
            window_sum = 0.0
            valid_count = 0
            continue

        if valid_count > period:
            dropped = values[idx - period]
            assert dropped is not None
            window_sum -= float(dropped)
            valid_count = period

        if valid_count == period:
            out[idx] = window_sum / period
    return out


def ema(values: Sequence[float | None], period: int = 20) -> list[float | None]:
    """Exponential Moving Average seeded with an SMA of the first *period* valid values.

    Uses standard smoothing factor ``alpha = 2 / (period + 1)``.
    """
    validate_period(period, "period")
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    alpha = 2.0 / (period + 1.0)
    run_sum = 0.0
    run_len = 0
    seed_idx: int | None = None

    for idx, val in enumerate(values):
        if is_valid_number(val):
            assert val is not None
            run_sum += float(val)
            run_len += 1
            if run_len == period:
                seed_idx = idx
                out[idx] = run_sum / period
                break
        else:
            run_sum = 0.0
            run_len = 0

    if seed_idx is None:
        return out

    prev = out[seed_idx]
    assert prev is not None
    for idx in range(seed_idx + 1, n):
        val = values[idx]
        if not is_valid_number(val):
            out[idx] = None
            continue
        assert val is not None
        prev = alpha * float(val) + (1.0 - alpha) * prev
        out[idx] = prev
    return out


def rma(values: Sequence[float | None], period: int = 14) -> list[float | None]:
    """Wilder's Moving Average (RMA/SMMA)."""
    return wilder_smooth(values, period)


def wma(values: Sequence[float | None], period: int = 20) -> list[float | None]:
    """Weighted Moving Average with linear weights ``1, 2, ..., period``."""
    validate_period(period, "period")
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    denom = period * (period + 1) / 2.0
    for idx in range(period - 1, n):
        window = values[idx - period + 1 : idx + 1]
        if not all(is_valid_number(v) for v in window):
            continue
        weighted = sum((weight + 1) * float(v) for weight, v in enumerate(window) if v is not None)
        out[idx] = weighted / denom
    return out


def vwma(
    closes: Sequence[float | None],
    volumes: Sequence[float | None],
    period: int = 20,
) -> list[float | None]:
    """Volume-Weighted Moving Average over *period* bars.

    Returns ``None`` during warm-up or when window cumulative volume is zero.
    """
    validate_period(period, "period")
    if len(closes) != len(volumes):
        raise ValueError("closes and volumes must have identical length")
    n = len(closes)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    for idx in range(period - 1, n):
        c_win = closes[idx - period + 1 : idx + 1]
        v_win = volumes[idx - period + 1 : idx + 1]
        if not (all(is_valid_number(c) for c in c_win) and all(is_valid_number(v) for v in v_win)):
            continue
        vol_sum = sum(float(v) for v in v_win if v is not None)
        if vol_sum <= 0.0:
            continue
        pv_sum = sum(
            float(c) * float(v)
            for c, v in zip(c_win, v_win)
            if c is not None and v is not None
        )
        out[idx] = pv_sum / vol_sum
    return out


def adx(bars: Sequence[OHLCV], period: int = 14) -> dict[str, list[float | None]]:
    """Average Directional Index (ADX, +DI, -DI) using Wilder smoothing.

    - ``plus_di`` / ``minus_di`` become valid at index ``period``.
    - ``adx`` becomes valid at index ``2 * period - 1``.
    """
    validate_period(period, "period")
    n = len(bars)
    adx_out: list[float | None] = [None] * n
    plus_di_out: list[float | None] = [None] * n
    minus_di_out: list[float | None] = [None] * n
    if n <= period:
        return {"adx": adx_out, "plus_di": plus_di_out, "minus_di": minus_di_out}

    tr_vals: list[float] = [0.0] * n
    plus_dm: list[float] = [0.0] * n
    minus_dm: list[float] = [0.0] * n

    for idx in range(1, n):
        curr = bars[idx]
        prev = bars[idx - 1]
        tr_vals[idx] = max(
            curr.high - curr.low,
            abs(curr.high - prev.close),
            abs(curr.low - prev.close),
        )
        up_move = curr.high - prev.high
        down_move = prev.low - curr.low
        plus_dm[idx] = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        minus_dm[idx] = down_move if (down_move > up_move and down_move > 0.0) else 0.0

    tr_smooth = sum(tr_vals[1 : period + 1])
    plus_smooth = sum(plus_dm[1 : period + 1])
    minus_smooth = sum(minus_dm[1 : period + 1])

    dx_vals: list[float | None] = [None] * n

    def _compute_di_dx(index: int, tr_s: float, p_s: float, m_s: float) -> None:
        if tr_s <= 0.0:
            plus_di_out[index] = 0.0
            minus_di_out[index] = 0.0
            dx_vals[index] = 0.0
            return
        p_di = 100.0 * (p_s / tr_s)
        m_di = 100.0 * (m_s / tr_s)
        plus_di_out[index] = p_di
        minus_di_out[index] = m_di
        di_sum = p_di + m_di
        dx_vals[index] = 100.0 * abs(p_di - m_di) / di_sum if di_sum > 0.0 else 0.0

    _compute_di_dx(period, tr_smooth, plus_smooth, minus_smooth)

    for idx in range(period + 1, n):
        tr_smooth = tr_smooth - (tr_smooth / period) + tr_vals[idx]
        plus_smooth = plus_smooth - (plus_smooth / period) + plus_dm[idx]
        minus_smooth = minus_smooth - (minus_smooth / period) + minus_dm[idx]
        _compute_di_dx(idx, tr_smooth, plus_smooth, minus_smooth)

    first_adx_idx = 2 * period - 1
    if first_adx_idx < n:
        initial_dx = [dx_vals[j] for j in range(period, first_adx_idx + 1)]
        if all(v is not None for v in initial_dx):
            prev_adx = sum(float(v) for v in initial_dx if v is not None) / period
            adx_out[first_adx_idx] = prev_adx
            for idx in range(first_adx_idx + 1, n):
                dx = dx_vals[idx]
                if dx is not None:
                    prev_adx = ((prev_adx * (period - 1)) + dx) / period
                    adx_out[idx] = prev_adx

    return {"adx": adx_out, "plus_di": plus_di_out, "minus_di": minus_di_out}


def supertrend(
    bars: Sequence[OHLCV],
    period: int = 10,
    multiplier: float = 3.0,
) -> dict[str, list[float | None]]:
    """Causal Supertrend indicator using Wilder ATR.

    Returns:
        - ``supertrend``: active trailing support (uptrend) or resistance (downtrend)
        - ``supertrend_direction``: ``1.0`` (bullish) or ``-1.0`` (bearish)
    """
    validate_period(period, "period")
    mult = validate_positive_float(multiplier, "multiplier")
    n = len(bars)
    line_out: list[float | None] = [None] * n
    dir_out: list[float | None] = [None] * n

    atr_vals = atr(bars, period=period)
    if n <= period:
        return {"supertrend": line_out, "supertrend_direction": dir_out}

    prev_upper: float | None = None
    prev_lower: float | None = None
    prev_dir: float | None = None

    for idx in range(period, n):
        atr_i = atr_vals[idx]
        if atr_i is None:
            continue
        bar = bars[idx]
        hl2 = (bar.high + bar.low) / 2.0
        basic_upper = hl2 + mult * atr_i
        basic_lower = hl2 - mult * atr_i

        if prev_upper is None or prev_lower is None or prev_dir is None:
            final_upper = basic_upper
            final_lower = basic_lower
            curr_dir = 1.0 if bar.close >= hl2 else -1.0
        else:
            prev_close = bars[idx - 1].close
            final_upper = (
                basic_upper
                if (basic_upper < prev_upper or prev_close > prev_upper)
                else prev_upper
            )
            final_lower = (
                basic_lower
                if (basic_lower > prev_lower or prev_close < prev_lower)
                else prev_lower
            )
            if prev_dir < 0.0:
                curr_dir = 1.0 if bar.close > final_upper else -1.0
            else:
                curr_dir = -1.0 if bar.close < final_lower else 1.0

        line_out[idx] = final_lower if curr_dir > 0.0 else final_upper
        dir_out[idx] = curr_dir
        prev_upper = final_upper
        prev_lower = final_lower
        prev_dir = curr_dir

    return {"supertrend": line_out, "supertrend_direction": dir_out}


def parabolic_sar(
    bars: Sequence[OHLCV],
    step: float = 0.02,
    max_step: float = 0.20,
) -> dict[str, list[float | None]]:
    """Causal Parabolic Stop and Reverse (PSAR).

    Index ``0`` is ``None`` because trend orientation is established once
    bar ``1`` closes.
    """
    af_step = validate_positive_float(step, "step")
    af_max = validate_positive_float(max_step, "max_step")
    if af_step > af_max:
        raise ValueError("step must not exceed max_step")

    n = len(bars)
    sar_out: list[float | None] = [None] * n
    dir_out: list[float | None] = [None] * n
    if n < 2:
        return {"psar": sar_out, "psar_direction": dir_out}

    uptrend = bars[1].close >= bars[0].close
    sar = bars[0].low if uptrend else bars[0].high
    ep = bars[1].high if uptrend else bars[1].low
    af = af_step

    sar_out[1] = sar
    dir_out[1] = 1.0 if uptrend else -1.0

    for idx in range(2, n):
        curr = bars[idx]
        prev1 = bars[idx - 1]
        prev2 = bars[idx - 2]

        next_sar = sar + af * (ep - sar)
        if uptrend:
            next_sar = min(next_sar, prev1.low, prev2.low)
            if curr.low < next_sar:
                uptrend = False
                next_sar = ep
                ep = curr.low
                af = af_step
            else:
                if curr.high > ep:
                    ep = curr.high
                    af = min(af + af_step, af_max)
        else:
            next_sar = max(next_sar, prev1.high, prev2.high)
            if curr.high > next_sar:
                uptrend = True
                next_sar = ep
                ep = curr.high
                af = af_step
            else:
                if curr.low < ep:
                    ep = curr.low
                    af = min(af + af_step, af_max)

        sar = next_sar
        sar_out[idx] = sar
        dir_out[idx] = 1.0 if uptrend else -1.0

    return {"psar": sar_out, "psar_direction": dir_out}
