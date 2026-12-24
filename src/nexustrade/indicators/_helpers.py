"""Shared validation and smoothing helpers for technical indicators."""

from __future__ import annotations

import math
from collections.abc import Sequence


def validate_period(period: int, name: str = "period", *, minimum: int = 1) -> int:
    """Validate an integer lookback period."""
    if isinstance(period, bool) or not isinstance(period, int) or period < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {period!r}")
    return period


def validate_positive_float(value: float, name: str) -> float:
    """Validate a finite positive float parameter."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def is_valid_number(value: float | None) -> bool:
    """Return True when value is a finite real number."""
    return value is not None and not isinstance(value, bool) and math.isfinite(value)


def wilder_smooth(values: Sequence[float | None], period: int) -> list[float | None]:
    """Compute Wilder's moving average (RMA/SMMA) preserving leading warm-up Nones.

    Seeds with the arithmetic mean of the first contiguous run of ``period``
    valid values, then updates with ``(prev * (period - 1) + x_i) / period``.
    """
    validate_period(period, "period")
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period:
        return out

    run_start: int | None = None
    run_sum = 0.0
    run_len = 0
    seed_idx: int | None = None

    for idx, val in enumerate(values):
        if is_valid_number(val):
            assert val is not None
            if run_start is None:
                run_start = idx
                run_sum = 0.0
                run_len = 0
            run_sum += float(val)
            run_len += 1
            if run_len == period:
                seed_idx = idx
                out[idx] = run_sum / period
                break
        else:
            run_start = None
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
        prev = (prev * (period - 1) + float(val)) / period
        out[idx] = prev
    return out
