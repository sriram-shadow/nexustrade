"""Price-structure indicators: pivot points, Fibonacci retracements, and S/R."""

from __future__ import annotations

from collections.abc import Sequence

from nexustrade.core.models import OHLCV
from nexustrade.indicators._helpers import validate_period, validate_positive_float

_FIB_RATIOS: tuple[tuple[str, float], ...] = (
    ("fib_0", 0.0),
    ("fib_236", 0.236),
    ("fib_382", 0.382),
    ("fib_500", 0.5),
    ("fib_618", 0.618),
    ("fib_786", 0.786),
    ("fib_1000", 1.0),
)


def compute_pivot_levels(
    high: float,
    low: float,
    close: float,
    *,
    method: str = "classic",
) -> dict[str, float]:
    """Compute pivot support/resistance levels from a single completed reference bar."""
    if high < low:
        raise ValueError("Reference bar high must be >= low")
    rng = high - low
    pp = (high + low + close) / 3.0
    norm = method.strip().lower()

    if norm == "classic":
        return {
            "pp": pp,
            "r1": 2.0 * pp - low,
            "r2": pp + rng,
            "r3": high + 2.0 * (pp - low),
            "s1": 2.0 * pp - high,
            "s2": pp - rng,
            "s3": low - 2.0 * (high - pp),
        }
    if norm == "fibonacci":
        return {
            "pp": pp,
            "r1": pp + 0.382 * rng,
            "r2": pp + 0.618 * rng,
            "r3": pp + 1.0 * rng,
            "s1": pp - 0.382 * rng,
            "s2": pp - 0.618 * rng,
            "s3": pp - 1.0 * rng,
        }
    if norm == "camarilla":
        return {
            "pp": pp,
            "r1": close + rng * 1.1 / 12.0,
            "r2": close + rng * 1.1 / 6.0,
            "r3": close + rng * 1.1 / 4.0,
            "s1": close - rng * 1.1 / 12.0,
            "s2": close - rng * 1.1 / 6.0,
            "s3": close - rng * 1.1 / 4.0,
        }
    raise ValueError(f"Unsupported pivot method: {method!r}")


def rolling_pivot_points(
    bars: Sequence[OHLCV],
    *,
    method: str = "classic",
) -> dict[str, list[float | None]]:
    """Causal bar-by-bar pivot levels using ONLY the prior completed bar ``bars[i - 1]``.

    Index ``0`` is ``None`` to guarantee zero lookahead.
    """
    n = len(bars)
    keys = ("pivot_pp", "pivot_r1", "pivot_r2", "pivot_r3", "pivot_s1", "pivot_s2", "pivot_s3")
    out: dict[str, list[float | None]] = {k: [None] * n for k in keys}
    for idx in range(1, n):
        prev = bars[idx - 1]
        levels = compute_pivot_levels(prev.high, prev.low, prev.close, method=method)
        out["pivot_pp"][idx] = levels["pp"]
        out["pivot_r1"][idx] = levels["r1"]
        out["pivot_r2"][idx] = levels["r2"]
        out["pivot_r3"][idx] = levels["r3"]
        out["pivot_s1"][idx] = levels["s1"]
        out["pivot_s2"][idx] = levels["s2"]
        out["pivot_s3"][idx] = levels["s3"]
    return out


def fibonacci_retracement(
    swing_high: float,
    swing_low: float,
    *,
    direction: str = "up",
) -> dict[str, float]:
    """Compute Fibonacci retracement levels from explicit swing bounds.

    - ``direction="up"``: retracements down from ``swing_high`` toward ``swing_low``.
    - ``direction="down"``: retracements up from ``swing_low`` toward ``swing_high``.
    """
    if swing_high < swing_low:
        raise ValueError("swing_high must be >= swing_low")
    span = swing_high - swing_low
    norm = direction.strip().lower()
    if norm == "up":
        return {name: swing_high - ratio * span for name, ratio in _FIB_RATIOS}
    if norm == "down":
        return {name: swing_low + ratio * span for name, ratio in _FIB_RATIOS}
    raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")


def rolling_fibonacci_levels(
    bars: Sequence[OHLCV],
    *,
    lookback: int = 50,
) -> dict[str, list[float | None]]:
    """Causal rolling Fibonacci retracement levels over the trailing *lookback* bars."""
    validate_period(lookback, "lookback", minimum=2)
    n = len(bars)
    keys = [name for name, _ in _FIB_RATIOS]
    out: dict[str, list[float | None]] = {k: [None] * n for k in keys}
    if n < lookback:
        return out

    for idx in range(lookback - 1, n):
        window = bars[idx - lookback + 1 : idx + 1]
        hi_bar_idx = max(range(len(window)), key=lambda j: window[j].high)
        lo_bar_idx = min(range(len(window)), key=lambda j: window[j].low)
        direction = "up" if lo_bar_idx <= hi_bar_idx else "down"
        levels = fibonacci_retracement(
            window[hi_bar_idx].high, window[lo_bar_idx].low, direction=direction
        )
        for name, val in levels.items():
            out[name][idx] = val
    return out


def _cluster_levels(raw_levels: list[float], cluster_pct: float) -> list[float]:
    if not raw_levels:
        return []
    ordered = sorted(raw_levels)
    clusters: list[list[float]] = [[ordered[0]]]
    for lvl in ordered[1:]:
        anchor = sum(clusters[-1]) / len(clusters[-1])
        if anchor > 0.0 and abs(lvl - anchor) / anchor <= cluster_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return [sum(c) / len(c) for c in clusters]


def detect_support_resistance_levels(
    bars: Sequence[OHLCV],
    *,
    lookback: int = 50,
    pivot_window: int = 2,
    cluster_pct: float = 0.005,
) -> dict[str, list[float] | float | None]:
    """Identify clustered support/resistance levels strictly causally up to ``bars[-1]``.

    A swing extrema at index ``k`` is only considered confirmed once ``k + pivot_window``
    is present in ``bars``, eliminating any future-bar lookahead.
    """
    validate_period(lookback, "lookback", minimum=3)
    validate_period(pivot_window, "pivot_window", minimum=1)
    tol = validate_positive_float(cluster_pct, "cluster_pct")

    if not bars:
        return {
            "support_levels": [],
            "resistance_levels": [],
            "nearest_support": None,
            "nearest_resistance": None,
        }

    window = bars[-lookback:]
    m = len(window)
    swing_highs: list[float] = []
    swing_lows: list[float] = []

    if m >= 2 * pivot_window + 1:
        for k in range(pivot_window, m - pivot_window):
            slice_bars = window[k - pivot_window : k + pivot_window + 1]
            center = window[k]
            if center.high == max(b.high for b in slice_bars):
                swing_highs.append(center.high)
            if center.low == min(b.low for b in slice_bars):
                swing_lows.append(center.low)

    current_close = window[-1].close
    all_clustered = _cluster_levels(swing_highs + swing_lows, tol)
    supports = sorted([lvl for lvl in all_clustered if lvl <= current_close], reverse=True)
    resistances = sorted([lvl for lvl in all_clustered if lvl > current_close])

    return {
        "support_levels": supports,
        "resistance_levels": resistances,
        "nearest_support": supports[0] if supports else None,
        "nearest_resistance": resistances[0] if resistances else None,
    }


def support_resistance(
    bars: Sequence[OHLCV],
    *,
    lookback: int = 50,
    pivot_window: int = 2,
    cluster_pct: float = 0.005,
) -> dict[str, list[float | None]]:
    """Causal rolling nearest support and resistance levels aligned 1:1 with ``bars``."""
    validate_period(lookback, "lookback", minimum=3)
    validate_period(pivot_window, "pivot_window", minimum=1)
    tol = validate_positive_float(cluster_pct, "cluster_pct")

    n = len(bars)
    nearest_sup: list[float | None] = [None] * n
    nearest_res: list[float | None] = [None] * n
    min_bars = 2 * pivot_window + 1
    if n < min_bars:
        return {"nearest_support": nearest_sup, "nearest_resistance": nearest_res}

    confirmed_highs: list[tuple[int, float]] = []
    confirmed_lows: list[tuple[int, float]] = []

    for idx in range(min_bars - 1, n):
        # Center k becomes confirmed once bar idx = k + pivot_window closes.
        k = idx - pivot_window
        slice_bars = bars[k - pivot_window : idx + 1]
        center = bars[k]
        if center.high == max(b.high for b in slice_bars):
            confirmed_highs.append((k, center.high))
        if center.low == min(b.low for b in slice_bars):
            confirmed_lows.append((k, center.low))

        min_center = max(0, idx + 1 - lookback) + pivot_window
        raw_levels = [
            p for s_idx, p in confirmed_highs if s_idx >= min_center
        ] + [
            p for s_idx, p in confirmed_lows if s_idx >= min_center
        ]
        if not raw_levels:
            continue

        clustered = _cluster_levels(raw_levels, tol)
        curr_close = bars[idx].close
        supports = [lvl for lvl in clustered if lvl <= curr_close]
        resistances = [lvl for lvl in clustered if lvl > curr_close]
        nearest_sup[idx] = max(supports) if supports else None
        nearest_res[idx] = min(resistances) if resistances else None

    return {"nearest_support": nearest_sup, "nearest_resistance": nearest_res}
