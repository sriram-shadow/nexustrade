"""Deterministic market trend classification built on Phase 3 indicators."""

from __future__ import annotations

import math
from collections.abc import Sequence

from nexustrade.core.models import OHLCV
from nexustrade.indicators import IndicatorEngine, IndicatorSpec
from nexustrade.scanner.models import MarketTrend, TrendClassification

TREND_SPECS: tuple[IndicatorSpec, ...] = (
    IndicatorSpec("ema", {"period": 9}),
    IndicatorSpec("ema", {"period": 21}),
    IndicatorSpec("ema", {"period": 50}),
    IndicatorSpec("adx", {"period": 14}),
    IndicatorSpec("atr", {"period": 14}),
)


def _finite(val: float | None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def classify_market_trend(
    bars: Sequence[OHLCV],
    *,
    market: str = "us_equity",
    indicator_engine: IndicatorEngine | None = None,
    adx_trend_threshold: float = 20.0,
) -> TrendClassification:
    """Classify a closed OHLCV series into bullish, bearish, or sideways.

    Uses Phase 3 EMA (9/21/50), ADX (14), and ATR (14) computed exclusively
    from supplied closed bars. Never fabricates prices or lookahead values.
    """
    if not bars:
        raise ValueError("classify_market_trend requires at least one closed bar")

    engine = indicator_engine or IndicatorEngine()
    result = engine.compute(bars, TREND_SPECS)

    last_bar = bars[-1]
    close = float(last_bar.close)
    ema9 = _finite(result.latest("ema_9"))
    ema21 = _finite(result.latest("ema_21"))
    ema50 = _finite(result.latest("ema_50"))
    adx_val = _finite(result.latest("adx"))
    atr_val = _finite(result.latest("atr"))
    atr_pct = (atr_val / close * 100.0) if (atr_val is not None and close > 0.0) else None
    slope_pct: float | None = None
    if ema21 is not None and ema21 > 0.0:
        slope_pct = (close - ema21) / ema21 * 100.0

    reasons: list[str] = []
    if ema9 is None or ema21 is None:
        reasons.append("Insufficient warm-up bars for EMA(9)/EMA(21); classifying sideways")
        return TrendClassification(
            symbol=last_bar.symbol,
            market=market,
            timeframe=last_bar.timeframe,
            trend=MarketTrend.SIDEWAYS,
            close=close,
            ema_fast=ema9,
            ema_slow=ema21,
            ema_trend=ema50,
            adx=adx_val,
            atr=atr_val,
            atr_pct=round(atr_pct, 4) if atr_pct is not None else None,
            slope_pct=round(slope_pct, 4) if slope_pct is not None else None,
            as_of=last_bar.timestamp,
            reasons=tuple(reasons),
        )

    ema_bull = close > ema9 and ema9 > ema21 and (ema50 is None or ema21 >= ema50 or close > ema50)
    ema_bear = close < ema9 and ema9 < ema21 and (ema50 is None or ema21 <= ema50 or close < ema50)

    if adx_val is not None and adx_val < adx_trend_threshold:
        reasons.append(
            f"ADX(14)={adx_val:.1f} < {adx_trend_threshold:.1f} indicates range-bound/sideways "
            "structure"
        )
        trend = MarketTrend.SIDEWAYS
    elif ema_bull:
        reasons.append(f"Price ({close:.4f}) > EMA(9) ({ema9:.4f}) > EMA(21) ({ema21:.4f})")
        if ema50 is not None:
            reasons.append(f"EMA(50) anchor={ema50:.4f}")
        if adx_val is not None:
            reasons.append(f"ADX(14)={adx_val:.1f} confirms directional strength")
        trend = MarketTrend.BULLISH
    elif ema_bear:
        reasons.append(f"Price ({close:.4f}) < EMA(9) ({ema9:.4f}) < EMA(21) ({ema21:.4f})")
        if ema50 is not None:
            reasons.append(f"EMA(50) anchor={ema50:.4f}")
        if adx_val is not None:
            reasons.append(f"ADX(14)={adx_val:.1f} confirms directional strength")
        trend = MarketTrend.BEARISH
    else:
        reasons.append(
            f"Mixed moving averages: close={close:.4f}, EMA(9)={ema9:.4f}, EMA(21)={ema21:.4f}"
        )
        trend = MarketTrend.SIDEWAYS

    return TrendClassification(
        symbol=last_bar.symbol,
        market=market,
        timeframe=last_bar.timeframe,
        trend=trend,
        close=close,
        ema_fast=round(ema9, 6),
        ema_slow=round(ema21, 6),
        ema_trend=round(ema50, 6) if ema50 is not None else None,
        adx=round(adx_val, 4) if adx_val is not None else None,
        atr=round(atr_val, 6) if atr_val is not None else None,
        atr_pct=round(atr_pct, 4) if atr_pct is not None else None,
        slope_pct=round(slope_pct, 4) if slope_pct is not None else None,
        as_of=last_bar.timestamp,
        reasons=tuple(reasons),
    )
