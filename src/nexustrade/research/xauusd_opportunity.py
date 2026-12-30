"""Live, multi-timeframe XAUUSD opportunity screening and LLM review.

This module is research-only: it fetches OHLCV, screens the latest closed
candle on each requested timeframe, and optionally asks the configured fast
LLM for a structured second opinion. It never creates or submits orders.
"""
from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime, timedelta
from typing import Any

_TIMEFRAME_MINUTES = {"15m": 15, "1h": 60, "4h": 240}
_TIMEFRAME_DAYS = {"15m": 2, "1h": 7, "4h": 30}


def _value(bar: Any, key: str) -> Any:
    if isinstance(bar, dict):
        return bar[key]
    return getattr(bar, key)


def _normalize_bars(bars: list[Any], timeframe: str) -> list[dict[str, Any]]:
    interval = _TIMEFRAME_MINUTES[timeframe]
    normalized: list[dict[str, Any]] = []
    previous: datetime | None = None
    now = datetime.now(UTC)
    for raw in bars:
        timestamp_raw = _value(raw, "timestamp")
        timestamp = (
            timestamp_raw if isinstance(timestamp_raw, datetime)
            else datetime.fromisoformat(str(timestamp_raw).replace("Z", "+00:00"))
        )
        if timestamp.tzinfo is None:
            raise ValueError("OHLC timestamps must include a timezone.")
        timestamp = timestamp.astimezone(UTC)
        if previous is not None and timestamp <= previous:
            raise ValueError("OHLC timestamps must be chronological and unique.")
        previous = timestamp
        candle: dict[str, Any] = {"timestamp": timestamp.isoformat()}
        for field in ("open", "high", "low", "close"):
            value = float(_value(raw, field))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {field} in OHLC data.")
            candle[field] = value
        try:
            volume = _value(raw, "volume")
            candle["volume"] = (
                float(volume) if volume is not None and math.isfinite(float(volume))
                and float(volume) >= 0 else 0.0
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            candle["volume"] = 0.0
        if candle["high"] < max(candle["open"], candle["close"], candle["low"]):
            raise ValueError("Inconsistent candle high.")
        if candle["low"] > min(candle["open"], candle["close"], candle["high"]):
            raise ValueError("Inconsistent candle low.")
        # Provider timestamps represent candle-open time. Exclude the current
        # forming candle so indicators never read an unfinished bar.
        if timestamp + timedelta(minutes=interval) <= now:
            normalized.append(candle)
    if len(normalized) < 60:
        raise ValueError(
            f"{timeframe} needs at least 60 closed candles; received {len(normalized)}."
        )
    return normalized


def _ema(values: list[float], period: int) -> float:
    alpha = 2.0 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def _rsi(values: list[float], period: int = 14) -> float:
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(change, 0.0) for change in changes[-period:]]
    losses = [max(-change, 0.0) for change in changes[-period:]]
    average_gain, average_loss = sum(gains) / period, sum(losses) / period
    if average_loss == 0:
        return 100.0 if average_gain else 50.0
    return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


def _atr(candles: list[dict[str, Any]], period: int = 14) -> float:
    ranges = []
    for index in range(1, len(candles)):
        current = candles[index]
        previous_close = candles[index - 1]["close"]
        ranges.append(max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close),
        ))
    return sum(ranges[-period:]) / period


def screen_latest(
    candles: list[dict[str, Any]],
    timeframe: str,
    check_gap: bool = True,
) -> dict[str, Any]:
    closes = [item["close"] for item in candles]
    current, previous = candles[-1], candles[-2]
    interval = _TIMEFRAME_MINUTES[timeframe]
    current_time = datetime.fromisoformat(current["timestamp"])
    previous_time = datetime.fromisoformat(previous["timestamp"])
    gap_minutes = (current_time - previous_time).total_seconds() / 60.0
    if check_gap and gap_minutes > interval * 2.1:
        return {"status": "data_gap", "timeframe": timeframe,
                "detail": f"Latest candle follows a {gap_minutes:.0f}-minute gap."}

    ema20, ema50 = _ema(closes, 20), _ema(closes, 50)
    previous_ema20 = _ema(closes[:-1], 20)
    rsi14, atr14 = _rsi(closes), _atr(candles)
    atr_pct = atr14 / closes[-1] * 100.0
    prior = candles[-21:-1]
    prior_high = max(item["high"] for item in prior)
    prior_low = min(item["low"] for item in prior)
    recent_lows = [item["low"] for item in candles[-4:-1]]
    recent_highs = [item["high"] for item in candles[-4:-1]]

    setups = []
    for direction, trend, pullback, breakout, momentum_ok in (
        ("BUY", ema20 > ema50 and closes[-1] > ema20,
         min(recent_lows) <= ema20 * 1.0015 and closes[-1] > ema20
         and closes[-2] <= previous_ema20 * 1.001,
         closes[-1] > prior_high and closes[-2] <= prior_high,
         42 <= rsi14 <= 72),
        ("SELL", ema20 < ema50 and closes[-1] < ema20,
         max(recent_highs) >= ema20 * 0.9985 and closes[-1] < ema20
         and closes[-2] >= previous_ema20 * 0.999,
         closes[-1] < prior_low and closes[-2] >= prior_low,
         28 <= rsi14 <= 58),
    ):
        if not trend or not momentum_ok or not (pullback or breakout):
            continue
        setup = "range_breakout" if breakout else "trend_pullback"
        trend_gap_atr = abs(ema20 - ema50) / max(atr14, 1e-9)
        trend_score = min(20.0, trend_gap_atr * 4.0)
        momentum_center = 57.0 if direction == "BUY" else 43.0
        momentum_score = max(0.0, 10.0 - abs(rsi14 - momentum_center) * 0.25)
        setup_score = 10.0 if breakout else 8.0
        volatility_score = 5.0 if 0.025 <= atr_pct <= 0.60 else 0.0
        score = round(min(
            100.0, 30.0 + trend_score + momentum_score + setup_score + volatility_score
        ), 1)
        setups.append({
            "direction": direction, "score": score,
            "setup_type": setup,
            "score_components": {
                "trend_separation": round(trend_score, 2),
                "momentum": round(momentum_score, 2),
                "setup": setup_score,
                "volatility": volatility_score,
            },
            "reasons": [
                f"EMA20/EMA50 trend alignment; separation={trend_gap_atr:.2f} ATR",
                "Price is on the trend side of EMA20",
                "Breakout of the prior 20-candle range" if breakout
                else "Pullback/retest of EMA20",
                f"RSI14={rsi14:.1f} is within the directional screening band",
                f"ATR14={atr14:.4f} ({atr_pct:.3f}% of price)",
            ],
        })
    metrics = {
        "price": round(closes[-1], 4), "ema20": round(ema20, 4),
        "ema50": round(ema50, 4), "rsi14": round(rsi14, 2),
        "atr14": round(atr14, 4), "atr_pct": round(atr_pct, 4),
        "closed_candles": len(candles), "last_closed_candle": current["timestamp"],
    }
    if not setups:
        return {"status": "no_setup", "timeframe": timeframe, **metrics}
    candidate = max(setups, key=lambda item: float(str(item["score"])))
    return {
        "status": "candidate_for_review", "timeframe": timeframe,
        **metrics, **candidate,
        "warning": "Heuristic screening only; not a prediction or trade instruction.",
    }


def _build_review_prompt(results: list[dict[str, Any]]) -> str:
    compact = []
    for item in results:
        compact.append({
            key: item.get(key) for key in (
                "timeframe", "status", "direction", "score", "setup_type",
                "reasons", "price", "ema20", "ema50", "rsi14", "atr14",
                "atr_pct", "last_closed_candle",
            ) if key in item
        })
    return (
        "You are a cautious gold-market analyst. Review these independently "
        "screened XAUUSD timeframe results. Do not invent missing data. "
        "Return ONLY valid JSON with keys: overall_bias (BUY, SELL, HOLD), "
        "confidence (number 0..1), timeframe_alignment (string), "
        "key_risks (array of strings), invalidation (string), "
        "decision (TRADE_SETUP or NO_TRADE). Be conservative; disagreement "
        "between timeframes or absent candidates should produce HOLD/NO_TRADE. "
        "This is research only; never recommend automatic execution.\n"
        + json.dumps(compact, separators=(",", ":"))
    )


def _parse_review(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip())
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM returned invalid JSON; review was rejected.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM review must be a JSON object.")
    bias = str(parsed.get("overall_bias", "HOLD")).upper()
    if bias not in {"BUY", "SELL", "HOLD"}:
        raise ValueError("LLM returned an unsupported overall_bias.")
    decision = str(parsed.get("decision", "NO_TRADE")).upper()
    if decision not in {"TRADE_SETUP", "NO_TRADE"}:
        raise ValueError("LLM returned an unsupported decision.")
    confidence = float(parsed.get("confidence", 0.0))
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("LLM confidence must be between 0 and 1.")
    risks = parsed.get("key_risks", [])
    if not isinstance(risks, list) or not all(isinstance(x, str) for x in risks):
        raise ValueError("LLM key_risks must be an array of strings.")
    return {
        "status": "ok", "overall_bias": bias, "confidence": confidence,
        "timeframe_alignment": str(parsed.get("timeframe_alignment", "")),
        "key_risks": risks[:8],
        "invalidation": str(parsed.get("invalidation", "")),
        "decision": decision,
        "model": "configured_fast_channel",
        "warning": "LLM second opinion only; it does not authorize or place orders.",
    }


async def scan_live_gold(loop: Any, symbol: str, timeframes: list[str]) -> dict[str, Any]:
    if symbol != "XAUUSD":
        raise ValueError("Only XAUUSD is enabled in this first live-gold dashboard integration.")
    if not timeframes or any(tf not in _TIMEFRAME_MINUTES for tf in timeframes):
        raise ValueError("Supported timeframes are 15m, 1h, and 4h.")
    timeframe_results = []
    for timeframe in timeframes:
        end = datetime.now(UTC)
        start = end - timedelta(days=_TIMEFRAME_DAYS[timeframe])
        # Use the router's canonical Yahoo-style gold alias so the data router
        # selects the precious_metals route (Deriv primary, Biquote fallback).
        bars = await loop.data_provider.get_ohlcv("XAUUSD=X", timeframe, start, end)
        candles = _normalize_bars(bars, timeframe)
        result = screen_latest(candles, timeframe)
        result["chart_data"] = [
            {key: candle[key] for key in ("timestamp", "open", "high", "low", "close")}
            for candle in candles[-60:]
        ]
        timeframe_results.append(result)

    review: dict[str, Any]
    try:
        raw = await loop.llm_router.complete(
            messages=[{"role": "user", "content": _build_review_prompt(timeframe_results)}],
            channel="fast",
            allow_fallback=False,
        )
        review = _parse_review(str(raw))
    except Exception as exc:
        review = {
            "status": "unavailable",
            "error": str(exc)[:300],
            "warning": "Heuristic results remain visible; no LLM review was accepted.",
        }

    return {
        "symbol": symbol,
        "timeframes": timeframe_results,
        "llm_review": review,
        "data_mode": "live provider OHLCV; forming candles excluded",
        "research_only": True,
        "orders_created": 0,
        "automatic_execution": False,
        "manual_approval_required": True,
        "generated_at": datetime.now(UTC).isoformat(),
    }
