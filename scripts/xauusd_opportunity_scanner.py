"""Offline, prefix-only XAUUSD opportunity scanner.

This Stage-A research tool screens OHLC candles without calling an LLM,
NexusTrade runtime, broker, order service, or paper-trading loop.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value}")
    return parsed


def load_candles(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("candles", payload.get("bars"))
    if not isinstance(payload, list) or len(payload) < 60:
        raise ValueError("History must contain at least 60 OHLC candles.")
    candles: list[dict[str, Any]] = []
    previous: datetime | None = None
    for index, raw in enumerate(payload):
        if not isinstance(raw, dict):
            raise ValueError(f"Candle {index} must be an object.")
        timestamp = parse_timestamp(str(raw["timestamp"]))
        if previous is not None and timestamp <= previous:
            raise ValueError("Candle timestamps must be chronological and unique.")
        previous = timestamp
        candle = dict(raw)
        candle["_time"] = timestamp
        for field in ("open", "high", "low", "close"):
            value = float(raw[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Candle {index} has invalid {field}.")
            candle[field] = value
        if candle["high"] < max(candle["open"], candle["close"], candle["low"]) or candle["low"] > min(candle["open"], candle["close"], candle["high"]):
            raise ValueError(f"Candle {index} has inconsistent OHLC.")
        candles.append(candle)
    return candles


def ema(values: list[float], period: int) -> float:
    if len(values) < period:
        raise ValueError(f"EMA{period} requires at least {period} values.")
    multiplier = 2.0 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = value * multiplier + result * (1.0 - multiplier)
    return result


def rsi(values: list[float], period: int = 14) -> float:
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    if len(changes) < period:
        raise ValueError(f"RSI{period} requires at least {period + 1} closes.")
    gains = [max(change, 0.0) for change in changes[-period:]]
    losses = [max(-change, 0.0) for change in changes[-period:]]
    avg_gain, avg_loss = sum(gains) / period, sum(losses) / period
    if avg_loss == 0:
        return 100.0 if avg_gain else 50.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def atr(candles: list[dict[str, Any]], period: int = 14) -> float:
    ranges = []
    for index in range(1, len(candles)):
        current, previous_close = candles[index], float(candles[index - 1]["close"])
        ranges.append(max(
            float(current["high"]) - float(current["low"]),
            abs(float(current["high"]) - previous_close),
            abs(float(current["low"]) - previous_close),
        ))
    if len(ranges) < period:
        raise ValueError(f"ATR{period} requires at least {period + 1} candles.")
    return sum(ranges[-period:]) / period


def apply_primary_setup_bonus(
    score: int, pullback: bool, breakout: bool
) -> tuple[int, str, str]:
    """Apply one setup bonus, preferring breakout when both conditions match."""
    if breakout:
        reason = (
            "both pullback and breakout conditions are present; "
            "range_breakout selected as primary setup (one setup bonus only)"
            if pullback
            else "close broke the prior 20-candle range"
        )
        return score + 25, "range_breakout", reason
    if pullback:
        return (
            score + 25,
            "trend_pullback",
            "recent pullback/retest with close back on trend side of EMA20",
        )
    raise ValueError("A primary setup requires pullback or breakout conditions.")


def score_latest_setup(candles: list[dict[str, Any]], index: int) -> dict[str, Any] | None:
    """Score the candle at index using only candles through index."""
    if index < 55:
        return None
    window = candles[: index + 1]
    current, previous = window[-1], window[-2]
    times = [
        item.get("_time") or parse_timestamp(str(item["timestamp"]))
        for item in window[-2:]
    ]
    gap_minutes = (times[1] - times[0]).total_seconds() / 60.0
    if gap_minutes > 30:
        return None

    closes = [float(item["close"]) for item in window]
    current_close, previous_close = closes[-1], closes[-2]
    ema20, ema50 = ema(closes, 20), ema(closes, 50)
    previous_ema20 = ema(closes[:-1], 20)
    rsi14, atr14 = rsi(closes), atr(window)
    atr_pct = atr14 / current_close * 100.0
    prior = window[-21:-1]
    prior_high = max(float(item["high"]) for item in prior)
    prior_low = min(float(item["low"]) for item in prior)
    recent_lows = [float(item["low"]) for item in window[-4:-1]]
    recent_highs = [float(item["high"]) for item in window[-4:-1]]
    bullish_trend = ema20 > ema50 and current_close > ema20
    bearish_trend = ema20 < ema50 and current_close < ema20
    bullish_pullback = min(recent_lows) <= ema20 * 1.0015 and current_close > ema20 and previous_close <= previous_ema20 * 1.001
    bearish_pullback = max(recent_highs) >= ema20 * 0.9985 and current_close < ema20 and previous_close >= previous_ema20 * 0.999
    bullish_breakout = current_close > prior_high and previous_close <= prior_high
    bearish_breakout = current_close < prior_low and previous_close >= prior_low

    candidates = []
    for direction, trend, pullback, breakout, momentum_ok in (
        ("BUY", bullish_trend, bullish_pullback, bullish_breakout, 42 <= rsi14 <= 72),
        ("SELL", bearish_trend, bearish_pullback, bearish_breakout, 28 <= rsi14 <= 58),
    ):
        if not trend or not momentum_ok or not (pullback or breakout):
            continue
        score = 35
        reasons = ["EMA20/EMA50 trend alignment", "price is on the trend side of EMA20"]
        # A candle can satisfy both conditions; apply only one primary setup bonus.
        score, setup_type, setup_reason = apply_primary_setup_bonus(
            score, pullback, breakout
        )
        reasons.append(setup_reason)
        if momentum_ok:
            score += 10
            reasons.append(f"RSI14={rsi14:.1f} is not at an extreme for this direction")
        if 0.025 <= atr_pct <= 0.60:
            score += 5
            reasons.append(f"ATR14 volatility is within screening band ({atr_pct:.3f}% of price)")
        else:
            reasons.append(f"ATR14 volatility outside preferred band ({atr_pct:.3f}%); score not boosted")
        candidates.append({
            "direction": direction,
            "score": min(score, 100),
            "setup_type": setup_type,
            "reasons": reasons,
        })
    if not candidates:
        return None
    chosen = max(candidates, key=lambda item: item["score"])
    return {
        "timestamp": current["timestamp"],
        "index": index,
        "symbol": "XAUUSD",
        "timeframe": "15m",
        **chosen,
        "price": round(current_close, 4),
        "ema20": round(ema20, 4),
        "ema50": round(ema50, 4),
        "rsi14": round(rsi14, 2),
        "atr14": round(atr14, 4),
        "atr_pct": round(atr_pct, 4),
        "prior_20_high": round(prior_high, 4),
        "prior_20_low": round(prior_low, 4),
        "status": "CANDIDATE_FOR_REVIEW",
        "warning": "Screening candidate only; not a prediction, trade instruction, or evidence of profitability.",
    }


def _candidate_priority(candidate: dict[str, Any]) -> tuple[int, int]:
    """Rank by score, then by the number of setup conditions independently met."""
    has_overlapping_setup_evidence = any(
        "both pullback and breakout conditions are present" in reason
        for reason in candidate.get("reasons", [])
    )
    setup_evidence_count = 2 if has_overlapping_setup_evidence else 1
    return int(candidate["score"]), setup_evidence_count


def scan_history(candles: list[dict[str, Any]], min_score: int = 60, dedupe_bars: int = 4) -> list[dict[str, Any]]:
    if not 1 <= min_score <= 100:
        raise ValueError("min_score must be between 1 and 100.")
    if dedupe_bars < 0:
        raise ValueError("dedupe_bars cannot be negative.")
    found = []
    for index in range(55, len(candles)):
        candidate = score_latest_setup(candles, index)
        if candidate and candidate["score"] >= min_score:
            found.append(candidate)

    # Keep only the strongest same-direction candidate in each short cooldown window.
    deduped: list[dict[str, Any]] = []
    for candidate in found:
        prior_match = next((
            item for item in reversed(deduped)
            if item["direction"] == candidate["direction"]
            and candidate["index"] - item["index"] <= dedupe_bars
        ), None)
        if prior_match is None:
            deduped.append(candidate)
        elif _candidate_priority(candidate) > _candidate_priority(prior_match):
            # Prefer higher score, then two independently satisfied setup conditions.
            # Exact ties retain the earlier timestamp for deterministic results.
            deduped[deduped.index(prior_match)] = candidate
    return deduped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Exported XAUUSD 15-minute OHLC JSON file.")
    parser.add_argument("--output", default="gold_opportunity_scan.json")
    parser.add_argument("--min-score", type=int, default=60)
    parser.add_argument("--dedupe-bars", type=int, default=4)
    args = parser.parse_args()
    candles = load_candles(Path(args.history))
    candidates = scan_history(candles, args.min_score, args.dedupe_bars)
    payload = {
        "symbol": "XAUUSD",
        "timeframe": "15m",
        "candles_scanned": len(candles),
        "minimum_score": args.min_score,
        "dedupe_bars": args.dedupe_bars,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "research_only": True,
        "llm_calls": 0,
        "orders_created": 0,
    }
    destination = Path(args.output)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"XAUUSD opportunity scan complete: {len(candidates)} candidates from {len(candles)} candles.")
    print(f"Output: {destination}")
    print("Research only: no AI requests, NexusTrade agents, broker, orders, or paper loop were used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
