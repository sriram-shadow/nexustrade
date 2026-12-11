"""Evaluate saved XAUUSD vision predictions against the next 16 historical candles.

This is a read-only research script. It never calls an LLM, broker, agent, or trading loop.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

CHALLENGES = {
    1: "2026-11-19T17:15:00+00:00",
    3: "2026-11-24T16:30:00+00:00",
    5: "2026-11-30T00:00:00+00:00",
    8: "2026-12-04T07:30:00+00:00",
    10: "2026-12-09T07:00:00+00:00",
}
FUTURE_CANDLES = 16


def parse_timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError(f"Timestamp has no timezone: {value}")
    return result


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_candles(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    if isinstance(payload, dict):
        payload = payload.get("candles", payload.get("bars"))
    if not isinstance(payload, list):
        raise ValueError("History JSON must contain a list of candles.")
    candles = []
    previous = None
    for row_number, raw in enumerate(payload, start=1):
        item = dict(raw)
        timestamp = parse_timestamp(str(item["timestamp"]))
        if previous is not None and timestamp <= previous:
            raise ValueError(f"History is not strictly chronological at row {row_number}.")
        previous = timestamp
        for key in ("open", "high", "low", "close"):
            item[key] = float(item[key])
            if not math.isfinite(item[key]):
                raise ValueError(f"Invalid {key} at row {row_number}.")
        if item["high"] < max(item["open"], item["close"], item["low"]):
            raise ValueError(f"Inconsistent OHLC at row {row_number}.")
        if item["low"] > min(item["open"], item["close"], item["high"]):
            raise ValueError(f"Inconsistent OHLC at row {row_number}.")
        item["_time"] = timestamp
        candles.append(item)
    return candles


def extract_prediction(response: str) -> dict[str, Any]:
    text = response.strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model response.")
    decoder = json.JSONDecoder()
    value, _ = decoder.raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("Model response JSON is not an object.")
    return value


def parse_zones(value: Any) -> list[tuple[float, float]]:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    zones: list[tuple[float, float]] = []
    for entry in value:
        if isinstance(entry, (int, float)):
            low = high = float(entry)
        elif isinstance(entry, str):
            # Gold price zones are positive; do not treat the range separator
            # in "3695-3700" as a negative sign.
            numbers = re.findall(r"\d+(?:\.\d+)?", entry.replace(",", ""))
            if not numbers:
                continue
            parsed = [float(number) for number in numbers[:2]]
            low = min(parsed)
            high = max(parsed)
        else:
            continue
        if math.isfinite(low) and math.isfinite(high):
            zones.append((low, high))
    return zones


def first_zone_touch(
    future: list[dict[str, Any]], zones: list[tuple[float, float]]
) -> str | None:
    for candle in future:
        for low, high in zones:
            if candle["low"] <= high and candle["high"] >= low:
                return candle["timestamp"]
    return None


def evaluate_one(
    record: dict[str, Any], candles: list[dict[str, Any]], index_by_time: dict[datetime, int]
) -> dict[str, Any]:
    chart = int(record["chart"])
    if chart not in CHALLENGES:
        raise ValueError(f"Unexpected chart number: {chart}")
    anchor = parse_timestamp(CHALLENGES[chart])
    if anchor not in index_by_time:
        raise ValueError(f"Chart {chart} anchor missing from history.")
    index = index_by_time[anchor]
    if record.get("decision_timestamp") and parse_timestamp(record["decision_timestamp"]) != anchor:
        raise ValueError(f"Chart {chart} prediction timestamp does not match configured anchor.")
    future = candles[index + 1 : index + 1 + FUTURE_CANDLES]
    if len(future) != FUTURE_CANDLES:
        raise ValueError(
            f"Chart {chart} has only {len(future)} future candles; {FUTURE_CANDLES} required."
        )

    prediction = extract_prediction(str(record.get("response") or ""))
    start_close = candles[index]["close"]
    final_close = future[-1]["close"]
    max_high = max(item["high"] for item in future)
    min_low = min(item["low"] for item in future)
    support = parse_zones(prediction.get("support_zones"))
    resistance = parse_zones(prediction.get("resistance_zones"))

    return {
        "chart": chart,
        "decision_timestamp": anchor.isoformat(),
        "actual_model": record.get("actual_model"),
        "provider": record.get("provider"),
        "decision": str(prediction.get("decision", "UNKNOWN")).upper(),
        "confidence": prediction.get("confidence"),
        "market_condition": prediction.get("market_condition"),
        "decision_close": round(start_close, 4),
        "future_candles": len(future),
        "future_start": future[0]["timestamp"],
        "future_end": future[-1]["timestamp"],
        "horizon_close": round(final_close, 4),
        "horizon_change_usd": round(final_close - start_close, 4),
        "horizon_change_pct": round((final_close / start_close - 1) * 100, 4),
        "max_favourable_up_usd": round(max_high - start_close, 4),
        "max_adverse_down_usd": round(start_close - min_low, 4),
        "future_high": round(max_high, 4),
        "future_low": round(min_low, 4),
        "support_zone_first_touch": first_zone_touch(future, support),
        "resistance_zone_first_touch": first_zone_touch(future, resistance),
        "support_zones": [[round(a, 4), round(b, 4)] for a, b in support],
        "resistance_zones": [[round(a, 4), round(b, 4)] for a, b in resistance],
        "reasoning": prediction.get("reasoning"),
        "invalidation": prediction.get("invalidation"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Original cleaned XAUUSD 15m OHLC JSON.")
    parser.add_argument("predictions", help="Saved predictions.json from the blind run.")
    parser.add_argument(
        "--output",
        default="vision_auto_test/outcome_evaluation.json",
        help="Output JSON path (default: vision_auto_test/outcome_evaluation.json).",
    )
    args = parser.parse_args()

    candles = load_candles(Path(args.history))
    index_by_time = {item["_time"]: i for i, item in enumerate(candles)}
    records = load_json(Path(args.predictions))
    if not isinstance(records, list):
        raise ValueError("Predictions file must contain a JSON list.")
    successful = [item for item in records if item.get("status") == "success"]
    if len(successful) != 5:
        raise ValueError(f"Expected exactly five successful predictions; found {len(successful)}.")

    results = [evaluate_one(item, candles, index_by_time) for item in successful]
    results.sort(key=lambda item: item["chart"])
    decisions = {}
    for item in results:
        decisions[item["decision"]] = decisions.get(item["decision"], 0) + 1
    summary = {
        "method": "next 16 available 15-minute candles after each fixed decision timestamp",
        "future_candles_per_chart": FUTURE_CANDLES,
        "predictions_evaluated": len(results),
        "decision_counts": decisions,
        "charts": results,
        "limitations": [
            "This is descriptive outcome analysis, not a simulated executable strategy.",
            "MFE/MAE use future high/low extremes and do not model intrabar order.",
            "Zone touches mean candle range intersected a predicted zone; they do not prove a trade entry.",
            "Only five selected charts are evaluated; results are exploratory, not statistically significant.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("XAUUSD VISION OUTCOME EVALUATION")
    print(f"Predictions evaluated: {len(results)}")
    print(f"Future window: {FUTURE_CANDLES} available 15m candles per chart")
    print("Chart | Decision | Confidence | Horizon % | Max up $ | Max down $ | Support hit | Resistance hit")
    for item in results:
        print(
            f"{item['chart']:>5} | {item['decision']:<8} | {str(item['confidence']):>10} | "
            f"{item['horizon_change_pct']:>9.3f} | {item['max_favourable_up_usd']:>8.2f} | "
            f"{item['max_adverse_down_usd']:>10.2f} | "
            f"{str(bool(item['support_zone_first_touch'])):<12} | "
            f"{bool(item['resistance_zone_first_touch'])}"
        )
    print(f"Detailed report: {output}")
    print("Research only: no trades, agents, broker, or paper loop were invoked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
