from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODULE_PATH = Path(__file__).parents[2] / "scripts" / "evaluate_vision_predictions.py"
SPEC = importlib.util.spec_from_file_location("evaluate_vision_predictions", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_extract_prediction_accepts_markdown_fence():
    result = MODULE.extract_prediction('prefix\n```json\n{"decision":"NO_TRADE"}\n```')
    assert result["decision"] == "NO_TRADE"


def test_parse_zones_accepts_numbers_and_ranges():
    assert MODULE.parse_zones([3580, "3695-3700", "3708-3712"]) == [
        (3580.0, 3580.0),
        (3695.0, 3700.0),
        (3708.0, 3712.0),
    ]


def test_evaluate_one_measures_next_sixteen_available_bars():
    anchor = MODULE.parse_timestamp(MODULE.CHALLENGES[1])
    candles = []
    for i in range(20):
        timestamp = anchor + timedelta(minutes=15 * (i - 2))
        candles.append({
            "timestamp": timestamp.isoformat(),
            "_time": timestamp,
            "open": 100.0,
            "high": 101.0 if i <= 2 else 103.0,
            "low": 99.0 if i <= 2 else 98.0,
            "close": 100.0 + (0.1 if i > 2 else 0.0),
        })
    index = {item["_time"]: i for i, item in enumerate(candles)}
    record = {
        "chart": 1,
        "decision_timestamp": anchor.isoformat(),
        "actual_model": "test/model",
        "provider": "test",
        "status": "success",
        "response": '{"decision":"NO_TRADE","confidence":0,"support_zones":["98-99"],"resistance_zones":[102]}',
    }
    result = MODULE.evaluate_one(record, candles, index)
    assert result["future_candles"] == 16
    assert result["decision"] == "NO_TRADE"
    assert result["horizon_change_usd"] == 0.1
    assert result["max_favourable_up_usd"] == 3.0
    assert result["max_adverse_down_usd"] == 2.0
    assert result["support_zone_first_touch"] is not None
    assert result["resistance_zone_first_touch"] is not None
