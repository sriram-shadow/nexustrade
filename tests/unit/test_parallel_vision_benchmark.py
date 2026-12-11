from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.run_parallel_vision_benchmark import (
    extract_text,
    load_history,
    model_matches,
    resolve_challenges,
    save_results,
)


def make_history() -> list[dict[str, object]]:
    start = datetime(2026, 11, 18, tzinfo=timezone.utc)
    end = datetime(2026, 12, 10, tzinfo=timezone.utc)
    candles: list[dict[str, object]] = []
    timestamp = start
    while timestamp <= end:
        candles.append(
            {
                "timestamp": timestamp.isoformat(),
                "open": 3000.0,
                "high": 3002.0,
                "low": 2998.0,
                "close": 3001.0,
            }
        )
        timestamp += timedelta(minutes=15)
    return candles


def test_resolve_challenges_uses_exact_anchor_timestamps() -> None:
    candles = make_history()

    resolved = resolve_challenges(candles)

    assert list(resolved) == [1, 3, 5, 8, 10]
    for chart_number, index in resolved.items():
        assert candles[index]["timestamp"] == {
            1: "2026-11-19T17:15:00+00:00",
            3: "2026-11-24T16:30:00+00:00",
            5: "2026-11-30T00:00:00+00:00",
            8: "2026-12-04T07:30:00+00:00",
            10: "2026-12-09T07:00:00+00:00",
        }[chart_number]
        assert index >= 99


def test_load_history_rejects_duplicate_timestamps(tmp_path: Path) -> None:
    candles = make_history()[:100]
    candles[99]["timestamp"] = candles[98]["timestamp"]
    history_path = tmp_path / "history.json"
    history_path.write_text(json.dumps(candles), encoding="utf-8")

    with pytest.raises(ValueError, match="chronological and unique"):
        load_history(history_path)


def test_load_history_rejects_inconsistent_ohlc(tmp_path: Path) -> None:
    candles = make_history()[:100]
    candles[50]["high"] = 2999.0
    history_path = tmp_path / "history.json"
    history_path.write_text(json.dumps(candles), encoding="utf-8")

    with pytest.raises(ValueError, match="inconsistent OHLC"):
        load_history(history_path)


def test_model_matches_accepts_provider_prefix_only_for_same_model() -> None:
    assert model_matches("gemini-3.8-flash", "google/gemini-3.8-flash")
    assert model_matches("qwen2.5-vl-72b", "Qwen/Qwen2.5-VL-72B")
    assert not model_matches("qwen2.5-vl-72b", "qwen/qwen3.8-27b")


def test_extract_text_supports_text_blocks() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "text", "text": "analysis "},
                        {"type": "text", "text": "result"},
                    ]
                }
            }
        ]
    }

    assert extract_text(payload) == "analysis \nresult"


def test_save_results_writes_json_atomically(tmp_path: Path) -> None:
    destination = tmp_path / "model" / "predictions.json"
    records = [{"chart": 1, "status": "success", "response": "NO_TRADE"}]

    save_results(destination, records)

    assert json.loads(destination.read_text(encoding="utf-8")) == records
    assert list(destination.parent.iterdir()) == [destination]
