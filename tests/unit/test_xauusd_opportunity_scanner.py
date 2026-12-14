from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from scripts.xauusd_opportunity_scanner import load_candles, scan_history


def make_history(count: int = 120) -> list[dict[str, object]]:
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    candles = []
    for index in range(count):
        close = 3000.0 + index * 0.25
        candles.append({
            "timestamp": (start + timedelta(minutes=15 * index)).isoformat(),
            "open": close - 0.10,
            "high": close + 0.35,
            "low": close - 0.30,
            "close": close,
        })
    return candles


def test_scanner_returns_no_candidates_for_flat_market() -> None:
    candles = make_history()
    for item in candles:
        item.update({"open": 3000.0, "high": 3001.0, "low": 2999.0, "close": 3000.0})

    from scripts.xauusd_opportunity_scanner import scan_history

    assert scan_history(candles) == []


def test_scanner_detects_trend_breakout_without_future_data() -> None:
    candles = make_history()
    from scripts.xauusd_opportunity_scanner import scan_history

    result = scan_history(candles)

    assert result
    assert all(item["direction"] == "BUY" for item in result)
    assert all(item["setup_type"] in {"range_breakout", "trend_pullback"} for item in result)
    assert all(item["status"] == "CANDIDATE_FOR_REVIEW" for item in result)
    assert all(item["score"] >= 60 for item in result)


def test_scanner_rejects_duplicate_or_nonchronological_timestamps(tmp_path) -> None:
    candles = make_history()
    candles[20]["timestamp"] = candles[19]["timestamp"]
    path = tmp_path / "candles.json"
    import json
    path.write_text(json.dumps(candles), encoding="utf-8")

    with pytest.raises(ValueError, match="chronological and unique"):
        load_candles(path)


def test_scanner_does_not_create_candidates_across_large_gap() -> None:
    candles = make_history()
    candles[100]["timestamp"] = (
        datetime.fromisoformat(candles[99]["timestamp"]) + timedelta(hours=2)
    ).isoformat()
    for index in range(101, len(candles)):
        candles[index]["timestamp"] = (
            datetime.fromisoformat(candles[index - 1]["timestamp"]) + timedelta(minutes=15)
        ).isoformat()
    from scripts.xauusd_opportunity_scanner import scan_history

    results = scan_history(candles)
    assert all(item["index"] < 100 or item["index"] > 100 for item in results)
    assert all(
        not (item["index"] == 100)
        for item in results
    )
