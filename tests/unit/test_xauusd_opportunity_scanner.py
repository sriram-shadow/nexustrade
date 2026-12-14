from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

import scripts.xauusd_opportunity_scanner as scanner

from scripts.xauusd_opportunity_scanner import (
    apply_primary_setup_bonus,
    load_candles,
    scan_history,
)


def make_history(count: int = 120) -> list[dict[str, object]]:
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    candles = []
    close = 3000.0
    increments = (0.2, 0.2, -0.1, -0.1)
    for index in range(count):
        if index:
            close += increments[(index - 1) % len(increments)]
        candles.append({
            "timestamp": (start + timedelta(minutes=15 * index)).isoformat(),
            "open": close - 0.10,
            "high": close + 0.02,
            "low": close - 0.30,
            "close": close,
        })
    return candles


def test_overlapping_setup_conditions_receive_only_one_bonus() -> None:
    score, setup_type, reason = apply_primary_setup_bonus(
        35, pullback=True, breakout=True
    )

    assert score == 60
    assert setup_type == "range_breakout"
    assert "one setup bonus only" in reason


def test_pullback_only_candidate_gets_pullback_classification() -> None:
    score, setup_type, reason = apply_primary_setup_bonus(
        35, pullback=True, breakout=False
    )

    assert score == 60
    assert setup_type == "trend_pullback"
    assert "pullback/retest" in reason


def test_breakout_only_candidate_gets_breakout_classification() -> None:
    score, setup_type, reason = apply_primary_setup_bonus(
        35, pullback=False, breakout=True
    )

    assert score == 60
    assert setup_type == "range_breakout"
    assert "broke the prior 20-candle range" in reason




def test_dedupe_prefers_more_setup_evidence_when_scores_tie(monkeypatch) -> None:
    candles = make_history(70)

    def fake_score(_candles, index):
        if index == 55:
            return {
                "index": index,
                "direction": "BUY",
                "score": 75,
                "setup_type": "trend_pullback",
                "reasons": ["recent pullback/retest"],
            }
        if index == 57:
            return {
                "index": index,
                "direction": "BUY",
                "score": 75,
                "setup_type": "range_breakout",
                "reasons": [
                    "both pullback and breakout conditions are present; "
                    "range_breakout selected as primary setup (one setup bonus only)"
                ],
            }
        return None

    monkeypatch.setattr(scanner, "score_latest_setup", fake_score)

    result = scan_history(candles, dedupe_bars=4)

    assert len(result) == 1
    assert result[0]["index"] == 57


def test_dedupe_keeps_earlier_candidate_when_priority_is_equal(monkeypatch) -> None:
    candles = make_history(70)

    def fake_score(_candles, index):
        if index in {55, 57}:
            return {
                "index": index,
                "direction": "BUY",
                "score": 75,
                "setup_type": "trend_pullback",
                "reasons": ["recent pullback/retest"],
            }
        return None

    monkeypatch.setattr(scanner, "score_latest_setup", fake_score)

    result = scan_history(candles, dedupe_bars=4)

    assert len(result) == 1
    assert result[0]["index"] == 55


def test_scanner_returns_no_candidates_for_flat_market() -> None:
    candles = make_history()
    for item in candles:
        item.update({"open": 3000.0, "high": 3001.0, "low": 2999.0, "close": 3000.0})

    assert scan_history(candles) == []


def test_scanner_detects_trend_breakout_without_future_data() -> None:
    candles = make_history()
    result = scan_history(candles)

    assert result
    assert all(item["direction"] == "BUY" for item in result)
    assert all(item["setup_type"] in {"range_breakout", "trend_pullback"} for item in result)
    assert all(item["status"] == "CANDIDATE_FOR_REVIEW" for item in result)
    assert all(item["score"] >= 60 for item in result)
    # The primary setup receives one bonus only; score cannot exceed 75.
    assert all(item["score"] <= 75 for item in result)
    for item in result:
        if any("both pullback and breakout" in reason for reason in item["reasons"]):
            assert item["setup_type"] == "range_breakout"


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

    results = scan_history(candles)
    assert all(item["index"] != 100 for item in results)
