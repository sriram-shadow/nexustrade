from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.run_parallel_vision_benchmark import (
    build_market_context,
    extract_text,
    load_history,
    model_matches,
    parse_models,
    resolve_challenges,
    save_results,
    validate_analysis_response,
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


def test_call_model_records_actual_model_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.run_parallel_vision_benchmark import call_model

    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake-png")
    monkeypatch.setattr(
        "scripts.run_parallel_vision_benchmark.httpx.post",
        lambda *args, **kwargs: FakeResponse(
            {
                "model": "qwen/qwen3.8-27b",
                "choices": [
                    {"message": {"content": "NO_TRADE"}, "finish_reason": "stop"}
                ],
            }
        ),
    )

    result = call_model(
        model="qwen2.5-vl-72b",
        image_path=image_path,
        api_url="http://localhost/v1/chat/completions",
        api_key="test-key",
        timeout=1,
        retry_wait=1,
    )

    assert result["status"] == "model_mismatch"
    assert result["actual_model"] == "qwen/qwen3.8-27b"


def test_call_model_marks_token_limited_response_as_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.run_parallel_vision_benchmark import call_model

    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake-png")
    monkeypatch.setattr(
        "scripts.run_parallel_vision_benchmark.httpx.post",
        lambda *args, **kwargs: FakeResponse(
            {
                "model": "google/gemini-3.8-flash",
                "choices": [
                    {"message": {"content": '{"decision":'}, "finish_reason": "length"}
                ],
            }
        ),
    )

    result = call_model(
        model="gemini-3.8-flash",
        image_path=image_path,
        api_url="http://localhost/v1/chat/completions",
        api_key="test-key",
        timeout=1,
        retry_wait=1,
    )

    assert result["status"] == "truncated"
    assert result["finish_reason"] == "length"


class FakeResponse:
    def __init__(
        self, payload: dict[str, object], headers: dict[str, str] | None = None
    ) -> None:
        self.status_code = 200
        self.headers = headers or {}
        self._payload = payload

    def json(self) -> dict[str, object]:
        return self._payload



def test_parse_models_accepts_comma_separated_ids_and_removes_duplicates() -> None:
    assert parse_models("gemini-3.8-flash, qwen2.5-vl-72b,gemini-3.8-flash") == (
        "gemini-3.8-flash",
        "qwen2.5-vl-72b",
    )


def test_parse_models_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        parse_models(" ,  ")



def test_call_model_auto_accepts_and_records_routed_model_and_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.run_parallel_vision_benchmark import call_model

    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake-png")
    monkeypatch.setattr(
        "scripts.run_parallel_vision_benchmark.httpx.post",
        lambda *args, **kwargs: FakeResponse(
            {
                "model": "google/gemini-3.8-flash",
                "choices": [
                    {"message": {"content": "NO_TRADE"}, "finish_reason": "stop"}
                ],
            },
            headers={
                "x-routed-via": "google/gemini-3.8-flash",
                "x-fallback-attempts": "2",
            },
        ),
    )

    result = call_model(
        model="auto",
        image_path=image_path,
        api_url="http://localhost/v1/chat/completions",
        api_key="test-key",
        timeout=1,
        retry_wait=1,
    )

    assert result["status"] == "success"
    assert result["actual_model"] == "google/gemini-3.8-flash"
    assert result["routed_via"] == "google/gemini-3.8-flash"
    assert result["provider"] == "google"
    assert result["fallback_attempts"] == "2"



def test_build_market_context_reports_indicators_and_recent_ohlc() -> None:
    candles = make_history()[:100]
    for index, candle in enumerate(candles):
        candle["open"] = 3000.0 + index * 0.1
        candle["high"] = float(candle["open"]) + 2.0
        candle["low"] = float(candle["open"]) - 1.0
        candle["close"] = float(candle["open"]) + 1.0

    context = build_market_context(candles)

    assert "EMA20:" in context
    assert "EMA50:" in context
    assert "Simple ATR14:" in context
    assert "RSI14" in context
    assert "LAST 8 CANDLES" in context
    assert candles[-1]["timestamp"] in context


def test_validate_analysis_response_flags_zero_confidence_and_wrong_zone_side() -> None:
    response = json.dumps({
        "confidence": 0,
        "setup_confidence": 0,
        "current_price": 100.0,
        "support_zones": [{
            "low": 105.0, "high": 110.0,
            "relation_to_current_price": "ABOVE",
        }],
        "resistance_zones": [],
    })

    warnings = validate_analysis_response(response)

    assert any("confidence must be an integer" in item for item in warnings)
    assert any("setup_confidence must be an integer" in item for item in warnings)
    assert any("conflicts with support_zones" in item for item in warnings)


def test_validate_analysis_response_accepts_consistent_fenced_json() -> None:
    response = """```json
{
  "confidence": 72,
  "setup_confidence": 15,
  "current_price": 100.0,
  "support_zones": [{"low": 95.0, "high": 99.0, "relation_to_current_price": "BELOW"}],
  "resistance_zones": [{"low": 101.0, "high": 105.0, "relation_to_current_price": "ABOVE"}]
}
```"""

    assert validate_analysis_response(response) == []



def test_validate_analysis_response_uses_actual_visible_close_for_zone_checks() -> None:
    response = json.dumps({
        "confidence": 70,
        "setup_confidence": 20,
        "current_price": 105.0,
        "support_zones": [{
            "low": 102.0, "high": 104.0,
            "relation_to_current_price": "BELOW",
        }],
        "resistance_zones": [],
    })

    warnings = validate_analysis_response(response, expected_current_price=100.0)

    assert any("current_price differs" in item for item in warnings)
    assert any("numeric levels imply ABOVE" in item for item in warnings)
