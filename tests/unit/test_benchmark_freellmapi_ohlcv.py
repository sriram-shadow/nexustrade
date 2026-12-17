from __future__ import annotations

import json
from pathlib import Path

import httpx

from scripts.benchmark_freellmapi_ohlcv import (
    build_cases,
    call_model,
    compact_case_payload,
    load,
    parse_answer,
    prompt_for,
    score,
    assess_route,
    select_models,
    dataset_fingerprint,
    prepare_resume_record,
    expected_route_for,
    ranking_eligibility,
)


def sample_candles(count: int = 100):
    rows = []
    price = 2000.0
    for i in range(count):
        price += 0.2 if i % 3 else -0.1
        rows.append({
            "timestamp": 1_800_000_000 + i * 900,
            "open": price - 0.1,
            "high": price + 0.5,
            "low": price - 0.5,
            "close": price,
            "volume": 12,
        })
    return rows


def test_load_accepts_timestamp_ohlcv_json(tmp_path: Path):
    path = tmp_path / "candles.json"
    path.write_text(json.dumps({"candles": sample_candles()}), encoding="utf-8")
    result = load(path)
    assert len(result) == 100
    assert result[0]["v"] == 12


def test_cases_have_ten_blind_inputs_and_separate_outcomes():
    cases, outcomes = build_cases([
        {"time": "2026-01-01T00:00:00+00:00", **x}
        for x in [
            {"o": 2000+i, "h": 2001+i, "l": 1999+i, "c": 2000+i, "v": 1}
            for i in range(100)
        ]
    ])
    assert len(cases) == len(outcomes) == 10
    assert "outcome" not in cases[0]
    assert len(cases[0]["candles"]) == 64
    assert outcomes[0]["future_bars"] == 16


def test_prompt_is_numeric_only_and_has_no_image_payload():
    cases, _ = build_cases([
        {"time": f"2026-01-01T00:{i:02d}:00+00:00", "o": 2000+i, "h": 2001+i,
         "l": 1999+i, "c": 2000+i, "v": 1}
        for i in range(100)
    ])
    prompt = prompt_for(cases[0])
    assert "image_url" not in prompt and "data:image" not in prompt
    assert "OHLCV" in prompt and "ohlcv" in prompt
    assert '"case_id":"Q01"' in prompt
    assert '"case_id":"Q02"' not in prompt
    assert "blind task" in prompt.lower() and "next 16" in prompt.lower()
    assert len(prompt) < 5000


def test_score_rewards_correct_decision_and_valid_risk_levels():
    truths = [{
        "case_id": "Q01", "decision_close": 2000.0, "outcome": "UP",
        "change_pct": 0.5, "future_start": "x", "future_end": "y",
        "future_bars": 16, "max_up_pct": 1, "max_down_pct": -0.2,
    }]
    pred = {"cases": [{
        "case_id": "Q01", "decision": "BUY", "confidence": 90,
        "stop_loss": 1990, "take_profit": 2020, "regime": "uptrend",
        "rationale": "Higher highs",
    }]}
    result = score(pred, truths)
    assert result["directional_correct"] == 1
    assert result["directional_trade_count"] == 1
    assert result["directional_accuracy_pct"] == 100.0
    assert result["details"][0]["risk_levels_valid"] is True
    assert "score" not in result


def test_model_call_is_one_text_only_request_and_records_route():
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        body = json.loads(request.content)
        assert body["model"] == "sample-model"
        assert body["max_tokens"] == 512
        assert isinstance(body["messages"][0]["content"], str)
        assert "image_url" not in body["messages"][0]["content"]
        return httpx.Response(
            200,
            headers={"X-Routed-Via": "groq/sample-model", "X-Fallback-Attempts": "0"},
            json={"model": "sample-model", "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140}, "choices": [{"message": {"content": '{"cases": []}'}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gateway/v1/") as client:
        result = call_model(client, "sample-model", "numeric candles only", 10, 512)
    assert len(calls) == 1
    assert result["status"] == "responded"
    assert result["routed_via"] == "groq/sample-model"
    assert result["usage"]["total_tokens"] == 140


def test_parse_answer_rejects_non_cases_json():
    try:
        parse_answer('{"items":[]}')
    except ValueError as exc:
        assert "cases" in str(exc)
    else:
        raise AssertionError("Expected invalid schema to be rejected")


def _valid_answer():
    return {
        "cases": [{
            "case_id": f"Q{i:02d}",
            "decision": "NO_TRADE",
            "confidence": 50,
            "stop_loss": None,
            "take_profit": None,
            "regime": "range",
            "rationale": "No clear edge.",
        } for i in range(1, 11)]
    }


def test_parse_answer_requires_all_ten_unique_case_ids():
    answer = _valid_answer()
    answer["cases"].pop()
    try:
        parse_answer(json.dumps(answer))
    except ValueError as exc:
        assert "exactly 10" in str(exc)
    else:
        raise AssertionError("Expected incomplete case list to be rejected")


def test_parse_answer_rejects_duplicate_case_ids():
    answer = _valid_answer()
    answer["cases"][1]["case_id"] = "Q01"
    try:
        parse_answer(json.dumps(answer))
    except ValueError as exc:
        assert "Q01-Q10 exactly once" in str(exc)
    else:
        raise AssertionError("Expected duplicate case ID to be rejected")


def test_parse_answer_accepts_complete_schema_and_json_fence():
    answer = _valid_answer()
    fence = chr(96) * 3
    parsed = parse_answer(fence + "json\n" + json.dumps(answer) + "\n" + fence)
    assert len(parsed["cases"]) == 10


def test_parse_answer_rejects_invalid_decision_and_confidence():
    answer = _valid_answer()
    answer["cases"][0]["decision"] = "HOLD"
    try:
        parse_answer(json.dumps(answer))
    except ValueError as exc:
        assert "decision" in str(exc)
    else:
        raise AssertionError("Expected invalid decision to be rejected")


def test_select_models_accepts_only_requested_ids():
    assert select_models("qwen3.8-27b,qwen3.6-27b") == [
        "qwen3.8-27b", "qwen3.6-27b"
    ]


def test_select_models_rejects_unknown_or_duplicate_ids():
    for value in ("unknown-model", "qwen3.8-27b,qwen3.8-27b"):
        try:
            select_models(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid model selection to fail: {value}")


def test_select_models_defaults_to_all_eight():
    from scripts.benchmark_freellmapi_ohlcv import MODELS
    assert select_models(None) == MODELS



def test_compact_payload_preserves_all_64_ohlcv_rows_and_indicators():
    cases, _ = build_cases([
        {"time": f"2026-01-01T00:{i:02d}:00+00:00", "o": 2000+i, "h": 2001+i,
         "l": 1999+i, "c": 2000+i, "v": 12+i}
        for i in range(100)
    ])
    payload = compact_case_payload(cases[0])
    assert len(payload["ohlcv"]) == 64
    assert all(len(row) == 5 for row in payload["ohlcv"])
    assert payload["ohlcv"][0] == [
        cases[0]["candles"][0]["o"], cases[0]["candles"][0]["h"],
        cases[0]["candles"][0]["l"], cases[0]["candles"][0]["c"],
        cases[0]["candles"][0]["v"],
    ]
    assert set(payload["indicators"]) == {
        "ema20", "ema50", "rsi14", "atr14", "plus_di14",
        "minus_di14", "dx14_proxy", "atr_pct",
    }
    assert "time" not in payload["ohlcv"][0]


def test_prompt_for_sends_only_one_case_and_keeps_full_lookback():
    cases, _ = build_cases([
        {"time": f"2026-01-01T00:{i:02d}:00+00:00", "o": 2000+i, "h": 2001+i,
         "l": 1999+i, "c": 2000+i, "v": 1}
        for i in range(100)
    ])
    prompt = prompt_for(cases[0])
    assert '"case_id":"Q01"' in prompt
    assert '"case_id":"Q02"' not in prompt
    assert '"ohlcv":[' in prompt
    assert len(prompt) < 5000


def test_parse_answer_accepts_exactly_one_requested_case():
    answer = _valid_answer()["cases"][0]
    parsed = parse_answer(json.dumps(answer), ["Q01"])
    assert parsed["cases"][0]["case_id"] == "Q01"


def test_parse_answer_rejects_wrong_single_case_id():
    answer = _valid_answer()["cases"][0]
    try:
        parse_answer(json.dumps(answer), ["Q02"])
    except ValueError as exc:
        assert "requested case" in str(exc)
    else:
        raise AssertionError("Expected wrong case ID to be rejected")


def test_no_trade_is_excluded_from_directional_accuracy():
    truths = [
        {"case_id": "Q01", "decision_close": 2000.0, "outcome": "UP", "change_pct": 0.5},
        {"case_id": "Q02", "decision_close": 2000.0, "outcome": "DOWN", "change_pct": -0.5},
        {"case_id": "Q03", "decision_close": 2000.0, "outcome": "FLAT", "change_pct": 0.02},
    ]
    predictions = {"cases": [
        {"case_id": "Q01", "decision": "BUY", "confidence": 70, "stop_loss": 1990, "take_profit": 2020},
        {"case_id": "Q02", "decision": "NO_TRADE", "confidence": 50, "stop_loss": None, "take_profit": None},
        {"case_id": "Q03", "decision": "SELL", "confidence": 60, "stop_loss": 2010, "take_profit": 1990},
    ]}
    result = score(predictions, truths)
    assert result["directional_trade_count"] == 2
    assert result["directional_correct"] == 1
    assert result["directional_wrong"] == 1
    assert result["directional_accuracy_pct"] == 50.0
    assert result["trade_participation_pct"] == 66.67
    assert result["no_trade_count"] == 1


def test_route_assessment_requires_one_known_route_and_explicit_identity():
    assert assess_route([])["status"] == "route_unknown"
    stable = [{"routed_via": "google/model"}, {"routed_via": "google/model"}]
    assert assess_route(stable)["status"] == "stable_route_unverified"
    assert assess_route(stable, "google/model")["status"] == "route_verified"
    mismatch = assess_route(stable, "nvidia/other")
    assert mismatch["status"] == "route_mismatch"
    assert mismatch["actual_route"] == "google/model"
    mixed = assess_route([{"routed_via": "google/model"}, {"routed_via": "nvidia/other"}])
    assert mixed["status"] == "mixed_route"
    assert mixed["routes_seen"] == ["google/model", "nvidia/other"]
    assert assess_route([{"routed_via": None}])["status"] == "route_unknown"


def test_build_cases_supports_larger_case_counts():
    cases, outcomes = build_cases([
        {"time": f"2026-01-01T00:{i:02d}:00+00:00", "o": 2000+i, "h": 2001+i,
         "l": 1999+i, "c": 2000+i, "v": 1}
        for i in range(100)
    ], count=25)
    assert len(cases) == len(outcomes) == 25
    assert cases[0]["case_id"] == "Q01"
    assert cases[-1]["case_id"] == "Q25"


def test_dataset_fingerprint_is_stable_and_changes_with_candles():
    rows = sample_candles(100)
    assert dataset_fingerprint(rows) == dataset_fingerprint(rows)
    changed = [dict(row) for row in rows]
    changed[0]["close"] += 0.01
    assert dataset_fingerprint(rows) != dataset_fingerprint(changed)


def test_resume_reuses_only_matching_dataset_and_case_count():
    archived = []
    existing = {"schema_version": 3, "model_id": "qwen3.8-27b", "case_count": 2,
                "dataset_fingerprint": "same-data", "case_results": [{"case_id": "Q01", "status": "parsed"}]}
    resumed = prepare_resume_record(existing, "qwen3.8-27b", 2, "same-data", archived)
    assert resumed is existing
    assert archived == []


def test_changed_case_count_archives_completed_results_instead_of_losing_them():
    archived = []
    existing = {"schema_version": 3, "model_id": "qwen3.8-27b", "case_count": 2,
                "dataset_fingerprint": "same-data", "case_results": [
                    {"case_id": "Q01", "status": "parsed", "prediction": {"decision": "NO_TRADE"}},
                    {"case_id": "Q02", "status": "parsed", "prediction": {"decision": "BUY"}}]}
    fresh = prepare_resume_record(existing, "qwen3.8-27b", 10, "same-data", archived)
    assert fresh["case_results"] == []
    assert len(archived) == 1 and len(archived[0]["case_results"]) == 2
    assert archived[0]["archive_reason"] == "dataset_or_case_count_changed"


def test_changed_dataset_archives_prior_results():
    archived = []
    existing = {"schema_version": 3, "model_id": "qwen3.8-27b", "case_count": 2,
                "dataset_fingerprint": "old-data", "case_results": [{"case_id": "Q01", "status": "parsed"}]}
    fresh = prepare_resume_record(existing, "qwen3.8-27b", 2, "new-data", archived)
    assert fresh["case_results"] == []
    assert archived[0]["archive_reason"] == "dataset_or_case_count_changed"


def test_legacy_run_without_fingerprint_is_preserved_not_resumed():
    archived = []
    existing = {"schema_version": 3, "model_id": "qwen3.8-27b", "case_results": [{"case_id": "Q01", "status": "parsed"}]}
    fresh = prepare_resume_record(existing, "qwen3.8-27b", 10, "new-data", archived)
    assert fresh["case_results"] == []
    assert archived[0]["case_results"][0]["case_id"] == "Q01"
    assert archived[0]["archive_reason"] == "legacy_run_missing_fingerprint_or_case_count"



def test_expected_routes_are_resolved_per_model(tmp_path: Path):
    route_file = tmp_path / "routes.json"
    route_file.write_text(json.dumps({
        "qwen3.8-27b": "groq/qwen/qwen3.8-27b",
        "llama-3.3-70b": "ovh/Meta-Llama-3_3-70B-Instruct",
    }), encoding="utf-8")
    from types import SimpleNamespace
    args = SimpleNamespace(expected_route=None, expected_routes=route_file)
    assert expected_route_for("qwen3.8-27b", args) == "groq/qwen/qwen3.8-27b"
    assert expected_route_for("llama-3.3-70b", args) == "ovh/Meta-Llama-3_3-70B-Instruct"
    assert expected_route_for("unknown", args) is None


def test_explicit_expected_route_overrides_per_model_file(tmp_path: Path):
    from types import SimpleNamespace
    args = SimpleNamespace(
        expected_route="provider/pinned-model",
        expected_routes=tmp_path / "does-not-exist.json",
    )
    assert expected_route_for("qwen3.8-27b", args) == "provider/pinned-model"



def test_two_case_screen_is_never_ranking_eligible():
    assert not ranking_eligibility(True, "route_verified", 2)
    assert not ranking_eligibility(True, "route_unknown", 10)
    assert not ranking_eligibility(False, "route_verified", 10)
    assert ranking_eligibility(True, "route_verified", 10)
