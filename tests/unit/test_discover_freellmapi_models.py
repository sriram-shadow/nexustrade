from __future__ import annotations

import json
from pathlib import Path

import httpx

from scripts.discover_freellmapi_models import (
    load_results,
    ready_models,
    run_one,
    save_results,
)


def test_ready_models_deduplicates_and_sorts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        assert request.url.params["execution_status"] == "ready"
        return httpx.Response(
            200,
            json={"data": [{"id": "z-model"}, {"id": "a-model"}, {"id": "z-model"}, {}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gateway/v1/") as client:
        assert [item["id"] for item in ready_models(client)] == ["a-model", "z-model"]


def test_text_success_records_route_and_exact_match() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["messages"][0]["content"].endswith("HELLO_OK")
        return httpx.Response(
            200,
            headers={"X-Routed-Via": "groq/test-model", "X-Fallback-Attempts": "0"},
            json={"model": "test-model", "choices": [{"message": {"content": "HELLO_OK"}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gateway/v1/") as client:
        result = run_one(client, "test-model", "text", "https://example.com/image.png")
    assert result["status"] == "responded"
    assert result["exact_match"] is True
    assert result["routed_via"] == "groq/test-model"


def test_vision_request_contains_image_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        parts = body["messages"][0]["content"]
        assert any(part.get("type") == "image_url" for part in parts)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "VISION_OK"}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gateway/v1/") as client:
        result = run_one(client, "vision-model", "vision", "https://example.com/image.png")
    assert result["status"] == "responded"
    assert result["exact_match"] is True


def test_rate_limit_is_inconclusive_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow down")

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gateway/v1/") as client:
        result = run_one(client, "limited-model", "text", "https://example.com/image.png")
    assert result["status"] == "rate_limited"
    assert result["http_status"] == 429


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    payload = load_results(path)
    payload["results"].append({"stage": "text", "model_id": "saved-model"})
    save_results(path, payload)
    assert load_results(path)["results"][0]["model_id"] == "saved-model"
