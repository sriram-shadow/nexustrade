"""Unit tests for provider-aware LLM health checks."""

from __future__ import annotations

from typing import Any

import pytest

from nexustrade.core.config import LLMProviderConfig
from nexustrade.web.api import health


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.is_success = 200 <= status_code < 300


class _AsyncClient:
    def __init__(self, response: _Response, captured: dict[str, Any]) -> None:
        self.response = response
        self.captured = captured

    async def __aenter__(self) -> _AsyncClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def get(self, url: str, headers: dict[str, str]) -> _Response:
        self.captured["url"] = url
        self.captured["headers"] = headers
        return self.response


@pytest.mark.asyncio
async def test_openai_compatible_health_uses_custom_gateway_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    config = LLMProviderConfig(
        provider="openai",
        model="openai/qwen3.8-27b",
        base_url="http://127.0.0.1:31415/v1",
        api_key="test-gateway-key",
    )
    monkeypatch.setattr(
        health.httpx,
        "AsyncClient",
        lambda timeout: _AsyncClient(_Response(200), captured),
    )

    result = await health._probe_llm(config)

    assert result == {
        "llm": "ok",
        "provider": "openai",
        "model": "openai/qwen3.8-27b",
    }
    assert captured["url"] == "http://127.0.0.1:31415/v1/models"
    assert captured["headers"] == {"Authorization": "Bearer test-gateway-key"}


@pytest.mark.asyncio
async def test_ollama_health_uses_tags_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    config = LLMProviderConfig(
        provider="ollama",
        model="llama3:8b",
        base_url="http://localhost:11434",
    )
    monkeypatch.setattr(
        health.httpx,
        "AsyncClient",
        lambda timeout: _AsyncClient(_Response(200), captured),
    )

    result = await health._probe_llm(config)

    assert result["llm"] == "ok"
    assert captured["url"] == "http://localhost:11434/api/tags"


@pytest.mark.asyncio
async def test_provider_auth_failure_is_reported_without_response_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    config = LLMProviderConfig(
        provider="openai",
        model="openai/qwen3.8-27b",
        base_url="http://127.0.0.1:31415/v1",
        api_key="test-gateway-key",
    )
    monkeypatch.setattr(
        health.httpx,
        "AsyncClient",
        lambda timeout: _AsyncClient(_Response(401), captured),
    )

    result = await health._probe_llm(config)

    assert result["llm"] == "error"
    assert result["status_code"] == "401"
    assert result["error"] == "Provider rejected the configured credentials"
    assert "test-gateway-key" not in str(result)
