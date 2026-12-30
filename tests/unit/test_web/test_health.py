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


# ---------------------------------------------------------------------------
# Optional Redis health check regression tests
# ---------------------------------------------------------------------------


class _FakeRedisClient:
    def __init__(
        self,
        *,
        ping_exc: Exception | None = None,
        sleep_seconds: float = 0.0,
        close_sleep_seconds: float = 0.0,
    ) -> None:
        self._ping_exc = ping_exc
        self._sleep_seconds = sleep_seconds
        self._close_sleep_seconds = close_sleep_seconds
        self.closed = False

    async def ping(self) -> bool:
        if self._sleep_seconds > 0:
            import asyncio

            await asyncio.sleep(self._sleep_seconds)
        if self._ping_exc is not None:
            raise self._ping_exc
        return True

    async def aclose(self) -> None:
        if self._close_sleep_seconds > 0:
            import asyncio

            await asyncio.sleep(self._close_sleep_seconds)
        self.closed = True


@pytest.mark.asyncio
async def test_health_redis_disabled_when_env_unset_skips_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import redis.asyncio as aioredis

    monkeypatch.delenv("REDIS_URL", raising=False)
    connect_called = False

    def _fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal connect_called
        connect_called = True
        raise AssertionError("Redis connection must not be attempted when REDIS_URL is unset")

    async def _llm_ok(_cfg: Any) -> dict[str, str]:
        return {"llm": "ok", "provider": "openai", "model": "test"}

    monkeypatch.setattr(aioredis, "from_url", _fail_if_called)
    monkeypatch.setattr(health, "_probe_llm", _llm_ok)
    monkeypatch.setattr(
        health,
        "_configured_fast_model",
        lambda: LLMProviderConfig(provider="openai", model="test"),
    )

    body = await health.health_check()
    redis_body = await health.health_redis()

    assert connect_called is False
    assert body == {"status": "ok", "services": {"redis": "disabled", "llm": "ok"}}
    assert redis_body["redis"] == "disabled"


@pytest.mark.asyncio
async def test_health_redis_configured_and_reachable_reports_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import redis.asyncio as aioredis

    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    captured: dict[str, Any] = {}
    fake = _FakeRedisClient()

    def _from_url(url: str, **kwargs: Any) -> _FakeRedisClient:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return fake

    async def _llm_ok(_cfg: Any) -> dict[str, str]:
        return {"llm": "ok", "provider": "openai", "model": "test"}

    monkeypatch.setattr(aioredis, "from_url", _from_url)
    monkeypatch.setattr(health, "_probe_llm", _llm_ok)
    monkeypatch.setattr(
        health,
        "_configured_fast_model",
        lambda: LLMProviderConfig(provider="openai", model="test"),
    )

    body = await health.health_check()
    redis_body = await health.health_redis()

    assert body == {"status": "ok", "services": {"redis": "ok", "llm": "ok"}}
    assert redis_body == {"redis": "ok"}
    assert captured["url"] == "redis://127.0.0.1:6379/0"
    assert captured["kwargs"]["socket_connect_timeout"] == health._REDIS_HEALTH_TIMEOUT_SECONDS
    assert captured["kwargs"]["socket_timeout"] == health._REDIS_HEALTH_TIMEOUT_SECONDS
    assert fake.closed is True


@pytest.mark.asyncio
async def test_health_redis_configured_and_unreachable_reports_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import redis.asyncio as aioredis

    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6399/0")
    fake = _FakeRedisClient(ping_exc=ConnectionError("Connection refused"))

    def _from_url(url: str, **kwargs: Any) -> _FakeRedisClient:
        return fake

    async def _llm_ok(_cfg: Any) -> dict[str, str]:
        return {"llm": "ok", "provider": "openai", "model": "test"}

    monkeypatch.setattr(aioredis, "from_url", _from_url)
    monkeypatch.setattr(health, "_probe_llm", _llm_ok)
    monkeypatch.setattr(
        health,
        "_configured_fast_model",
        lambda: LLMProviderConfig(provider="openai", model="test"),
    )

    body = await health.health_check()
    redis_body = await health.health_redis()

    assert body == {"status": "degraded", "services": {"redis": "unavailable", "llm": "ok"}}
    assert redis_body["redis"] == "unavailable"
    assert "Connection refused" in redis_body["error"]
    assert fake.closed is True


@pytest.mark.asyncio
async def test_health_redis_probe_uses_short_timeout_and_does_not_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import redis.asyncio as aioredis

    fake = _FakeRedisClient(sleep_seconds=5.0)
    monkeypatch.setattr(aioredis, "from_url", lambda url, **kwargs: fake)

    t0 = time.perf_counter()
    res = await health._probe_redis("redis://127.0.0.1:6399/0", timeout_seconds=0.1)
    elapsed = time.perf_counter() - t0

    assert res["redis"] == "unavailable"
    assert "timed out" in res["error"].lower()
    assert elapsed < 1.0
    assert fake.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_value", ["", "   "])
async def test_health_redis_disabled_when_env_empty_or_whitespace(
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
) -> None:
    import redis.asyncio as aioredis

    monkeypatch.setenv("REDIS_URL", raw_value)
    connect_called = False

    def _fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal connect_called
        connect_called = True
        raise AssertionError("Redis connection must not be attempted when REDIS_URL is blank")

    async def _llm_ok(_cfg: Any) -> dict[str, str]:
        return {"llm": "ok", "provider": "openai", "model": "test"}

    monkeypatch.setattr(aioredis, "from_url", _fail_if_called)
    monkeypatch.setattr(health, "_probe_llm", _llm_ok)
    monkeypatch.setattr(
        health,
        "_configured_fast_model",
        lambda: LLMProviderConfig(provider="openai", model="test"),
    )

    body = await health.health_check()
    redis_body = await health.health_redis()

    assert connect_called is False
    assert body == {"status": "ok", "services": {"redis": "disabled", "llm": "ok"}}
    assert redis_body["redis"] == "disabled"


@pytest.mark.asyncio
async def test_health_redis_invalid_url_reports_unavailable_and_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REDIS_URL", "not-a-valid-redis-url")

    async def _llm_ok(_cfg: Any) -> dict[str, str]:
        return {"llm": "ok", "provider": "openai", "model": "test"}

    monkeypatch.setattr(health, "_probe_llm", _llm_ok)
    monkeypatch.setattr(
        health,
        "_configured_fast_model",
        lambda: LLMProviderConfig(provider="openai", model="test"),
    )

    body = await health.health_check()
    redis_body = await health.health_redis()

    assert body == {"status": "degraded", "services": {"redis": "unavailable", "llm": "ok"}}
    assert redis_body["redis"] == "unavailable"
    assert redis_body.get("error")


@pytest.mark.asyncio
async def test_health_redis_cleanup_timeout_does_not_hang_or_mask_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import redis.asyncio as aioredis

    fake = _FakeRedisClient(close_sleep_seconds=5.0)
    monkeypatch.setattr(aioredis, "from_url", lambda url, **kwargs: fake)

    t0 = time.perf_counter()
    res = await health._probe_redis("redis://127.0.0.1:6379/0", timeout_seconds=0.1)
    elapsed = time.perf_counter() - t0

    assert res == {"redis": "ok"}
    assert elapsed < 1.0
    assert fake.closed is False
