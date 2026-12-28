"""Regression tests for Phase 14 — Reliability, Security & Integrations."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from nexustrade.core.config import LLMConfig, LLMProviderConfig
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.cache import DataCache
from nexustrade.data.provider_health import ProviderHealthTracker
from nexustrade.data.router import DataRouter
from nexustrade.llm.router import LLMRouter
from nexustrade.web.app import _configured_cors_origins, app


def _make_quote(symbol: str, price: float, source: str) -> Quote:
    return Quote(
        symbol=symbol,
        bid=price - 0.1,
        ask=price + 0.1,
        last=price,
        volume=1000.0,
        timestamp=datetime.now(UTC),
        source=source,
    )


def _make_bar(symbol: str, price: float, source: str, ts: datetime) -> OHLCV:
    return OHLCV(
        timestamp=ts,
        open=price,
        high=price + 1.0,
        low=price - 1.0,
        close=price,
        volume=100.0,
        symbol=symbol,
        timeframe="1d",
        source=source,
    )


# ----------------------------------------------------------------------
# 1. CORS & API Authentication / Raw Config Protection
# ----------------------------------------------------------------------


def test_cors_origins_restricted_and_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEXUSTRADE_CORS_ORIGINS", raising=False)
    defaults = _configured_cors_origins()
    assert "*" not in defaults
    assert "http://localhost:8501" in defaults

    monkeypatch.setenv("NEXUSTRADE_CORS_ORIGINS", "https://trade.example.com, https://ops.example.com")
    assert _configured_cors_origins() == ["https://trade.example.com", "https://ops.example.com"]


def test_raw_config_fails_closed_and_api_token_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(app)

    # Without token or explicit opt-in -> /config/raw MUST return 403
    monkeypatch.delenv("NEXUSTRADE_API_TOKEN", raising=False)
    monkeypatch.delenv("NEXUSTRADE_ALLOW_RAW_CONFIG", raising=False)
    assert client.get("/config/raw").status_code == 403

    # With API token configured -> sensitive routes enforce 401
    monkeypatch.setenv("NEXUSTRADE_API_TOKEN", "s3cr3t-token-value")
    assert client.get("/config/raw").status_code == 401
    assert client.get("/config/raw", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/runtime/pause").status_code == 401
    assert client.post("/paper-trading/orders", json={}).status_code == 401
    assert client.post("/orders/manual", json={}).status_code == 401
    assert client.post("/risk/queue-plan", json={"decision_id": "x"}).status_code == 401

    # Valid Bearer or X-API-Key grants access
    assert client.get(
        "/config/raw", headers={"Authorization": "Bearer s3cr3t-token-value"}
    ).status_code == 200
    assert client.get(
        "/config/raw", headers={"X-API-Key": "s3cr3t-token-value"}
    ).status_code == 200


# ----------------------------------------------------------------------
# 2. Config Validation, Nested-List Secret Blocking & Hot-Reload Guard
# ----------------------------------------------------------------------


def test_config_update_blocks_nested_list_secrets_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nexustrade.web.api import config as cfg_api

    monkeypatch.delenv("NEXUSTRADE_API_TOKEN", raising=False)
    state = SimpleNamespace(
        config_snapshot={
            "llm": {
                "mode": "cloud",
                "fast": {"provider": "openai", "model": "gpt-4o-mini"},
                "deep": {"provider": "anthropic", "model": "claude-haiku-4-5"},
            },
            "risk": {"max_position_pct": 0.05, "max_portfolio_risk": 0.10},
        },
        record_audit=lambda *a, **kw: None,
    )
    monkeypatch.setattr(cfg_api, "get_runtime_state", lambda: state)
    monkeypatch.setattr("nexustrade.runtime.paper_loop.get_running_loop", lambda: None)
    client = TestClient(app)

    # Secret nested inside a list of dicts MUST be rejected (400)
    r_sec = client.put(
        "/config",
        json={"config": {"data": {"providers": [{"name": "p", "config": {"api_key": "leak"}}]}}},
    )
    assert r_sec.status_code == 400

    # Invalid Pydantic field leaves original snapshot intact (atomic rejection)
    r_bad = client.put("/config", json={"config": {"risk": {"max_position_pct": "not-a-float"}}})
    assert r_bad.status_code == 400
    assert state.config_snapshot["risk"]["max_position_pct"] == 0.05

    # Active runtime blocks unsafe hot-reload of live sections (409)
    monkeypatch.setattr(
        "nexustrade.runtime.paper_loop.get_running_loop",
        lambda: SimpleNamespace(is_running=False),
    )
    r_hot = client.put("/config", json={"config": {"risk": {"max_position_pct": 0.02}}})
    assert r_hot.status_code == 409


# ----------------------------------------------------------------------
# 3. Provider Error Secret Redaction & DataRouter Timeout / Fallback
# ----------------------------------------------------------------------


def test_provider_health_redacts_secrets_in_errors() -> None:
    tracker = ProviderHealthTracker(failure_threshold=2, cooldown_seconds=30.0)
    tracker.record_failure(
        "yahoo",
        "GET https://api.example.com/v1?api_key=MY_SECRET_123&token=TOK456 Authorization: Bearer BEARER999",
    )
    snap = tracker.snapshot()["yahoo"]
    assert "MY_SECRET_123" not in (snap["last_error"] or "")
    assert "TOK456" not in (snap["last_error"] or "")
    assert "BEARER999" not in (snap["last_error"] or "")
    assert "***REDACTED***" in (snap["last_error"] or "")


class _SlowProvider:
    name = "slow_primary"
    supported_markets = ["us_equity"]
    supports_quotes = True

    async def health_check(self) -> bool:
        return True

    async def get_quote(self, symbol: str) -> Quote:
        await asyncio.sleep(2.0)
        return _make_quote(symbol, 100.0, self.name)

    async def get_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCV]:
        await asyncio.sleep(2.0)
        return []


class _FastBackupProvider:
    name = "fast_backup"
    supported_markets = ["us_equity"]
    supports_quotes = True

    async def health_check(self) -> bool:
        return True

    async def get_quote(self, symbol: str) -> Quote:
        return _make_quote(symbol, 101.5, self.name)

    async def get_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCV]:
        ts = end.replace(hour=0, minute=0, second=0, microsecond=0)
        return [_make_bar(symbol, 101.5, self.name, ts)]


class _DerivBarProvider:
    name = "deriv"
    supported_markets = ["precious_metals"]
    supports_quotes = False

    async def health_check(self) -> bool:
        return True

    async def get_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCV]:
        ts = end.replace(hour=0, minute=0, second=0, microsecond=0)
        return [_make_bar(symbol, 2300.0, "deriv", ts)]


@pytest.mark.asyncio
async def test_data_router_timeout_fallback_visibility_and_deriv_no_cache() -> None:
    cache = DataCache(enabled=True, ttl_seconds={"ohlcv_1d": 3600})
    router = DataRouter(
        request_timeout_seconds=0.05,
        provider_failure_threshold=1,
        provider_cooldown_seconds=30.0,
        cache=cache,
    )
    router.register_provider(_SlowProvider())
    router.register_provider(_FastBackupProvider())
    router.register_provider(_DerivBarProvider())
    router.configure_routing(
        {
            "us_equity": ["slow_primary", "fast_backup"],
            "precious_metals": ["deriv"],
        }
    )

    quote = await router.get_quote("AAPL")
    assert quote.source == "fast_backup"
    assert len(router.fallback_events) == 1
    assert router.fallback_events[0]["primary_provider"] == "slow_primary"
    assert router.fallback_events[0]["served_by"] == "fast_backup"

    # Deriv raw bars MUST NOT be written into cache
    end = datetime.now(UTC)
    start = end - timedelta(days=2)
    bars = await router.get_ohlcv("XAUUSD=X", "1d", start, end)
    assert bars[0].source == "deriv"
    cached = await cache.get(
        "ohlcv_1d",
        "XAUUSD=X",
        timeframe="1d",
        start=start.astimezone(UTC).isoformat(),
        end=end.astimezone(UTC).isoformat(),
        provider_route="deriv",
    )
    assert cached is None


# ----------------------------------------------------------------------
# 4. LLMRouter Cooldown & Fallback Recovery
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_router_cooldown_skips_failing_primary_and_recovers() -> None:
    now_box = [100.0]
    cfg = LLMConfig(
        mode="cloud",
        fast=LLMProviderConfig(provider="primary_p", model="m1"),
        deep=LLMProviderConfig(provider="primary_p", model="m1"),
        fallbacks=[LLMProviderConfig(provider="backup_p", model="m2")],
    )
    router = LLMRouter(
        cfg,
        failure_threshold=2,
        cooldown_seconds=30.0,
        clock=lambda: now_box[0],
    )
    calls: list[str] = []

    async def _fake_raw(params: dict[str, Any], messages: list[dict[str, str]]) -> Any:
        model = str(params.get("model", ""))
        calls.append(model)
        if "m1" in model and now_box[0] < 130.0:
            raise TimeoutError("primary down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"ok from {model}"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    router._call_llm_raw = _fake_raw  # type: ignore[method-assign]

    # First 2 requests hit primary (fails -> enters cooldown) then succeed on fallback
    r1 = await router.complete_with_metadata([{"role": "user", "content": "hi"}])
    r2 = await router.complete_with_metadata([{"role": "user", "content": "hi"}])
    assert r1.used_fallback is True and r1.provider == "backup_p"
    assert r2.used_fallback is True and r2.provider == "backup_p"
    assert calls.count("m1") == 2

    # 3rd request during cooldown MUST skip primary completely!
    r3 = await router.complete_with_metadata([{"role": "user", "content": "hi"}])
    assert r3.used_fallback is True and r3.provider == "backup_p"
    assert calls.count("m1") == 2
    snap = router.health_snapshot()
    assert snap["primary_p:m1"]["status"] == "cooldown"

    # After cooldown expires, primary is probed again and recovers
    now_box[0] = 135.0
    r4 = await router.complete_with_metadata([{"role": "user", "content": "hi"}])
    assert r4.used_fallback is False and r4.provider == "primary_p"
    assert calls.count("m1") == 3
    assert router.health_snapshot()["primary_p:m1"]["status"] == "healthy"


# ----------------------------------------------------------------------
# 5. PaperTradingLoop Concurrent Start Guard
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_paper_loop_concurrent_start_creates_single_task() -> None:
    from nexustrade.runtime.paper_loop import PaperTradingLoop

    loop = object.__new__(PaperTradingLoop)
    loop._lifecycle_lock = asyncio.Lock()
    loop._stop_event = asyncio.Event()
    loop._task = None
    loop.state = SimpleNamespace(record_audit=lambda *a, **kw: None, stop=lambda: None)
    run_count = 0

    async def _fake_run() -> None:
        nonlocal run_count
        run_count += 1
        await loop._stop_event.wait()

    loop._run = _fake_run  # type: ignore[method-assign]

    await asyncio.gather(loop.start(), loop.start(), loop.start())
    await asyncio.sleep(0.01)
    assert run_count == 1
    await loop.stop()
    assert loop._task is None
