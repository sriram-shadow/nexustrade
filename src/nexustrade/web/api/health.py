"""Health check endpoints."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from fastapi import APIRouter

from nexustrade.core.config import LLMProviderConfig, load_config

router = APIRouter()
logger = logging.getLogger(__name__)

# OpenAI-compatible providers expose a standard /models endpoint. A custom
# base_url takes precedence, which supports local gateways such as FreeLLMAPI.
_OPENAI_COMPATIBLE_URLS = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "deepseek": "https://api.deepseek.com/v1",
}


def _configured_fast_model() -> LLMProviderConfig:
    """Load the configured fast-channel model using the normal config rules."""
    config_path = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
    return load_config(config_path).llm.fast


async def _probe_llm(config: LLMProviderConfig) -> dict[str, str]:
    """Probe the configured provider without generating a billable completion."""
    provider = config.provider.lower()
    headers: dict[str, str] = {}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    if provider == "ollama":
        base_url = (config.base_url or "http://localhost:11434").rstrip("/")
        url = f"{base_url}/api/tags"
    elif provider in _OPENAI_COMPATIBLE_URLS:
        base_url = (config.base_url or _OPENAI_COMPATIBLE_URLS[provider]).rstrip("/")
        url = f"{base_url}/models"
    elif provider == "anthropic":
        url = f"{(config.base_url or 'https://api.anthropic.com').rstrip('/')}/v1/models"
        headers.pop("Authorization", None)
        if config.api_key:
            headers["x-api-key"] = config.api_key
        headers["anthropic-version"] = "2023-06-01"
    else:
        return {
            "llm": "unsupported",
            "provider": provider,
            "model": config.model,
            "error": "No non-billable health probe is configured for this provider",
        }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url, headers=headers)
        if response.is_success:
            return {"llm": "ok", "provider": provider, "model": config.model}
        result = {
            "llm": "error",
            "provider": provider,
            "model": config.model,
            "status_code": str(response.status_code),
        }
        if response.status_code == 401:
            result["error"] = "Provider rejected the configured credentials"
        elif response.status_code == 403:
            result["error"] = "Provider denied access to the models endpoint"
        return result
    except httpx.TimeoutException:
        return {
            "llm": "unavailable",
            "provider": provider,
            "model": config.model,
            "error": "Provider health check timed out",
        }
    except httpx.HTTPError as exc:
        logger.warning("LLM health probe failed for provider %s: %s", provider, exc)
        return {
            "llm": "unavailable",
            "provider": provider,
            "model": config.model,
            "error": "Could not connect to configured provider",
        }


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Return overall service health status."""
    services: dict[str, Any] = {}

    # Check Redis
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url("redis://localhost:6379")
        await r.ping()  # type: ignore[misc]
        services["redis"] = "ok"
        await r.aclose()
    except Exception:
        services["redis"] = "unavailable"

    try:
        services["llm"] = (await _probe_llm(_configured_fast_model()))["llm"]
    except Exception as exc:
        logger.warning("Unable to load configured LLM health settings: %s", exc)
        services["llm"] = "unavailable"

    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"
    return {"status": overall, "services": services}


@router.get("/health/redis")
async def health_redis() -> dict[str, str]:
    """Check Redis connectivity."""
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url("redis://localhost:6379")
        await r.ping()  # type: ignore[misc]
        await r.aclose()
        return {"redis": "ok"}
    except Exception as exc:
        return {"redis": "unavailable", "error": str(exc)}


@router.get("/health/llm")
async def health_llm() -> dict[str, str]:
    """Check availability of the configured fast-channel LLM provider."""
    try:
        return await _probe_llm(_configured_fast_model())
    except Exception as exc:
        logger.warning("Unable to load configured LLM health settings: %s", exc)
        return {"llm": "unavailable", "error": "Could not load LLM configuration"}


@router.get("/health/providers")
async def health_providers() -> dict[str, Any]:
    """Return the registered market-data providers' runtime health state."""
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        return {
            "status": "not_started",
            "provider_count": 0,
            "providers": {},
        }

    provider = loop.data_provider
    snapshot = provider.provider_health if hasattr(provider, "provider_health") else {}
    registered = getattr(provider, "providers", {}) or {}
    providers: dict[str, dict[str, Any]] = {}
    for name, details in snapshot.items():
        enriched = {
            **details,
            "status": details.get("status", "healthy"),
        }
        adapter = registered.get(name)
        cap_fn = getattr(adapter, "capabilities", None)
        if callable(cap_fn):
            try:
                caps = cap_fn()
                if isinstance(caps, dict):
                    for k in ("feed", "feed_coverage", "feed_entitled", "configured", "historical_bars", "latest_quotes", "live_streaming"):
                        if k in caps:
                            enriched[k] = caps[k]
            except Exception:
                pass
        providers[name] = enriched
    fallback_events = (
        provider.fallback_events[-20:]
        if hasattr(provider, "fallback_events")
        else []
    )
    return {
        "status": "ok" if all(
            item["status"] == "healthy" for item in providers.values()
        ) else "degraded",
        "provider_count": len(providers),
        "providers": providers,
        "fallback_events": fallback_events,
    }


@router.get("/health/brokers")
async def health_brokers() -> dict[str, Any]:
    """Return safe, non-secret status for configured paper-trading brokers."""
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        return {
            "status": "not_started",
            "authoritative_ledger": "realistic_paper_engine",
            "paper_only": True,
            "brokers": {},
        }

    brokers: dict[str, dict[str, Any]] = {}
    active = getattr(loop, "broker", None)
    if active is not None:
        snap_fn = getattr(active, "status_snapshot", None)
        if callable(snap_fn):
            brokers[active.name] = snap_fn()
        else:
            brokers[active.name] = {
                "broker": active.name,
                "paper": bool(getattr(active, "is_paper", True)),
                "supported_markets": list(getattr(active, "supported_markets", [])),
                "authoritative": active.name == "paper",
            }
    # Surface optional configured external broker entries without exposing secrets.
    for entry in getattr(loop.config.execution, "brokers", []):
        if entry.name == "alpaca" and entry.name not in brokers:
            import os

            configured = bool(
                os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
            ) and bool(
                os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
            )
            brokers["alpaca"] = {
                "broker": "alpaca",
                "mode": "paper_only",
                "paper": True,
                "enabled": bool(entry.enabled),
                "configured": configured,
                "endpoint": "https://paper-api.alpaca.markets",
                "supported_markets": list(entry.markets),
                "authoritative": False,
            }
    return {
        "status": "ok",
        "authoritative_ledger": "realistic_paper_engine",
        "paper_only": True,
        "brokers": brokers,
    }


@router.get("/health/providers/events")
async def health_provider_events(limit: int = 50) -> dict[str, Any]:
    """Return recent provider failure, cooldown, and recovery events."""
    if limit < 1 or limit > 200:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400, detail="limit must be between 1 and 200"
        )

    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        return {"status": "not_started", "event_count": 0, "events": []}

    provider = loop.data_provider
    events = (
        provider.provider_events[:]
        if hasattr(provider, "provider_events")
        else []
    )
    return {
        "status": "ok",
        "event_count": min(len(events), limit),
        "events": events[-limit:],
    }
