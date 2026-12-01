"""Health check endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Return overall service health status."""
    services: dict[str, str] = {}

    # Check Redis
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url("redis://localhost:6379")
        await r.ping()  # type: ignore[misc]
        services["redis"] = "ok"
        await r.aclose()
    except Exception:
        services["redis"] = "unavailable"

    # Check LLM (Ollama)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get("http://localhost:11434/api/tags")
            services["llm"] = "ok" if resp.status_code == 200 else "error"
    except Exception:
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
    """Check LLM (Ollama) availability."""
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get("http://localhost:11434/api/tags")
            if resp.status_code == 200:
                return {"llm": "ok"}
            return {"llm": "error", "status_code": str(resp.status_code)}
    except Exception as exc:
        return {"llm": "unavailable", "error": str(exc)}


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
    providers = {
        name: {
            **details,
            "status": details.get("status", "healthy"),
        }
        for name, details in snapshot.items()
    }
    return {
        "status": "ok" if all(
            item["status"] == "healthy" for item in providers.values()
        ) else "degraded",
        "provider_count": len(providers),
        "providers": providers,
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
