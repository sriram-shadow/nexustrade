"""NexusTrade FastAPI application.

Aggregates every API router, exposes the Prometheus ``/metrics`` scrape
endpoint, and adds CORS so the Streamlit dashboard can talk to it from
either the same container or a different origin during development.

When the env var ``NEXUSTRADE_AUTOSTART_LOOP`` is set, the FastAPI
``lifespan`` boots the paper-trading orchestrator at startup using
``NEXUSTRADE_CONFIG`` (defaults to ``config/demo.yaml``). This is what
makes the Hugging Face Spaces demo "just work" — visitors hit the URL
and the loop is already ticking with mock data.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from nexustrade.web.api.agents import router as agents_router
from nexustrade.web.api.audit import router as audit_router
from nexustrade.web.api.backtest import router as backtest_router
from nexustrade.web.api.command_center import router as command_center_router
from nexustrade.web.api.config import router as config_router
from nexustrade.web.api.evaluations import router as evaluations_router
from nexustrade.web.api.health import router as health_router
from nexustrade.web.api.markets import router as markets_router
from nexustrade.web.api.opportunities import router as opportunities_router
from nexustrade.web.api.orders import router as orders_router
from nexustrade.web.api.paper_trading import router as paper_trading_router
from nexustrade.web.api.portfolio import router as portfolio_router
from nexustrade.web.api.risk import router as risk_router
from nexustrade.web.api.robustness import router as robustness_router
from nexustrade.web.api.runtime import router as runtime_router
from nexustrade.web.api.signals import router as signals_router
from nexustrade.web.api.strategies import router as strategies_router
from nexustrade.web.api.trade_plans import router as trade_plans_router

logger = logging.getLogger(__name__)


_DEFAULT_CORS_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:8085",
    "http://127.0.0.1:8085",
]


def _configured_cors_origins() -> list[str]:
    raw = os.environ.get("NEXUSTRADE_CORS_ORIGINS", "").strip()
    if not raw:
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(_DEFAULT_CORS_ORIGINS)


_FREELLMAPI_MANAGER: Any = None


def get_freellmapi_manager() -> Any:
    """Return the active FreeLLMAPI lifecycle manager, if initialized."""
    return _FREELLMAPI_MANAGER


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """FastAPI lifespan — optionally ensure FreeLLMAPI and optionally autostart loop."""
    global _FREELLMAPI_MANAGER
    autostart = os.environ.get("NEXUSTRADE_AUTOSTART_LOOP", "").lower() in {
        "1", "true", "yes", "on"
    }
    autostart_freellm = os.environ.get("NEXUSTRADE_AUTOSTART_FREELLMAPI", "true").lower() in {
        "1", "true", "yes", "on"
    }
    config_path = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")

    # Non-blocking FreeLLMAPI startup/reuse (never starts the trading runtime).
    if autostart_freellm:
        try:
            from nexustrade.core.config import load_config
            from nexustrade.llm.freellmapi import FreeLLMAPIManager, is_freellmapi_url

            cfg_llm = load_config(config_path)
            if is_freellmapi_url(cfg_llm.llm.fast.base_url):
                _FREELLMAPI_MANAGER = FreeLLMAPIManager(
                    base_url=cfg_llm.llm.fast.base_url or "http://127.0.0.1:31415/v1",
                    startup_timeout_seconds=12.0,
                )
                state = await _FREELLMAPI_MANAGER.ensure_running(
                    preferred_model=cfg_llm.llm.fast.model,
                    allow_launch=True,
                )
                logger.info(
                    "FreeLLMAPI status=%s reused_existing=%s owned=%s",
                    state.status,
                    state.reused_existing,
                    state.owned_by_nexustrade,
                )
        except Exception:
            logger.exception("FreeLLMAPI startup check failed; continuing NexusTrade boot")

    if autostart:
        try:
            from nexustrade.core.config import load_config
            from nexustrade.runtime.paper_loop import get_or_create_loop

            cfg = load_config(config_path)
            loop = await get_or_create_loop(cfg, config_path=config_path)
            await loop.start()
            logger.info(
                "Auto-started paper trading loop with config: %s", config_path
            )
        except Exception:
            logger.exception(
                "Failed to autostart loop with config: %s", config_path
            )
            try:
                from nexustrade.runtime.paper_loop import get_running_loop, reset_loop

                partial = get_running_loop()
                if partial is not None:
                    await partial.stop()
                reset_loop()
            except Exception:
                logger.exception("Failed to clean up partial loop after autostart error")
    yield

    # Shutdown — stop the loop cleanly even if partially running.
    try:
        from nexustrade.runtime.paper_loop import get_running_loop

        shutdown_loop = get_running_loop()
        if shutdown_loop is not None:
            await shutdown_loop.stop()
            logger.info("Stopped paper trading loop on shutdown")
    except Exception:
        logger.exception("Failed to stop loop on shutdown")

    # Gracefully stop FreeLLMAPI ONLY if launched and owned by this NexusTrade instance.
    if _FREELLMAPI_MANAGER is not None:
        try:
            stopped = await _FREELLMAPI_MANAGER.shutdown()
            if stopped:
                logger.info("Stopped NexusTrade-owned FreeLLMAPI instance")
        except Exception:
            logger.exception("Failed to shut down owned FreeLLMAPI instance")
        finally:
            _FREELLMAPI_MANAGER = None


app = FastAPI(
    title="NexusTrade API",
    version="0.2.0",
    description="Unified open-source LLM trading platform — REST API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_configured_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)

# --- Routers -------------------------------------------------------------

app.include_router(health_router, tags=["health"])
app.include_router(signals_router, prefix="/signals", tags=["signals"])
app.include_router(portfolio_router, prefix="/portfolio", tags=["portfolio"])
app.include_router(config_router, prefix="/config", tags=["config"])
app.include_router(runtime_router, prefix="/runtime", tags=["runtime"])
app.include_router(orders_router, prefix="/orders", tags=["orders"])
app.include_router(paper_trading_router, prefix="/paper-trading", tags=["paper_trading"])
app.include_router(agents_router, prefix="/agents", tags=["agents"])
app.include_router(risk_router, prefix="/risk", tags=["risk"])
app.include_router(audit_router, prefix="/audit", tags=["audit"])
app.include_router(backtest_router, prefix="/backtest", tags=["backtest"])
app.include_router(evaluations_router, prefix="/evaluations", tags=["evaluations"])
app.include_router(robustness_router, prefix="/robustness", tags=["robustness"])
app.include_router(markets_router, prefix="/markets", tags=["markets"])
app.include_router(opportunities_router, prefix="/opportunities", tags=["opportunities"])
app.include_router(trade_plans_router, prefix="/trade-plans", tags=["trade_plans"])
app.include_router(strategies_router, prefix="/strategies", tags=["strategies"])
app.include_router(command_center_router, prefix="/command-center", tags=["command_center"])


@app.get("/", tags=["meta"])
async def root() -> dict[str, str]:
    return {
        "name": "NexusTrade API",
        "version": app.version,
        "docs": "/docs",
        "metrics": "/metrics",
    }


@app.get("/metrics", tags=["observability"])
async def prometheus_metrics() -> PlainTextResponse:
    """Prometheus metrics scraping endpoint."""
    from nexustrade.core.metrics import MetricsCollector

    return PlainTextResponse(
        MetricsCollector.get().get_metrics_text(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
