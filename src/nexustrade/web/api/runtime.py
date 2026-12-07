"""Runtime control endpoints — start/stop/tick the paper trading loop.

Lets the dashboard kick the orchestrator on demand. In production the
loop typically runs as a long-running background task spawned from the
``nexus paper`` CLI; in the HF Spaces demo we expose start/stop and a
manual ``/tick`` button so visitors can trigger one cycle without
waiting for the scheduler.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from nexustrade.runtime.paper_loop import (
    get_or_create_loop,
    get_running_loop,
)
from nexustrade.runtime.state import get_runtime_state

router = APIRouter()
logger = logging.getLogger(__name__)


class StartPayload(BaseModel):
    config_path: str = "config/demo.yaml"


@router.get("")
async def runtime_snapshot() -> dict[str, Any]:
    """Return a top-level snapshot of the runtime state."""
    state = get_runtime_state()
    snapshot = state.snapshot()
    loop = get_running_loop()
    loop_running = bool(loop and loop.is_running)
    # RuntimeState.is_running currently means constructed; expose scheduler
    # activity consistently through both status fields.
    snapshot["is_running"] = loop_running
    snapshot["loop_running"] = loop_running
    return snapshot


async def _refresh_initialized_account(loop: Any) -> None:
    """Populate the dashboard snapshot from the broker without running a tick."""
    account = await loop.broker.get_account()
    positions = await loop.broker.get_positions()
    loop.state.update_account(account)
    loop.state.update_positions(positions)


@router.post("/start")
async def runtime_start(payload: StartPayload) -> dict[str, Any]:
    """Boot the paper-trading loop with the given config."""
    from nexustrade.core.config import load_config

    try:
        cfg = load_config(payload.config_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"Config not found: {payload.config_path}") from exc
    except Exception as exc:
        raise HTTPException(400, f"Invalid config: {exc}") from exc

    loop = await get_or_create_loop(cfg, config_path=payload.config_path)
    if not loop.is_running:
        await loop.start()
    return {"status": "started", "config_path": payload.config_path}


@router.post("/initialize")
async def runtime_initialize(payload: StartPayload | None = None) -> dict[str, Any]:
    """Construct the paper runtime without starting its scheduler or running a tick.

    This initializes configured durable stores (including pending approvals)
    and restores valid approval tickets. It does not fetch market data, create
    signals, queue orders, or execute trades.
    """
    from nexustrade.core.config import load_config

    existing = get_running_loop()
    if existing is not None:
        try:
            await _refresh_initialized_account(existing)
        except Exception:
            logger.exception("Failed to refresh initialized paper account snapshot")
            raise HTTPException(500, "Paper account snapshot refresh failed") from None
        return {
            "status": "already_initialized",
            "config_path": existing.config_path,
            "loop_running": existing.is_running,
            "pending_approvals": len(existing.list_pending_approvals()),
        }

    config_path = (
        payload.config_path
        if payload is not None
        else os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
    )
    try:
        cfg = load_config(config_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"Config not found: {config_path}") from exc
    except Exception as exc:
        raise HTTPException(400, f"Invalid config: {exc}") from exc

    try:
        loop = await get_or_create_loop(cfg, config_path=config_path)
    except Exception:
        logger.exception("Failed to initialize paper runtime with config: %s", config_path)
        raise HTTPException(500, "Paper runtime initialization failed") from None

    try:
        await _refresh_initialized_account(loop)
    except Exception:
        logger.exception("Failed to refresh initialized paper account snapshot")
        raise HTTPException(500, "Paper account snapshot initialization failed") from None

    return {
        "status": "initialized",
        "config_path": config_path,
        "loop_running": loop.is_running,
        "pending_approvals": len(loop.list_pending_approvals()),
    }


@router.post("/stop")
async def runtime_stop() -> dict[str, Any]:
    loop = get_running_loop()
    if loop is None:
        raise HTTPException(400, "Loop is not running")
    await loop.stop()
    return {"status": "stopped"}


@router.post("/pause")
async def runtime_pause(reason: str = "manual") -> dict[str, Any]:
    state = get_runtime_state()
    state.pause(reason=reason)
    return {"status": "paused", "reason": reason}


@router.post("/resume")
async def runtime_resume() -> dict[str, Any]:
    state = get_runtime_state()
    state.resume()
    return {"status": "resumed"}


@router.post("/kill-switch")
async def runtime_kill_switch(reason: str = "manual") -> dict[str, Any]:
    """Engage the kill switch — pauses the loop and blocks all orders."""
    state = get_runtime_state()
    state.engage_kill_switch(reason=reason)
    return {"status": "kill_switch_engaged", "reason": reason}


@router.post("/kill-switch/release")
async def runtime_kill_switch_release() -> dict[str, Any]:
    state = get_runtime_state()
    state.disengage_kill_switch()
    return {"status": "kill_switch_released"}


@router.post("/tick")
async def runtime_tick(payload: StartPayload | None = None) -> dict[str, Any]:
    """Run exactly one tick, creating the paper runtime without starting its scheduler."""
    loop = get_running_loop()
    if loop is None:
        from nexustrade.core.config import load_config

        config_path = (
            payload.config_path
            if payload is not None
            else os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
        )
        try:
            cfg = load_config(config_path)
        except FileNotFoundError as exc:
            raise HTTPException(404, f"Config not found: {config_path}") from exc
        except Exception as exc:
            raise HTTPException(400, f"Invalid config: {exc}") from exc
        loop = await get_or_create_loop(cfg, config_path=config_path)

    if loop.is_running:
        raise HTTPException(
            409,
            "The continuous loop is already running; wait for its scheduled tick instead.",
        )
    if loop.state.kill_switch_engaged or loop.state.is_paused:
        raise HTTPException(
            409,
            "One-shot analysis is blocked while the runtime is paused or the kill switch is engaged.",
        )

    summary = await loop.tick_once()
    return {
        "correlation_id": summary.correlation_id,
        "symbols": summary.symbols,
        "signals_emitted": summary.signals_emitted,
        "composite_signals": summary.composite_signals,
        "orders_placed": summary.orders_placed,
        "orders_blocked": summary.orders_blocked,
        "orders_pending": summary.orders_pending,
        "duration_ms": summary.duration_ms,
        "error": summary.error,
    }


@router.get("/ticks")
async def runtime_ticks(limit: int = 50) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.ticks)[-limit:]
    return [_asdict(t) for t in items]


def _asdict(obj: Any) -> dict[str, Any]:
    from dataclasses import asdict, is_dataclass

    if is_dataclass(obj):
        return asdict(obj)
    return dict(obj)
