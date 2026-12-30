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
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from nexustrade.runtime.paper_loop import (
    get_or_create_loop,
    get_running_loop,
)
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter()
logger = logging.getLogger(__name__)


class StartPayload(BaseModel):
    config_path: str = "config/demo.yaml"


@router.get("", dependencies=[Depends(require_api_auth)])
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


@router.post("/start", dependencies=[Depends(require_api_auth)])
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


@router.post("/initialize", dependencies=[Depends(require_api_auth)])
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


@router.post("/stop", dependencies=[Depends(require_api_auth)])
async def runtime_stop() -> dict[str, Any]:
    loop = get_running_loop()
    if loop is None:
        raise HTTPException(400, "Loop is not running")
    await loop.stop()
    return {"status": "stopped"}


@router.post("/pause", dependencies=[Depends(require_api_auth)])
async def runtime_pause(reason: str = "manual") -> dict[str, Any]:
    state = get_runtime_state()
    state.pause(reason=reason)
    return {"status": "paused", "reason": reason}


@router.post("/resume", dependencies=[Depends(require_api_auth)])
async def runtime_resume() -> dict[str, Any]:
    state = get_runtime_state()
    state.resume()
    return {"status": "resumed"}


@router.post("/kill-switch", dependencies=[Depends(require_api_auth)])
async def runtime_kill_switch(reason: str = "manual") -> dict[str, Any]:
    """Engage the kill switch — pauses the loop and blocks all orders."""
    state = get_runtime_state()
    state.engage_kill_switch(reason=reason)
    return {"status": "kill_switch_engaged", "reason": reason}


@router.post("/kill-switch/release", dependencies=[Depends(require_api_auth)])
async def runtime_kill_switch_release() -> dict[str, Any]:
    state = get_runtime_state()
    state.disengage_kill_switch()
    return {"status": "kill_switch_released"}


@router.post("/tick", dependencies=[Depends(require_api_auth)])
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
            "One-shot analysis is blocked while the runtime is paused or the kill switch is "
            "engaged.",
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


@router.get("/ticks", dependencies=[Depends(require_api_auth)])
async def runtime_ticks(limit: int = 50) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.ticks)[-limit:]
    return [_asdict(t) for t in items]


def _asdict(obj: Any) -> dict[str, Any]:
    from dataclasses import asdict, is_dataclass

    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return dict(obj)


@router.get("/readiness")
async def runtime_readiness() -> dict[str, Any]:
    """Report paper-trading guardrails without changing runtime state or fetching data."""
    loop = get_running_loop()
    if loop is None:
        return {
            "status": "not_initialized",
            "ready": False,
            "runtime": {"initialized": False, "loop_running": False},
            "checks": [{
                "name": "runtime_initialized",
                "status": "blocked",
                "detail": "Initialize the paper runtime before assessing readiness.",
            }],
        }

    config = loop.config
    state = loop.state
    broker_name = str(getattr(loop.broker, "name", "unknown"))
    paper_only = (
        broker_name in {"paper", "paper_broker"}
        and bool(getattr(loop.broker, "is_paper", False))
    )
    manual_approval_required = bool(
        getattr(loop, "manual_approval_required", False)
    )
    kill_switch_engaged = bool(state.kill_switch_engaged)
    is_paused = bool(state.is_paused)
    approval_database_path = getattr(loop, "_approval_database_path", None)
    approval_store_enabled = _approval_store_is_durable(approval_database_path)
    pending_approvals = len(getattr(loop, "_pending_approvals", {}))

    risk = config.risk
    risk_limits = {
        "max_position_pct": float(risk.max_position_pct),
        "max_portfolio_risk": float(risk.max_portfolio_risk),
        "max_daily_loss_pct": float(risk.circuit_breaker.max_daily_loss_pct),
        "max_consecutive_losses": int(risk.circuit_breaker.max_consecutive_losses),
        "max_open_positions": int(risk.circuit_breaker.max_open_positions),
    }
    risk_limits_valid = (
        0 < risk_limits["max_position_pct"] <= 1
        and 0 < risk_limits["max_portfolio_risk"] <= 1
        and 0 < risk_limits["max_daily_loss_pct"] <= 1
        and risk_limits["max_consecutive_losses"] > 0
        and risk_limits["max_open_positions"] > 0
    )

    registered_providers = getattr(loop.data_provider, "providers", {})
    registered_providers = (
        registered_providers if isinstance(registered_providers, dict) else {}
    )
    provider_names = sorted(registered_providers)
    configured_providers = sorted(
        entry.name for entry in config.data.providers if entry.enabled
    )
    markets: dict[str, dict[str, Any]] = {}
    for market_name, market in config.markets.items():
        symbols = list(market.symbols)
        supporting_providers = sorted(
            provider_name
            for provider_name, provider in registered_providers.items()
            if market_name in getattr(provider, "supported_markets", [])
        )
        markets[market_name] = {
            "symbols": symbols,
            "symbol_count": len(symbols),
            "providers": supporting_providers,
            "provider_count": len(supporting_providers),
            "covered": bool(symbols and supporting_providers),
        }

    configured_symbol_count = sum(item["symbol_count"] for item in markets.values())
    uncovered_markets = [
        name for name, item in markets.items() if not item["covered"]
    ]
    market_data_ready = bool(markets) and not uncovered_markets

    checks = [
        {
            "name": "market_data",
            "status": "pass" if market_data_ready else "blocked",
            "detail": (
                f"{configured_symbol_count} configured symbol(s) have at least one "
                "registered provider supporting each configured market."
                if market_data_ready
                else (
                    "No markets are configured."
                    if not markets
                    else "No registered provider supports configured market(s): "
                    + ", ".join(uncovered_markets)
                )
            ),
        },
        {
            "name": "paper_execution",
            "status": "pass" if paper_only else "blocked",
            "detail": (
                f"Effective broker is {broker_name}."
                if paper_only
                else f"Expected paper broker; found {broker_name}."
            ),
        },
        {
            "name": "manual_approval_required",
            "status": "pass" if manual_approval_required else "blocked",
            "detail": (
                "Orders remain pending until a person explicitly approves them."
                if manual_approval_required
                else "The runtime does not confirm a mandatory human approval gate."
            ),
        },
        {
            "name": "risk_limits",
            "status": "pass" if risk_limits_valid else "blocked",
            "detail": (
                "Configured risk limits are positive and within valid percentage bounds."
                if risk_limits_valid
                else "One or more configured risk limits are invalid."
            ),
        },
        {
            "name": "kill_switch",
            "status": "blocked" if kill_switch_engaged else "pass",
            "detail": "Kill switch is engaged." if kill_switch_engaged else "Kill switch is clear.",
        },
        {
            "name": "runtime_pause",
            "status": "blocked" if is_paused else "pass",
            "detail": "Runtime is paused." if is_paused else "Runtime is not paused.",
        },
        {
            "name": "approval_persistence",
            "status": "pass" if approval_store_enabled else "blocked",
            "detail": (
                "The pending-approval SQLite database and required table are readable."
                if approval_store_enabled
                else "Durable pending-approval storage is missing or unreadable."
            ),
        },
    ]
    ready = all(check["status"] == "pass" for check in checks)

    return {
        "status": "ready" if ready else "blocked",
        "ready": ready,
        "runtime": {
            "initialized": True,
            "loop_running": bool(loop.is_running),
            "is_paused": is_paused,
            "kill_switch_engaged": kill_switch_engaged,
            "config_path": loop.config_path,
        },
        "execution": {
            "effective_broker": broker_name,
            "paper_only": paper_only,
            "manual_approval_required": manual_approval_required,
        },
        "risk_limits": risk_limits,
        "approvals": {
            "pending_count": pending_approvals,
            "durable_storage_enabled": approval_store_enabled,
        },
        "markets": markets,
        "data": {
            "configured_providers": configured_providers,
            "registered_providers": provider_names,
            "registered_provider_count": len(provider_names),
            "configured_symbol_count": configured_symbol_count,
            "uncovered_markets": uncovered_markets,
            "market_coverage": markets,
        },
        "checks": checks,
    }



def _approval_store_is_durable(database_path: Any) -> bool:
    """Check the approval database without creating or modifying it."""
    if not database_path:
        return False
    try:
        path = Path(database_path).expanduser()
        if not path.is_file():
            return False
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=1.0) as connection:
            row = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'pending_approvals'"
            ).fetchone()
        return row is not None
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return False
