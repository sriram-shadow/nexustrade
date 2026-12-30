"""Live gold opportunity finder endpoints (research-only)."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


class GoldOpportunityScanRequest(BaseModel):
    symbol: str = "XAUUSD"
    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h"])


@router.post("/scan")
async def scan_gold_opportunities(
    payload: GoldOpportunityScanRequest,
) -> dict[str, Any]:
    """Fetch live closed XAUUSD candles and request one Qwen fast-channel review.

    This endpoint does not call the trading loop, create signals, create orders,
    or change runtime state.
    """
    from nexustrade.research.xauusd_opportunity import scan_live_gold
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before scanning live market data.",
        )
    symbol = payload.symbol.strip().upper()
    if symbol != "XAUUSD":
        raise HTTPException(400, "Only XAUUSD is enabled in this release.")
    if len(payload.timeframes) > 3 or len(set(payload.timeframes)) != len(payload.timeframes):
        raise HTTPException(400, "Select one to three unique timeframes.")
    try:
        return await scan_live_gold(loop, symbol, payload.timeframes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Gold market-data scan failed: {exc}") from exc



class WatchlistOpportunityScanRequest(BaseModel):
    """Configured-watchlist scan request; an empty symbol list scans all configured symbols."""

    symbols: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h"])
    max_candidates: int = Field(default=2, ge=1, le=3)


@router.post("/scan-watchlist")
async def scan_configured_watchlist(
    payload: WatchlistOpportunityScanRequest,
) -> dict[str, Any]:
    """Screen configured markets and send only top candidates to the AI committee."""
    from nexustrade.research.watchlist_opportunity import scan_watchlist_opportunities
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before scanning market data.",
        )
    if len(set(payload.timeframes)) != len(payload.timeframes):
        raise HTTPException(400, "Timeframes must be unique.")
    if payload.symbols and len(set(payload.symbols)) != len(payload.symbols):
        raise HTTPException(400, "Symbols must be unique.")
    try:
        return await scan_watchlist_opportunities(
            loop,
            symbols=payload.symbols or None,
            timeframes=payload.timeframes,
            max_candidates=payload.max_candidates,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Configured-watchlist scan failed: {exc}") from exc



class OpportunityMonitorStartRequest(BaseModel):
    """Periodic scanner settings; this task is independent of trading execution."""

    symbols: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h"])
    interval_seconds: int = Field(default=900, ge=300, le=86400)
    max_candidates: int = Field(default=1, ge=1, le=3)


@router.post("/monitor/start")
async def start_opportunity_monitor(
    payload: OpportunityMonitorStartRequest,
) -> dict[str, Any]:
    """Start a periodic research scanner; never starts the trading loop."""
    from nexustrade.research.opportunity_monitor import get_opportunity_monitor
    from nexustrade.research.watchlist_opportunity import configured_watchlist
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(503, (
            "Initialize the paper runtime before starting the opportunity monitor."
        ))
    if not payload.timeframes or len(payload.timeframes) > 3:
        raise HTTPException(400, "Select one to three timeframes.")
    if len(set(payload.timeframes)) != len(payload.timeframes):
        raise HTTPException(400, "Timeframes must be unique.")
    if any(frame not in {"15m", "1h", "4h"} for frame in payload.timeframes):
        raise HTTPException(400, "Supported timeframes are 15m, 1h, and 4h.")
    if len(payload.symbols) > 20:
        raise HTTPException(400, "Select at most 20 configured symbols.")
    if len(set(payload.symbols)) != len(payload.symbols):
        raise HTTPException(400, "Symbols must be unique.")
    allowed = {symbol.upper() for symbol, _ in configured_watchlist(loop.config)}
    if "XAUUSD=X" in allowed:
        allowed.add("XAUUSD")
    unknown = [symbol for symbol in payload.symbols if symbol.strip().upper() not in allowed]
    if unknown:
        raise HTTPException(400, f"Symbols are not in the configured watchlist: {(
            ', '
        ).join(unknown)}")
    monitor = get_opportunity_monitor(loop)
    started = await monitor.start(
        symbols=payload.symbols or None,
        timeframes=payload.timeframes,
        interval_seconds=payload.interval_seconds,
        max_candidates=payload.max_candidates,
    )
    return {"started": started, **monitor.status()}


@router.post("/monitor/stop")
async def stop_opportunity_monitor() -> dict[str, Any]:
    """Stop the periodic opportunity scanner without touching trading-loop state."""
    from nexustrade.research.opportunity_monitor import get_opportunity_monitor
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(503, "Paper runtime is not initialized.")
    monitor = get_opportunity_monitor(loop)
    stopped = await monitor.stop()
    return {"stopped": stopped, **monitor.status()}


@router.get("/monitor/status")
async def opportunity_monitor_status() -> dict[str, Any]:
    """Return the process-local background scanner status and latest research result."""
    from nexustrade.research.opportunity_monitor import get_opportunity_monitor
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(503, "Paper runtime is not initialized.")
    return get_opportunity_monitor(loop).status()


class StrategyScannerRequest(BaseModel):
    """Phase 5 deterministic multi-instrument strategy scanner request."""

    symbols: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h", "1d"])
    strategies: list[str] = Field(default_factory=list)
    min_quality_score: float = Field(default=40.0, ge=0.0, le=100.0)
    min_reward_risk: float | None = Field(default=None, gt=0.0)
    max_candidates: int = Field(default=20, ge=1, le=100)


@router.post("/scan-strategies")
async def scan_strategy_opportunities(
    payload: StrategyScannerRequest,
) -> dict[str, Any]:
    """Scan configured watchlists using Phase 3 indicators and Phase 4 strategies.

    Uses closed candles strictly and never triggers order execution or bypasses
    manual approval or risk validation.
    """
    from nexustrade.runtime.paper_loop import get_running_loop
    from nexustrade.scanner import OpportunityScanner, ScannerConfig, watchlist_from_config

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before scanning market data.",
        )

    all_watchlist = watchlist_from_config(loop.config)
    if payload.symbols:
        by_symbol = {item.symbol.upper(): item for item in all_watchlist}
        selected = []
        for sym in payload.symbols:
            clean = sym.strip().upper()
            if clean not in by_symbol:
                raise HTTPException(
                    400, f"Symbol '{sym}' is not in the configured market watchlist."
                )
            selected.append(by_symbol[clean])
    else:
        selected = all_watchlist

    try:
        cfg = ScannerConfig(
            timeframes=payload.timeframes,
            strategies=payload.strategies,
            min_quality_score=payload.min_quality_score,
            min_reward_risk=payload.min_reward_risk,
            max_candidates=payload.max_candidates,
        )
        # Keep scanner state on the runtime loop so setup deduplication and
        # per-symbol strategy state survive separate API requests.
        scanner = getattr(loop, "_phase5_opportunity_scanner", None)
        if scanner is None:
            scanner = OpportunityScanner(config=cfg)
            setattr(loop, "_phase5_opportunity_scanner", scanner)
        result = await scanner.scan_provider(
            loop.data_provider, watchlist=selected, config=cfg
        )
        return result.model_dump(mode="json")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Strategy opportunity scan failed: {exc}") from exc


class RunPipelineRequest(BaseModel):
    """Run the unified Phase 4–12 strategy-to-pending-approval pipeline.

    Committee policy contract:
    - Omitting both ``committee_policy`` and ``run_committee`` defaults safely to
      ``committee_policy="require_committee"``.
    - Legacy clients sending ``run_committee=false`` (without ``committee_policy``)
      continue to resolve explicitly to ``committee_policy="strategy_only"``.
    - Legacy clients sending ``run_committee=true`` resolve to ``"require_committee"``.
    - Sending both parameters with contradictory values is rejected with HTTP 400.
    """

    symbols: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=lambda: ["1h", "4h", "1d"])
    strategies: list[str] = Field(default_factory=list)
    strategy_config_ids: list[str] = Field(default_factory=list)
    min_quality_score: float = Field(default=40.0, ge=0.0, le=100.0)
    run_committee: bool | None = None
    committee_policy: Literal["require_committee", "strategy_only"] | None = None
    max_stage: int = Field(default=5, ge=1, le=20)


@router.post("/run-pipeline")
async def run_intelligence_pipeline(
    payload: RunPipelineRequest,
) -> dict[str, Any]:
    """Execute Strategy -> Scanner -> Context -> Committee -> Validation -> Risk -> PENDING.

    Never auto-approves or executes orders.
    """
    from nexustrade.runtime.paper_loop import get_running_loop
    from nexustrade.scanner import ScannerConfig, watchlist_from_config

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before running the intelligence "
            "pipeline.",
        )

    all_wl = watchlist_from_config(loop.config)
    if payload.symbols:
        by_sym = {item.symbol.upper(): item for item in all_wl}
        selected = []
        for sym in payload.symbols:
            clean = sym.strip().upper()
            if clean not in by_sym:
                raise HTTPException(400, f"Symbol '{sym}' is not in the configured watchlist.")
            selected.append(by_sym[clean])
    else:
        selected = all_wl

    cfg = ScannerConfig(
        timeframes=payload.timeframes,
        strategies=payload.strategies,
        min_quality_score=payload.min_quality_score,
        max_candidates=payload.max_stage,
    )
    try:
        result = await loop.run_strategy_pipeline(
            watchlist=selected,
            scanner_config=cfg,
            run_committee=payload.run_committee,
            committee_policy=payload.committee_policy,
            strategy_config_ids=payload.strategy_config_ids or None,
            max_stage=payload.max_stage,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return result.model_dump(mode="json")
