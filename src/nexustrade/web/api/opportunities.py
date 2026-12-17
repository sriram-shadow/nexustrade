"""Live gold opportunity finder endpoints (research-only)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()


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
    from nexustrade.runtime.paper_loop import get_running_loop
    from nexustrade.research.xauusd_opportunity import scan_live_gold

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
    from nexustrade.runtime.paper_loop import get_running_loop
    from nexustrade.research.watchlist_opportunity import scan_watchlist_opportunities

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
