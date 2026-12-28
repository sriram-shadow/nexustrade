"""Order endpoints — list and queue manual orders for approval.

Replaces the dashboard's old call to a non-existent ``/webhook/order``
route. Manual orders go through the same risk-aware execution path as
orchestrated orders.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.runtime.paper_loop import get_running_loop, submit_manual_order
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])
logger = logging.getLogger(__name__)


class ManualOrderPayload(BaseModel):
    symbol: str
    side: str = Field(pattern="^(buy|sell|BUY|SELL)$")
    quantity: float = Field(gt=0)
    price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: float | None = Field(default=None, gt=0)
    market: str = "us_equity"
    plan_id: str | None = None
    is_fno: bool | None = None
    lot_size: float | None = Field(default=None, gt=0)


@router.get("")
async def list_orders(limit: int = 200) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.orders)[-limit:]
    return [asdict(o) for o in items]


@router.get("/fills")
async def list_fills(limit: int = 200) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.fills)[-limit:]
    return [asdict(f) for f in items]


@router.post("/manual", dependencies=[Depends(require_api_auth)])
async def submit_order(payload: ManualOrderPayload) -> dict[str, Any]:
    """Queue a manual paper order; a separate approval is required to fill it."""
    try:
        result = await submit_manual_order(
            symbol=payload.symbol.upper(),
            side=payload.side.lower(),
            quantity=payload.quantity,
            price=payload.price,
            market=payload.market,
            stop_loss=payload.stop_loss,
            take_profit=payload.take_profit,
            plan_id=payload.plan_id,
            is_fno=payload.is_fno,
            lot_size=payload.lot_size,
        )
        return result
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc



@router.get("/pending")
async def list_pending_approvals() -> list[dict[str, Any]]:
    """List strategy-generated paper orders waiting for explicit approval."""
    loop = get_running_loop()
    return loop.list_pending_approvals() if loop is not None else []


@router.post("/pending/{approval_id}/approve", dependencies=[Depends(require_api_auth)])
async def approve_pending_order(approval_id: str) -> dict[str, Any]:
    """Approve one queued paper order after a fresh risk and quote recheck."""
    loop = get_running_loop()
    if loop is None:
        raise HTTPException(409, "Paper trading loop is not running")
    try:
        return await loop.approve_pending_approval(approval_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        logger.exception("Pending paper order approval failed")
        raise HTTPException(400, str(exc)) from exc


@router.post("/pending/{approval_id}/reject", dependencies=[Depends(require_api_auth)])
async def reject_pending_order(approval_id: str) -> dict[str, Any]:
    """Reject one queued paper order without creating a fill."""
    loop = get_running_loop()
    if loop is None:
        raise HTTPException(409, "Paper trading loop is not running")
    try:
        return await loop.reject_pending_approval(approval_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
