"""Phase 12 Realistic Paper Trading FastAPI router.

All endpoints strictly operate in paper-only mode with mandatory manual approval
and deterministic Phase 9 risk revalidation. No live broker orders are ever placed.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from nexustrade.paper_trading import (
    PaperOrderStatus,
    PaperTargetLeg,
    PaperTradingStore,
    RealisticPaperTradingEngine,
)
from nexustrade.risk.portfolio_risk import RiskDecisionStore
from nexustrade.trade_validation.validator import SetupValidationStore
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])

_ENGINE: RealisticPaperTradingEngine | None = None


def _paper_engine() -> RealisticPaperTradingEngine:
    """Return the process-scoped realistic paper engine backed by SQLite."""
    global _ENGINE
    if _ENGINE is None:
        base_dir = Path(".nexustrade")
        _ENGINE = RealisticPaperTradingEngine(
            store=PaperTradingStore(base_dir / "paper_trading.sqlite3"),
            validation_store=SetupValidationStore(base_dir / "trade_validations.sqlite3"),
            decision_store=RiskDecisionStore(base_dir / "risk_decisions.sqlite3"),
        )
    return _ENGINE


def _trusted_data_provider(engine: RealisticPaperTradingEngine) -> Any:
    """Resolve the trusted market-data provider from the active runtime DataRouter.

    Never accepts caller-supplied prices, timestamps, or provider names.
    Fails closed (HTTP 503) if no trusted provider is configured.
    """
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is not None and getattr(loop, "data_provider", None) is not None:
        return loop.data_provider
    if engine.data_provider is not None:
        return engine.data_provider
    raise HTTPException(
        503,
        "No trusted market-data provider is configured; initialize the market-data runtime before executing orders.",
    )


class SubmitPaperOrderRequest(BaseModel):
    symbol: str
    side: Literal["buy", "sell"]
    quantity: float | None = Field(default=None, gt=0)
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "market"
    market: str = "us_equity"
    reference_price: float | None = Field(default=None, gt=0)
    limit_price: float | None = Field(default=None, gt=0)
    stop_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: float | None = Field(default=None, gt=0)
    trailing_stop_distance: float | None = Field(default=None, gt=0)
    targets: list[PaperTargetLeg] = Field(default_factory=list)
    plan_id: str | None = None
    is_fno: bool | None = None
    lot_size: float | None = Field(default=None, gt=0)
    minimum_quantity: float | None = Field(default=None, gt=0)
    tick_size: float | None = Field(default=None, gt=0)
    shortable: bool | None = None
    risk_per_trade_pct: float | None = Field(default=None, gt=0, le=0.05)
    timeframe: str = "1d"
    client_order_id: str | None = None
    expires_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ApprovePaperOrderRequest(BaseModel):
    """Approval request body — strictly forbids caller-supplied market quote data."""

    model_config = ConfigDict(extra="forbid")

    max_fill_qty: float | None = Field(default=None, gt=0)
    idempotency_key: str | None = None


class CancelPaperOrderRequest(BaseModel):
    reason: str = "User cancelled"


class ProcessQuoteRequest(BaseModel):
    """Trigger quote processing using the trusted provider for *symbol* only."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    max_fill_qty: float | None = Field(default=None, gt=0)


@router.post("/orders", dependencies=[Depends(require_api_auth)])
async def submit_paper_order(payload: SubmitPaperOrderRequest) -> dict[str, Any]:
    """Submit a paper order into the mandatory manual-approval queue."""
    engine = _paper_engine()
    try:
        order = engine.submit_order_for_approval(**payload.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return order.model_dump(mode="json")


@router.post("/orders/{order_id}/approve", dependencies=[Depends(require_api_auth)])
async def approve_paper_order(
    order_id: str,
    payload: ApprovePaperOrderRequest | None = None,
) -> dict[str, Any]:
    """Explicitly approve a pending paper order using trusted provider data and fresh Phase 9 risk checks."""
    engine = _paper_engine()
    provider = _trusted_data_provider(engine)
    req = payload or ApprovePaperOrderRequest()
    try:
        order, execution = await engine.approve_and_execute_async(
            order_id,
            quote=None,
            data_provider=provider,
            max_fill_qty=req.max_fill_qty,
            idempotency_key=req.idempotency_key,
        )
    except ValueError as exc:
        msg = str(exc)
        code = 404 if "not found" in msg.lower() else 400
        raise HTTPException(code, msg) from exc
    except RuntimeError as exc:
        msg = str(exc)
        code = 502 if "provider failure" in msg.lower() else 409
        raise HTTPException(code, msg) from exc

    return {
        "order": order.model_dump(mode="json"),
        "execution": execution.model_dump(mode="json") if execution is not None else None,
        "paper_only": True,
    }


@router.post("/orders/{order_id}/cancel", dependencies=[Depends(require_api_auth)])
async def cancel_paper_order(
    order_id: str,
    payload: CancelPaperOrderRequest | None = None,
) -> dict[str, Any]:
    engine = _paper_engine()
    reason = payload.reason if payload is not None else "User cancelled"
    try:
        order = engine.cancel_order(order_id, reason=reason)
    except ValueError as exc:
        msg = str(exc)
        code = 404 if "not found" in msg.lower() else 400
        raise HTTPException(code, msg) from exc
    return order.model_dump(mode="json")


@router.get("/orders")
async def list_paper_orders(
    status: str | None = None,
    symbol: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    engine = _paper_engine()
    parsed_status: PaperOrderStatus | None = None
    if status is not None:
        try:
            parsed_status = PaperOrderStatus(status.strip().lower())
        except ValueError as exc:
            raise HTTPException(400, f"Invalid order status: {status!r}") from exc
    return [
        o.model_dump(mode="json")
        for o in engine.list_orders(status=parsed_status, symbol=symbol, limit=limit)
    ]


@router.get("/orders/{order_id}")
async def get_paper_order(order_id: str) -> dict[str, Any]:
    engine = _paper_engine()
    order = engine.get_order(order_id)
    if order is None:
        raise HTTPException(404, f"Paper order {order_id!r} not found.")
    return order.model_dump(mode="json")


@router.get("/executions")
async def list_paper_executions(
    order_id: str | None = None,
    symbol: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    engine = _paper_engine()
    return [
        e.model_dump(mode="json")
        for e in engine.list_executions(order_id=order_id, symbol=symbol, limit=limit)
    ]


@router.get("/positions")
async def list_paper_positions(
    include_closed: bool = False,
    symbol: str | None = None,
) -> list[dict[str, Any]]:
    engine = _paper_engine()
    return [
        p.model_dump(mode="json")
        for p in engine.list_positions(include_closed=include_closed, symbol=symbol)
    ]


@router.get("/trades")
async def list_closed_paper_trades(
    symbol: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    engine = _paper_engine()
    return [
        t.model_dump(mode="json")
        for t in engine.list_closed_trades(symbol=symbol, limit=limit)
    ]


@router.get("/portfolio")
async def get_paper_portfolio() -> dict[str, Any]:
    engine = _paper_engine()
    state = engine.get_portfolio_state()
    return {
        "cash": state.cash,
        "total_value": state.total_value,
        "daily_pnl": state.daily_pnl,
        "total_pnl": state.total_pnl,
        "circuit_breaker_active": state.circuit_breaker_active,
        "open_positions": len(state.positions),
        "positions": [p.to_dict() for p in state.positions],
        "paper_only": True,
        "manual_approval_required": True,
    }


@router.get("/performance")
async def get_paper_performance() -> dict[str, Any]:
    engine = _paper_engine()
    return engine.get_performance_summary().model_dump(mode="json")


@router.get("/audit")
async def list_paper_audit(
    event_type: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    engine = _paper_engine()
    return [
        a.model_dump(mode="json")
        for a in engine.list_audit(event_type=event_type, limit=limit)
    ]


@router.post("/process-quote", dependencies=[Depends(require_api_auth)])
async def process_paper_quote(payload: ProcessQuoteRequest) -> dict[str, Any]:
    """Fetch a fresh quote from the trusted market-data provider and process orders/exits."""
    engine = _paper_engine()
    provider = _trusted_data_provider(engine)
    sym = payload.symbol.strip().upper()
    if not sym:
        raise HTTPException(400, "symbol must not be empty")
    try:
        quote, executions = await engine.process_symbol_from_provider_async(
            sym,
            data_provider=provider,
            max_fill_qty=payload.max_fill_qty,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {
        "symbol": quote.symbol,
        "source": quote.source,
        "quote_timestamp": quote.timestamp.isoformat(),
        "executions": [e.model_dump(mode="json") for e in executions],
    }


@router.post("/reconcile", dependencies=[Depends(require_api_auth)])
async def reconcile_paper_portfolio() -> dict[str, Any]:
    engine = _paper_engine()
    return engine.reconcile_portfolio().model_dump(mode="json")
