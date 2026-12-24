"""Risk endpoints — assessments, Phase 9 portfolio risk evaluation, and manual approval queuing."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from nexustrade.risk.portfolio_risk import (
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskDecision,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
    decision_to_pending_approval_payload,
)
from nexustrade.runtime.state import get_runtime_state

router = APIRouter()


def _decision_store() -> RiskDecisionStore:
    return RiskDecisionStore(Path(".nexustrade") / "risk_decisions.sqlite3")


def _validation_store() -> Any:
    from nexustrade.trade_validation import SetupValidationStore

    return SetupValidationStore(Path(".nexustrade") / "trade_validations.sqlite3")


class RiskEvaluatePlanRequest(BaseModel):
    plan_id: str
    lot_size: float = Field(default=1.0, gt=0)
    minimum_quantity: float = Field(default=1.0, gt=0)
    tick_size: float | None = Field(default=None, gt=0)
    shortable: bool | None = None
    risk_per_trade_pct: float | None = Field(default=None, gt=0, le=0.05)


class RiskQueuePlanRequest(BaseModel):
    decision_id: str


@router.get("")
async def risk_status() -> dict[str, Any]:
    state = get_runtime_state()
    return {
        "kill_switch_engaged": state.kill_switch_engaged,
        "is_paused": state.is_paused,
        **state.risk_status,
    }


@router.get("/assessments")
async def risk_assessments(
    limit: int = 200, symbol: str | None = None
) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.risk_assessments)
    if symbol:
        s = symbol.upper()
        items = [a for a in items if a.symbol.upper() == s]
    return [asdict(a) for a in items[-limit:]]


@router.post("/evaluate-plan")
async def evaluate_validated_plan(
    payload: RiskEvaluatePlanRequest,
) -> dict[str, Any]:
    """Evaluate a Phase 8 ValidatedTradePlan through Phase 9 PortfolioRiskManager (no order created)."""
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503, "Paper runtime is not initialized. Initialize it before evaluating risk."
        )

    plan = _validation_store().load(payload.plan_id)
    if plan is None:
        raise HTTPException(404, f"Validated trade plan {payload.plan_id!r} not found")

    risk_cfg = PortfolioRiskConfig.from_nexus_risk_config(loop.config.risk)
    shortable = payload.shortable
    if shortable is None:
        shortable_set = getattr(loop.broker, "_shortable_markets", set())
        shortable = plan.market.lower() in shortable_set if shortable_set else False

    constraints = MarketConstraints(
        market=plan.market,
        lot_size=payload.lot_size,
        minimum_quantity=payload.minimum_quantity,
        tick_size=payload.tick_size,
        shortable=shortable,
    )
    portfolio = await loop._portfolio_snapshot()
    cb = getattr(loop.risk_engine, "circuit_breaker", None)
    manager = PortfolioRiskManager(
        config=risk_cfg,
        circuit_breaker=cb,
        store=_decision_store(),
    )
    decision = manager.evaluate(
        plan,
        portfolio,
        constraints=constraints,
        risk_per_trade_pct=payload.risk_per_trade_pct,
    )
    loop.state.record_audit(
        "risk",
        "info" if decision.verdict in {RiskVerdict.APPROVED, RiskVerdict.REDUCED} else "warn",
        f"Phase 9 risk decision for {decision.symbol}: {decision.verdict.value} (qty={decision.approved_quantity})",
        metadata={"decision_id": decision.decision_id, "plan_id": plan.plan_id},
    )
    return decision.model_dump(mode="json")


@router.post("/queue-plan")
async def queue_risk_approved_plan(
    payload: RiskQueuePlanRequest,
) -> dict[str, Any]:
    """Queue an APPROVED or REDUCED risk decision for mandatory human paper approval."""
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(503, "Paper trading loop is not initialized")

    decision = _decision_store().load(payload.decision_id)
    if decision is None:
        raise HTTPException(404, f"Risk decision {payload.decision_id!r} not found")

    plan = _validation_store().load(decision.plan_id)
    if plan is None:
        raise HTTPException(404, f"Validated trade plan {decision.plan_id!r} not found")

    try:
        order, composite = decision_to_pending_approval_payload(decision, plan)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    # Re-run existing PreTradeValidator on the exact proposed Order before queuing
    market_data = {"current_price": float(order.price or 0.0)}
    correlation_id = uuid.uuid4().hex[:8]
    pre_ok, pre_warnings = await loop._validate_order_before_execution(
        order, market_data, correlation_id
    )
    if not pre_ok:
        raise HTTPException(
            409,
            "Rejected by pre-trade validation: "
            + ("; ".join(pre_warnings) or "order failed pre-trade checks"),
        )

    approval_id = uuid.uuid4().hex
    async with loop._approval_lock:
        loop._expire_pending_approvals()
        if loop._find_pending_order(order.symbol, order.side) is not None:
            raise HTTPException(
                409,
                f"A {order.side.value.upper()} order for {order.symbol} is already awaiting approval.",
            )
        if len(loop._pending_approvals) >= 200:
            raise HTTPException(409, "Pending approval queue is full")
        pending_item = {
            "order": order,
            "composite": composite,
            "market": decision.market,
            "correlation_id": correlation_id,
            "created_at": datetime.now(UTC).isoformat(),
        }
        try:
            loop._persist_pending_approval(approval_id, pending_item)
        except sqlite3.Error as exc:
            raise HTTPException(500, "Failed to persist approval ticket") from exc
        loop._pending_approvals[approval_id] = pending_item

    return {
        "approval_id": approval_id,
        "status": "pending",
        "manual_approval_required": True,
        "paper_only": True,
        "orders_executed": 0,
        "decision_id": decision.decision_id,
        "plan_id": plan.plan_id,
        "symbol": order.symbol,
        "side": order.side.value,
        "quantity": order.quantity,
        "price": order.price,
    }


@router.get("/decisions")
async def list_risk_decisions(
    symbol: str | None = None,
    verdict: RiskVerdict | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List persisted Phase 9 risk decisions for auditability."""
    decisions = _decision_store().list_decisions(
        symbol=symbol, verdict=verdict, limit=max(1, min(limit, 200))
    )
    return [d.model_dump(mode="json") for d in decisions]


@router.get("/decisions/{decision_id}")
async def get_risk_decision(decision_id: str) -> dict[str, Any]:
    """Fetch a single persisted risk decision by ID."""
    decision = _decision_store().load(decision_id)
    if decision is None:
        raise HTTPException(404, f"Risk decision {decision_id!r} not found")
    return decision.model_dump(mode="json")
