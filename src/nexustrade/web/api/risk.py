"""Risk endpoints — assessments, Phase 9 portfolio risk evaluation, and manual approval queuing."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.risk.portfolio_risk import (
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
    decision_to_pending_approval_payload,
)
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


def _decision_store() -> RiskDecisionStore:
    return RiskDecisionStore(Path(".nexustrade") / "risk_decisions.sqlite3")


def _validation_store() -> Any:
    from nexustrade.trade_validation import SetupValidationStore

    return SetupValidationStore(Path(".nexustrade") / "trade_validations.sqlite3")


def _extract_india_rules(loop: Any) -> IndiaRiskRules:
    pre_trade = getattr(getattr(loop, "risk_engine", None), "pre_trade", None)
    configured_rules = getattr(pre_trade, "india_rules", None)
    if isinstance(configured_rules, IndiaRiskRules):
        return configured_rules
    engine_cfg = getattr(getattr(loop, "risk_engine", None), "config", None)
    if isinstance(engine_cfg, dict):
        lot_sizes = engine_cfg.get("lot_sizes") or engine_cfg.get("india_lot_sizes")
        if isinstance(lot_sizes, dict):
            return IndiaRiskRules({"lot_sizes": lot_sizes})
    return IndiaRiskRules()


def _is_symbol_configured_fno(loop: Any, symbol: str) -> bool:
    sym_u = str(symbol).strip().upper()
    base_sym = sym_u.split(".")[0]
    markets_cfg = getattr(getattr(loop, "config", None), "markets", None)
    if isinstance(markets_cfg, dict) and "india_fno" in markets_cfg:
        fno_syms = {str(s).strip().upper() for s in getattr(markets_cfg[(
            "india_fno"
        )], "symbols", [])}
        if sym_u in fno_syms or base_sym in fno_syms:
            return True
    engine_cfg = getattr(getattr(loop, "risk_engine", None), "config", None)
    if isinstance(engine_cfg, dict):
        fno_syms = {str(s).strip().upper() for s in engine_cfg.get("fno_symbols", [])}
        if sym_u in fno_syms or base_sym in fno_syms:
            return True
    return False


def _resolve_is_fno(loop: Any, plan: Any, explicit_is_fno: bool | None) -> bool:
    market_is_fno = str(getattr(plan, "market", "")).strip().lower() == "india_fno"
    symbol_is_fno = _is_symbol_configured_fno(loop, str(getattr(plan, "symbol", "")))
    if (market_is_fno or symbol_is_fno) and explicit_is_fno is False:
        raise HTTPException(
            400,
            f"Contradictory input: is_fno=false cannot override F&O validation for {getattr(plan, (
                'symbol'
            ), '')} ({getattr(plan, 'market', '')})",
        )
    if market_is_fno or symbol_is_fno:
        return True
    if explicit_is_fno is not None:
        return bool(explicit_is_fno)
    return False


class RiskEvaluatePlanRequest(BaseModel):
    plan_id: str
    is_fno: bool | None = None
    lot_size: float | None = Field(default=None, gt=0)
    minimum_quantity: float | None = Field(default=None, gt=0)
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
    """
    Evaluate a Phase 8 ValidatedTradePlan through Phase 9 PortfolioRiskManager (no order created).
    """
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
        shortable_set: set[str] | frozenset[str] = getattr(
            loop.broker, "_shortable_markets", set()
        )
        shortable = plan.market.lower() in shortable_set if shortable_set else False

    is_fno = _resolve_is_fno(loop, plan, payload.is_fno)
    constraint_kwargs: dict[str, Any] = {
        "market": plan.market,
        "shortable": shortable,
        "is_fno": is_fno,
    }
    if payload.lot_size is not None:
        constraint_kwargs["lot_size"] = payload.lot_size
    if payload.minimum_quantity is not None:
        constraint_kwargs["minimum_quantity"] = payload.minimum_quantity
    if payload.tick_size is not None:
        constraint_kwargs["tick_size"] = payload.tick_size
    constraints = MarketConstraints(**constraint_kwargs)

    portfolio = await loop._portfolio_snapshot()
    cb = getattr(loop.risk_engine, "circuit_breaker", None)
    india_rules = _extract_india_rules(loop)
    manager = PortfolioRiskManager(
        config=risk_cfg,
        circuit_breaker=cb,
        india_rules=india_rules,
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
        f"Phase 9 risk decision for {decision.symbol}: {decision.verdict.value} "
        f"(qty={decision.approved_quantity})",
        metadata={"decision_id": decision.decision_id, "plan_id": plan.plan_id},
    )
    return decision.model_dump(mode="json")


@router.post("/queue-plan", dependencies=[Depends(require_api_auth)])
async def queue_risk_approved_plan(
    payload: RiskQueuePlanRequest,
) -> dict[str, Any]:
    """Revalidate risk on a fresh portfolio snapshot, then queue for manual paper approval."""
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(503, "Paper trading loop is not initialized")

    dec_store = _decision_store()
    prior_decision = dec_store.load(payload.decision_id)
    if prior_decision is None:
        raise HTTPException(404, f"Risk decision {payload.decision_id!r} not found")
    if prior_decision.verdict not in {RiskVerdict.APPROVED, RiskVerdict.REDUCED}:
        raise HTTPException(
            400,
            "Only APPROVED or REDUCED risk decisions may be queued for approval (got "
            f"{prior_decision.verdict.value})",
        )

    val_store = _validation_store()
    plan = val_store.load(prior_decision.plan_id)
    if plan is None:
        raise HTTPException(404, f"Validated trade plan {prior_decision.plan_id!r} not found")

    if getattr(loop, "_risk_decision_store", None) is None:
        loop._risk_decision_store = dec_store
    if getattr(loop, "_validation_store", None) is None:
        loop._validation_store = val_store

    # Obtain fresh portfolio snapshot and re-run deterministic Phase 9 risk evaluation before
    # queueing
    fresh_portfolio = await loop._portfolio_snapshot()
    risk_cfg = PortfolioRiskConfig.from_nexus_risk_config(loop.config.risk)
    cb = getattr(loop.risk_engine, "circuit_breaker", None)
    india_rules = _extract_india_rules(loop)

    constraints = prior_decision.constraints
    if constraints is None:
        shortable_set: set[str] | frozenset[str] = getattr(
            loop.broker, "_shortable_markets", set()
        )
        shortable = plan.market.lower() in shortable_set if shortable_set else False
        constraints = MarketConstraints(
            market=plan.market,
            shortable=shortable,
            is_fno=_resolve_is_fno(loop, plan, None),
        )

    manager = PortfolioRiskManager(
        config=risk_cfg,
        circuit_breaker=cb,
        india_rules=india_rules,
        store=None,
    )
    refreshed = manager.evaluate(
        plan,
        fresh_portfolio,
        constraints=constraints,
        risk_per_trade_pct=prior_decision.requested_risk_per_trade_pct,
    ).model_copy(update={"decision_id": prior_decision.decision_id})

    if refreshed.verdict in {RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW}:
        dec_store.save(refreshed)
        reasons = refreshed.rejection_reasons or refreshed.warnings or [refreshed.summary]
        loop.state.record_audit(
            "risk",
            "warn",
            f"Blocked queueing for {plan.symbol} after fresh risk revalidation: "
            f"{refreshed.verdict.value}",
            metadata={
                "decision_id": refreshed.decision_id,
                "plan_id": plan.plan_id,
            },
        )
        raise HTTPException(
            409,
            f"Revalidation before queueing returned {refreshed.verdict.value}: "
            + "; ".join(reasons),
        )

    if refreshed.approved_quantity > prior_decision.approved_quantity:
        lot = float(constraints.lot_size) if constraints.lot_size > 0 else 1.0
        capped_qty = round(min(refreshed.approved_quantity, prior_decision.approved_quantity), 8)
        capped_qty = round(int(capped_qty // lot) * lot if lot > 1.0 else capped_qty, 8)
        refreshed = refreshed.model_copy(
            update={
                "verdict": RiskVerdict.REDUCED,
                "approved_quantity": capped_qty,
                "reduction_reasons": list(
                    dict.fromkeys(
                        list(refreshed.reduction_reasons)
                        + [
                            "Capped at originally evaluated quantity "
                            f"({prior_decision.approved_quantity})"
                        ]
                    )
                ),
            }
        )

    dec_store.save(refreshed)

    try:
        order, composite = decision_to_pending_approval_payload(refreshed, plan)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    # Re-run existing PreTradeValidator on the exact proposed Order before queuing
    market_data = {
        "current_price": float(order.price or 0.0),
        "is_fno": bool(refreshed.constraints.is_fno) if refreshed.constraints else False,
    }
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
                f"A {order.side.value.upper()} order for {order.symbol} is already awaiting "
                "approval.",
            )
        if len(loop._pending_approvals) >= 200:
            raise HTTPException(409, "Pending approval queue is full")
        pending_item = {
            "order": order,
            "composite": composite,
            "market": refreshed.market,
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
        "decision_id": refreshed.decision_id,
        "evaluated_decision_id": prior_decision.decision_id,
        "verdict": refreshed.verdict.value,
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
