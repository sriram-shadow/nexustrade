"""Phase 8 Trade Setup Validation endpoints (plan & audit only; zero order execution)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.models import OHLCV
from nexustrade.strategy.base import timeframe_duration
from nexustrade.trade_validation import (
    SetupValidationConfig,
    SetupValidationStatus,
    SetupValidationStore,
    TradeSetupValidator,
)
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


def _validation_store() -> SetupValidationStore:
    return SetupValidationStore(Path(".nexustrade") / "trade_validations.sqlite3")


class TradeSetupValidateRequest(BaseModel):
    symbol: str
    market: str = "us_equity"
    direction: str
    timeframe: str = "1d"
    strategy_name: str | None = None
    entry_price: float | None = None
    entry_zone: tuple[float, float] | None = None
    stop_loss_price: float | None = None
    targets: list[float] = Field(default_factory=list)
    invalidation_price: float | None = None
    reasons: list[str] = Field(default_factory=list)
    signal_timestamp: datetime | None = None
    commission_pct: float | None = None
    spread_pct: float | None = None
    slippage_pct: float | None = None
    quantity_step: float = 1.0
    minimum_quantity: float = 1.0
    portfolio_value: float | None = None
    risk_per_trade_pct: float | None = None
    run_committee: bool = False


@router.post("/validate")
async def validate_trade_setup(
    payload: TradeSetupValidateRequest,
) -> dict[str, Any]:
    """Validate an opportunity setup using closed candles, structure, costs, and optional committee."""
    from nexustrade.committee import AICommittee, build_evidence_packet
    from nexustrade.context import MarketContextAnalyzer
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before validating trade setups.",
        )

    as_of = datetime.now(UTC)
    duration = timeframe_duration(payload.timeframe)
    start = as_of - duration * 160

    try:
        set_sym_mkt = getattr(loop.data_provider, "set_symbol_market", None)
        if callable(set_sym_mkt):
            set_sym_mkt(payload.symbol, payload.market)
        bars: list[OHLCV] = await loop.data_provider.get_ohlcv(
            payload.symbol, payload.timeframe, start, as_of
        )
    except Exception as exc:
        bars = []
        fetch_err = str(exc)
    else:
        fetch_err = ""

    cost_profile: MarketCostProfile | dict[str, Any] | None = None
    if (
        payload.commission_pct is not None
        and payload.spread_pct is not None
        and payload.slippage_pct is not None
    ):
        if payload.market in {"us_equity", "india_equity", "forex", "crypto"}:
            cost_profile = MarketCostProfile(
                market=payload.market,
                commission_pct=payload.commission_pct,
                spread_pct=payload.spread_pct,
                slippage_pct=payload.slippage_pct,
                quantity_step=payload.quantity_step,
                minimum_quantity=payload.minimum_quantity,
            )
        else:
            cost_profile = {
                "commission_pct": payload.commission_pct,
                "spread_pct": payload.spread_pct,
                "slippage_pct": payload.slippage_pct,
            }

    ctx_analyzer = MarketContextAnalyzer()
    sym_ctx = None
    if bars:
        sym_ctx, _ = ctx_analyzer.analyze_symbol(
            {payload.timeframe: bars},
            symbol=payload.symbol,
            market=payload.market,
            as_of=as_of,
        )

    committee_decision = None
    if payload.run_committee and hasattr(loop, "llm_router") and loop.llm_router is not None:
        from nexustrade.core.config import resolve_committee_config

        pkt = build_evidence_packet(
            case_id=f"val_{payload.symbol}_{payload.timeframe}",
            symbol=payload.symbol,
            market=payload.market,
            bars_by_timeframe={payload.timeframe: bars},
            market_context=sym_ctx,
            as_of=as_of,
        )
        committee_cfg = resolve_committee_config(getattr(loop, "config", None))
        committee_decision = await AICommittee(
            loop.llm_router, config=committee_cfg
        ).evaluate(pkt)

    store = _validation_store()
    validator = TradeSetupValidator(
        config=SetupValidationConfig(),
        context_analyzer=ctx_analyzer,
        store=store,
    )
    try:
        plan = validator.validate(
            {
                "symbol": payload.symbol,
                "market": payload.market,
                "direction": payload.direction,
                "timeframe": payload.timeframe,
                "strategy_name": payload.strategy_name,
                "entry_price": payload.entry_price,
                "entry_zone": payload.entry_zone,
                "stop_loss_price": payload.stop_loss_price,
                "targets": payload.targets,
                "invalidation_price": payload.invalidation_price,
                "reasons": (
                    payload.reasons + ([f"Provider error: {fetch_err}"] if fetch_err else [])
                ),
                "signal_timestamp": payload.signal_timestamp,
            },
            bars,
            market_context=sym_ctx,
            committee_decision=committee_decision,
            cost_profile=cost_profile,
            portfolio_value=payload.portfolio_value,
            risk_per_trade_pct=payload.risk_per_trade_pct,
            as_of=as_of,
        )
        return plan.model_dump(mode="json")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/validations")
async def list_validated_trade_plans(
    symbol: str | None = None,
    status: SetupValidationStatus | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Retrieve persisted trade setup validations (including rejected setups)."""
    plans = _validation_store().list_plans(
        symbol=symbol, status=status, limit=max(1, min(limit, 200))
    )
    return [p.model_dump(mode="json") for p in plans]


@router.get("/validations/{plan_id}")
async def get_validated_trade_plan(plan_id: str) -> dict[str, Any]:
    """Retrieve one persisted trade setup validation record by ID."""
    plan = _validation_store().load(plan_id)
    if plan is None:
        raise HTTPException(404, f"Validated trade plan {plan_id!r} not found")
    return plan.model_dump(mode="json")
