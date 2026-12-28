"""Models and validated configuration schemas for Phase 12 Realistic Paper Trading."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

OHLCV_FILL_LIMITATION_NOTE = (
    "OHLCV candle simulation lacks order-book depth and intrabar tick ordering. "
    "When both stop-loss and take-profit lie inside one candle, conservative "
    "stop-first execution is assumed; gap-through opens fill at the bar open."
)


class PaperOrderStatus(StrEnum):
    PENDING_APPROVAL = "pending_approval"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class PaperCostModel(BaseModel):
    """Configurable transaction-cost, spread, slippage, latency, and liquidity model."""

    commission_pct: float = 0.0005
    exchange_fee_pct: float = 0.0001
    tax_pct: float = 0.0
    spread_pct: float = 0.0004
    slippage_pct: float = 0.0005
    latency_ms: float = 50.0
    max_quote_age_seconds: float = 60.0
    max_volume_participation_pct: float | None = None
    short_margin_pct: float = 1.5

    @field_validator(
        "commission_pct",
        "exchange_fee_pct",
        "tax_pct",
        "spread_pct",
        "slippage_pct",
    )
    @classmethod
    def _val_pct(cls, value: float, info: Any) -> float:
        if not math.isfinite(value) or value < 0.0 or value >= 0.5:
            raise ValueError(f"{info.field_name} must be finite and in [0, 0.5)")
        return float(value)

    @field_validator("latency_ms")
    @classmethod
    def _val_nonneg(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("latency_ms must be finite and >= 0")
        return float(value)

    @field_validator("max_quote_age_seconds")
    @classmethod
    def _val_pos(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("max_quote_age_seconds must be finite and > 0")
        return float(value)

    @field_validator("max_volume_participation_pct")
    @classmethod
    def _val_part(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or not (0.0 < value <= 1.0)):
            raise ValueError("max_volume_participation_pct must be in (0, 1.0]")
        return float(value) if value is not None else None

    @field_validator("short_margin_pct")
    @classmethod
    def _val_margin(cls, value: float) -> float:
        if not math.isfinite(value) or value < 1.0:
            raise ValueError("short_margin_pct must be finite and >= 1.0")
        return float(value)


class PaperTargetLeg(BaseModel):
    """Partial exit profit-target leg derived from trade plan or explicit order."""

    label: str = "TP1"
    price: float
    exit_pct: float = 1.0
    triggered: bool = False

    @field_validator("price")
    @classmethod
    def _val_price(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Target price must be finite and > 0")
        return float(value)

    @field_validator("exit_pct")
    @classmethod
    def _val_exit_pct(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 < value <= 1.0):
            raise ValueError("exit_pct must be in (0, 1.0]")
        return float(value)


class PaperOrderRecord(BaseModel):
    """Complete persisted lifecycle record for a simulated paper order."""

    order_id: str
    client_order_id: str | None = None
    approval_id: str | None = None
    plan_id: str | None = None
    risk_decision_id: str | None = None
    symbol: str
    market: str = "us_equity"
    side: Literal["buy", "sell"]
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "market"
    requested_qty: float
    filled_qty: float = 0.0
    remaining_qty: float
    avg_fill_price: float | None = None
    reference_price: float | None = None
    limit_price: float | None = None
    stop_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_stop_distance: float | None = None
    targets: list[PaperTargetLeg] = Field(default_factory=list)
    is_fno: bool = False
    lot_size: float = 1.0
    status: PaperOrderStatus = PaperOrderStatus.PENDING_APPROVAL
    rejection_reason: str | None = None
    cancel_reason: str | None = None
    provider_source: str | None = None
    quote_timestamp: str | None = None
    total_fees: float = 0.0
    total_slippage: float = 0.0
    total_spread_cost: float = 0.0
    reapproval_required: bool = False
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True


class PaperExecutionRecord(BaseModel):
    """Immutable simulated fill or partial-fill execution audit record."""

    execution_id: str
    order_id: str
    symbol: str
    market: str
    side: Literal["buy", "sell"]
    filled_qty: float
    remaining_qty_after: float
    fill_price: float
    reference_price: float
    bid: float | None = None
    ask: float | None = None
    spread_cost: float = 0.0
    slippage_cost: float = 0.0
    brokerage_fee: float = 0.0
    exchange_fee: float = 0.0
    tax_fee: float = 0.0
    total_cost: float = 0.0
    latency_ms: float = 0.0
    provider_source: str | None = None
    quote_timestamp: str | None = None
    executed_at: datetime
    realized_pnl_gross: float = 0.0
    realized_pnl_net: float = 0.0
    is_partial: bool = False
    exit_reason: str | None = None
    simulation_note: str = "Simulated paper fill (no real broker order)."


class PaperPositionRecord(BaseModel):
    """Tracked paper position supporting longs, shorts, stops, targets, and trailing stops."""

    position_id: str
    symbol: str
    market: str = "us_equity"
    side: Literal["LONG", "SHORT"]
    quantity: float  # signed: >0 LONG, <0 SHORT, 0 closed
    initial_quantity: float | None = None
    avg_entry_price: float
    current_price: float
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    accumulated_costs: float = 0.0
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_stop_distance: float | None = None
    highest_price: float | None = None
    lowest_price: float | None = None
    targets: list[PaperTargetLeg] = Field(default_factory=list)
    plan_id: str | None = None
    risk_decision_id: str | None = None
    provider_source: str | None = None
    last_quote_timestamp: str | None = None
    status: Literal["open", "closed"] = "open"
    opened_at: datetime
    updated_at: datetime
    closed_at: datetime | None = None


class ClosedPaperTradeRecord(BaseModel):
    """Complete round-trip or partial-exit closed trade record."""

    trade_id: str
    position_id: str
    order_id: str | None = None
    execution_id: str
    symbol: str
    market: str
    side: Literal["LONG", "SHORT"]
    quantity: float
    entry_price: float
    exit_price: float
    gross_pnl: float
    total_costs: float
    net_pnl: float
    exit_reason: str
    plan_id: str | None = None
    risk_decision_id: str | None = None
    opened_at: datetime
    closed_at: datetime


class PaperAuditEvent(BaseModel):
    """Timestamped paper-trading audit and observability event."""

    event_id: str
    event_type: str
    level: Literal["info", "warn", "error"] = "info"
    symbol: str | None = None
    order_id: str | None = None
    detail: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime


class PaperReconciliationReport(BaseModel):
    """Portfolio and ledger reconciliation check result."""

    reconciled: bool
    initial_cash: float
    cash: float
    positions_market_value: float
    total_equity: float
    expected_equity_from_ledger: float
    equity_discrepancy: float
    realized_pnl_total: float
    unrealized_pnl_total: float
    total_costs_paid: float
    open_positions_count: int
    open_orders_count: int
    pending_approvals_count: int
    order_fill_mismatches: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checked_at: datetime


class PaperPerformanceSummary(BaseModel):
    """Performance and execution observability summary (None when undefined)."""

    initial_cash: float
    cash: float
    positions_value: float
    total_equity: float
    total_return_pct: float
    realized_pnl: float
    unrealized_pnl: float
    total_costs_paid: float
    total_brokerage_fees: float
    total_exchange_fees: float
    total_taxes: float
    total_slippage_cost: float
    total_spread_cost: float
    closed_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float | None = None
    profit_factor: float | None = None
    expectancy_per_trade: float | None = None
    avg_win: float | None = None
    avg_loss: float | None = None
    orders_submitted: int
    orders_approved: int
    orders_rejected: int
    orders_cancelled: int
    orders_expired: int
    fills_total: int
    partial_fills_count: int
    provider_failures_count: int
    execution_errors_count: int
    recovery_events_count: int
    paper_only: Literal[True] = True
    simulation_note: str = OHLCV_FILL_LIMITATION_NOTE
