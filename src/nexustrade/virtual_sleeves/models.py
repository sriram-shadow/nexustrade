"""Data models and frozen V2.2.1 B1 configuration for the virtual seven-sleeve ledger."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Frozen V2.2.1 Configuration B1 baseline constants
# ---------------------------------------------------------------------------

DEFAULT_DB_PATH = Path(".nexustrade/virtual_sleeves/v2_3_paper_ledger.sqlite3")
V221_INITIAL_CAPITAL: float = 100_000.0
V221_SLEEVE_CAPITAL: float = 14_285.71  # 7 * 14,285.71 = 99,999.97; $0.03 in rounding_reserve_cash

SEVEN_SLEEVES: tuple[str, ...] = (
    "ibs_1d",
    "connors_double7_1d",
    "connors_pct_b_1d",
    "connors_rsi2_1d",
    "rayner_rsi10_1d",
    "nt_supertrend_1d",
    "nt_sma_crossover_1d",
)

SLEEVE_METADATA: dict[str, dict[str, str]] = {
    "ibs_1d": {
        "name": "IBS Mean Reversion",
        "direction": "long_only",
        "timeframe": "1d",
        "description": "Internal Bar Strength < 0.2 entry, > 0.8 exit.",
    },
    "connors_double7_1d": {
        "name": "Connors Double 7s",
        "direction": "long_only",
        "timeframe": "1d",
        "description": "Close > SMA(200) and 7-day low entry; 7-day high exit.",
    },
    "connors_pct_b_1d": {
        "name": "Connors Bollinger %B",
        "direction": "long_only",
        "timeframe": "1d",
        "description": "Close > SMA(200) and 3 consecutive days %B < 0.2; %B > 0.8 exit.",
    },
    "connors_rsi2_1d": {
        "name": "Connors RSI-2",
        "direction": "long_only",
        "timeframe": "1d",
        "description": "Close > SMA(200) and RSI(2) < 5 entry; close > SMA(5) exit.",
    },
    "rayner_rsi10_1d": {
        "name": "Rayner RSI-10 Pullback",
        "direction": "long_only",
        "timeframe": "1d",
        "description": "Close > SMA(200) and RSI(10) < 30 entry; RSI(10) > 40 or 10-bar exit.",
    },
    "nt_supertrend_1d": {
        "name": "Supertrend",
        "direction": "long_short",
        "timeframe": "1d",
        "description": "Built-in NexusTrade Supertrend trend-following sleeve.",
    },
    "nt_sma_crossover_1d": {
        "name": "SMA Crossover",
        "direction": "long_short",
        "timeframe": "1d",
        "description": "Built-in NexusTrade SMA crossover trend-following sleeve.",
    },
}


class VirtualOrderStatus(StrEnum):
    PENDING_APPROVAL = "pending_approval"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


OrderSide = Literal["buy", "sell"]
PositionSide = Literal["long", "short"]
OrderIntent = Literal["enter_long", "enter_short", "exit_long", "exit_short", "auto_trim_short"]
OrderType = Literal["market", "limit", "stop"]
TrimTriggerReason = Literal[
    "short_cap_breach",
    "negative_cash_guard",
]


class MarketCostProfile(BaseModel):
    """Per-market transaction-cost assumptions frozen from V2.2.1."""

    model_config = ConfigDict(extra="forbid")

    commission_pct: float
    spread_pct: float
    slippage_pct: float
    statutory_tax_per_side_pct: float = 0.0
    fx_conv_per_side_pct: float = 0.0
    short_borrow_pa_pct: float = 0.0075

    @field_validator(
        "commission_pct",
        "spread_pct",
        "slippage_pct",
        "statutory_tax_per_side_pct",
        "fx_conv_per_side_pct",
        "short_borrow_pa_pct",
    )
    @classmethod
    def _validate_rate(cls, v: float, info: Any) -> float:
        if not math.isfinite(v) or v < 0.0 or v >= 0.5:
            raise ValueError(f"{info.field_name} must be finite and in [0, 0.5)")
        return float(v)


def _default_market_costs() -> dict[str, MarketCostProfile]:
    return {
        "us_equity": MarketCostProfile(
            commission_pct=0.0002,
            spread_pct=0.0002,
            slippage_pct=0.0002,
            statutory_tax_per_side_pct=0.0,
            fx_conv_per_side_pct=0.0,
            short_borrow_pa_pct=0.0075,
        ),
        "india_equity": MarketCostProfile(
            commission_pct=0.0003,
            spread_pct=0.0004,
            slippage_pct=0.00025,
            statutory_tax_per_side_pct=0.0008,  # 8 bps/side STT/stamp/exchange proxy
            fx_conv_per_side_pct=0.0005,        # 5 bps/side INR<->USD FX spread proxy
            short_borrow_pa_pct=0.0075,
        ),
        "precious_metals": MarketCostProfile(
            commission_pct=0.0001,
            spread_pct=0.0002,
            slippage_pct=0.0001,
            statutory_tax_per_side_pct=0.0,
            fx_conv_per_side_pct=0.0,
            short_borrow_pa_pct=0.0050,
        ),
        "forex": MarketCostProfile(
            commission_pct=0.0,
            spread_pct=0.00015,
            slippage_pct=0.000075,
            statutory_tax_per_side_pct=0.0,
            fx_conv_per_side_pct=0.0,
            short_borrow_pa_pct=0.0100,
        ),
    }


class VirtualSleeveCostModel(BaseModel):
    """Frozen V2.2.1 all-in cost model with configurable multiplier and volume cap."""

    model_config = ConfigDict(extra="forbid")

    cost_multiplier: float = 1.0
    max_volume_participation_pct: float = 0.05
    markets: dict[str, MarketCostProfile] = Field(default_factory=_default_market_costs)

    @field_validator("cost_multiplier")
    @classmethod
    def _val_mult(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0.0 or v > 20.0:
            raise ValueError("cost_multiplier must be finite and in [0, 20]")
        return float(v)

    @field_validator("max_volume_participation_pct")
    @classmethod
    def _val_part(cls, v: float) -> float:
        if not math.isfinite(v) or not (0.0 < v <= 1.0):
            raise ValueError("max_volume_participation_pct must be in (0, 1.0]")
        return float(v)

    def profile_for(self, market: str) -> MarketCostProfile:
        return self.markets.get(market, self.markets["us_equity"])

    def scaled_rates(self, market: str) -> tuple[float, float, float, float, float, float]:
        """Return (comm, half_spread, slip, stt, fx, short_borrow_pa) scaled by multiplier."""
        p = self.profile_for(market)
        m = self.cost_multiplier
        return (
            p.commission_pct * m,
            (p.spread_pct * m) / 2.0,
            p.slippage_pct * m,
            p.statutory_tax_per_side_pct * m,
            p.fx_conv_per_side_pct * m,
            p.short_borrow_pa_pct * m,
        )


class VirtualSleeveConfig(BaseModel):
    """Frozen V2.2.1 B1 configuration with non-overridable paper-only safety locks."""

    model_config = ConfigDict(extra="forbid")

    initial_capital: float = V221_INITIAL_CAPITAL
    sleeve_initial_capital: float = V221_SLEEVE_CAPITAL
    sleeve_ids: tuple[str, ...] = SEVEN_SLEEVES
    risk_pct_per_trade: float = 0.005
    max_positions_per_sleeve: int = 12
    max_symbol_pct_of_sleeve: float = 0.25
    short_cap_limit_pct: float = 100.0
    short_cap_trim_target_pct: float = 99.5

    # Explicit minimum free-cash operating buffer (never $0.01!)
    min_free_cash_reserve_usd: float = 250.0
    min_free_cash_reserve_pct: float = 5.0

    # Soft drawdown throttling (never permanent liquidation!)
    soft_dd_level1_pct: float = 5.0
    soft_dd_level2_pct: float = 10.0
    sleeve_entry_halt_dd_pct: float | None = None

    # Default operational posture: infrastructure starts paused, manual approval mandatory
    default_portfolio_paused: bool = True
    default_signal_processing_active: bool = False

    # Cost model
    cost_model: VirtualSleeveCostModel = Field(default_factory=VirtualSleeveCostModel)

    # Non-overridable safety invariants
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    cross_strategy_duplicate_suppression: Literal[False] = False
    allow_cross_sleeve_borrowing: Literal[False] = False
    allow_negative_cash: Literal[False] = False
    permanent_drawdown_liquidation: Literal[False] = False

    @field_validator("initial_capital", "sleeve_initial_capital")
    @classmethod
    def _val_pos_cap(cls, v: float, info: Any) -> float:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{info.field_name} must be positive and finite")
        return float(v)

    @field_validator("short_cap_limit_pct")
    @classmethod
    def _val_short_limit(cls, v: float) -> float:
        if not math.isfinite(v) or not (0.0 < v <= 100.0):
            raise ValueError("short_cap_limit_pct must be in (0, 100]")
        return float(v)

    @field_validator("short_cap_trim_target_pct")
    @classmethod
    def _val_short_target(cls, v: float) -> float:
        if not math.isfinite(v) or not (0.0 < v <= 100.0):
            raise ValueError("short_cap_trim_target_pct must be in (0, 100]")
        return float(v)

    @field_validator("min_free_cash_reserve_usd")
    @classmethod
    def _val_min_res_usd(cls, v: float) -> float:
        if not math.isfinite(v) or v < 50.0:
            raise ValueError("min_free_cash_reserve_usd must be >= $50.00 (no trivial buffer)")
        return float(v)

    @field_validator("min_free_cash_reserve_pct")
    @classmethod
    def _val_min_res_pct(cls, v: float) -> float:
        if not math.isfinite(v) or not (1.0 <= v <= 50.0):
            raise ValueError("min_free_cash_reserve_pct must be in [1.0, 50.0]")
        return float(v)

    @field_validator("max_positions_per_sleeve")
    @classmethod
    def _val_max_pos(cls, v: int) -> int:
        if v < 1 or v > 100:
            raise ValueError("max_positions_per_sleeve must be in [1, 100]")
        return v

    def required_reserve_for(self, sleeve_equity: float) -> float:
        """Operating free-cash reserve floor for a sleeve."""
        pct_floor = max(sleeve_equity, 0.0) * (self.min_free_cash_reserve_pct / 100.0)
        return max(self.min_free_cash_reserve_usd, pct_floor)

    def rounding_reserve_cash(self) -> float:
        """Unallocated rounding remainder so sum(sleeves) + remainder == initial_capital."""
        rem = self.initial_capital - (self.sleeve_initial_capital * len(self.sleeve_ids))
        if rem < -1e-6:
            raise ValueError("Sum of sleeve initial capitals exceeds portfolio initial_capital")
        return max(round(rem, 6), 0.0)


class VirtualPortfolioState(BaseModel):
    """Persisted portfolio-level control and reconciliation metadata."""

    portfolio_id: str = "nexustrade_v2_3_seven_sleeves"
    created_at: datetime
    updated_at: datetime
    initial_capital: float = V221_INITIAL_CAPITAL
    rounding_reserve_cash: float = 0.03
    portfolio_paused: bool = True
    pause_reason: str = "Initial infrastructure state — awaiting explicit approval to activate."
    paused_at: datetime | None = None
    paused_by: str = "system_init"
    signal_processing_active: bool = False
    kill_switch_active: bool = False
    kill_switch_reason: str | None = None
    kill_switch_at: datetime | None = None
    last_mark_at: datetime | None = None
    last_accrual_date: str | None = None
    last_tbill_annual_rate: float = 0.0
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_enabled: Literal[False] = False


class VirtualSleeveState(BaseModel):
    """Independent accounting, risk, and telemetry state for a single virtual sleeve."""

    sleeve_id: str
    strategy_name: str
    direction: str
    description: str
    initial_capital: float
    free_cash: float
    locked_collateral: float = 0.0
    cash_interest_accrued: float = 0.0  # Strictly separate from trading equity & P&L!
    realized_trading_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    long_unrealized_pnl: float = 0.0
    short_unrealized_pnl: float = 0.0
    long_market_value: float = 0.0
    short_notional: float = 0.0
    peak_equity: float
    max_drawdown_pct: float = 0.0
    current_drawdown_pct: float = 0.0
    cost_base_total: float = 0.0
    cost_india_stt_total: float = 0.0
    cost_fx_total: float = 0.0
    cost_short_borrow_total: float = 0.0
    cost_trim_total: float = 0.0
    max_short_pre_trim_pct: float = 0.0
    max_short_post_trim_pct: float = 0.0
    min_free_cash_seen: float
    trade_count: int = 0
    win_count: int = 0
    trim_count: int = 0
    short_cap_blocks: int = 0
    reserve_blocks: int = 0
    risk_blocks: int = 0
    entry_paused: bool = False
    entry_pause_reason: str | None = None

    @property
    def trading_equity(self) -> float:
        """Authoritative trading-only equity (excludes separate cash interest)."""
        return (
            self.free_cash
            + self.locked_collateral
            + self.long_market_value
            + self.short_unrealized_pnl
        )


class VirtualPositionRecord(BaseModel):
    """Virtual position strictly scoped to (sleeve_id, symbol, side).

    Opposing long and short positions held by different sleeves are NEVER netted.
    """

    position_id: str
    sleeve_id: str
    symbol: str
    market: str = "us_equity"
    side: PositionSide
    qty: float
    initial_qty: float
    fractional: bool = False
    raw_entry_price: float
    avg_entry_price: float
    current_price: float
    collateral_locked: float = 0.0
    entry_comm: float = 0.0
    entry_spread: float = 0.0
    entry_slip: float = 0.0
    entry_stt: float = 0.0
    entry_fx: float = 0.0
    accrued_borrow: float = 0.0
    stop_loss: float | None = None
    take_profit: float | None = None
    max_hold_bars: int | None = None
    bars_held: int = 0
    entry_signal_time: datetime
    entry_order_time: datetime
    entry_fill_time: datetime
    updated_at: datetime

    @property
    def market_notional(self) -> float:
        return self.qty * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        if self.side == "long":
            return (self.current_price - self.avg_entry_price) * self.qty
        return (self.avg_entry_price - self.current_price) * self.qty


class VirtualOrderRecord(BaseModel):
    """Simulated order with mandatory signal/order/fill timestamps and manual approval."""

    order_id: str
    sleeve_id: str
    symbol: str
    market: str = "us_equity"
    side: OrderSide
    intent: OrderIntent
    order_type: OrderType = "market"
    fractional: bool = False
    requested_qty: float
    filled_qty: float = 0.0
    remaining_qty: float
    limit_price: float | None = None
    stop_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    max_hold_bars: int | None = None
    status: VirtualOrderStatus = VirtualOrderStatus.PENDING_APPROVAL
    rejection_reason: str | None = None
    cancel_reason: str | None = None
    approved_by: str | None = None
    approved_at: datetime | None = None
    signal_time: datetime
    order_time: datetime
    first_fill_time: datetime | None = None
    last_fill_time: datetime | None = None
    avg_fill_price: float | None = None
    total_tx_cost: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    simulated_execution: Literal[True] = True
    execution_source: Literal["SIMULATED_PAPER_ORDER"] = "SIMULATED_PAPER_ORDER"
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True


class VirtualExecutionFill(BaseModel):
    """Immutable simulated fill / partial-fill record."""

    fill_id: str
    order_id: str
    sleeve_id: str
    symbol: str
    market: str
    side: OrderSide
    intent: OrderIntent
    qty: float
    remaining_qty_after: float
    reference_price: float
    fill_price: float
    is_partial: bool = False
    gap_applied: bool = False
    commission_cost: float = 0.0
    spread_cost: float = 0.0
    slippage_cost: float = 0.0
    india_stt_cost: float = 0.0
    fx_conv_cost: float = 0.0
    total_tx_cost: float = 0.0
    realized_pnl_gross: float = 0.0
    realized_pnl_net: float = 0.0
    signal_time: datetime
    order_time: datetime
    fill_time: datetime
    execution_source: Literal["SIMULATED_PAPER_FILL"] = "SIMULATED_PAPER_FILL"
    note: str = "Simulated paper fill — not a live broker execution."


class VirtualClosedTradeRecord(BaseModel):
    """Completed trade slice (full close, partial exit, or short-cap auto-trim)."""

    trade_id: str
    position_id: str
    sleeve_id: str
    symbol: str
    market: str
    side: PositionSide
    qty: float
    raw_entry_price: float
    avg_entry_price: float
    raw_exit_price: float
    exit_fill_price: float
    gross_pnl: float
    base_cost: float
    india_stt_cost: float
    fx_conv_cost: float
    borrow_cost: float
    total_cost: float
    net_pnl: float
    exit_reason: str
    entry_signal_time: datetime
    entry_order_time: datetime
    entry_fill_time: datetime
    exit_fill_time: datetime
    execution_source: Literal["SIMULATED_PAPER_FILL"] = "SIMULATED_PAPER_FILL"


class ShortTrimEventRecord(BaseModel):
    """Audit record for every automatic mark-to-market short exposure reduction."""

    trim_id: str
    sleeve_id: str
    symbol: str
    market: str
    trigger_reason: TrimTriggerReason
    trim_qty: float
    reference_price: float
    fill_price: float
    tx_cost: float
    pre_short_pct: float
    post_short_pct: float
    pre_free_cash: float
    post_free_cash: float
    timestamp: datetime
    execution_source: Literal["SIMULATED_PAPER_FILL"] = "SIMULATED_PAPER_FILL"


class VirtualAuditEvent(BaseModel):
    """Structured append-only operational & safety audit event."""

    event_id: str
    timestamp: datetime
    event_type: str
    sleeve_id: str | None = None
    symbol: str | None = None
    severity: Literal["info", "warning", "critical"] = "info"
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None


class EquitySnapshot(BaseModel):
    """Point-in-time checkpoint for equity curve, short-cap usage, and cash interest."""

    snapshot_id: str
    timestamp: datetime
    trading_equity: float
    total_free_cash: float
    total_locked_collateral: float
    total_cash_interest: float
    gross_exposure_pct: float
    net_exposure_pct: float
    max_sleeve_short_pct: float
    drawdown_pct: float
    tbill_annual_rate_pct: float
    reconcile_error: float
    sleeve_equities: dict[str, float] = Field(default_factory=dict)
    sleeve_short_pcts: dict[str, float] = Field(default_factory=dict)


class BrokerNettedExposureRow(BaseModel):
    """Broker-level netted symbol view showing virtual opposing legs stay un-netted."""

    symbol: str
    virtual_long_qty: float
    virtual_short_qty: float
    broker_net_qty: float
    long_sleeves: list[str]
    short_sleeves: list[str]
    has_opposing_virtual_legs: bool
    gross_virtual_notional: float
    net_broker_notional: float


class CandidateSignal(BaseModel):
    """Read-only strategy signal produced by the frozen seven-sleeve signal adapter."""

    sleeve_id: str
    symbol: str
    market: str
    action: Literal["enter_long", "enter_short", "exit_long", "exit_short"]
    signal_time: datetime
    reference_close: float
    stop_loss: float | None = None
    take_profit: float | None = None
    max_hold_bars: int | None = None
    atr_14: float | None = None
    signal_strength: float = 0.0
    reason: str = ""
    auto_submitted: Literal[False] = False


SignalOutcome = Literal[
    "detected_only",
    "proposed",
    "skipped_duplicate",
    "blocked_or_rejected",
]


class PollRunRecord(BaseModel):
    """Persisted metadata summary for a single controlled signal poll run."""

    poll_id: str
    polled_at: datetime
    mode: Literal["dry_run", "propose_only"]
    symbols_requested: int
    symbols_loaded: int
    symbols_failed: int
    tbill_annual_rate_pct: float | None = None
    signals_total: int = 0
    signals_by_sleeve: dict[str, int] = Field(default_factory=dict)
    proposals_submitted: int = 0
    proposals_skipped_duplicate: int = 0
    proposals_blocked_or_rejected: int = 0
    mtm_trims_triggered: int = 0
    reconcile_all_ok: bool = True
    notes: list[str] = Field(default_factory=list)


class PersistedSignalRecord(BaseModel):
    """Persisted candidate signal linked to its poll run (distinct from orders/fills)."""

    signal_id: str
    poll_id: str
    sleeve_id: str
    symbol: str
    market: str
    action: Literal["enter_long", "enter_short", "exit_long", "exit_short"]
    signal_time: datetime
    reference_close: float
    stop_loss: float | None = None
    take_profit: float | None = None
    max_hold_bars: int | None = None
    atr_14: float | None = None
    signal_strength: float = 0.0
    reason: str = ""
    auto_submitted: Literal[False] = False
    signal_outcome: SignalOutcome = "detected_only"
    proposal_order_id: str | None = None
    recorded_at: datetime


class ReconciliationReport(BaseModel):
    """Strict invariant and double-entry reconciliation report."""

    checked_at: datetime
    all_ok: bool
    initial_capital: float
    trading_equity: float
    sum_sleeve_equity: float
    rounding_reserve_cash: float
    total_realized_trading_pnl: float
    total_unrealized_pnl: float
    total_cash_interest_separate: float
    trading_equity_reconcile_err: float
    trade_ledger_reconcile_err: float
    negative_cash_sleeves: list[str]
    short_cap_breach_sleeves: list[str]
    collateral_mismatch_sleeves: list[str]
    reserve_warning_sleeves: list[str]
    opposing_virtual_symbols: list[str]
    checks: dict[str, bool]
