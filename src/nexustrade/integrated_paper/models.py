"""Data models and non-overridable safety locks for integrated paper evaluation."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nexustrade.virtual_sleeves.models import (
    SEVEN_SLEEVES,
    V221_INITIAL_CAPITAL,
    V221_SLEEVE_CAPITAL,
)

DEFAULT_INTEGRATED_DB_PATH = Path(
    ".nexustrade/integrated_paper/integrated_paper_ledger.sqlite3"
)
# Conservative default additive News Trading allocation (~10% of combined capital):
# preserves V2.3's exact 7 * $14,285.71 + $0.03 = $100,000.00 untouched while giving
# News Trading an explicit, isolated $11,111.11 sleeve inside a $111,111.11 portfolio.
DEFAULT_NEWS_ALLOCATION_USD: float = 11_111.11
DEFAULT_COMBINED_INITIAL_CAPITAL: float = round(
    V221_INITIAL_CAPITAL + DEFAULT_NEWS_ALLOCATION_USD, 2
)


class AllocationMode(StrEnum):
    """Explicit configurable capital allocation policy mode."""

    ADDITIVE = "additive"
    FIXED_CAP = "fixed_cap"


class ReservationStatus(StrEnum):
    """Lifecycle states for atomic SQLite capital reservations."""

    RESERVED = "reserved"
    COMMITTED = "committed"
    RELEASED = "released"
    CANCELLED = "cancelled"


class IntegratedProposalStatus(StrEnum):
    """Lifecycle states for unified manual-approval paper proposals."""

    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    BLOCKED_BY_RISK = "blocked_by_risk"


OriginType = Literal["virtual_sleeve", "news_trading"]
ConflictSeverity = Literal["info", "warning", "block"]
ConflictType = Literal[
    "same_symbol_same_dir",
    "opposing_sleeves",
    "news_vs_sleeve",
    "multi_news_same_symbol",
    "instrument_concentration",
    "sector_concentration",
    "correlated_cluster",
    "gross_exposure",
    "net_exposure",
    "capital_insufficient",
    "duplicate_order",
    "invalid_market_data",
    "invalid_stop_loss",
    "safety_lock",
    "news_position_limit",
]


class IntegratedCapitalPolicy(BaseModel):
    """Explicit, configurable capital allocation policy preserving all 7 V2.3 sleeves.

    Default conservative policy (``ADDITIVE``):
      - All 7 V2.3 sleeves keep exact frozen V2.2.1 B1 allocation:
        7 × $14,285.71 + $0.03 rounding reserve = $100,000.00.
      - News Trading receives an explicit isolated allocation: $11,111.11 (10.0% of
        combined $111,111.11 portfolio capital).
      - Total allocated capital never exceeds portfolio_initial_capital.

    Optional ``FIXED_CAP`` mode:
      - Carves News Trading out of a fixed portfolio_initial_capital (e.g. $100,000.00)
        and explicitly divides the remainder across the 7 sleeves without silently
        changing V2.3's standalone configuration.
    """

    model_config = ConfigDict(extra="forbid")

    mode: AllocationMode = AllocationMode.ADDITIVE
    sleeve_ids: tuple[str, ...] = SEVEN_SLEEVES
    v23_sleeve_capital: float = V221_SLEEVE_CAPITAL
    v23_initial_capital: float = V221_INITIAL_CAPITAL
    news_initial_capital: float = DEFAULT_NEWS_ALLOCATION_USD
    news_capital_pct_cap: float = 0.30
    fixed_portfolio_capital: float | None = None
    fixed_news_capital_pct: float = 0.10

    @field_validator(
        "v23_sleeve_capital",
        "v23_initial_capital",
        "news_initial_capital",
        "news_capital_pct_cap",
        "fixed_news_capital_pct",
    )
    @classmethod
    def _val_finite_nonneg(cls, v: float, info: Any) -> float:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{info.field_name} must be finite and >= 0")
        return float(v)

    @model_validator(mode="after")
    def _validate_policy(self) -> IntegratedCapitalPolicy:
        if not self.sleeve_ids:
            raise ValueError("sleeve_ids must not be empty.")
        if self.news_capital_pct_cap > 0.50:
            raise ValueError("news_capital_pct_cap must not exceed 0.50 (conservative bound).")
        if self.mode == AllocationMode.ADDITIVE:
            if self.v23_sleeve_capital <= 0 or self.v23_initial_capital <= 0:
                raise ValueError("V2.3 capital values must be positive.")
            sleeves_sum = self.v23_sleeve_capital * len(self.sleeve_ids)
            if sleeves_sum > self.v23_initial_capital + 1e-6:
                raise ValueError("Sum of V2.3 sleeve allocations exceeds v23_initial_capital.")
            total = self.portfolio_initial_capital
            if total > 0 and (self.news_initial_capital / total) > self.news_capital_pct_cap + 1e-9:
                raise ValueError(
                    f"News allocation ({self.news_initial_capital / total:.1%}) exceeds "
                    f"news_capital_pct_cap ({self.news_capital_pct_cap:.1%})."
                )
        else:
            if (
                self.fixed_portfolio_capital is None
                or not math.isfinite(self.fixed_portfolio_capital)
                or self.fixed_portfolio_capital <= 0
            ):
                raise ValueError("fixed_portfolio_capital must be positive in FIXED_CAP mode.")
            if not (0.0 <= self.fixed_news_capital_pct <= self.news_capital_pct_cap):
                raise ValueError(
                    "fixed_news_capital_pct must be within [0.0, news_capital_pct_cap]."
                )
        return self

    @property
    def effective_v23_sleeve_capital(self) -> float:
        if self.mode == AllocationMode.ADDITIVE:
            return self.v23_sleeve_capital
        assert self.fixed_portfolio_capital is not None
        rem = self.fixed_portfolio_capital - self.effective_news_capital
        return math.floor((rem / len(self.sleeve_ids)) * 100.0) / 100.0

    @property
    def effective_v23_capital(self) -> float:
        if self.mode == AllocationMode.ADDITIVE:
            return self.v23_initial_capital
        assert self.fixed_portfolio_capital is not None
        return round(self.fixed_portfolio_capital - self.effective_news_capital, 2)

    @property
    def effective_news_capital(self) -> float:
        if self.mode == AllocationMode.ADDITIVE:
            return self.news_initial_capital
        assert self.fixed_portfolio_capital is not None
        return round(self.fixed_portfolio_capital * self.fixed_news_capital_pct, 2)

    @property
    def portfolio_initial_capital(self) -> float:
        if self.mode == AllocationMode.ADDITIVE:
            return round(self.v23_initial_capital + self.news_initial_capital, 2)
        assert self.fixed_portfolio_capital is not None
        return round(self.fixed_portfolio_capital, 2)

    @property
    def rounding_reserve_cash(self) -> float:
        allocated = (
            self.effective_v23_sleeve_capital * len(self.sleeve_ids)
            + self.effective_news_capital
        )
        rem = self.portfolio_initial_capital - allocated
        return max(round(rem, 6), 0.0)

    def news_allocation_pct(self) -> float:
        tot = self.portfolio_initial_capital
        return (self.effective_news_capital / tot * 100.0) if tot > 0 else 0.0

    def allocation_map(self) -> dict[str, float]:
        out = {sid: self.effective_v23_sleeve_capital for sid in self.sleeve_ids}
        out["news_trading"] = self.effective_news_capital
        return out


class IntegratedPaperConfig(BaseModel):
    """Unified configuration with hard portfolio risk caps and safety invariants."""

    model_config = ConfigDict(extra="forbid")

    capital_policy: IntegratedCapitalPolicy = Field(default_factory=IntegratedCapitalPolicy)

    # Portfolio-level risk coordination limits (AI committee CANNOT override these)
    max_portfolio_gross_exposure_pct: float = 200.0
    max_portfolio_net_exposure_pct: float = 120.0
    max_instrument_gross_pct: float = 35.0
    max_sector_gross_pct: float = 60.0
    max_correlated_cluster_gross_pct: float = 65.0
    max_correlation_threshold: float = 0.80
    max_news_position_pct_of_news: float = 15.0
    max_news_open_positions: int = 8
    max_news_stop_distance_pct: float = 0.25
    min_news_committee_confidence: float = 0.50
    max_news_context_age_seconds: float = 3600.0
    max_news_thesis_age_hours: float = 24.0
    block_duplicate_news_same_symbol: bool = True

    # Default operational posture: paused, manual approval mandatory, live disabled
    default_paused: bool = True

    # Non-overridable safety locks
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    cross_strategy_duplicate_suppression: Literal[False] = False
    allow_cross_sleeve_borrowing: Literal[False] = False
    news_committee_required: Literal[True] = True
    allow_routine_strategy_committee: Literal[False] = False

    @field_validator(
        "max_portfolio_gross_exposure_pct",
        "max_portfolio_net_exposure_pct",
        "max_instrument_gross_pct",
        "max_sector_gross_pct",
        "max_correlated_cluster_gross_pct",
        "max_news_position_pct_of_news",
    )
    @classmethod
    def _val_pos_pct(cls, v: float, info: Any) -> float:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{info.field_name} must be finite and > 0")
        return float(v)

    @field_validator("max_correlation_threshold", "min_news_committee_confidence")
    @classmethod
    def _val_unit(cls, v: float, info: Any) -> float:
        if not math.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError(f"{info.field_name} must be in [0.0, 1.0]")
        return float(v)


class IntegratedControlState(BaseModel):
    """Authoritative control state mirrored across coordinator, V2.3, and News."""

    portfolio_id: str = "nexustrade_integrated_paper_v1"
    created_at: datetime
    updated_at: datetime
    paused: bool = True
    pause_reason: str = "Initial integrated state — manual resume required."
    paused_by: str = "system_init"
    kill_switch_active: bool = False
    kill_switch_reason: str | None = None
    kill_switch_at: datetime | None = None
    last_cycle_at: datetime | None = None
    last_mark_at: datetime | None = None
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_enabled: Literal[False] = False


class CapitalReservationRecord(BaseModel):
    """Atomic SQLite capital reservation tied to a single proposal/origin."""

    reservation_id: str
    idempotency_key: str
    origin_type: OriginType
    origin_id: str
    event_id: str | None = None
    thesis_id: str | None = None
    order_id: str | None = None
    symbol: str
    market: str
    side: Literal["buy", "sell"]
    reserved_usd: float
    committed_usd: float = 0.0
    status: ReservationStatus = ReservationStatus.RESERVED
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None
    note: str = ""


class ConflictFinding(BaseModel):
    """Detected cross-sleeve, news-vs-strategy, concentration, or correlation interaction."""

    conflict_type: ConflictType
    severity: ConflictSeverity
    symbol: str
    participants: list[str] = Field(default_factory=list)
    detail: str
    blocking: bool = False
    metric_value: float | None = None
    limit_value: float | None = None


class RiskAssessmentRecord(BaseModel):
    """Persisted portfolio-level risk check result for a candidate opportunity."""

    assessment_id: str
    timestamp: datetime
    origin_type: OriginType
    origin_id: str
    symbol: str
    market: str
    intent: str
    proposed_notional: float
    allowed: bool
    findings: list[ConflictFinding] = Field(default_factory=list)
    portfolio_gross_pct_after: float = 0.0
    portfolio_net_pct_after: float = 0.0
    instrument_gross_pct_after: float = 0.0
    sector: str = "other"
    sector_gross_pct_after: float = 0.0
    ai_committee_override_attempted: bool = False


class IntegratedProposalRecord(BaseModel):
    """Unified manual-approval paper proposal with full sleeve/event/committee lineage."""

    proposal_id: str
    idempotency_key: str
    cycle_id: str | None = None
    origin_type: OriginType
    origin_id: str
    event_id: str | None = None
    thesis_id: str | None = None
    committee_review_id: str | None = None
    evidence_snapshot_hash: str | None = None
    underlying_order_id: str | None = None
    reservation_id: str | None = None
    symbol: str
    market: str
    side: Literal["buy", "sell"]
    intent: Literal["enter_long", "enter_short", "exit_long", "exit_short"]
    qty: float
    filled_qty: float = 0.0
    reference_price: float
    stop_loss: float | None = None
    take_profit: float | None = None
    estimated_notional: float
    status: IntegratedProposalStatus = IntegratedProposalStatus.PENDING_APPROVAL
    conflict_findings: list[ConflictFinding] = Field(default_factory=list)
    rejection_reason: str | None = None
    approved_by: str | None = None
    approved_at: datetime | None = None
    avg_fill_price: float | None = None
    total_tx_cost: float = 0.0
    signal_time: datetime
    created_at: datetime
    updated_at: datetime
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True


class IntegratedCycleRunRecord(BaseModel):
    """Persisted record of one coordinated discovery -> analysis -> risk -> proposal cycle."""

    cycle_id: str
    started_at: datetime
    completed_at: datetime | None = None
    status: Literal["in_progress", "completed", "failed"] = "in_progress"
    worker_id: str = "coordinator"
    strategy_signals_detected: int = 0
    strategy_proposals_created: int = 0
    strategy_proposals_blocked: int = 0
    news_events_total: int = 0
    news_queue_processed: int = 0
    news_committee_reviewed: int = 0
    news_committee_approved: int = 0
    news_proposals_created: int = 0
    news_proposals_blocked: int = 0
    conflicts_info: int = 0
    conflicts_warning: int = 0
    conflicts_blocking: int = 0
    queue_items_recovered: int = 0
    reservations_expired: int = 0
    reconcile_all_ok: bool = True
    error_message: str | None = None
    notes: list[str] = Field(default_factory=list)


class IntegratedAuditEvent(BaseModel):
    """Append-only operational, conflict, reservation, and safety audit event."""

    audit_id: str
    timestamp: datetime
    event_type: str
    severity: Literal["info", "warning", "critical"] = "info"
    origin_type: OriginType | None = None
    origin_id: str | None = None
    symbol: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None


class IntegratedPortfolioSnapshot(BaseModel):
    """Consolidated mark-to-market snapshot spanning V2.3 sleeves + News Trading."""

    snapshot_id: str
    timestamp: datetime
    portfolio_initial_capital: float
    combined_trading_equity: float
    v23_trading_equity: float
    news_trading_equity: float
    combined_free_cash: float
    combined_reserved_usd: float
    combined_locked_collateral: float
    cash_interest_separate: float
    gross_exposure_pct: float
    net_exposure_pct: float
    drawdown_pct: float
    open_positions_v23: int
    open_positions_news: int
    pending_approvals: int
    reconcile_all_ok: bool


class IntegratedReconciliationReport(BaseModel):
    """Cross-ledger invariant and double-entry reconciliation report."""

    checked_at: datetime
    all_ok: bool
    portfolio_initial_capital: float
    allocated_v23_capital: float
    allocated_news_capital: float
    rounding_reserve_cash: float
    combined_trading_equity: float
    v23_reconcile_ok: bool
    news_reconcile_ok: bool
    capital_cap_ok: bool
    reservations_consistent: bool
    active_reserved_by_origin: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
