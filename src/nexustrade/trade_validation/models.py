"""Models and validated configuration for Phase 8 Trade Setup Validation."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from nexustrade.committee.models import AgentOpinion, CommitteeVerdict
from nexustrade.context.models import DEFAULT_STALE_AGE_SECONDS
from nexustrade.strategy.base import TIMEFRAME_SECONDS


class SetupValidationStatus(StrEnum):
    VALID = "VALID"
    INVALID = "INVALID"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class EntryOrderType(StrEnum):
    MARKET = "market"
    LIMIT_ZONE = "limit_zone"


class CheckSeverity(StrEnum):
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"


class ValidationCheckRecord(BaseModel):
    """Individual deterministic check result preserved in validation audit."""

    check_name: str
    status: CheckSeverity
    detail: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class ProfitTarget(BaseModel):
    """Realistic structural profit target with gross and net reward/risk."""

    label: str
    price: float
    partial_exit_pct: float = 1.0
    source: str
    gross_reward: float
    gross_rr: float
    net_reward: float | None = None
    net_rr: float | None = None


class StructuralStopPlan(BaseModel):
    """Objective structural stop-loss anchored to market structure + volatility buffer."""

    stop_loss_price: float
    structure_anchor: float
    structure_source: str
    volatility_buffer: float = 0.0
    atr_used: float | None = None
    distance: float
    risk_pct: float
    explanation: str


class CostEstimate(BaseModel):
    """Explicit transaction cost breakdown; marks unavailable inputs instead of assuming zero."""

    commission_pct: float | None = None
    spread_pct: float | None = None
    slippage_pct: float | None = None
    other_cost_pct: float = 0.0
    cost_data_available: bool = False
    per_unit_round_trip_cost: float | None = None
    estimated_total_cost: float | None = None
    notes: list[str] = Field(default_factory=list)


class PositionSizingPlan(BaseModel):
    """Position sizing summary computed only when portfolio & stop inputs exist."""

    sizing_inputs_available: bool = False
    sizing_model: str | None = None
    portfolio_value: float | None = None
    risk_per_trade_pct: float | None = None
    risk_budget_amount: float | None = None
    estimated_quantity: float | None = None
    quantity_step: float | None = None
    minimum_quantity: float | None = None
    estimated_notional: float | None = None
    estimated_max_loss: float | None = None
    notes: list[str] = Field(default_factory=list)


class CommitteeSummaryForSetup(BaseModel):
    """Preserved Phase 7 committee record attached in advisory mode only."""

    verdict: CommitteeVerdict
    confidence: float
    confidence_note: str
    valid_agent_count: int
    failed_agent_count: int
    insufficient_data_count: int
    failed_agents: list[str] = Field(default_factory=list)
    disagreement_detected: bool
    disagreement_summary: str
    opinions: list[AgentOpinion] = Field(default_factory=list)
    review_mode: str = "full_four"
    escalated: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    invoked_agents: list[str] = Field(default_factory=list)
    skipped_agents: list[str] = Field(default_factory=list)
    distinct_upstream_providers: list[str] = Field(default_factory=list)
    independent_provider_count: int = 0
    correlated_provider_warning: str = ""
    deferred_models: list[str] = Field(default_factory=list)
    advisory_only: bool = True


class SetupValidationConfig(BaseModel):
    """Configurable thresholds for objective trade setup validation."""

    min_candles: int = 20
    max_stale_age_seconds: dict[str, int] = Field(
        default_factory=lambda: dict(DEFAULT_STALE_AGE_SECONDS)
    )
    atr_stop_buffer_mult: float = 0.35
    min_stop_distance_pct: float = 0.001
    max_stop_distance_pct: float = 0.15
    min_net_reward_risk: float = 1.0
    max_entry_deviation_atr: float = 1.5
    max_entry_deviation_pct: float = 0.05
    max_targets: int = 3
    reject_on_committee_conflict: bool = True
    require_committee: bool = False
    allow_missing_cost_profile_review: bool = True
    default_risk_pct: float = 0.01

    @field_validator("min_candles", "max_targets")
    @classmethod
    def _pos_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Counts must be >= 1")
        return value

    @field_validator(
        "atr_stop_buffer_mult",
        "min_stop_distance_pct",
        "max_stop_distance_pct",
        "min_net_reward_risk",
        "max_entry_deviation_atr",
        "max_entry_deviation_pct",
        "default_risk_pct",
    )
    @classmethod
    def _finite_pos(cls, value: float, info: Any) -> float:
        if not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite")
        if info.field_name == "atr_stop_buffer_mult":
            if value < 0.0:
                raise ValueError("atr_stop_buffer_mult must be >= 0")
        elif value <= 0.0:
            raise ValueError(f"{info.field_name} must be > 0")
        return float(value)

    def model_post_init(self, __context: object) -> None:
        if self.min_stop_distance_pct >= self.max_stop_distance_pct:
            raise ValueError("min_stop_distance_pct must be < max_stop_distance_pct")
        if self.default_risk_pct > 0.10:
            raise ValueError("default_risk_pct must not exceed 0.10 (10%)")
        for tf, age in self.max_stale_age_seconds.items():
            if tf not in TIMEFRAME_SECONDS:
                raise ValueError(f"Unsupported timeframe in max_stale_age_seconds: {tf!r}")
            if age < 0:
                raise ValueError(f"max_stale_age_seconds[{tf!r}] must be >= 0")


class ValidatedTradePlan(BaseModel):
    """Complete objective trade setup validation record (advisory/plan only)."""

    plan_id: str
    validated_at: datetime
    as_of: datetime
    status: SetupValidationStatus
    symbol: str
    market: str
    direction: Literal["LONG", "SHORT"]
    timeframe: str
    strategy_name: str | None = None
    strategy_config_id: str | None = None
    strategy_config_version: str | None = None
    strategy_params_snapshot: dict[str, Any] = Field(default_factory=dict)
    entry_type: EntryOrderType = EntryOrderType.MARKET
    entry_price: float | None = None
    entry_zone: tuple[float, float] | None = None
    stop_loss: StructuralStopPlan | None = None
    targets: list[ProfitTarget] = Field(default_factory=list)
    overall_gross_rr: float | None = None
    overall_net_rr: float | None = None
    costs: CostEstimate = Field(default_factory=CostEstimate)
    position_sizing: PositionSizingPlan = Field(default_factory=PositionSizingPlan)
    committee: CommitteeSummaryForSetup | None = None
    invalidation_conditions: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    checks: list[ValidationCheckRecord] = Field(default_factory=list)
    source_timestamps: dict[str, Any] = Field(default_factory=dict)
    data_provenance: list[str] = Field(default_factory=list)
    summary: str = ""
    paper_only: bool = True
    manual_approval_required: bool = True
    orders_created: int = 0
