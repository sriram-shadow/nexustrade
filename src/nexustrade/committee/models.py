"""Structured models for Phase 7 Four-Agent AI Committee and evaluation."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class CommitteeVerdict(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class CommitteeRole(StrEnum):
    # Legacy Phase 7 perspectives (preserved for backward compatibility).
    FUNDAMENTAL_VALUE = "fundamental_value"
    TECHNICAL_ANALYSIS = "technical_analysis"
    MOMENTUM_TREND = "momentum_trend"
    RISK_CHALLENGE = "risk_challenge"
    # Specialised four-role staged review architecture.
    MARKET_ANALYST = "market_analyst"
    INDEPENDENT_CRITIC = "independent_critic"
    RISK_REVIEWER = "risk_reviewer"
    DECISION_REVIEWER = "decision_reviewer"


class AgentCallStatus(StrEnum):
    SUCCEEDED = "succeeded"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    PROVIDER_ERROR = "provider_error"
    MALFORMED_OUTPUT = "malformed_output"
    COOLDOWN_SKIPPED = "cooldown_skipped"


class TokenUsage(BaseModel):
    """Provider-reported token consumption; never estimated when unavailable."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    usage_available: bool = False


class AgentMemberConfig(BaseModel):
    """Configuration for one seat on the four-agent committee."""

    agent_name: str
    role: CommitteeRole
    channel: str = "fast"
    provider: str = ""
    model: str = ""
    upstream_provider: str = ""
    fallback_provider: str = ""
    fallback_model: str = ""
    fallback_channel: str = "fast"
    fallback_upstream_provider: str = ""
    stage: Literal[1, 2] = 1
    llm_overrides: dict[str, Any] = Field(default_factory=dict)
    weight: float = 1.0

    @field_validator("agent_name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("agent_name must not be empty")
        return clean

    @field_validator("weight")
    @classmethod
    def _positive_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Agent weight must be positive and finite")
        return float(value)


def default_four_agent_members() -> list[AgentMemberConfig]:
    """Default four independent committee perspectives reusing NexusTrade personas."""
    return [
        AgentMemberConfig(
            agent_name="warren_buffett",
            role=CommitteeRole.FUNDAMENTAL_VALUE,
            channel="fast",
        ),
        AgentMemberConfig(
            agent_name="technical_analyst",
            role=CommitteeRole.TECHNICAL_ANALYSIS,
            channel="fast",
        ),
        AgentMemberConfig(
            agent_name="stanley_druckenmiller",
            role=CommitteeRole.MOMENTUM_TREND,
            channel="fast",
        ),
        AgentMemberConfig(
            agent_name="trade_quality_analyst",
            role=CommitteeRole.RISK_CHALLENGE,
            channel="fast",
        ),
    ]


class CommitteeConfig(BaseModel):
    """Operational and quorum parameters for the Four-Agent AI Committee."""

    agents: list[AgentMemberConfig] = Field(default_factory=default_four_agent_members)
    timeout_seconds: float = 15.0
    max_retries: int = 1
    retry_backoff_seconds: float = 0.25
    cooldown_threshold: int = 2
    cooldown_seconds: float = 60.0
    min_valid_agents: int = 3
    min_confidence: float = 0.5
    allow_fallback: bool = False
    require_all_four_roles: bool = True
    # Two-stage review & concurrency controls (opt-in so legacy 4-agent callers stay unchanged).
    staged_review_enabled: bool = False
    escalation_min_confidence: float = 0.65
    escalation_on_disagreement: bool = True
    escalation_on_partial_evidence: bool = True
    escalation_on_risk_flags: bool = True
    max_concurrency: int = 2
    respect_retry_after: bool = True
    max_short_retry_after_seconds: float = 5.0

    @field_validator("max_concurrency")
    @classmethod
    def _val_concurrency(cls, value: int) -> int:
        if value < 1 or value > 8:
            raise ValueError("max_concurrency must be between 1 and 8")
        return value

    @field_validator("escalation_min_confidence")
    @classmethod
    def _val_esc_conf(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError("escalation_min_confidence must be in [0, 1]")
        return float(value)

    @field_validator("max_short_retry_after_seconds")
    @classmethod
    def _val_short_ra(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("max_short_retry_after_seconds must be >= 0 and finite")
        return float(value)

    @field_validator("timeout_seconds")
    @classmethod
    def _val_timeout(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("timeout_seconds must be > 0")
        return float(value)

    @field_validator("max_retries")
    @classmethod
    def _val_retries(cls, value: int) -> int:
        if not (0 <= value <= 3):
            raise ValueError("max_retries must be between 0 and 3")
        return value

    @field_validator("retry_backoff_seconds", "cooldown_seconds")
    @classmethod
    def _val_nonneg(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Timing parameters must be >= 0 and finite")
        return float(value)

    @field_validator("cooldown_threshold", "min_valid_agents")
    @classmethod
    def _val_pos_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Counts must be >= 1")
        return value

    @field_validator("min_confidence")
    @classmethod
    def _val_conf(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError("min_confidence must be in [0, 1]")
        return float(value)

    def model_post_init(self, __context: object) -> None:
        if len(self.agents) != 4:
            raise ValueError(
                f"Four-agent committee requires exactly 4 agents, got {len(self.agents)}"
            )
        if self.min_valid_agents > len(self.agents):
            raise ValueError("min_valid_agents cannot exceed number of committee agents")
        if self.require_all_four_roles:
            roles = {a.role for a in self.agents}
            if len(roles) != 4:
                raise ValueError(
                    "All four CommitteeRole perspectives must be represented distinctly"
                )


class CommitteeEvidencePacket(BaseModel):
    """Identical factual market evidence provided to every committee member."""

    case_id: str
    symbol: str
    market: str
    as_of: datetime
    current_price: float | None = None
    timeframe_candles: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    fundamentals: dict[str, Any] = Field(default_factory=dict)
    market_context: dict[str, Any] | None = None
    candidate: dict[str, Any] | None = None
    missing_fields: list[str] = Field(default_factory=list)
    evidence_quality: Literal["complete", "partial", "insufficient"] = "complete"


class AgentOpinion(BaseModel):
    """Structured per-agent verdict or explicit non-voting failure record."""

    agent_name: str
    role: CommitteeRole
    provider: str
    model: str
    upstream_provider: str = ""
    stage: int = 1
    fallback_used: bool = False
    fallback_from_provider: str | None = None
    fallback_from_model: str | None = None
    status: AgentCallStatus
    verdict: CommitteeVerdict | None = None
    confidence: float | None = None
    confidence_note: str = (
        "Model-reported/self-assessed confidence; not calibrated against historical outcomes."
    )
    supporting_evidence: list[str] = Field(default_factory=list)
    counter_evidence: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    reasoning: str = ""
    latency_ms: float = 0.0
    attempts: int = 1
    recovered_from_cooldown: bool = False
    deferred_reason: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    error_detail: str | None = None


class ProviderHealthSnapshot(BaseModel):
    """Reliability, cooldown, latency, and reported-usage telemetry per provider/model."""

    provider_key: str
    provider: str
    model: str
    total_calls: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    timeouts: int = 0
    malformed_outputs: int = 0
    consecutive_failures: int = 0
    cooldown_triggers: int = 0
    recoveries: int = 0
    cooldown_active: bool = False
    cooldown_until: datetime | None = None
    avg_latency_ms: float | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    usage_reported_calls: int = 0


class CommitteeDecision(BaseModel):
    """Transparent multi-agent committee synthesis (strictly advisory)."""

    decision_id: str
    case_id: str
    symbol: str
    market: str
    as_of: datetime
    verdict: CommitteeVerdict
    confidence: float
    confidence_note: str = (
        "Aggregated from model-reported self-assessed confidences; not calibrated accuracy."
    )
    consensus_ratio: float
    valid_agent_count: int
    failed_agent_count: int
    insufficient_data_count: int
    buy_votes: list[str] = Field(default_factory=list)
    sell_votes: list[str] = Field(default_factory=list)
    hold_votes: list[str] = Field(default_factory=list)
    insufficient_votes: list[str] = Field(default_factory=list)
    failed_agents: list[str] = Field(default_factory=list)
    disagreement_detected: bool = False
    disagreement_summary: str = ""
    evidence_quality: Literal["complete", "partial", "insufficient"] = "complete"
    review_mode: Literal["full_four", "staged_stage1", "staged_escalated"] = "full_four"
    escalated: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    distinct_upstream_providers: list[str] = Field(default_factory=list)
    independent_provider_count: int = 0
    correlated_provider_warning: str = ""
    deferred_models: list[str] = Field(default_factory=list)
    invoked_agents: list[str] = Field(default_factory=list)
    skipped_agents: list[str] = Field(default_factory=list)
    opinions: list[AgentOpinion] = Field(default_factory=list)
    summary_reasoning: str = ""
    provider_health: dict[str, ProviderHealthSnapshot] = Field(default_factory=dict)
    advisory_only: bool = True
    risk_engine_final_veto: bool = True
    paper_only: bool = True
    manual_approval_required: bool = True
    orders_created: int = 0
