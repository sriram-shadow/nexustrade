"""Data models for the NexusTrade Intelligence-Led News Trading System.

Five separated responsibilities:
  A. News discovery & monitoring (bots detect; never decide direction)
  B. Intelligent event understanding & structured trade thesis
  C. Historical event analogues & market-reaction evidence (zero leakage)
  D. Four-AI committee review (challenge, counter-evidence, quorum)
  E. Supervised paper execution & risk management (manual approval mandatory)
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_NEWS_DB_PATH = Path(".nexustrade/news_trading/news_trading.sqlite3")

CORRELATION_DISCLAIMER = (
    "Statistical post-event price moves measure correlation, not proven causation. "
    "Concurrent macro shocks, sector flows, or overlapping news may confound attribution."
)


class EventCategory(StrEnum):
    EARNINGS = "earnings"
    CENTRAL_BANK = "central_bank"
    MACRO_INFLATION = "macro_inflation"
    GEOPOLITICS = "geopolitics"
    COMMODITY_GOLD = "commodity_gold"
    FOREX_MACRO = "forex_macro"
    M_AND_A = "m_and_a"
    REGULATORY = "regulatory"
    CORPORATE_ACTION = "corporate_action"
    GUIDANCE = "guidance"
    SECTOR_NEWS = "sector_news"
    GENERAL_MARKET = "general_market"


class MarketType(StrEnum):
    INDIA_EQUITY = "india_equity"
    US_EQUITY = "us_equity"
    PRECIOUS_METALS = "precious_metals"
    FOREX = "forex"
    COMMODITIES = "commodities"
    RATES = "rates"


TimestampQuality = Literal[
    "exact_exchange_release",
    "exact_provider_utc",
    "rss_pubdate_utc",
    "date_only_ambiguous",
]

TimestampPrecision = Literal[
    "minute_exact",
    "hour_approx",
    "date_only",
    "unknown",
]

ReactionType = Literal[
    "continuation",
    "reversal",
    "already_priced_in",
    "muted",
    "mixed",
    "insufficient_data",
]

SessionPhase = Literal["pre_market", "regular_session", "after_market", "unknown"]

EPSSurpriseQuality = Literal[
    "valid",
    "zero_estimate",
    "near_zero_estimate",
    "negative_estimate",
    "extreme_pct_flagged",
    "missing_estimate",
    "not_applicable",
]

DecisionDirection = Literal["long", "short", "abstain"]
DirectionalAssessment = Literal["bullish", "bearish", "mixed", "neutral", "uncertain"]
EntryRecommendation = Literal["ENTER_NOW", "WAIT_FOR_CONFIRMATION", "ABSTAIN"]
DataGranularity = Literal["intraday_1m", "intraday_5m", "intraday_15m", "daily_only"]

MarketConfirmationState = Literal[
    "strong_confirmed_move",
    "failed_gap",
    "fading_reaction",
    "delayed_reaction",
    "already_priced_in",
    "conflicting_behaviour",
    "insufficient_evidence",
]

AnalysisQueueStatus = Literal[
    "pending_analysis",
    "in_progress",
    "completed",
    "deferred_cooldown",
    "abstained",
    "failed",
]

CommitteeRecommendation = Literal[
    "APPROVE_FOR_MANUAL_REVIEW",
    "REJECT",
    "ABSTAIN",
    "DEFERRED",
]

OutcomeBucket = Literal[
    "true_positive",
    "false_positive",
    "true_negative_abstain",
    "missed_opportunity",
    "pending_outcome",
]

AITier = Literal["tier0_triage", "fast_rule", "fast_llm", "deep_llm", "committee", "abstained"]

SourceTier = Literal[
    "exchange_earnings",
    "exchange_filing",
    "sec_filing",
    "central_bank_official",
    "macro_official",
    "provider_news",
    "rss_news",
    "gdelt",
    "fixture",
]


class NewsEventRecord(BaseModel):
    """Normalized historical or live news event with full source provenance.

    Produced exclusively by discovery bots — carries materiality metadata only,
    NEVER a directional trading decision.
    """

    event_id: str
    content_hash: str
    dedup_group_id: str
    title: str
    summary: str = ""
    source_name: str
    source_url: str = ""
    source_tier: SourceTier
    license_note: str
    published_at: datetime
    ingested_at: datetime
    raw_published_at: str | None = None
    timestamp_quality: TimestampQuality
    timestamp_precision: TimestampPrecision = "unknown"
    category: EventCategory = EventCategory.GENERAL_MARKET
    primary_market: MarketType = MarketType.INDIA_EQUITY
    entities: list[str] = Field(default_factory=list)
    affected_symbols: list[str] = Field(default_factory=list)
    primary_symbol: str | None = None
    materiality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    source_reliability: float = Field(default=0.5, ge=0.0, le=1.0)
    eps_estimate: float | None = None
    eps_reported: float | None = None
    numeric_surprise_pct: float | None = None
    eps_surprise_quality: EPSSurpriseQuality = "not_applicable"
    eps_surprise_reliable: bool = True
    eps_surprise_note: str | None = None
    revision_of_event_id: str | None = None
    is_correction: bool = False
    is_duplicate_alias: bool = False
    raw_meta: dict[str, Any] = Field(default_factory=dict)


class EventRevisionRecord(BaseModel):
    """Append-only record of an update or correction linked to an earlier event."""

    revision_id: str
    original_event_id: str
    revised_event_id: str
    reason: str
    detected_at: datetime


class SourceReliabilityRecord(BaseModel):
    """Rolling operational reliability telemetry per news provider."""

    source_name: str
    total_runs: int = 0
    ok_runs: int = 0
    degraded_runs: int = 0
    unavailable_runs: int = 0
    total_fetched: int = 0
    total_inserted: int = 0
    total_duplicates: int = 0
    total_missing_ts: int = 0
    reliability_score: float = Field(default=0.5, ge=0.0, le=1.0)
    last_error: str | None = None
    updated_at: datetime


class IntradayBarRecord(BaseModel):
    """Archived event-window intraday OHLCV bar for forward validation."""

    symbol: str
    timeframe: Literal["1m", "5m", "15m"]
    ts_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    source: str = "yahoo"


class EventReactionRecord(BaseModel):
    """Measured causal pre-event context and post-event price/volume/volatility reaction."""

    reaction_id: str
    event_id: str
    symbol: str
    market: MarketType
    benchmark_symbol: str
    event_bar_date: str
    session_phase: SessionPhase = "unknown"
    reaction_start_utc: str | None = None
    first_tradable_session: str | None = None
    data_granularity: DataGranularity = "daily_only"
    pre_event_close: float
    entry_open: float | None = None
    gap_pct: float | None = None
    pre_event_drift_5d_pct: float | None = None
    pre_event_volatility_pct: float | None = None
    atr_14_pct: float | None = None
    immediate_return_pct: float | None = None
    intraday_return_pct: float | None = None
    end_of_session_return_pct: float | None = None
    next_session_return_pct: float | None = None
    vwap_delta_pct: float | None = None
    ret_15m_pct: float | None = None
    ret_1h_pct: float | None = None
    ret_1d_pct: float | None = None
    ret_3d_pct: float | None = None
    ret_5d_pct: float | None = None
    ret_10d_pct: float | None = None
    ret_20d_pct: float | None = None
    abnormal_ret_1d_pct: float | None = None
    abnormal_ret_5d_pct: float | None = None
    abnormal_ret_10d_pct: float | None = None
    abnormal_ret_20d_pct: float | None = None
    volume_ratio_20d: float | None = None
    volatility_ratio: float | None = None
    # Strictly historical pre-event context (safe for AI inputs).
    cross_market_pre_moves_5d: dict[str, float] = Field(default_factory=dict)
    # Post-event analysis ONLY — never pass to AI or decision logic!
    cross_market_moves_5d: dict[str, float] = Field(default_factory=dict)
    reaction_type: ReactionType = "insufficient_data"
    correlation_note: str = CORRELATION_DISCLAIMER
    measured_at: datetime


class HorizonDistribution(BaseModel):
    """Empirical distribution across strictly prior historical analogues."""

    horizon: str
    count: int
    mean_pct: float
    p10_pct: float
    p50_pct: float
    p90_pct: float
    positive_rate_pct: float


class AnalogueItem(BaseModel):
    """One strictly prior historical analogue paired with its realized outcome."""

    event_id: str
    published_at: str
    symbol: str | None = None
    category: str
    title: str
    similarity_score: float
    surprise_pct: float | None = None
    pre_drift_5d_pct: float | None = None
    gap_pct: float | None = None
    ret_1d_pct: float | None = None
    ret_5d_pct: float | None = None
    ret_10d_pct: float | None = None
    ret_20d_pct: float | None = None
    abnormal_ret_5d_pct: float | None = None
    volume_ratio_20d: float | None = None
    reaction_type: ReactionType = "insufficient_data"


class AnalogueEvidenceSummary(BaseModel):
    """Outcome-aware historical evidence distribution (zero future leakage)."""

    target_event_id: str
    count: int = 0
    count_with_outcomes: int = 0
    horizon_stats: dict[str, HorizonDistribution] = Field(default_factory=dict)
    continuation_rate_pct: float | None = None
    reversal_rate_pct: float | None = None
    already_priced_in_rate_pct: float | None = None
    muted_rate_pct: float | None = None
    avg_gap_pct: float | None = None
    avg_volume_ratio_20d: float | None = None
    analogues: list[AnalogueItem] = Field(default_factory=list)
    regime_match_note: str = ""
    data_coverage_note: str = ""
    uncertainty_note: str = ""


class MarketContextSnapshot(BaseModel):
    """Point-in-time market context & reaction-confirmation state."""

    as_of: datetime
    symbol: str
    market: MarketType
    benchmark_symbol: str
    sector_etf_symbol: str | None = None
    data_granularity: DataGranularity = "daily_only"
    price: float | None = None
    pre_event_close: float | None = None
    gap_pct: float | None = None
    intraday_change_pct: float | None = None
    pre_event_drift_5d_pct: float | None = None
    volume: float | None = None
    relative_volume_20d: float | None = None
    vwap: float | None = None
    vwap_delta_pct: float | None = None
    atr_14: float | None = None
    atr_14_pct: float | None = None
    realized_vol_20d_pct: float | None = None
    benchmark_ret_1d_pct: float | None = None
    benchmark_ret_5d_pct: float | None = None
    sector_etf_ret_5d_pct: float | None = None
    spread_proxy_bps: float | None = None
    cross_asset_pre_moves_5d: dict[str, float] = Field(default_factory=dict)
    competing_event_ids: list[str] = Field(default_factory=list)
    session_phase: SessionPhase = "unknown"
    event_published_at: str | None = None
    first_tradable_session: str | None = None
    reaction_start_utc: str | None = None
    confirmation_state: MarketConfirmationState = "insufficient_evidence"
    confirmation_notes: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)


class ReturnDistribution(BaseModel):
    """Defensible return uncertainty interval estimated from reasoning + analogues."""

    horizon_label: str = "5d"
    p10_pct: float
    p50_pct: float
    p90_pct: float
    basis_note: str = ""


class EventTradeThesis(BaseModel):
    """Complete structured intelligent event-analysis contract.

    Separates verified facts, assumptions, unknowns, causal reasoning, historical
    analogue distributions, market context, entry timing, and invalidation.
    """

    thesis_id: str
    event_id: str
    symbol: str | None = None
    affected_instruments: list[str] = Field(default_factory=list)
    category: EventCategory
    event_facts: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    causal_explanation: str
    direct_implications: list[str] = Field(default_factory=list)
    second_order_implications: list[str] = Field(default_factory=list)
    competing_explanations: list[str] = Field(default_factory=list)
    analogue_evidence: AnalogueEvidenceSummary | None = None
    market_context: MarketContextSnapshot | None = None
    directional_assessment: DirectionalAssessment = "uncertain"
    direction_decision: DecisionDirection = "abstain"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=1.0, ge=0.0, le=1.0)
    expected_return_dist: ReturnDistribution | None = None
    expected_duration_days: int | None = None
    entry_recommendation: EntryRecommendation = "ABSTAIN"
    entry_conditions: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)
    exit_considerations: list[str] = Field(default_factory=list)
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    continuation_risk: str = ""
    reversal_risk: str = ""
    already_priced_in_assessment: str = ""
    already_priced_in_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    abstain_reason: str | None = None
    decision_timestamp: datetime
    evidence_snapshot_hash: str
    parent_thesis_id: str | None = None
    thesis_version: int = 1
    confirmation_transition_note: str | None = None
    tier_used: AITier = "abstained"
    model_used: str = ""
    provider_used: str = ""
    latency_ms: float = 0.0
    error: str | None = None
    valid_for_evaluation: bool = True
    invalidation_reason: str | None = None


ConfirmationOutcome = Literal[
    "confirmed_enter_now",
    "still_waiting",
    "invalidated_abstain",
    "stale_data",
    "insufficient_data",
]


class ConfirmationCheckResult(BaseModel):
    """Immutable result of re-evaluating a WAIT_FOR_CONFIRMATION thesis."""

    parent_thesis_id: str
    event_id: str
    outcome: ConfirmationOutcome
    confirmation_state: MarketConfirmationState = "insufficient_evidence"
    reasons: list[str] = Field(default_factory=list)
    new_thesis: EventTradeThesis | None = None
    evidence_snapshot_hash: str
    checked_at: datetime


class PendingAnalysisItem(BaseModel):
    """Non-blocking analysis queue entry preventing retry storms during cooldowns."""

    queue_id: str
    event_id: str
    status: AnalysisQueueStatus = "pending_analysis"
    priority: float = Field(default=0.0, ge=0.0, le=1.0)
    attempts: int = 0
    max_attempts: int = 3
    worker_id: str | None = None
    claimed_at: datetime | None = None
    next_retry_at: datetime | None = None
    last_error: str | None = None
    last_provider: str | None = None
    last_model: str | None = None
    enqueued_at: datetime
    updated_at: datetime


class CommitteeReviewRecord(BaseModel):
    """Persisted Four-AI committee review challenging a structured event thesis."""

    review_id: str
    event_id: str
    thesis_id: str
    evidence_snapshot_hash: str | None = None
    symbol: str
    verdict: str
    recommendation: CommitteeRecommendation
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    consensus_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    valid_agents: int = 0
    failed_agents: int = 0
    disagreements: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
    opinions_json: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""
    latency_ms: float = 0.0
    reviewed_at: datetime


class ForecastEvaluationRecord(BaseModel):
    """Post-event learning & calibration record comparing thesis vs realized move."""

    eval_id: str
    event_id: str
    thesis_id: str
    symbol: str
    category: EventCategory
    market: MarketType
    decision_timestamp: datetime
    predicted_direction: DecisionDirection
    predicted_entry_rec: EntryRecommendation
    predicted_confidence: float
    predicted_p50_pct: float | None = None
    predicted_p10_pct: float | None = None
    predicted_p90_pct: float | None = None
    expected_duration_days: int | None = None
    predicted_priced_in_prob: float | None = None
    realized_ret_1d_pct: float | None = None
    realized_ret_5d_pct: float | None = None
    realized_ret_10d_pct: float | None = None
    realized_ret_20d_pct: float | None = None
    realized_abnormal_5d_pct: float | None = None
    realized_reaction_type: ReactionType = "insufficient_data"
    direction_correct: bool | None = None
    magnitude_error_pct: float | None = None
    interval_covered: bool | None = None
    continuation_matched: bool | None = None
    priced_in_matched: bool | None = None
    brier_score: float | None = None
    outcome_bucket: OutcomeBucket = "pending_outcome"
    learning_notes: list[str] = Field(default_factory=list)
    evaluated_at: datetime


class AIEventAssessment(BaseModel):
    """Evidence-linked, abstention-capable AI/rule assessment (legacy-compatible)."""

    assessment_id: str
    event_id: str
    symbol: str | None = None
    category: EventCategory
    affected_assets: list[str] = Field(default_factory=list)
    novelty_score: float = Field(ge=0.0, le=1.0)
    surprise_score: float = Field(ge=-1.0, le=1.0)
    likely_impact: Literal["bullish", "bearish", "neutral", "mixed"]
    impact_magnitude: Literal["low", "medium", "high"]
    direction_decision: DecisionDirection
    confidence: float = Field(ge=0.0, le=1.0)
    cross_market_confirmation: str = ""
    historical_analogue_ids: list[str] = Field(default_factory=list)
    explanation: str
    evidence_links: list[str] = Field(default_factory=list)
    tier_used: AITier
    model_used: str
    latency_ms: float = 0.0
    abstain_reason: str | None = None
    error: str | None = None
    valid_for_evaluation: bool = True
    invalidation_reason: str | None = None
    created_at: datetime


class AIInferenceAuditRecord(BaseModel):
    """Complete audit record of an AI model call (never stores secret API keys)."""

    audit_id: str
    event_id: str
    tier: AITier
    provider: str
    model: str
    prompt_text: str
    input_snapshot: dict[str, Any] = Field(default_factory=dict)
    raw_output: str = ""
    parsed_ok: bool = False
    latency_ms: float = 0.0
    error: str | None = None
    valid_for_evaluation: bool = True
    invalidation_reason: str | None = None
    timestamp: datetime


class DataHealthReport(BaseModel):
    """Per-source ingestion coverage, quality, deduplication, and licensing report."""

    source_name: str
    status: Literal["ok", "degraded", "unavailable"]
    items_fetched: int = 0
    items_inserted: int = 0
    duplicates_skipped: int = 0
    missing_timestamps: int = 0
    earliest_utc: str | None = None
    latest_utc: str | None = None
    timestamp_quality: str = ""
    coverage_note: str = ""
    license_note: str = ""
    error: str | None = None
    checked_at: datetime


class NewsCostProfile(BaseModel):
    """Market-specific round-trip transaction-cost assumptions (reusing V2.2.1 model)."""

    commission_pct: float
    spread_pct: float
    slippage_pct: float
    statutory_tax_per_side_pct: float = 0.0
    fx_conv_per_side_pct: float = 0.0


def default_news_cost_profiles() -> dict[str, NewsCostProfile]:
    return {
        "us_equity": NewsCostProfile(commission_pct=0.0002, spread_pct=0.0002, slippage_pct=0.0002),
        "india_equity": NewsCostProfile(
            commission_pct=0.0003,
            spread_pct=0.0004,
            slippage_pct=0.00025,
            statutory_tax_per_side_pct=0.0008,
            fx_conv_per_side_pct=0.0005,
        ),
        "precious_metals": NewsCostProfile(
            commission_pct=0.0001, spread_pct=0.0002, slippage_pct=0.0001
        ),
        "forex": NewsCostProfile(commission_pct=0.0, spread_pct=0.00015, slippage_pct=0.000075),
        "commodities": NewsCostProfile(
            commission_pct=0.00015, spread_pct=0.0003, slippage_pct=0.00015
        ),
        "rates": NewsCostProfile(commission_pct=0.0001, spread_pct=0.0002, slippage_pct=0.0001),
    }


class NewsBacktestConfig(BaseModel):
    """Zero-leakage chronological news event backtest configuration."""

    model_config = ConfigDict(extra="forbid")

    label: str
    initial_capital: float = 100_000.0
    risk_pct_per_trade: float = 0.005
    max_position_pct: float = 0.15
    max_concurrent_positions: int = 8
    max_gross_exposure_pct: float = 100.0
    holding_bars: int = 5
    stop_loss_pct: float = 0.04
    take_profit_pct: float = 0.08
    min_confidence: float = 0.55
    min_surprise_abs_pct: float = 2.0
    max_event_age_hours: float = 72.0
    ai_latency_seconds: float = 30.0
    entry_delay_seconds: float = 60.0
    max_pre_vol_pct: float = 6.0
    cost_multiplier: float = 1.0
    allow_short: bool = True
    skip_date_only_timestamps: bool = False
    cost_profiles: dict[str, NewsCostProfile] = Field(default_factory=default_news_cost_profiles)

    @field_validator("cost_multiplier")
    @classmethod
    def _val_cm(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0.0 or v > 20.0:
            raise ValueError("cost_multiplier must be finite in [0, 20]")
        return float(v)

    @field_validator("holding_bars", "max_concurrent_positions")
    @classmethod
    def _val_pos_int(cls, v: int) -> int:
        if v < 1:
            raise ValueError("Must be >= 1")
        return v


class NewsBacktestTrade(BaseModel):
    """Executed simulated trade inside the chronological news event backtester."""

    trade_id: str
    event_id: str
    category: str
    symbol: str
    market: str
    side: Literal["long", "short"]
    qty: float
    published_at: datetime
    decision_at: datetime
    entry_date: str
    exit_date: str
    raw_entry_price: float
    entry_fill_price: float
    raw_exit_price: float
    exit_fill_price: float
    gross_pnl: float
    total_cost: float
    net_pnl: float
    exit_reason: str
    confidence: float
    surprise_pct: float | None = None


class WalkForwardFold(BaseModel):
    """Single chronological walk-forward out-of-sample evaluation fold."""

    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    test_events: int
    test_trades: int
    test_net_pnl: float
    test_return_pct: float
    test_win_rate_pct: float | None = None
    test_profit_factor: float | None = None
    test_max_dd_pct: float


class NewsBacktestSummary(BaseModel):
    """Canonical summary metrics for a news backtest run (None for undefined ratios)."""

    label: str
    strategy_name: str
    period_start: str | None = None
    period_end: str | None = None
    initial_capital: float
    final_equity: float
    net_pnl: float
    net_return_pct: float
    events_seen: int
    trades: int
    abstained: int
    stale_rejected: int
    risk_rejected: int
    missing_data_skipped: int
    win_rate_pct: float | None = None
    profit_factor: float | None = None
    expectancy: float | None = None
    max_drawdown_pct: float
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    total_costs: float
    cost_multiplier: float
    trades_detail: list[NewsBacktestTrade] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    walk_forward_folds: list[WalkForwardFold] = Field(default_factory=list)


class NewsPaperOrderStatus(StrEnum):
    PENDING_APPROVAL = "pending_approval"
    OPEN = "open"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class NewsPaperState(BaseModel):
    """Supervised news paper-trading account control state."""

    account_id: str = "news_paper_supervised"
    initial_capital: float = 100_000.0
    free_cash: float = 100_000.0
    locked_collateral: float = 0.0
    realized_pnl: float = 0.0
    total_costs: float = 0.0
    paused: bool = True
    pause_reason: str = "Initialized paused — explicit manual resume required."
    kill_switch_active: bool = False
    kill_switch_reason: str | None = None
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    updated_at: datetime


class NewsPaperOrderRecord(BaseModel):
    """Event-linked supervised paper order requiring explicit manual approval."""

    order_id: str
    event_id: str
    assessment_id: str
    thesis_id: str | None = None
    committee_review_id: str | None = None
    idempotency_key: str | None = None
    symbol: str
    market: str
    side: Literal["buy", "sell"]
    intent: Literal["enter_long", "enter_short", "exit_long", "exit_short"]
    qty: float
    reference_price: float
    fill_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str
    confidence: float
    status: NewsPaperOrderStatus = NewsPaperOrderStatus.PENDING_APPROVAL
    rejection_reason: str | None = None
    approved_by: str | None = None
    approved_at: datetime | None = None
    event_published_at: datetime
    proposed_at: datetime
    filled_at: datetime | None = None
    tx_cost: float = 0.0
    execution_source: Literal["SIMULATED_NEWS_PAPER"] = "SIMULATED_NEWS_PAPER"
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True


class NewsPaperPositionRecord(BaseModel):
    """Open supervised news paper position linked to its originating event."""

    position_id: str
    event_id: str
    order_id: str
    symbol: str
    market: str
    side: Literal["long", "short"]
    qty: float
    avg_entry_price: float
    current_price: float
    collateral_locked: float = 0.0
    entry_cash_fee: float = 0.0
    stop_loss: float | None = None
    take_profit: float | None = None
    opened_at: datetime


class NewsPaperAuditEvent(BaseModel):
    """Append-only event -> thesis -> committee -> proposal -> approval -> order audit."""

    audit_id: str
    timestamp: datetime
    event_type: str
    event_id: str | None = None
    assessment_id: str | None = None
    thesis_id: str | None = None
    committee_review_id: str | None = None
    order_id: str | None = None
    symbol: str | None = None
    severity: Literal["info", "warning", "critical"] = "info"
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
