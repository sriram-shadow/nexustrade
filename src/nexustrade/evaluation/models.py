"""Models and configuration schemas for Phase 10 Strategy Evaluation & Comparison."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class StrategySpec(BaseModel):
    """Specification of a strategy and exact parameters to evaluate."""

    strategy_type: str | None = None
    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    higher_timeframe: str | None = None
    allow_long: bool = True
    allow_short: bool = True
    strategy_yaml: str | None = None
    yaml_dict: dict[str, Any] | None = None

    def model_post_init(self, __context: Any) -> None:
        if (
            not self.strategy_type
            and not self.strategy_yaml
            and self.yaml_dict is None
            and not self.name
        ):
            raise ValueError(
                "StrategySpec requires at least one of strategy_type, strategy_yaml, yaml_dict, or "
                "name"
            )


class EvaluationCostConfig(BaseModel):
    """Shared capital, transaction cost, and annualization assumptions."""

    initial_capital: float = 100_000.0
    commission_pct: float = 0.001
    slippage_pct: float = 0.001
    spread_pct: float = 0.0
    risk_free_rate: float = 0.04
    periods_per_year: float | None = None

    @field_validator("initial_capital")
    @classmethod
    def _val_cap(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("initial_capital must be finite and > 0")
        return float(value)

    @field_validator("commission_pct", "spread_pct", "risk_free_rate")
    @classmethod
    def _val_nonneg(cls, value: float, info: Any) -> float:
        if not math.isfinite(value) or value < 0.0 or value >= 1.0:
            raise ValueError(f"{info.field_name} must be finite in [0, 1)")
        return float(value)

    @field_validator("slippage_pct")
    @classmethod
    def _val_slip(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0 or value >= 1.0:
            raise ValueError("slippage_pct must be finite in [0, 1)")
        return float(value)

    @field_validator("periods_per_year")
    @classmethod
    def _val_ppy(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("periods_per_year must be finite and > 0")
        return float(value) if value is not None else None


class RankingCriteria(BaseModel):
    """Transparent multi-criteria weights (never ranks by historical returns alone)."""

    risk_adjusted_weight: float = 0.30
    return_weight: float = 0.20
    drawdown_weight: float = 0.20
    profit_factor_weight: float = 0.15
    sample_reliability_weight: float = 0.15
    min_trades_for_significance: int = 20
    min_bars_required: int = 30
    max_drawdown_penalty_pct: float = 25.0
    require_sufficient_sample_for_top_rank: bool = True

    @field_validator(
        "risk_adjusted_weight",
        "return_weight",
        "drawdown_weight",
        "profit_factor_weight",
        "sample_reliability_weight",
    )
    @classmethod
    def _val_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Ranking weights must be finite and >= 0")
        return float(value)

    @field_validator("min_trades_for_significance", "min_bars_required")
    @classmethod
    def _val_min_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Minimum counts must be >= 1")
        return value

    def model_post_init(self, __context: Any) -> None:
        total_w = (
            self.risk_adjusted_weight
            + self.return_weight
            + self.drawdown_weight
            + self.profit_factor_weight
            + self.sample_reliability_weight
        )
        if total_w <= 0.0:
            raise ValueError("At least one ranking criterion weight must be > 0")


class RegimePerformance(BaseModel):
    """Strategy performance attributed causally to market-regime buckets."""

    regime: str
    bar_count: int
    trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float | None = None
    win_rate_pct: float | None = None
    total_pnl: float | None = None
    profit_factor: float | None = None
    expectancy: float | None = None
    insufficient_sample: bool = True


class EvaluationMetricsSummary(BaseModel):
    """Complete strategy metrics preserving None for unavailable ratios/counts."""

    net_return: float | None = None
    net_return_pct: float | None = None
    gross_return: float | None = None
    gross_return_pct: float | None = None
    total_commissions: float = 0.0
    total_slippage_and_spread: float = 0.0
    total_trading_costs: float = 0.0
    cost_drag_pct: float | None = None
    annualized_return: float | None = None
    annualized_return_pct: float | None = None
    benchmark_return: float | None = None
    benchmark_return_pct: float | None = None
    excess_return: float | None = None
    excess_return_pct: float | None = None

    win_rate: float | None = None
    win_rate_pct: float | None = None
    profit_factor: float | None = None
    expectancy_per_trade: float | None = None
    expectancy_pct: float | None = None
    avg_win: float | None = None
    avg_loss: float | None = None
    avg_risk_reward: float | None = None
    avg_r_multiple: float | None = None

    max_drawdown: float | None = None
    max_drawdown_pct: float | None = None
    max_drawdown_duration_bars: int = 0
    max_drawdown_duration_days: float = 0.0

    volatility: float | None = None
    volatility_pct: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None

    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    trade_frequency_per_year: float | None = None
    exposure_fraction: float | None = None
    exposure_pct: float | None = None
    avg_holding_period_days: float | None = None
    avg_holding_bars: float | None = None

    bars_evaluated: int = 0
    periods_per_year: float = 252.0
    years_covered: float = 0.0
    sample_size_sufficient: bool = False
    min_trades_required: int = 20
    insufficient_sample_reason: str | None = None
    unavailable_metrics: list[str] = Field(default_factory=list)
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)


class StrategyEvaluationRecord(BaseModel):
    """Persisted single-strategy evaluation over one (symbol, timeframe) slice."""

    evaluation_id: str
    evaluated_at: datetime
    strategy_name: str
    strategy_type: str
    strategy_id: str
    strategy_version: str = "1.0"
    strategy_config: dict[str, Any] = Field(default_factory=dict)
    symbol: str
    market: str | None = None
    timeframe: str
    higher_timeframe: str | None = None
    start_date: str
    end_date: str
    dataset_fingerprint: str
    cost_config: EvaluationCostConfig
    metrics: EvaluationMetricsSummary
    dominant_regime: str = "unavailable"
    volatility_regime: str = "unavailable"
    regime_breakdown: list[RegimePerformance] = Field(default_factory=list)
    why_summary: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    paper_only: Literal[True] = True
    auto_activate: Literal[False] = False


class RankedStrategyEntry(BaseModel):
    """Transparent ranked summary for one strategy configuration in a comparison."""

    rank: int
    strategy_name: str
    strategy_type: str
    strategy_config: dict[str, Any] = Field(default_factory=dict)
    aggregate_score: float
    score_components: dict[str, float | None] = Field(default_factory=dict)
    score_notes: list[str] = Field(default_factory=list)
    cases_evaluated: int
    cases_with_sufficient_sample: int
    sample_size_sufficient: bool
    avg_net_return_pct: float | None = None
    avg_gross_return_pct: float | None = None
    avg_sharpe: float | None = None
    avg_sortino: float | None = None
    worst_max_drawdown_pct: float | None = None
    avg_win_rate_pct: float | None = None
    avg_profit_factor: float | None = None
    avg_expectancy_per_trade: float | None = None
    total_trades: int = 0
    avg_exposure_pct: float | None = None
    avg_holding_period_days: float | None = None
    why_summary: str
    evaluation_ids: list[str] = Field(default_factory=list)


class BenchmarkCaseSummary(BaseModel):
    """Buy-and-hold reference metrics on the exact same dataset & cost assumptions."""

    symbol: str
    timeframe: str
    dataset_fingerprint: str
    start_date: str
    end_date: str
    net_return: float | None = None
    net_return_pct: float | None = None
    max_drawdown_pct: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None


class StrategyComparisonReport(BaseModel):
    """Complete multi-strategy comparison under shared data and trading costs."""

    comparison_id: str
    created_at: datetime
    instruments: list[str]
    timeframes: list[str]
    market: str | None = None
    start_date: str
    end_date: str
    dataset_fingerprints: dict[str, str] = Field(default_factory=dict)
    cost_config: EvaluationCostConfig
    ranking_criteria: RankingCriteria
    evaluations: list[StrategyEvaluationRecord] = Field(default_factory=list)
    ranked_strategies: list[RankedStrategyEntry] = Field(default_factory=list)
    benchmarks: list[BenchmarkCaseSummary] = Field(default_factory=list)
    comparison_summary: str = ""
    warnings: list[str] = Field(default_factory=list)
    paper_only: Literal[True] = True
    auto_activate: Literal[False] = False
