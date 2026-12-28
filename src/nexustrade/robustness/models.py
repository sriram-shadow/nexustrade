"""Models and validated configuration schemas for Phase 11 Robustness & OOS Testing."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from nexustrade.evaluation.models import (
    EvaluationCostConfig,
    EvaluationMetricsSummary,
    RankingCriteria,
    StrategyEvaluationRecord,
    StrategySpec,
)


class RobustnessVerdict(StrEnum):
    ROBUST = "robust"
    MODERATE = "moderate"
    FRAGILE = "fragile"
    INSUFFICIENT_DATA = "insufficient_data"


class SplitConfig(BaseModel):
    """Chronological in-sample / out-of-sample split configuration (never shuffled)."""

    in_sample_ratio: float = 0.70
    split_date: datetime | None = None
    min_in_sample_bars: int = 30
    min_out_of_sample_bars: int = 15
    purge_gap_bars: int = 0

    @field_validator("in_sample_ratio")
    @classmethod
    def _val_ratio(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.1 <= value <= 0.9):
            raise ValueError("in_sample_ratio must be finite and in [0.1, 0.9]")
        return float(value)

    @field_validator("min_in_sample_bars", "min_out_of_sample_bars")
    @classmethod
    def _val_min_bars(cls, value: int) -> int:
        if value < 2:
            raise ValueError("Minimum bar counts must be >= 2")
        return value

    @field_validator("purge_gap_bars")
    @classmethod
    def _val_gap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("purge_gap_bars must be >= 0")
        return value


class WalkForwardConfig(BaseModel):
    """Chronological rolling or expanding walk-forward validation configuration."""

    mode: Literal["rolling", "expanding"] = "rolling"
    train_bars: int = 60
    test_bars: int = 20
    step_bars: int | None = None
    purge_gap_bars: int = 0
    max_windows: int = 20
    candidate_params: list[dict[str, Any]] | None = None
    min_train_trades: int = 1

    @field_validator("train_bars", "test_bars", "max_windows")
    @classmethod
    def _val_pos(cls, value: int, info: Any) -> int:
        if value < 2 and info.field_name != "max_windows":
            raise ValueError(f"{info.field_name} must be >= 2")
        if value < 1:
            raise ValueError(f"{info.field_name} must be >= 1")
        return value

    @field_validator("step_bars")
    @classmethod
    def _val_step(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("step_bars must be >= 1")
        return value

    @field_validator("purge_gap_bars", "min_train_trades")
    @classmethod
    def _val_nonneg(cls, value: int, info: Any) -> int:
        if value < 0:
            raise ValueError(f"{info.field_name} must be >= 0")
        return value


class ParameterSensitivityConfig(BaseModel):
    """Grid specification for deterministic parameter stability testing."""

    param_grid: dict[str, list[Any]]
    max_combinations: int = 36
    use_in_sample_only: bool = True
    stability_metric: Literal[
        "net_return_pct",
        "sharpe_ratio",
        "profit_factor",
        "expectancy_per_trade",
    ] = "net_return_pct"
    positive_threshold: float | None = None

    @field_validator("param_grid")
    @classmethod
    def _val_grid(cls, value: dict[str, list[Any]]) -> dict[str, list[Any]]:
        if not value:
            raise ValueError("param_grid must contain at least one parameter")
        for key, vals in value.items():
            if not key.strip():
                raise ValueError("param_grid keys must be non-empty")
            if not vals:
                raise ValueError(f"param_grid[{key!r}] must contain at least one value")
        return value

    @field_validator("max_combinations")
    @classmethod
    def _val_max_combos(cls, value: int) -> int:
        if not (1 <= value <= 200):
            raise ValueError("max_combinations must be between 1 and 200")
        return value


class CostStressScenario(BaseModel):
    """One commission, spread, and slippage stress scenario."""

    name: str
    commission_pct: float
    slippage_pct: float
    spread_pct: float = 0.0

    @field_validator("name")
    @classmethod
    def _val_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Scenario name must not be empty")
        return value.strip()

    @field_validator("commission_pct", "slippage_pct", "spread_pct")
    @classmethod
    def _val_rate(cls, value: float, info: Any) -> float:
        if not math.isfinite(value) or value < 0.0 or value >= 1.0:
            raise ValueError(f"{info.field_name} must be finite in [0, 1)")
        return float(value)

    def model_post_init(self, __context: Any) -> None:
        if self.spread_pct / 2.0 + self.slippage_pct >= 1.0:
            raise ValueError("Combined half-spread plus slippage must be below 1.0")


class CostStressConfig(BaseModel):
    """List of cost scenarios evaluated on identical bars and capital."""

    scenarios: list[CostStressScenario]

    @field_validator("scenarios")
    @classmethod
    def _val_scenarios(cls, value: list[CostStressScenario]) -> list[CostStressScenario]:
        if not value:
            raise ValueError("At least one cost stress scenario is required")
        return value


class RobustnessConfig(BaseModel):
    """Complete configuration for a Phase 11 robustness evaluation run."""

    split: SplitConfig = Field(default_factory=SplitConfig)
    walk_forward: WalkForwardConfig | None = None
    parameter_sensitivity: ParameterSensitivityConfig | None = None
    cost_stress: CostStressConfig | None = None
    ranking_criteria: RankingCriteria = Field(default_factory=RankingCriteria)
    min_trades_for_significance: int = 20
    min_regime_trades: int = 5
    max_acceptable_is_oos_drop_pct: float = 50.0
    confidence_level: float = 0.95
    bootstrap_samples: int = 500
    bootstrap_seed: int = 42

    @field_validator("min_trades_for_significance", "min_regime_trades")
    @classmethod
    def _val_min_tr(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Minimum trade counts must be >= 1")
        return value

    @field_validator("confidence_level")
    @classmethod
    def _val_conf(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.5 <= value < 1.0):
            raise ValueError("confidence_level must be in [0.5, 1.0)")
        return float(value)

    @field_validator("bootstrap_samples")
    @classmethod
    def _val_boot(cls, value: int) -> int:
        if value < 0 or value > 5000:
            raise ValueError("bootstrap_samples must be in [0, 5000]")
        return value

    @field_validator("max_acceptable_is_oos_drop_pct")
    @classmethod
    def _val_drop(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("max_acceptable_is_oos_drop_pct must be finite and > 0")
        return float(value)


class MetricDeterioration(BaseModel):
    """IS vs OOS delta for one metric (None if either side is unavailable)."""

    in_sample_value: float | None = None
    out_of_sample_value: float | None = None
    absolute_delta: float | None = None
    relative_drop_pct: float | None = None
    deteriorated: bool | None = None


class InSampleOutOfSampleResult(BaseModel):
    """Chronological IS/OOS evaluation and degradation diagnostics."""

    split_mode: Literal["ratio", "date"]
    split_date: str
    purge_gap_bars: int = 0
    in_sample_bars: int
    out_of_sample_bars: int
    insufficient_history: bool = False
    in_sample_record: StrategyEvaluationRecord | None = None
    out_of_sample_record: StrategyEvaluationRecord | None = None
    deterioration: dict[str, MetricDeterioration] = Field(default_factory=dict)
    oos_retention_ratio: float | None = None
    warnings: list[str] = Field(default_factory=list)


class WalkForwardWindowResult(BaseModel):
    """One chronological train -> validation walk-forward window."""

    window_index: int
    mode: Literal["rolling", "expanding"]
    train_start: str
    train_end: str
    train_bars: int
    train_fingerprint: str
    test_start: str
    test_end: str
    test_bars: int
    test_fingerprint: str
    selected_params: dict[str, Any] = Field(default_factory=dict)
    selection_basis: str = "fixed_params"
    train_metrics: EvaluationMetricsSummary | None = None
    test_metrics: EvaluationMetricsSummary | None = None
    train_to_test_net_drop_pct: float | None = None
    complete: bool = True
    incomplete_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


class WalkForwardResult(BaseModel):
    """Aggregated walk-forward validation results across chronological windows."""

    mode: Literal["rolling", "expanding"]
    config: WalkForwardConfig
    total_bars: int
    completed_windows: int
    incomplete_windows: int
    windows: list[WalkForwardWindowResult] = Field(default_factory=list)
    aggregate_oos_net_return_pct: float | None = None
    aggregate_oos_sharpe: float | None = None
    aggregate_oos_win_rate_pct: float | None = None
    aggregate_oos_profit_factor: float | None = None
    aggregate_oos_max_drawdown_pct: float | None = None
    total_oos_trades: int = 0
    profitable_window_ratio: float | None = None
    window_return_std_pct: float | None = None
    window_consistency_label: Literal[
        "consistent", "mixed", "inconsistent", "insufficient_data"
    ] = "insufficient_data"
    warnings: list[str] = Field(default_factory=list)


class ParameterVariantResult(BaseModel):
    """Result for one tested parameter combination."""

    params: dict[str, Any]
    is_valid: bool = True
    error: str | None = None
    score: float | None = None
    is_positive_net_return: bool | None = None
    metrics: EvaluationMetricsSummary | None = None
    evaluation_id: str | None = None


class ParameterSensitivityResult(BaseModel):
    """Parameter landscape stability metrics (never uses OOS when configured IS-only)."""

    param_grid: dict[str, list[Any]]
    evaluated_on: Literal["in_sample", "full_sample"]
    dataset_fingerprint: str
    start_date: str
    end_date: str
    stability_metric: str
    positive_threshold: float
    total_combinations: int
    valid_combinations: int
    failed_combinations: int
    best_params: dict[str, Any] | None = None
    best_score: float | None = None
    median_score: float | None = None
    mean_score: float | None = None
    score_std: float | None = None
    score_range: float | None = None
    coefficient_of_variation: float | None = None
    positive_variant_ratio: float | None = None
    stable_region_params: dict[str, list[Any]] = Field(default_factory=dict)
    stability_label: Literal["stable", "moderate", "fragile", "insufficient_data"] = (
        "insufficient_data"
    )
    variants: list[ParameterVariantResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CostStressScenarioResult(BaseModel):
    """Result of evaluating one transaction-cost/slippage scenario."""

    scenario: CostStressScenario
    net_return_pct: float | None = None
    gross_return_pct: float | None = None
    total_trading_costs: float = 0.0
    cost_drag_pct: float | None = None
    profit_factor: float | None = None
    sharpe_ratio: float | None = None
    max_drawdown_pct: float | None = None
    profitable: bool | None = None
    metrics: EvaluationMetricsSummary
    evaluation_id: str


class CostStressResult(BaseModel):
    """Cost and slippage stress-test summary across identical bars and capital."""

    dataset_fingerprint: str
    start_date: str
    end_date: str
    base_scenario_name: str
    scenarios: list[CostStressScenarioResult] = Field(default_factory=list)
    break_even_breached: bool = False
    first_unprofitable_scenario: str | None = None
    cost_sensitivity_drop_pct: float | None = None
    warnings: list[str] = Field(default_factory=list)


class RegimeRobustnessEntry(BaseModel):
    """Causal regime performance summary for robustness diagnosis."""

    regime: str
    bar_count: int
    trades: int = 0
    win_rate_pct: float | None = None
    total_pnl: float | None = None
    profit_factor: float | None = None
    expectancy: float | None = None
    insufficient_sample: bool = True
    consistent_positive: bool | None = None


class RegimeRobustnessResult(BaseModel):
    """Cross-regime consistency summary based on Phase 6 causal regime labels."""

    dominant_regime: str = "unavailable"
    volatility_regime: str = "unavailable"
    regimes_observed: list[str] = Field(default_factory=list)
    active_regimes: list[str] = Field(default_factory=list)
    profitable_regimes: list[str] = Field(default_factory=list)
    weak_regimes: list[str] = Field(default_factory=list)
    consistency_ratio: float | None = None
    regime_entries: list[RegimeRobustnessEntry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ConfidenceInterval(BaseModel):
    """Deterministic uncertainty interval (bootstrap percentile method)."""

    metric: str
    point_estimate: float | None = None
    lower: float | None = None
    upper: float | None = None
    confidence_level: float
    sample_size: int
    method: str = "bootstrap_percentile"
    note: str = ""


class StatisticalDiagnostics(BaseModel):
    """Sample reliability, uncertainty estimates, and overfitting diagnostics."""

    total_trades: int = 0
    sample_size_sufficient: bool = False
    min_trades_required: int = 20
    confidence_intervals: list[ConfidenceInterval] = Field(default_factory=list)
    is_oos_gap_pct: float | None = None
    parameter_sensitivity_label: str | None = None
    window_consistency_ratio: float | None = None
    window_return_std_pct: float | None = None
    overfitting_risk: Literal["low", "moderate", "high", "indeterminate"] = "indeterminate"
    overfitting_signals: list[str] = Field(default_factory=list)
    selection_bias_warnings: list[str] = Field(default_factory=list)
    statistical_conclusion_note: str = ""


class RobustnessReport(BaseModel):
    """Complete persisted Phase 11 robustness and out-of-sample evaluation report."""

    report_id: str
    created_at: datetime
    strategy_name: str
    strategy_type: str
    strategy_id: str
    strategy_config: dict[str, Any] = Field(default_factory=dict)
    symbol: str
    market: str | None = None
    timeframe: str
    higher_timeframe: str | None = None
    start_date: str
    end_date: str
    dataset_fingerprint: str
    cost_config: EvaluationCostConfig
    robustness_config: RobustnessConfig
    full_sample_record: StrategyEvaluationRecord | None = None
    is_oos: InSampleOutOfSampleResult | None = None
    walk_forward: WalkForwardResult | None = None
    parameter_sensitivity: ParameterSensitivityResult | None = None
    cost_stress: CostStressResult | None = None
    regime_robustness: RegimeRobustnessResult | None = None
    statistical_diagnostics: StatisticalDiagnostics
    verdict: RobustnessVerdict = RobustnessVerdict.INSUFFICIENT_DATA
    verdict_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    paper_only: Literal[True] = True
    auto_activate: Literal[False] = False


class RobustnessComparisonEntry(BaseModel):
    """Row representing one stored robustness report inside a side-by-side comparison."""

    rank: int
    report_id: str
    strategy_name: str
    strategy_type: str
    symbol: str
    timeframe: str
    dataset_fingerprint: str
    verdict: RobustnessVerdict
    overfitting_risk: str
    total_trades: int
    sample_size_sufficient: bool
    oos_net_return_pct: float | None = None
    oos_sharpe: float | None = None
    wf_profitable_window_ratio: float | None = None
    parameter_stability_label: str | None = None
    cost_break_even_breached: bool | None = None
    regime_consistency_ratio: float | None = None
    summary: str


class RobustnessComparisonReport(BaseModel):
    """Side-by-side comparison across persisted Phase 11 robustness reports."""

    comparison_id: str
    created_at: datetime
    report_ids: list[str]
    same_dataset: bool
    same_costs: bool
    dataset_fingerprints: dict[str, str] = Field(default_factory=dict)
    entries: list[RobustnessComparisonEntry] = Field(default_factory=list)
    comparison_summary: str
    warnings: list[str] = Field(default_factory=list)
    paper_only: Literal[True] = True
    auto_activate: Literal[False] = False


# Keep imports used for forward references clean
_ = StrategySpec
