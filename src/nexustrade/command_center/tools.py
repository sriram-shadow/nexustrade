"""Controlled, typed application tools wrapping existing NexusTrade 2.0 services.

Categories implemented:
  A. Application assistance (health, workspace & metrics guides, navigation, rejection reasons)
  B. Strategy discovery (built-in Phase 4 registry, schemas, market compatibility, saved configs)
  C. Backtesting (validated run via Phase 1/10 engines, multi-strategy comparison, history)
  D. Strategy evaluation & robustness (Calmar, IS/OOS, walk-forward, overfitting checks)
  E. Opportunity scanner (latest results, Phase 5 closed-candle scan, market bar summary)
  F. Bot configuration (read, validate/propose, confirm-gated apply for strategy & safe config)
  G. Paper-trading operations (portfolio, orders/fills, risk decisions, PENDING_APPROVAL proposal)
  H. AI Committee explanation (evaluations, opinions, disagreements, escalation, provider warnings)
  Prohibited policy sentinels (live orders, shell, python, sql, filesystem, unrestricted http)

Zero duplicated engines, zero live execution, zero fabricated market or AI data.
"""

from __future__ import annotations

import math
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nexustrade.command_center.models import ToolPermission, redact_secrets
from nexustrade.command_center.registry import (
    RegisteredTool,
    ToolContext,
    ToolRegistry,
    make_tool_handler,
)
from nexustrade.core.models import OHLCV
from nexustrade.evaluation import (
    EvaluationCostConfig,
    EvaluationStore,
    RankingCriteria,
    StrategyEvaluationEngine,
    StrategySpec,
)
from nexustrade.paper_trading import (
    PaperOrderStatus,
    RealisticPaperTradingEngine,
    get_shared_paper_engine,
)
from nexustrade.risk.portfolio_risk import (
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
)
from nexustrade.robustness import (
    RobustnessConfig,
    RobustnessStore,
    RobustnessTester,
    WalkForwardConfig,
)
from nexustrade.runtime.paper_loop import get_running_loop
from nexustrade.runtime.state import get_runtime_state
from nexustrade.strategy import (
    StrategyConfigStore,
    StrategyRegistry,
    default_strategy_config_db_path,
    validate_strategy_params,
)
from nexustrade.strategy.base import TIMEFRAME_SECONDS
from nexustrade.trade_validation import SetupValidationStore

_STATE_DIR_ENV = "NEXUSTRADE_STATE_DIR"


def _state_dir() -> Path:
    return Path(os.getenv(_STATE_DIR_ENV) or ".nexustrade")


def _evaluation_store() -> EvaluationStore:
    return EvaluationStore(_state_dir() / "strategy_evaluations.sqlite3")


def _robustness_store() -> RobustnessStore:
    return RobustnessStore(_state_dir() / "robustness_reports.sqlite3")


def _validation_store() -> SetupValidationStore:
    return SetupValidationStore(_state_dir() / "trade_validations.sqlite3")


def _risk_decision_store() -> RiskDecisionStore:
    return RiskDecisionStore(_state_dir() / "risk_decisions.sqlite3")


def _committee_eval_store() -> Any:
    from nexustrade.committee import EvaluationStore as CommitteeEvaluationStore

    return CommitteeEvaluationStore(_state_dir() / "committee_evaluations.sqlite3")


def _historical_store() -> Any:
    from nexustrade.data.historical import HistoricalBarStore

    return HistoricalBarStore(_state_dir() / "historical_bars.sqlite3")


def _resolve_paper_engine(ctx: ToolContext) -> RealisticPaperTradingEngine:
    if ctx.paper_engine is not None:
        return ctx.paper_engine
    loop = ctx.runtime_loop if ctx.runtime_loop is not None else get_running_loop()
    if loop is not None:
        loop_engine = getattr(loop, "paper_engine", None)
        if isinstance(loop_engine, RealisticPaperTradingEngine):
            return loop_engine
    return get_shared_paper_engine()


def _resolve_loop(ctx: ToolContext) -> Any | None:
    return ctx.runtime_loop if ctx.runtime_loop is not None else get_running_loop()


async def _load_historical_bars_for_tool(
    symbol: str,
    timeframe: str,
    days: int,
    ctx: ToolContext,
) -> tuple[list[OHLCV], str]:
    """Load real historical bars via injected hook, store, runtime DataRouter, or Yahoo/CCXT.

    Never fabricates or synthesizes price candles.
    """
    sym = symbol.strip().upper()
    tf = timeframe.strip()
    end_dt = datetime.now(UTC)
    start_dt = end_dt - timedelta(days=min(int(days), ctx.config.max_backtest_days))

    # Optional test/service loader override inside server-side ToolContext (never from LLM args).
    loader = ctx.extra.get("bars_loader")
    if callable(loader):
        bars = await loader(sym, tf, start_dt, end_dt)
        return list(bars or []), "configured_loader"

    hist_db = _state_dir() / "historical_bars.sqlite3"
    if hist_db.exists():
        try:
            stored = _historical_store().load(sym, tf, start_dt, end_dt)
            if stored:
                return list(stored), "historical_bar_store"
        except Exception:
            pass

    loop = _resolve_loop(ctx)
    if loop is not None and getattr(loop, "data_provider", None) is not None:
        bars = await loop.data_provider.get_ohlcv(sym, tf, start_dt, end_dt)
        if bars:
            return list(bars), "runtime_data_router"

    if "/" in sym:
        from nexustrade.data.adapters.ccxt_data import CCXTDataAdapter

        bars = await CCXTDataAdapter().get_ohlcv(sym, tf, start_dt, end_dt)
        return list(bars or []), "ccxt_readonly"

    from nexustrade.data.adapters.yahoo import YahooFinanceAdapter

    bars = await YahooFinanceAdapter({}).get_ohlcv(sym, tf, start_dt, end_dt)
    return list(bars or []), "yahoo_readonly"


def _active_sanitized_config(ctx: ToolContext) -> dict[str, Any]:
    from nexustrade.core.config import load_config
    from nexustrade.web.api.config import _sanitize

    loop = _resolve_loop(ctx)
    if loop is not None and getattr(loop, "config", None) is not None:
        return _sanitize(loop.config.model_dump(mode="json"))
    state = get_runtime_state()
    if state.config_snapshot:
        return _sanitize(state.config_snapshot)
    cfg_path = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
    try:
        return _sanitize(load_config(cfg_path).model_dump(mode="json"))
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Reference knowledge (static application docs — never fabricated trade data)
# ---------------------------------------------------------------------------

_WORKSPACES_GUIDE: dict[str, dict[str, Any]] = {
    "trading_dashboard": {
        "title": "Trading Dashboard",
        "purpose": (
            "High-level KPI overview of account equity, P&L, open positions, pending approvals, "
            "and system status."
        ),
        "key_controls": ["Market Overview", "Pending Approvals", "Runtime Status", "Kill Switch"],
    },
    "market_terminal": {
        "title": "Market Terminal",
        "purpose": (
            "Interactive candlestick charts with overlays/oscillators, timeframe selection, and "
            "data freshness badges."
        ),
        "key_controls": [
            "Symbol Selector",
            "Timeframe Selector",
            "Indicators",
            "Standalone Read-Only Charts",
        ],
    },
    "opportunity_scanner": {
        "title": "Opportunity Scanner",
        "purpose": (
            "Runs Phase 5 closed-candle multi-instrument scans using Phase 3 indicators and Phase "
            "4 strategies."
        ),
        "key_controls": [
            "Watchlist Filter",
            "Strategy Filter",
            "Quality Score",
            "Rejection Reasons",
        ],
    },
    "ai_committee": {
        "title": "AI Committee",
        "purpose": (
            "Displays the advisory four-role staged AI committee opinions, disagreements, "
            "escalation reasons, and provider health."
        ),
        "key_controls": [
            "Reviewer Opinions",
            "Upstream Providers",
            "Correlated Provider Warnings",
            "Evaluation Benchmarks",
        ],
    },
    "strategy_lab": {
        "title": "Strategy Lab",
        "purpose": (
            "Explore the 13 built-in Phase 4 strategies, save validated configs, run backtests, "
            "compare strategies, and check robustness."
        ),
        "key_controls": [
            "Built-in Strategies",
            "Saved Configs",
            "Backtest & Comparison",
            "IS/OOS & Walk-Forward",
        ],
    },
    "trade_setup": {
        "title": "Trade Setup Validation",
        "purpose": (
            "Runs Phase 8 structural setup validation (entry, stop-loss, targets, costs, R:R) and "
            "Phase 9 deterministic risk sizing."
        ),
        "key_controls": ["Validate Setup", "Evaluate Risk", "Queue for Manual Approval"],
    },
    "paper_trading": {
        "title": "Paper Trading",
        "purpose": (
            "Manages simulated paper-only orders, mandatory manual approval queue, open positions, "
            "fills, and protective exits."
        ),
        "key_controls": [
            "Pending Approvals",
            "Order Ticket",
            "Open Positions",
            "Execution History",
        ],
    },
    "performance_risk": {
        "title": "Performance & Risk",
        "purpose": (
            "Tracks portfolio equity curve, drawdown, exposure breakdown, circuit breaker state, "
            "and Phase 9 risk audit trail."
        ),
        "key_controls": ["Equity & Drawdown", "Exposure", "Risk Decisions", "Audit Feed"],
    },
    "system_health": {
        "title": "System Health",
        "purpose": (
            "Monitors runtime initialization state, FreeLLMAPI authenticated readiness, Redis "
            "status, and provider health."
        ),
        "key_controls": ["FreeLLMAPI Probe", "Runtime Controls", "Configuration Snapshot"],
    },
}

_METRICS_GUIDE: dict[str, str] = {
    "win_rate": (
        "Percentage of closed trades with positive net P&L. High win rate alone does not guarantee "
        "profitability if average loss exceeds average win."
    ),
    "expectancy": (
        "Average net profit or loss expected per trade: (win_rate * avg_win) - (loss_rate * "
        "avg_loss). Positive expectancy after costs is required for edge."
    ),
    "profit_factor": (
        "Gross winning P&L divided by absolute gross losing P&L. Above 1.0 indicates net profit; "
        "values below 1.2 are often fragile after slippage."
    ),
    "max_drawdown": (
        "Largest peak-to-trough decline in portfolio equity during the test period. Measures worst "
        "historical capital loss before recovery."
    ),
    "sharpe_ratio": (
        "Annualized excess return over risk-free rate divided by total return volatility. Rewards "
        "consistent risk-adjusted returns."
    ),
    "sortino_ratio": (
        "Annualized excess return divided by downside deviation only, avoiding penalizing upside "
        "volatility."
    ),
    "calmar_ratio": (
        "Annualized return divided by maximum drawdown percentage. Highlights return achieved per "
        "unit of peak-to-trough drawdown."
    ),
    "trade_frequency": (
        "Annualized number of completed trades per year. Too few trades causes insufficient "
        "statistical sample size."
    ),
    "transaction_costs": (
        "Commissions, spread, and slippage applied to simulated fills. Unrealistically low costs "
        "inflate backtest performance."
    ),
    "out_of_sample": (
        "Chronological test window strictly unseen during parameter selection. Reveals whether "
        "edge persists beyond fitting data."
    ),
    "walk_forward": (
        "Sequential rolling or expanding train/test windows verifying parameter stability over "
        "changing market regimes."
    ),
    "overfitting": (
        "Excessive tuning to historical noise, flagged by strong in-sample metrics collapsing "
        "out-of-sample or sharp parameter cliffs."
    ),
    "look_ahead_bias": (
        "Using future bar prices or unclosed higher-timeframe candles in signal decisions. "
        "NexusTrade enforces closed candles and next-bar-open fills."
    ),
}

_STRATEGY_SUPPORTED_MARKETS: dict[str, list[str]] = {}
_DEFAULT_MARKETS = ["us_equity", "india_equity", "forex", "precious_metals", "crypto"]
_SUPPORTED_TIMEFRAMES = sorted(TIMEFRAME_SECONDS.keys(), key=lambda tf: TIMEFRAME_SECONDS[tf])


# ---------------------------------------------------------------------------
# Strict Pydantic input/output schemas
# ---------------------------------------------------------------------------


class _StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _EmptyInput(_StrictInput):
    pass


class _DictOutput(BaseModel):
    data: dict[str, Any] = Field(default_factory=dict)


class SystemHealthOutput(BaseModel):
    status: str
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_possible: Literal[False] = False
    loop_initialized: bool
    loop_running: bool
    is_paused: bool
    kill_switch_engaged: bool
    pending_approvals: int
    available_stores: dict[str, bool]
    llm_model_config: dict[str, str]
    notes: list[str] = Field(default_factory=list)


class WorkspaceExplainInput(_StrictInput):
    workspace: str | None = Field(default=None, max_length=64)


class WorkspaceExplainOutput(BaseModel):
    workspaces: dict[str, dict[str, Any]]
    safe_settings_summary: dict[str, Any] = Field(default_factory=dict)


class MetricsGuideInput(_StrictInput):
    metric: str | None = Field(default=None, max_length=64)


class MetricsGuideOutput(BaseModel):
    metrics: dict[str, str]
    found: bool


class NavigationGuidanceInput(_StrictInput):
    goal: str = Field(min_length=2, max_length=300)


class NavigationGuidanceOutput(BaseModel):
    recommended_workspace: str
    workspace_title: str
    reason: str
    steps: list[str]
    note: str = "Navigation guidance only; UI actions remain under user control."


class ExplainRejectionInput(_StrictInput):
    plan_id: str | None = Field(default=None, max_length=128)
    decision_id: str | None = Field(default=None, max_length=128)
    order_id: str | None = Field(default=None, max_length=128)
    symbol: str | None = Field(default=None, max_length=32)


class ExplainRejectionOutput(BaseModel):
    found_evidence: bool
    kill_switch_engaged: bool
    is_paused: bool
    trade_plan: dict[str, Any] | None = None
    risk_decision: dict[str, Any] | None = None
    order: dict[str, Any] | None = None
    recent_risk_assessments: list[dict[str, Any]] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    missing_records: list[str] = Field(default_factory=list)


class ListStrategiesOutput(BaseModel):
    count: int
    strategies: list[dict[str, Any]]


class StrategyDetailsInput(_StrictInput):
    strategy_type: str = Field(min_length=1, max_length=64)


class StrategyDetailsOutput(BaseModel):
    strategy_type: str
    class_name: str
    description: str
    default_params: dict[str, Any]
    parameter_schema: dict[str, dict[str, Any]]
    supported_markets: list[str]
    supported_timeframes: list[str]


class CompatibleStrategiesInput(_StrictInput):
    market: str = Field(min_length=1, max_length=40)
    timeframe: str | None = Field(default=None, max_length=16)
    symbol: str | None = Field(default=None, max_length=32)


class CompatibleStrategiesOutput(BaseModel):
    market: str
    timeframe: str | None
    builtin_strategies: list[dict[str, Any]]
    saved_compatible_configs: list[dict[str, Any]]


class SavedStrategyConfigsOutput(BaseModel):
    count: int
    configs: list[dict[str, Any]]


class RunBacktestInput(_StrictInput):
    strategy_type: str = Field(min_length=1, max_length=64)
    symbol: str = Field(min_length=1, max_length=32)
    timeframe: str = Field(default="1d", max_length=16)
    market: str | None = Field(default=None, max_length=40)
    days: int = Field(default=365, ge=30, le=3650)
    params: dict[str, Any] = Field(default_factory=dict)
    initial_capital: float = Field(default=100_000.0, gt=0.0, le=100_000_000.0)
    commission_pct: float = Field(default=0.001, ge=0.0, lt=0.1)
    slippage_pct: float = Field(default=0.001, ge=0.0, lt=0.1)
    spread_pct: float = Field(default=0.0, ge=0.0, lt=0.1)


class BacktestResultOutput(BaseModel):
    evaluation_id: str
    strategy_type: str
    strategy_name: str
    symbol: str
    market: str | None
    timeframe: str
    data_source: str
    start_date: str
    end_date: str
    metrics: dict[str, Any]
    dominant_regime: str
    volatility_regime: str
    why_summary: str
    warnings: list[str]
    measured_result: Literal[True] = True
    paper_only: Literal[True] = True


class CompareStrategiesItem(_StrictInput):
    strategy_type: str = Field(min_length=1, max_length=64)
    name: str | None = Field(default=None, max_length=80)
    params: dict[str, Any] = Field(default_factory=dict)


class CompareStrategiesInput(_StrictInput):
    strategies: list[CompareStrategiesItem] = Field(min_length=2, max_length=6)
    symbol: str = Field(min_length=1, max_length=32)
    timeframe: str = Field(default="1d", max_length=16)
    market: str | None = Field(default=None, max_length=40)
    days: int = Field(default=365, ge=30, le=3650)
    initial_capital: float = Field(default=100_000.0, gt=0.0, le=100_000_000.0)
    commission_pct: float = Field(default=0.001, ge=0.0, lt=0.1)
    slippage_pct: float = Field(default=0.001, ge=0.0, lt=0.1)
    spread_pct: float = Field(default=0.0, ge=0.0, lt=0.1)


class CompareStrategiesOutput(BaseModel):
    comparison_id: str
    symbol: str
    timeframe: str
    market: str | None
    data_source: str
    start_date: str
    end_date: str
    ranked_strategies: list[dict[str, Any]]
    benchmarks: list[dict[str, Any]]
    comparison_summary: str
    warnings: list[str]
    measured_result: Literal[True] = True
    paper_only: Literal[True] = True


class BacktestHistoryInput(_StrictInput):
    symbol: str | None = Field(default=None, max_length=32)
    strategy_type: str | None = Field(default=None, max_length=64)
    limit: int = Field(default=10, ge=1, le=50)


class BacktestHistoryOutput(BaseModel):
    evaluations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    runtime_backtest_names: list[str]


class GetEvaluationInput(_StrictInput):
    evaluation_id: str | None = Field(default=None, max_length=128)
    comparison_id: str | None = Field(default=None, max_length=128)
    symbol: str | None = Field(default=None, max_length=32)
    strategy_type: str | None = Field(default=None, max_length=64)


class GetEvaluationOutput(BaseModel):
    found: bool
    evaluation: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    unavailable_metrics: list[str] = Field(default_factory=list)
    note: str = ""


class GetRobustnessInput(_StrictInput):
    report_id: str | None = Field(default=None, max_length=128)
    symbol: str | None = Field(default=None, max_length=32)
    strategy_type: str | None = Field(default=None, max_length=64)


class GetRobustnessOutput(BaseModel):
    available: bool
    report: dict[str, Any] | None = None
    note: str = ""


class RunRobustnessInput(_StrictInput):
    strategy_type: str = Field(min_length=1, max_length=64)
    symbol: str = Field(min_length=1, max_length=32)
    timeframe: str = Field(default="1d", max_length=16)
    market: str | None = Field(default=None, max_length=40)
    days: int = Field(default=365, ge=60, le=3650)
    params: dict[str, Any] = Field(default_factory=dict)
    run_walk_forward: bool = False
    commission_pct: float = Field(default=0.001, ge=0.0, lt=0.1)
    slippage_pct: float = Field(default=0.001, ge=0.0, lt=0.1)


class RunRobustnessOutput(BaseModel):
    report_id: str
    strategy_type: str
    symbol: str
    timeframe: str
    data_source: str
    verdict: str
    report: dict[str, Any]
    measured_result: Literal[True] = True


class ScannerResultsFilterInput(_StrictInput):
    market: str | None = Field(default=None, max_length=40)
    strategy: str | None = Field(default=None, max_length=64)
    symbol: str | None = Field(default=None, max_length=32)
    timeframe: str | None = Field(default=None, max_length=16)
    limit: int = Field(default=20, ge=1, le=50)


class ScannerResultsOutput(BaseModel):
    available: bool
    candidates: list[dict[str, Any]]
    rejected_candidates: list[dict[str, Any]]
    note: str = ""


class RunScannerInput(_StrictInput):
    symbols: list[str] = Field(default_factory=list, max_length=10)
    timeframes: list[str] = Field(default_factory=lambda: ["1d"], min_length=1, max_length=3)
    strategies: list[str] = Field(default_factory=list, max_length=13)
    min_quality_score: float = Field(default=40.0, ge=0.0, le=100.0)
    max_candidates: int = Field(default=10, ge=1, le=30)


class MarketBarsSummaryInput(_StrictInput):
    symbol: str = Field(min_length=1, max_length=32)
    timeframe: str = Field(default="1d", max_length=16)
    days: int = Field(default=90, ge=5, le=730)


class MarketBarsSummaryOutput(BaseModel):
    available: bool
    symbol: str
    timeframe: str
    data_source: str
    bar_count: int
    latest_timestamp: str | None = None
    latest_close: float | None = None
    period_high: float | None = None
    period_low: float | None = None
    period_return_pct: float | None = None
    note: str = ""


class BotConfigsOutput(BaseModel):
    active_config_redacted: dict[str, Any]
    saved_strategy_configs: list[dict[str, Any]]
    paper_only: Literal[True] = True


class StrategyConfigChangeInput(_StrictInput):
    config_id: str | None = Field(default=None, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    strategy_type: str = Field(min_length=1, max_length=64)
    timeframe: str = Field(default="1d", max_length=16)
    higher_timeframe: str | None = Field(default=None, max_length=16)
    allow_long: bool = True
    allow_short: bool = True
    markets: list[str] = Field(default_factory=lambda: ["us_equity", "india_equity"])
    symbols: list[str] = Field(default_factory=list, max_length=30)
    params: dict[str, Any] = Field(default_factory=dict)
    description: str = Field(default="", max_length=500)
    enabled: bool = True


class ProposeStrategyConfigOutput(BaseModel):
    validation_passed: bool
    errors: list[str]
    normalized_params: dict[str, Any]
    proposed_record: dict[str, Any]
    requires_confirmation: Literal[True] = True
    applied: Literal[False] = False


class ApplyStrategyConfigOutput(BaseModel):
    applied: bool
    saved_config: dict[str, Any]


class ConfigPatchInput(_StrictInput):
    patch: dict[str, Any] = Field(default_factory=dict)


class ProposeConfigPatchOutput(BaseModel):
    validation_passed: bool
    errors: list[str]
    blocked_keys: list[str]
    proposed_patch_redacted: dict[str, Any]
    requires_confirmation: Literal[True] = True
    applied: Literal[False] = False


class ApplyConfigPatchOutput(BaseModel):
    applied: bool
    persistence_mode: Literal["in_memory_session_only"] = "in_memory_session_only"
    persisted: Literal[False] = False
    runtime_reloaded: Literal[False] = False
    requires_restart_notice: str = (
        "Applied to the in-memory runtime config snapshot for the current process only. "
        "Not persisted to YAML/disk and will reset on restart."
    )
    updated_sections: list[str]
    sanitized_config: dict[str, Any]


class PaperPortfolioOutput(BaseModel):
    cash: float
    positions_value: float
    total_value: float
    total_pnl: float
    daily_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    initial_cash: float
    num_positions: int
    circuit_breaker_active: bool
    kill_switch_engaged: bool
    positions: list[dict[str, Any]]
    open_orders: list[dict[str, Any]]
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True


class PaperHistoryInput(_StrictInput):
    limit: int = Field(default=50, ge=1, le=200)
    symbol: str | None = Field(default=None, max_length=32)


class PaperHistoryOutput(BaseModel):
    orders: list[dict[str, Any]]
    pending_approvals: list[dict[str, Any]]
    executions: list[dict[str, Any]]
    closed_trades: list[dict[str, Any]]
    recent_audit: list[dict[str, Any]]
    paper_only: Literal[True] = True


class RiskDecisionsInput(_StrictInput):
    symbol: str | None = Field(default=None, max_length=32)
    limit: int = Field(default=20, ge=1, le=100)


class RiskDecisionsOutput(BaseModel):
    kill_switch_engaged: bool
    persisted_decisions: list[dict[str, Any]]
    runtime_assessments: list[dict[str, Any]]


class PreparePaperOrderInput(_StrictInput):
    symbol: str = Field(min_length=1, max_length=32)
    side: Literal["buy", "sell"]
    quantity: float = Field(gt=0.0)
    market: str = Field(default="us_equity", max_length=40)
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "market"
    reference_price: float | None = Field(default=None, gt=0.0)
    limit_price: float | None = Field(default=None, gt=0.0)
    stop_price: float | None = Field(default=None, gt=0.0)
    stop_loss: float | None = Field(default=None, gt=0.0)
    take_profit: float | None = Field(default=None, gt=0.0)
    plan_id: str | None = Field(default=None, max_length=128)
    is_fno: bool | None = None
    lot_size: float | None = Field(default=None, gt=0.0)
    timeframe: str = Field(default="1d", max_length=16)


class PreparePaperOrderOutput(BaseModel):
    queued_for_manual_approval: bool
    order_status: str
    order: dict[str, Any]
    risk_decision: dict[str, Any] | None = None
    executed: Literal[False] = False
    manual_approval_required: Literal[True] = True
    paper_only: Literal[True] = True
    live_execution_possible: Literal[False] = False


class CommitteeEvalsInput(_StrictInput):
    limit: int = Field(default=10, ge=1, le=50)
    data_origin: Literal["real_historical", "synthetic_archetype", "mixed"] | None = None


class CommitteeEvalsOutput(BaseModel):
    count: int
    reports: list[dict[str, Any]]


class ExplainCommitteeInput(_StrictInput):
    plan_id: str | None = Field(default=None, max_length=128)
    evaluation_id: str | None = Field(default=None, max_length=128)
    symbol: str | None = Field(default=None, max_length=32)


class ExplainCommitteeOutput(BaseModel):
    found: bool
    source: str | None = None
    committee_summary: dict[str, Any] | None = None
    reviewer_opinions: list[dict[str, Any]] = Field(default_factory=list)
    escalation_reasons: list[str] = Field(default_factory=list)
    failed_or_skipped_models: list[str] = Field(default_factory=list)
    correlated_provider_warning: str = ""
    note: str = ""


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


async def _handle_get_system_health(_args: _EmptyInput, ctx: ToolContext) -> SystemHealthOutput:
    state = get_runtime_state()
    loop = _resolve_loop(ctx)
    loop_running = bool(loop is not None and getattr(loop, "is_running", False))
    pending_count = 0
    try:
        pending_count = len(
            _resolve_paper_engine(ctx).list_orders(status=PaperOrderStatus.PENDING_APPROVAL)
        )
    except Exception:
        pending_count = 0

    sd = _state_dir()
    stores = {
        "strategy_configs": (sd / "strategy_configs.sqlite3").exists(),
        "strategy_evaluations": (sd / "strategy_evaluations.sqlite3").exists(),
        "robustness_reports": (sd / "robustness_reports.sqlite3").exists(),
        "trade_validations": (sd / "trade_validations.sqlite3").exists(),
        "risk_decisions": (sd / "risk_decisions.sqlite3").exists(),
        "committee_evaluations": (sd / "committee_evaluations.sqlite3").exists(),
        "historical_bars": (sd / "historical_bars.sqlite3").exists(),
        "command_center": (sd / "command_center.sqlite3").exists(),
    }
    notes = []
    if loop is None:
        notes.append(
            "Trading runtime is stopped/uninitialized (read-only operations remain available)."
        )
    elif not loop_running:
        notes.append("Trading runtime is initialized with automated loop disabled.")
    if state.kill_switch_engaged:
        notes.append("Kill switch is ENGAGED; all order actions are blocked.")

    status = (
        "kill_switch_engaged"
    ) if state.kill_switch_engaged else ("ready" if loop is not None else "standalone_readonly")
    return SystemHealthOutput(
        status=status,
        loop_initialized=loop is not None,
        loop_running=loop_running,
        is_paused=bool(state.is_paused),
        kill_switch_engaged=bool(state.kill_switch_engaged),
        pending_approvals=pending_count,
        available_stores=stores,
        llm_model_config={
            "primary": ctx.config.primary_model,
            "fallback": ctx.config.fallback_model,
            "lightweight": ctx.config.lightweight_model,
            "complex": ctx.config.complex_model,
        },
        notes=notes,
    )


async def _handle_explain_workspace(
    args: WorkspaceExplainInput, ctx: ToolContext
) -> WorkspaceExplainOutput:
    if args.workspace:
        key = args.workspace.strip().lower().replace(" ", "_").replace("-", "_")
        matched = {
            k: v for k, v in _WORKSPACES_GUIDE.items() if key in k or key in v["title"].lower()
        }
        workspaces = matched or _WORKSPACES_GUIDE
    else:
        workspaces = _WORKSPACES_GUIDE
    cfg = _active_sanitized_config(ctx)
    safe_summary = {
        "risk": cfg.get("risk", {}),
        "scheduler": cfg.get("scheduler", {}),
        "markets": list((cfg.get("markets") or {}).keys()),
        "paper_only": True,
        "manual_approval_required": True,
    }
    return WorkspaceExplainOutput(workspaces=workspaces, safe_settings_summary=safe_summary)


async def _handle_explain_metrics_guide(
    args: MetricsGuideInput, _ctx: ToolContext
) -> MetricsGuideOutput:
    if args.metric:
        key = args.metric.strip().lower().replace(" ", "_").replace("-", "_")
        matched = {k: v for k, v in _METRICS_GUIDE.items() if key in k}
        return MetricsGuideOutput(metrics=matched, found=bool(matched))
    return MetricsGuideOutput(metrics=dict(_METRICS_GUIDE), found=True)


async def _handle_navigation_guidance(
    args: NavigationGuidanceInput, _ctx: ToolContext
) -> NavigationGuidanceOutput:
    g = args.goal.lower()
    if any(w in g for w in ("backtest", "strategy", "compare", "sharpe", "robust", "walk")):
        key = "strategy_lab"
        steps = [
            "Open Strategy Lab",
            "Pick built-in strategy or saved config",
            "Run Backtest or Robustness check",
            "Inspect out-of-sample metrics before paper testing",
        ]
    elif any(w in g for w in ("scan", "opportunit", "setup idea", "find trade")):
        key = "opportunity_scanner"
        steps = [
            "Open Opportunity Scanner",
            "Select symbols, timeframes, and strategies",
            "Inspect candidate scores and rejection reasons",
        ]
    elif any(w in g for w in ("committee", "opinion", "disagree", "agent", "escalat")):
        key = "ai_committee"
        steps = [
            "Open AI Committee",
            "Review Stage 1 and Stage 2 verdicts",
            "Check upstream providers and escalation reasons",
        ]
    elif any(w in g for w in ("paper", "order", "approv", "position", "fill")):
        key = "paper_trading"
        steps = [
            "Open Paper Trading",
            "Review pending manual approvals",
            "Confirm risk checks before approving any paper order",
        ]
    elif any(w in g for w in ("risk", "drawdown", "exposure", "audit", "equity", "pnl")):
        key = "performance_risk"
        steps = [
            "Open Performance & Risk",
            "Review equity curve, drawdown, and exposure",
            "Inspect Phase 9 risk decision audit trail",
        ]
    elif any(w in g for w in ("health", "freellm", "model", "status", "config", "runtime")):
        key = "system_health"
        steps = [
            "Open System Health",
            "Verify FreeLLMAPI authenticated readiness and runtime status",
        ]
    elif any(w in g for w in ("validate", "stop loss", "target", "entry", "plan")):
        key = "trade_setup"
        steps = [
            "Open Trade Setup Validation",
            "Validate structural stop-loss, targets, and costs",
            "Run Phase 9 risk evaluation",
        ]
    elif any(w in g for w in ("chart", "candle", "indicator", "price", "ohlcv")):
        key = "market_terminal"
        steps = [
            "Open Market Terminal",
            "Select symbol and timeframe",
            "Toggle overlays and oscillators",
        ]
    else:
        key = "trading_dashboard"
        steps = [
            "Open Trading Dashboard",
            "Review portfolio KPIs, pending approvals, and runtime status",
        ]
    info = _WORKSPACES_GUIDE[key]
    return NavigationGuidanceOutput(
        recommended_workspace=key,
        workspace_title=info["title"],
        reason=info["purpose"],
        steps=steps,
    )


async def _handle_explain_rejection(
    args: ExplainRejectionInput, ctx: ToolContext
) -> ExplainRejectionOutput:
    state = get_runtime_state()
    plan_dict: dict[str, Any] | None = None
    risk_dict: dict[str, Any] | None = None
    order_dict: dict[str, Any] | None = None
    reasons: list[str] = []
    missing: list[str] = []

    if state.kill_switch_engaged:
        reasons.append("Global kill switch is engaged; all order execution is blocked.")

    val_store = _validation_store()
    if args.plan_id:
        plan = val_store.load(args.plan_id)
        if plan is not None:
            plan_dict = plan.model_dump(mode="json")
            reasons.extend(getattr(plan, "rejection_reasons", []) or [])
        else:
            missing.append(f"trade_plan:{args.plan_id}")
    elif args.symbol:
        plans = val_store.list_plans(symbol=args.symbol.upper(), limit=3)
        if plans:
            plan = plans[0]
            plan_dict = plan.model_dump(mode="json")
            reasons.extend(getattr(plan, "rejection_reasons", []) or [])

    dec_store = _risk_decision_store()
    if args.decision_id:
        dec = dec_store.load(args.decision_id)
        if dec is not None:
            risk_dict = dec.model_dump(mode="json")
            reasons.extend(getattr(dec, "rejection_reasons", []) or [])
        else:
            missing.append(f"risk_decision:{args.decision_id}")
    elif plan_dict is not None:
        decs = dec_store.list_decisions(symbol=plan_dict.get("symbol"), limit=10)
        matched = [d for d in decs if d.plan_id == plan_dict.get("plan_id")]
        if matched:
            risk_dict = matched[0].model_dump(mode="json")
            reasons.extend(getattr(matched[0], "rejection_reasons", []) or [])
    elif args.symbol:
        decs = dec_store.list_decisions(symbol=args.symbol.upper(), limit=3)
        if decs:
            risk_dict = decs[0].model_dump(mode="json")
            reasons.extend(getattr(decs[0], "rejection_reasons", []) or [])

    if args.order_id:
        engine = _resolve_paper_engine(ctx)
        matching_orders = [o for o in engine.list_orders(limit=200) if o.order_id == args.order_id]
        if matching_orders:
            o = matching_orders[0]
            order_dict = o.model_dump(mode="json")
            if getattr(o, "rejection_reason", None):
                reasons.append(str(o.rejection_reason))
        else:
            missing.append(f"order:{args.order_id}")

    assessments = list(state.risk_assessments)
    if args.symbol:
        sym_u = args.symbol.upper()
        assessments = [a for a in assessments if a.symbol.upper() == sym_u]
    recent = [
        {
            "timestamp": a.timestamp,
            "symbol": a.symbol,
            "approved": a.approved,
            "warnings": list(a.warnings),
            "sizing_model": a.sizing_model,
        }
        for a in assessments[-5:]
    ]

    found = any(x is not None for x in (plan_dict, risk_dict, order_dict)) or bool(recent)
    deduped = list(dict.fromkeys(str(r) for r in reasons if r))
    return ExplainRejectionOutput(
        found_evidence=found,
        kill_switch_engaged=bool(state.kill_switch_engaged),
        is_paused=bool(state.is_paused),
        trade_plan=plan_dict,
        risk_decision=risk_dict,
        order=order_dict,
        recent_risk_assessments=recent,
        rejection_reasons=deduped,
        missing_records=missing,
    )


async def _handle_list_strategies(_args: _EmptyInput, _ctx: ToolContext) -> ListStrategiesOutput:
    reg = StrategyRegistry.default()
    items = []
    for stype in reg.list_types():
        cls = reg.get_class(stype)
        doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
        items.append(
            {
                "strategy_type": cls.strategy_type,
                "class_name": cls.__name__,
                "description": doc,
                "default_params": cls.default_params(),
                "supported_markets": _STRATEGY_SUPPORTED_MARKETS.get(stype, list(_DEFAULT_MARKETS)),
                "supported_timeframes": list(_SUPPORTED_TIMEFRAMES),
            }
        )
    return ListStrategiesOutput(count=len(items), strategies=items)


async def _handle_get_strategy_details(
    args: StrategyDetailsInput, _ctx: ToolContext
) -> StrategyDetailsOutput:
    reg = StrategyRegistry.default()
    cls = reg.get_class(args.strategy_type)
    defaults = cls.default_params()
    schema: dict[str, dict[str, Any]] = {}
    for pname, default_val in defaults.items():
        if isinstance(default_val, bool):
            ptype = "boolean"
        elif isinstance(default_val, int):
            ptype = "integer"
        elif isinstance(default_val, float):
            ptype = "number"
        else:
            ptype = "string"
        schema[pname] = {"type": ptype, "default": default_val}
    doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
    return StrategyDetailsOutput(
        strategy_type=cls.strategy_type,
        class_name=cls.__name__,
        description=doc,
        default_params=defaults,
        parameter_schema=schema,
        supported_markets=_STRATEGY_SUPPORTED_MARKETS.get(
            cls.strategy_type, list(_DEFAULT_MARKETS)
        ),
        supported_timeframes=list(_SUPPORTED_TIMEFRAMES),
    )


async def _handle_list_compatible_strategies(
    args: CompatibleStrategiesInput, _ctx: ToolContext
) -> CompatibleStrategiesOutput:
    mkt = args.market.strip().lower()
    tf = args.timeframe.strip() if args.timeframe else None
    sym = args.symbol.strip().upper() if args.symbol else None
    if tf and tf not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe {tf!r}; supported: {_SUPPORTED_TIMEFRAMES}")

    reg = StrategyRegistry.default()
    builtins = []
    for stype in reg.list_types():
        supported = _STRATEGY_SUPPORTED_MARKETS.get(stype, _DEFAULT_MARKETS)
        if mkt in supported or mkt == "all":
            cls = reg.get_class(stype)
            doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
            builtins.append(
                {
                    "strategy_type": cls.strategy_type,
                    "description": doc,
                    "default_params": cls.default_params(),
                }
            )

    saved_compat = []
    try:
        store = StrategyConfigStore(default_strategy_config_db_path())
        for rec in store.list_all():
            rec_mkts = [str(m).lower() for m in (rec.get("markets") or [])]
            rec_syms = [str(s).upper() for s in (rec.get("symbols") or [])]
            if rec_mkts and mkt not in rec_mkts and mkt != "all":
                continue
            if tf and rec.get("timeframe") and rec.get("timeframe") != tf:
                continue
            if sym and rec_syms and sym not in rec_syms:
                continue
            saved_compat.append(rec)
    except Exception:
        saved_compat = []

    return CompatibleStrategiesOutput(
        market=mkt,
        timeframe=tf,
        builtin_strategies=builtins,
        saved_compatible_configs=saved_compat,
    )


async def _handle_get_saved_strategy_configs(
    _args: _EmptyInput, _ctx: ToolContext
) -> SavedStrategyConfigsOutput:
    store = StrategyConfigStore(default_strategy_config_db_path())
    recs = store.list_all()
    return SavedStrategyConfigsOutput(count=len(recs), configs=recs)


async def _handle_run_backtest(args: RunBacktestInput, ctx: ToolContext) -> BacktestResultOutput:
    if ctx.backtests_used >= ctx.config.max_backtests_per_task:
        raise RuntimeError(
            f"Task backtest limit reached ({ctx.config.max_backtests_per_task})."
        )
    if args.days > ctx.config.max_backtest_days:
        raise ValueError(
            f"Requested {args.days} days exceeds Command Center limit of "
            f"{ctx.config.max_backtest_days} days."
        )
    if args.timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe {args.timeframe!r}")

    reg = StrategyRegistry.default()
    merged_params, errors = validate_strategy_params(reg, args.strategy_type, args.params)
    if errors:
        raise ValueError("; ".join(errors))

    sym = args.symbol.strip().upper()
    bars, data_source = await _load_historical_bars_for_tool(sym, args.timeframe, args.days, ctx)
    if not bars:
        raise ValueError(f"No historical OHLCV bars available for {sym} ({args.timeframe}).")

    spec = StrategySpec(
        strategy_type=args.strategy_type.strip().lower(),
        name=args.strategy_type.strip().lower(),
        params=merged_params,
    )
    cost_cfg = EvaluationCostConfig(
        initial_capital=args.initial_capital,
        commission_pct=args.commission_pct,
        slippage_pct=args.slippage_pct,
        spread_pct=args.spread_pct,
    )
    engine = StrategyEvaluationEngine(store=_evaluation_store())
    record = engine.evaluate_single(
        spec,
        bars,
        market=args.market,
        timeframe=args.timeframe,
        cost_config=cost_cfg,
        persist=True,
    )
    return BacktestResultOutput(
        evaluation_id=record.evaluation_id,
        strategy_type=record.strategy_type,
        strategy_name=record.strategy_name,
        symbol=record.symbol,
        market=record.market,
        timeframe=record.timeframe,
        data_source=data_source,
        start_date=record.start_date,
        end_date=record.end_date,
        metrics=record.metrics.model_dump(mode="json"),
        dominant_regime=record.dominant_regime,
        volatility_regime=record.volatility_regime,
        why_summary=record.why_summary,
        warnings=list(record.warnings),
    )


async def _handle_compare_strategies(
    args: CompareStrategiesInput, ctx: ToolContext
) -> CompareStrategiesOutput:
    if ctx.backtests_used >= ctx.config.max_backtests_per_task:
        raise RuntimeError(
            f"Task backtest limit reached ({ctx.config.max_backtests_per_task})."
        )
    if args.days > ctx.config.max_backtest_days:
        raise ValueError(
            f"Requested {args.days} days exceeds Command Center limit of "
            f"{ctx.config.max_backtest_days} days."
        )
    if args.timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe {args.timeframe!r}")

    reg = StrategyRegistry.default()
    specs: list[StrategySpec] = []
    for item in args.strategies:
        merged, errors = validate_strategy_params(reg, item.strategy_type, item.params)
        if errors:
            raise ValueError(f"{item.strategy_type}: " + "; ".join(errors))
        specs.append(
            StrategySpec(
                strategy_type=item.strategy_type.strip().lower(),
                name=item.name or item.strategy_type.strip().lower(),
                params=merged,
            )
        )

    sym = args.symbol.strip().upper()
    bars, data_source = await _load_historical_bars_for_tool(sym, args.timeframe, args.days, ctx)
    if not bars:
        raise ValueError(f"No historical OHLCV bars available for {sym} ({args.timeframe}).")

    cost_cfg = EvaluationCostConfig(
        initial_capital=args.initial_capital,
        commission_pct=args.commission_pct,
        slippage_pct=args.slippage_pct,
        spread_pct=args.spread_pct,
    )
    engine = StrategyEvaluationEngine(store=_evaluation_store())
    report = engine.compare(
        specs,
        {(sym, args.timeframe): bars},
        market=args.market,
        cost_config=cost_cfg,
        ranking_criteria=RankingCriteria(),
        persist=True,
    )
    return CompareStrategiesOutput(
        comparison_id=report.comparison_id,
        symbol=sym,
        timeframe=args.timeframe,
        market=report.market,
        data_source=data_source,
        start_date=report.start_date,
        end_date=report.end_date,
        ranked_strategies=[r.model_dump(mode="json") for r in report.ranked_strategies],
        benchmarks=[b.model_dump(mode="json") for b in report.benchmarks],
        comparison_summary=report.comparison_summary,
        warnings=list(report.warnings),
    )


async def _handle_backtest_history(
    args: BacktestHistoryInput, _ctx: ToolContext
) -> BacktestHistoryOutput:
    store = _evaluation_store()
    evals = store.list_evaluations(
        symbol=args.symbol.upper() if args.symbol else None,
        strategy_type=args.strategy_type.lower() if args.strategy_type else None,
        limit=args.limit,
    )
    comps = store.list_comparisons(limit=min(args.limit, 20))
    return BacktestHistoryOutput(
        evaluations=[
            {
                "evaluation_id": e.evaluation_id,
                "strategy_type": e.strategy_type,
                "symbol": e.symbol,
                "timeframe": e.timeframe,
                "net_return_pct": e.metrics.net_return_pct,
                "win_rate_pct": e.metrics.win_rate_pct,
                "profit_factor": e.metrics.profit_factor,
                "max_drawdown_pct": e.metrics.max_drawdown_pct,
                "sharpe_ratio": e.metrics.sharpe_ratio,
                "calmar_ratio": e.metrics.calmar_ratio,
                "total_trades": e.metrics.total_trades,
                "evaluated_at": e.evaluated_at.isoformat(),
            }
            for e in evals
        ],
        comparisons=[
            {
                "comparison_id": c.comparison_id,
                "instruments": c.instruments,
                "timeframes": c.timeframes,
                "top_strategy": c.ranked_strategies[0].strategy_type
                if c.ranked_strategies
                else None,
                "created_at": c.created_at.isoformat(),
            }
            for c in comps
        ],
        runtime_backtest_names=sorted(get_runtime_state().backtests.keys()),
    )


async def _handle_get_evaluation(
    args: GetEvaluationInput, _ctx: ToolContext
) -> GetEvaluationOutput:
    store = _evaluation_store()
    if args.comparison_id:
        comp = store.load_comparison(args.comparison_id)
        if comp is None:
            return GetEvaluationOutput(
                found=False, note=f"Comparison {args.comparison_id!r} not found."
            )
        return GetEvaluationOutput(found=True, comparison=comp.model_dump(mode="json"))
    if args.evaluation_id:
        ev = store.load_evaluation(args.evaluation_id)
        if ev is None:
            return GetEvaluationOutput(
                found=False, note=f"Evaluation {args.evaluation_id!r} not found."
            )
        return GetEvaluationOutput(
            found=True,
            evaluation=ev.model_dump(mode="json"),
            unavailable_metrics=list(ev.metrics.unavailable_metrics),
        )
    evals = store.list_evaluations(
        symbol=args.symbol.upper() if args.symbol else None,
        strategy_type=args.strategy_type.lower() if args.strategy_type else None,
        limit=1,
    )
    if not evals:
        return GetEvaluationOutput(
            found=False, note="No persisted strategy evaluations matched the filter."
        )
    ev = evals[0]
    return GetEvaluationOutput(
        found=True,
        evaluation=ev.model_dump(mode="json"),
        unavailable_metrics=list(ev.metrics.unavailable_metrics),
    )


async def _handle_get_robustness(
    args: GetRobustnessInput, _ctx: ToolContext
) -> GetRobustnessOutput:
    store = _robustness_store()
    if args.report_id:
        rep = store.load_report(args.report_id)
        if rep is None:
            return GetRobustnessOutput(
                available=False, note=f"Robustness report {args.report_id!r} not found."
            )
        return GetRobustnessOutput(available=True, report=rep.model_dump(mode="json"))
    reps = store.list_reports(
        symbol=args.symbol.upper() if args.symbol else None,
        strategy_type=args.strategy_type.lower() if args.strategy_type else None,
        limit=1,
    )
    if not reps:
        return GetRobustnessOutput(
            available=False, note="No persisted robustness reports matched the filter."
        )
    return GetRobustnessOutput(available=True, report=reps[0].model_dump(mode="json"))


async def _handle_run_robustness(args: RunRobustnessInput, ctx: ToolContext) -> RunRobustnessOutput:
    if ctx.backtests_used >= ctx.config.max_backtests_per_task:
        raise RuntimeError(
            f"Task backtest limit reached ({ctx.config.max_backtests_per_task})."
        )
    if args.days > ctx.config.max_backtest_days:
        raise ValueError(
            f"Requested {args.days} days exceeds Command Center limit of "
            f"{ctx.config.max_backtest_days} days."
        )
    reg = StrategyRegistry.default()
    merged, errors = validate_strategy_params(reg, args.strategy_type, args.params)
    if errors:
        raise ValueError("; ".join(errors))
    sym = args.symbol.strip().upper()
    bars, data_source = await _load_historical_bars_for_tool(sym, args.timeframe, args.days, ctx)
    if not bars:
        raise ValueError(f"No historical OHLCV bars available for {sym} ({args.timeframe}).")
    spec = StrategySpec(
        strategy_type=args.strategy_type.strip().lower(),
        name=args.strategy_type.strip().lower(),
        params=merged,
    )
    tester = RobustnessTester(store=_robustness_store())
    report = tester.evaluate(
        spec,
        bars,
        market=args.market,
        timeframe=args.timeframe,
        cost_config=EvaluationCostConfig(
            commission_pct=args.commission_pct,
            slippage_pct=args.slippage_pct,
        ),
        robustness_config=RobustnessConfig(
            walk_forward=WalkForwardConfig() if args.run_walk_forward else None
        ),
        persist=True,
    )
    return RunRobustnessOutput(
        report_id=report.report_id,
        strategy_type=report.strategy_type,
        symbol=report.symbol,
        timeframe=report.timeframe,
        data_source=data_source,
        verdict=report.verdict.value,
        report=report.model_dump(mode="json"),
    )


async def _handle_get_scanner_results(
    args: ScannerResultsFilterInput, ctx: ToolContext
) -> ScannerResultsOutput:
    loop = _resolve_loop(ctx)
    latest = None
    if loop is not None:
        scanner = getattr(loop, "_phase5_opportunity_scanner", None)
        latest = getattr(scanner, "last_result", None) or getattr(loop, "_last_scan_result", None)
    if latest is None:
        return ScannerResultsOutput(
            available=False,
            candidates=[],
            rejected_candidates=[],
            note=(
                "No Phase 5 opportunity scan result is cached in the current runtime. Run "
                "run_opportunity_scan first (requires initialized runtime)."
            ),
        )

    def _matches(item: dict[str, Any]) -> bool:
        if args.symbol and str(item.get("symbol", "")).upper() != args.symbol.upper():
            return False
        if args.market and str(item.get("market", "")).lower() != args.market.lower():
            return False
        if args.timeframe and str(item.get("timeframe", "")) != args.timeframe:
            return False
        if (
            args.strategy
            and args.strategy.lower()
            not in str(item.get("strategy_name", item.get("strategy", ""))).lower()
        ):
            return False
        return True

    raw = latest.model_dump(mode="json") if hasattr(latest, "model_dump") else dict(latest)
    cands = [c for c in raw.get("candidates", []) if _matches(c)][: args.limit]
    rejs = [r for r in raw.get("rejected_candidates", []) if _matches(r)][: args.limit]
    return ScannerResultsOutput(available=True, candidates=cands, rejected_candidates=rejs)


async def _handle_run_scanner(args: RunScannerInput, ctx: ToolContext) -> ScannerResultsOutput:
    from nexustrade.scanner import OpportunityScanner, ScannerConfig, watchlist_from_config

    loop = _resolve_loop(ctx)
    if loop is None or getattr(loop, "data_provider", None) is None:
        return ScannerResultsOutput(
            available=False,
            candidates=[],
            rejected_candidates=[],
            note=(
                "Runtime data provider is not initialized; initialize the runtime before running "
                "live opportunity scans."
            ),
        )

    all_wl = watchlist_from_config(loop.config)
    if args.symbols:
        by_sym = {item.symbol.upper(): item for item in all_wl}
        selected = [by_sym[s.strip().upper()] for s in args.symbols if s.strip().upper() in by_sym]
        if not selected:
            raise ValueError("None of the requested symbols are in the configured watchlist.")
    else:
        selected = all_wl[:8]

    cfg = ScannerConfig(
        timeframes=args.timeframes,
        strategies=args.strategies,
        min_quality_score=args.min_quality_score,
        max_candidates=args.max_candidates,
    )
    scanner = getattr(loop, "_phase5_opportunity_scanner", None)
    if scanner is None:
        scanner = OpportunityScanner(config=cfg)
        setattr(loop, "_phase5_opportunity_scanner", scanner)
    res = await scanner.scan_provider(loop.data_provider, watchlist=selected, config=cfg)
    setattr(loop, "_last_scan_result", res)
    raw = res.model_dump(mode="json")
    return ScannerResultsOutput(
        available=True,
        candidates=raw.get("candidates", [])[: args.max_candidates],
        rejected_candidates=raw.get("rejected_candidates", [])[: args.max_candidates],
        note="Closed-candle scan completed (read-only; no orders created).",
    )


async def _handle_market_bars_summary(
    args: MarketBarsSummaryInput, ctx: ToolContext
) -> MarketBarsSummaryOutput:
    sym = args.symbol.strip().upper()
    bars, source = await _load_historical_bars_for_tool(sym, args.timeframe, args.days, ctx)
    if not bars:
        return MarketBarsSummaryOutput(
            available=False,
            symbol=sym,
            timeframe=args.timeframe,
            data_source=source,
            bar_count=0,
            note=f"No OHLCV bars available for {sym} ({args.timeframe}).",
        )
    first = bars[0]
    last = bars[-1]
    pct = ((last.close - first.close) / first.close * 100.0) if first.close > 0 else None
    return MarketBarsSummaryOutput(
        available=True,
        symbol=sym,
        timeframe=args.timeframe,
        data_source=source,
        bar_count=len(bars),
        latest_timestamp=last.timestamp.isoformat(),
        latest_close=float(last.close),
        period_high=float(max(b.high for b in bars)),
        period_low=float(min(b.low for b in bars)),
        period_return_pct=round(pct, 4) if pct is not None else None,
        note="Untrusted market data summary; closed candles only.",
    )


async def _handle_list_bot_configs(_args: _EmptyInput, ctx: ToolContext) -> BotConfigsOutput:
    saved = []
    try:
        saved = StrategyConfigStore(default_strategy_config_db_path()).list_all()
    except Exception:
        saved = []
    return BotConfigsOutput(
        active_config_redacted=_active_sanitized_config(ctx),
        saved_strategy_configs=saved,
    )


def _validate_strategy_config_payload(
    args: StrategyConfigChangeInput,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    reg = StrategyRegistry.default()
    merged, errors = validate_strategy_params(reg, args.strategy_type, args.params)
    if args.timeframe not in TIMEFRAME_SECONDS:
        errors.append(f"Unsupported timeframe {args.timeframe!r}")
    if args.higher_timeframe and args.higher_timeframe not in TIMEFRAME_SECONDS:
        errors.append(f"Unsupported higher_timeframe {args.higher_timeframe!r}")
    if not args.name.strip():
        errors.append("Configuration name must not be empty.")
    cfg_id = (
        args.config_id.strip()
        if args.config_id and args.config_id.strip()
        else f"sc_{uuid.uuid4().hex[:12]}"
    )
    record = {
        "config_id": cfg_id,
        "name": args.name.strip(),
        "strategy_type": args.strategy_type.strip().lower(),
        "description": args.description,
        "timeframe": args.timeframe,
        "higher_timeframe": args.higher_timeframe,
        "allow_long": args.allow_long,
        "allow_short": args.allow_short,
        "markets": list(args.markets),
        "symbols": [s.strip().upper() for s in args.symbols if s.strip()],
        "params": merged,
        "enabled": bool(args.enabled),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return merged, record, errors


async def _handle_propose_strategy_config(
    args: StrategyConfigChangeInput, _ctx: ToolContext
) -> ProposeStrategyConfigOutput:
    merged, record, errors = _validate_strategy_config_payload(args)
    return ProposeStrategyConfigOutput(
        validation_passed=not errors,
        errors=errors,
        normalized_params=merged,
        proposed_record=record,
    )


async def _handle_apply_strategy_config(
    args: StrategyConfigChangeInput, _ctx: ToolContext
) -> ApplyStrategyConfigOutput:
    _merged, record, errors = _validate_strategy_config_payload(args)
    if errors:
        raise ValueError("; ".join(errors))
    saved = StrategyConfigStore(default_strategy_config_db_path()).save(record)
    return ApplyStrategyConfigOutput(applied=True, saved_config=saved)


_ALWAYS_BLOCKED_CONFIG_SECTIONS = frozenset(
    {"risk", "execution", "command_center", "committee", "brokers"}
)
_REDACTED_SENTINEL = "***REDACTED***"


def _contains_redacted_placeholder(payload: Any) -> bool:
    """Return True if a config patch contains literal '***REDACTED***' placeholders."""
    if isinstance(payload, str):
        return _REDACTED_SENTINEL in payload
    if isinstance(payload, dict):
        return any(_contains_redacted_placeholder(v) for v in payload.values())
    if isinstance(payload, (list, tuple)):
        return any(_contains_redacted_placeholder(v) for v in payload)
    return False


def _load_real_config_base(ctx: ToolContext) -> dict[str, Any] | None:
    """Load real unredacted config snapshot without persisting redacted placeholders."""
    import copy

    state = get_runtime_state()
    if state.config_snapshot and not _contains_redacted_placeholder(state.config_snapshot):
        return copy.deepcopy(state.config_snapshot)
    loop = _resolve_loop(ctx)
    if loop is not None and getattr(loop, "config", None) is not None:
        return loop.config.model_dump(mode="json")
    cfg_path = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
    try:
        from nexustrade.core.config import load_config

        return load_config(cfg_path).model_dump(mode="json")
    except Exception:
        return None


def _collect_nested_protected_keys(payload: Any, *, prefix: str = "") -> list[str]:
    """Recursively find case-insensitive matches for protected config sections."""
    found: list[str] = []
    if isinstance(payload, dict):
        for raw_key, value in payload.items():
            key_str = str(raw_key)
            norm = key_str.strip().lower()
            path = f"{prefix}.{key_str}" if prefix else key_str
            if prefix and norm in _ALWAYS_BLOCKED_CONFIG_SECTIONS:
                found.append(path)
            found.extend(_collect_nested_protected_keys(value, prefix=path))
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            found.extend(_collect_nested_protected_keys(item, prefix=f"{prefix}[{idx}]"))
    return found


def _validate_safe_config_patch(
    patch: dict[str, Any], ctx: ToolContext
) -> tuple[list[str], list[str]]:
    from nexustrade.core.config import NexusTradeConfig
    from nexustrade.web.api.config import _NON_RELOADABLE_SECTIONS, _deep_merge, _has_sensitive_keys

    errors: list[str] = []
    blocked: list[str] = []
    if not patch:
        errors.append("Configuration patch must not be empty.")
        return errors, blocked

    allowed_top_level = frozenset(
        str(name).lower() for name in NexusTradeConfig.model_fields.keys()
    )
    normalized_top_keys: list[str] = []
    for raw_key in patch.keys():
        if not isinstance(raw_key, str) or not raw_key.strip():
            key_label = repr(raw_key)
            if key_label not in blocked:
                blocked.append(key_label)
            errors.append(f"Invalid top-level configuration key {key_label}.")
            continue
        norm = raw_key.strip().lower()
        normalized_top_keys.append(norm)
        if norm in _ALWAYS_BLOCKED_CONFIG_SECTIONS:
            if raw_key not in blocked:
                blocked.append(raw_key)
            errors.append(
                f"Section '{norm}' cannot be modified through Command Center; use the authorized "
                "config workflow."
            )
        elif norm not in allowed_top_level:
            if raw_key not in blocked:
                blocked.append(raw_key)
            errors.append(f"Unknown top-level configuration section '{raw_key}' is not permitted.")
        elif raw_key != norm:
            if raw_key not in blocked:
                blocked.append(raw_key)
            errors.append(
                f"Top-level configuration key '{raw_key}' must use canonical lowercase name "
                f"'{norm}'."
            )

    nested_protected = _collect_nested_protected_keys(patch)
    for path in nested_protected:
        if path not in blocked:
            blocked.append(path)
        errors.append(
            f"Nested protected configuration key '{path}' cannot be modified through Command "
            "Center."
        )

    if _has_sensitive_keys(patch):
        errors.append("Sensitive keys/credentials cannot be modified via Command Center.")
        blocked.extend(sorted(str(k) for k in patch.keys()))
    if _contains_redacted_placeholder(patch):
        errors.append("Patch must not contain '***REDACTED***' placeholder values.")
        blocked.extend(sorted(str(k) for k in patch.keys()))
    if _resolve_loop(ctx) is not None:
        hot_blocked = sorted(_NON_RELOADABLE_SECTIONS.intersection(normalized_top_keys))
        for key in hot_blocked:
            if key not in blocked:
                blocked.append(key)
        if hot_blocked:
            errors.append(
                f"Sections {hot_blocked} cannot be hot-reloaded while the runtime is initialized."
            )
    if not errors:
        current = _load_real_config_base(ctx)
        if current is None:
            errors.append("Active configuration base could not be loaded safely.")
        elif isinstance(current.get("llm"), dict) and "risk" in current:
            try:
                merged = _deep_merge(current, patch)
                NexusTradeConfig.model_validate(merged)
            except Exception as exc:
                errors.append(f"Merged configuration validation failed: {exc}")
    return errors, sorted(set(blocked))


async def _handle_propose_config_patch(
    args: ConfigPatchInput, ctx: ToolContext
) -> ProposeConfigPatchOutput:
    errors, blocked = _validate_safe_config_patch(args.patch, ctx)
    return ProposeConfigPatchOutput(
        validation_passed=not errors,
        errors=errors,
        blocked_keys=blocked,
        proposed_patch_redacted=redact_secrets(args.patch),
    )


async def _handle_apply_config_patch(
    args: ConfigPatchInput, ctx: ToolContext
) -> ApplyConfigPatchOutput:
    """Apply a validated safe patch to the IN-MEMORY session snapshot only (never persisted)."""
    from nexustrade.web.api.config import _deep_merge, _sanitize

    errors, blocked = _validate_safe_config_patch(args.patch, ctx)
    if errors:
        raise PermissionError("; ".join(errors)) if blocked else ValueError("; ".join(errors))
    base = _load_real_config_base(ctx)
    if base is None:
        raise PermissionError(
            "Refusing to apply in-memory config patch: unredacted base configuration unavailable."
        )
    if _contains_redacted_placeholder(base):
        raise PermissionError(
            "Refusing to apply in-memory config patch: base snapshot contains redacted "
            "placeholders."
        )
    merged = _deep_merge(base, args.patch)
    if _contains_redacted_placeholder(merged):
        raise PermissionError(
            "Refusing to apply in-memory config patch: merged snapshot contains redacted "
            "placeholders."
        )
    state = get_runtime_state()
    state.config_snapshot = merged
    state.record_audit(
        "config",
        "info",
        "Command Center applied confirmed IN-MEMORY ONLY config patch "
        f"(not persisted to disk; resets on restart): {sorted(args.patch.keys())}",
    )
    return ApplyConfigPatchOutput(
        applied=True,
        updated_sections=sorted(args.patch.keys()),
        sanitized_config=_sanitize(merged),
    )


async def _handle_get_paper_portfolio(_args: _EmptyInput, ctx: ToolContext) -> PaperPortfolioOutput:
    engine = _resolve_paper_engine(ctx)
    pstate = engine.get_portfolio_state()
    perf = engine.get_performance_summary()
    positions = engine.list_positions(include_closed=False)
    open_orders = [
        o.model_dump(mode="json")
        for o in engine.list_orders(limit=200)
        if o.status
        in (
            PaperOrderStatus.OPEN,
            PaperOrderStatus.PARTIALLY_FILLED,
            PaperOrderStatus.PENDING_APPROVAL,
        )
    ]
    return PaperPortfolioOutput(
        cash=pstate.cash,
        positions_value=sum(p.quantity * p.current_price for p in positions),
        total_value=pstate.total_value,
        total_pnl=pstate.total_pnl,
        daily_pnl=pstate.daily_pnl,
        realized_pnl=perf.realized_pnl,
        unrealized_pnl=perf.unrealized_pnl,
        initial_cash=perf.initial_cash,
        num_positions=len(positions),
        circuit_breaker_active=bool(pstate.circuit_breaker_active),
        kill_switch_engaged=bool(get_runtime_state().kill_switch_engaged),
        positions=[
            {
                "symbol": p.symbol,
                "quantity": p.quantity,
                "avg_entry_price": p.avg_entry_price,
                "current_price": p.current_price,
                "unrealized_pnl": p.unrealized_pnl,
                "realized_pnl": p.realized_pnl,
                "market": p.market,
            }
            for p in positions
        ],
        open_orders=open_orders,
    )


async def _handle_get_paper_history(
    args: PaperHistoryInput, ctx: ToolContext
) -> PaperHistoryOutput:
    engine = _resolve_paper_engine(ctx)
    sym_u = args.symbol.upper() if args.symbol else None

    def _filt(items: list[Any]) -> list[dict[str, Any]]:
        out = []
        for item in items:
            if sym_u and str(getattr(item, "symbol", "")).upper() != sym_u:
                continue
            out.append(item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item))
        return out[: args.limit]

    orders = engine.list_orders(limit=args.limit)
    pending = engine.list_orders(status=PaperOrderStatus.PENDING_APPROVAL, limit=args.limit)
    execs = engine.list_executions(limit=args.limit)
    trades = engine.list_trades(limit=args.limit) if hasattr(engine, "list_trades") else []
    audit = engine.list_audit(limit=args.limit) if hasattr(engine, "list_audit") else []
    return PaperHistoryOutput(
        orders=_filt(orders),
        pending_approvals=_filt(pending),
        executions=_filt(execs),
        closed_trades=_filt(trades),
        recent_audit=_filt(audit),
    )


async def _handle_get_risk_decisions(
    args: RiskDecisionsInput, _ctx: ToolContext
) -> RiskDecisionsOutput:
    decs = _risk_decision_store().list_decisions(
        symbol=args.symbol.upper() if args.symbol else None,
        limit=args.limit,
    )
    assessments = list(get_runtime_state().risk_assessments)
    if args.symbol:
        su = args.symbol.upper()
        assessments = [a for a in assessments if a.symbol.upper() == su]
    return RiskDecisionsOutput(
        kill_switch_engaged=bool(get_runtime_state().kill_switch_engaged),
        persisted_decisions=[d.model_dump(mode="json") for d in decs],
        runtime_assessments=[
            {
                "timestamp": a.timestamp,
                "symbol": a.symbol,
                "approved": a.approved,
                "position_size": a.position_size,
                "stop_loss_price": a.stop_loss_price,
                "take_profit_price": a.take_profit_price,
                "risk_reward_ratio": a.risk_reward_ratio,
                "warnings": list(a.warnings),
            }
            for a in assessments[-args.limit :]
        ],
    )


async def _handle_prepare_paper_order(
    args: PreparePaperOrderInput, ctx: ToolContext
) -> PreparePaperOrderOutput:
    """
    Queue a PENDING_APPROVAL paper order after deterministic risk checks. NEVER executes fills.
    """
    from nexustrade.execution.approval_auth import strip_untrusted_approval_metadata

    if get_runtime_state().kill_switch_engaged:
        raise PermissionError("Kill switch is engaged; cannot prepare paper orders.")

    engine = _resolve_paper_engine(ctx)
    risk_decision_dict: dict[str, Any] | None = None

    # Fail closed: Phase 9 deterministic portfolio-risk evaluation is mandatory before queuing.
    if not args.plan_id or not args.plan_id.strip():
        raise PermissionError(
            "NEEDS_REVIEW: Validated trade plan_id is required so deterministic Phase 9 "
            "portfolio-risk evaluation can run before queuing a paper-order proposal."
        )

    plan = _validation_store().load(args.plan_id)
    if plan is None:
        raise PermissionError(
            f"NEEDS_REVIEW: Validated trade plan {args.plan_id!r} not found; "
            "cannot run mandatory Phase 9 portfolio-risk evaluation."
        )

    # Strictly enforce consistency between caller arguments and the validated plan,
    # deriving authoritative protective prices directly from the plan before queuing.
    plan_symbol = plan.symbol.strip().upper()
    plan_market = plan.market.strip().lower()
    plan_side = "buy" if plan.direction == "LONG" else "sell"
    plan_timeframe = plan.timeframe.strip().lower()
    if args.symbol.strip().upper() != plan_symbol:
        raise PermissionError(
            f"Order symbol ({args.symbol}) does not match validated trade plan symbol "
            f"({plan_symbol})."
        )
    if args.market.strip().lower() != plan_market:
        raise PermissionError(
            f"Order market ({args.market}) does not match validated trade plan market "
            f"({plan_market})."
        )
    if args.side != plan_side:
        raise PermissionError(
            f"Order side ({args.side}) contradicts validated trade plan direction "
            f"({plan.direction})."
        )
    if args.timeframe.strip().lower() != plan_timeframe:
        raise PermissionError(
            f"Order timeframe ({args.timeframe}) does not match validated trade plan timeframe "
            f"({plan_timeframe})."
        )
    if plan.stop_loss is None:
        raise PermissionError(
            f"NEEDS_REVIEW: Validated trade plan {args.plan_id!r} is missing a structural "
            "stop-loss."
        )
    raw_plan_sl = plan.stop_loss.stop_loss_price
    if (
        isinstance(raw_plan_sl, bool)
        or not isinstance(raw_plan_sl, (int, float))
        or not math.isfinite(float(raw_plan_sl))
        or float(raw_plan_sl) <= 0.0
    ):
        raise PermissionError(
            f"NEEDS_REVIEW: Validated trade plan {args.plan_id!r} has an invalid structural "
            f"stop-loss ({raw_plan_sl!r})."
        )
    eff_stop_loss = float(raw_plan_sl)
    if args.stop_loss is not None and not math.isclose(
        float(args.stop_loss), eff_stop_loss, rel_tol=1e-9, abs_tol=1e-6
    ):
        raise PermissionError(
            f"Order stop_loss ({args.stop_loss}) does not match validated trade plan "
            f"stop_loss ({eff_stop_loss})."
        )
    plan_target_legs = [
        t
        for t in (plan.targets or [])
        if math.isfinite(float(t.price))
        and float(t.price) > 0.0
        and 0.0 < float(t.partial_exit_pct) <= 1.0
    ]
    eff_take_profit: float | None = (
        float(plan_target_legs[0].price)
        if plan_target_legs
        else (
            float(plan.targets[0].price)
            if plan.targets
            and math.isfinite(float(plan.targets[0].price))
            and float(plan.targets[0].price) > 0.0
            else None
        )
    )
    if args.take_profit is not None:
        if eff_take_profit is None:
            raise PermissionError(
                "Order take_profit was supplied, but validated trade plan defines no profit "
                "targets."
            )
        if not math.isclose(
            float(args.take_profit), eff_take_profit, rel_tol=1e-9, abs_tol=1e-6
        ):
            raise PermissionError(
                f"Order take_profit ({args.take_profit}) does not match validated trade plan "
                f"primary target ({eff_take_profit})."
            )

    loop = _resolve_loop(ctx)
    if (
        loop is None
        or getattr(loop, "config", None) is None
        or not callable(getattr(loop, "_portfolio_snapshot", None))
    ):
        raise PermissionError(
            "NEEDS_REVIEW: Paper trading runtime is not initialized; "
            "cannot obtain a fresh portfolio snapshot for mandatory Phase 9 risk evaluation."
        )

    risk_cfg = PortfolioRiskConfig.from_nexus_risk_config(loop.config.risk)
    cb = getattr(getattr(loop, "risk_engine", None), "circuit_breaker", None)
    manager = PortfolioRiskManager(
        config=risk_cfg, circuit_breaker=cb, store=_risk_decision_store()
    )
    portfolio = await loop._portfolio_snapshot()
    is_fno = bool(args.is_fno) or plan_market == "india_fno"
    if plan_market == "india_fno" and args.is_fno is False:
        raise PermissionError(
            "Contradictory input: is_fno=false cannot override india_fno validation."
        )
    constraint_kwargs: dict[str, Any] = {
        "market": plan_market,
        "shortable": False,
        "is_fno": is_fno,
    }
    if args.lot_size is not None:
        constraint_kwargs["lot_size"] = args.lot_size
    constraints = MarketConstraints(**constraint_kwargs)
    dec = manager.evaluate(plan, portfolio, constraints=constraints)
    risk_decision_dict = dec.model_dump(mode="json")
    if dec.verdict in {RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW}:
        raise PermissionError(
            f"Deterministic risk engine returned {dec.verdict.value}: "
            + "; ".join(dec.rejection_reasons or dec.warnings or [dec.summary])
        )

    safe_meta = strip_untrusted_approval_metadata(
        {"source": "command_center", "task_id": ctx.task_id, "requested_by": ctx.actor}
    )
    # submit_order_for_approval ALWAYS places the order in PENDING_APPROVAL — never executes.
    order = engine.submit_order_for_approval(
        symbol=plan_symbol,
        side=plan_side,
        quantity=args.quantity,
        order_type=args.order_type,
        market=plan_market,
        reference_price=args.reference_price,
        limit_price=args.limit_price,
        stop_price=args.stop_price,
        stop_loss=eff_stop_loss,
        take_profit=eff_take_profit,
        plan_id=args.plan_id,
        is_fno=args.is_fno,
        lot_size=args.lot_size,
        timeframe=plan_timeframe,
        metadata=safe_meta,
    )
    return PreparePaperOrderOutput(
        queued_for_manual_approval=True,
        order_status=order.status.value,
        order=order.model_dump(mode="json"),
        risk_decision=risk_decision_dict,
    )


async def _handle_get_committee_evals(
    args: CommitteeEvalsInput, _ctx: ToolContext
) -> CommitteeEvalsOutput:
    store = _committee_eval_store()
    reps = store.list_reports(limit=args.limit, data_origin=args.data_origin)
    return CommitteeEvalsOutput(
        count=len(reps),
        reports=[r.model_dump(mode="json") for r in reps],
    )


async def _handle_explain_committee(
    args: ExplainCommitteeInput, _ctx: ToolContext
) -> ExplainCommitteeOutput:
    if args.evaluation_id:
        reps = _committee_eval_store().list_reports(limit=50)
        matched = [r for r in reps if r.evaluation_id == args.evaluation_id]
        if matched:
            rep = matched[0].model_dump(mode="json")
            opinions: list[dict[str, Any]] = []
            esc: list[str] = []
            failed: list[str] = []
            corr = ""
            for case in rep.get("cases", []):
                for dec in case.get("decisions", []):
                    opinions.extend(dec.get("opinions", []))
                    esc.extend(dec.get("escalation_reasons", []))
                    failed.extend(dec.get("failed_agents", []))
                    failed.extend(dec.get("skipped_agents", []))
                    failed.extend(dec.get("deferred_models", []))
                    if dec.get("correlated_provider_warning"):
                        corr = dec["correlated_provider_warning"]
            return ExplainCommitteeOutput(
                found=True,
                source="committee_evaluation_store",
                committee_summary={
                    "evaluation_id": rep.get("evaluation_id"),
                    "profile_name": rep.get("profile_name"),
                    "data_origin": rep.get("data_origin"),
                    "case_count": rep.get("case_count"),
                    "verdict_distribution": rep.get("verdict_distribution"),
                },
                reviewer_opinions=opinions[:16],
                escalation_reasons=list(dict.fromkeys(esc)),
                failed_or_skipped_models=list(dict.fromkeys(failed)),
                correlated_provider_warning=corr,
            )

    val_store = _validation_store()
    plan = val_store.load(args.plan_id) if args.plan_id else None
    if plan is None and args.symbol:
        plans = val_store.list_plans(symbol=args.symbol.upper(), limit=5)
        for cand in plans:
            if (
                getattr(cand, "committee", None) is not None
                or getattr(cand, "committee_summary", None) is not None
            ):
                plan = cand
                break
    committee_obj = (
        (getattr(plan, "committee", None) or getattr(plan, "committee_summary", None))
        if plan is not None
        else None
    )
    if plan is not None and committee_obj is not None:
        cs = committee_obj.model_dump(mode="json")
        failed = (
            list(cs.get("failed_agents", []))
            + list(cs.get("skipped_agents", []))
            + list(cs.get("deferred_models", []))
        )
        return ExplainCommitteeOutput(
            found=True,
            source="trade_validation_store",
            committee_summary=cs,
            reviewer_opinions=[],
            escalation_reasons=list(cs.get("escalation_reasons", [])),
            failed_or_skipped_models=list(dict.fromkeys(failed)),
            correlated_provider_warning=str(cs.get("correlated_provider_warning", "")),
            note=(
                "Persisted trade validation stores the committee summary; per-agent raw opinions "
                "are only retained when recorded in committee evaluations."
            ),
        )

    return ExplainCommitteeOutput(
        found=False,
        note=(
            "No persisted committee decision matched the requested plan_id, evaluation_id, or "
            "symbol. Missing evidence is never fabricated."
        ),
    )


async def _handle_prohibited(_args: _EmptyInput, _ctx: ToolContext) -> _DictOutput:
    raise PermissionError("This operation is explicitly prohibited by NexusTrade safety policy.")


# ---------------------------------------------------------------------------
# Default registry builder
# ---------------------------------------------------------------------------


def build_default_tool_registry(
    *,
    store: Any | None = None,
    max_concurrency: int = 1,
) -> ToolRegistry:
    """Create the complete controlled NexusTrade 2.0 Command Center tool registry."""
    reg = ToolRegistry(store=store, max_concurrency=max_concurrency)

    # A. Application assistance
    reg.register(
        RegisteredTool(
            name="get_system_health",
            category="application",
            description=(
                "Retrieve runtime initialization state, kill-switch state, pending approvals, "
                "store availability, and configured Command Center models (no secrets)."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=_EmptyInput,
            output_model=SystemHealthOutput,
            handler=make_tool_handler(_EmptyInput, _handle_get_system_health),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"status={d.get('status')}, loop_running={d.get('loop_running')}, "
                f"kill_switch={d.get('kill_switch_engaged')}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="explain_workspace",
            category="application",
            description=(
                "Explain NexusTrade workstation workspaces and safe redacted configuration "
                "settings."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=WorkspaceExplainInput,
            output_model=WorkspaceExplainOutput,
            handler=make_tool_handler(WorkspaceExplainInput, _handle_explain_workspace),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"Returned {len(d.get('workspaces', {}))} workspace description(s)."
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="explain_metrics_guide",
            category="application",
            description=(
                "Explain strategy evaluation metrics and dashboard indicators (Sharpe, Sortino, "
                "Calmar, PF, expectancy, IS/OOS, walk-forward, overfitting, look-ahead bias)."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=MetricsGuideInput,
            output_model=MetricsGuideOutput,
            handler=make_tool_handler(MetricsGuideInput, _handle_explain_metrics_guide),
            timeout_seconds=5.0,
            summarizer=lambda d: f"Explained {len(d.get('metrics', {}))} metric(s).",
        )
    )
    reg.register(
        RegisteredTool(
            name="get_navigation_guidance",
            category="application",
            description=(
                "Recommend the appropriate NexusTrade workstation workspace and manual steps for a "
                "user goal."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=NavigationGuidanceInput,
            output_model=NavigationGuidanceOutput,
            handler=make_tool_handler(NavigationGuidanceInput, _handle_navigation_guidance),
            timeout_seconds=5.0,
            summarizer=lambda d: f"Recommended workspace: {d.get('recommended_workspace')}",
        )
    )
    reg.register(
        RegisteredTool(
            name="explain_rejection",
            category="application",
            description=(
                "Retrieve actual trade plan, risk decision, order, and kill-switch records to "
                "explain why an operation or trade was rejected."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=ExplainRejectionInput,
            output_model=ExplainRejectionOutput,
            handler=make_tool_handler(ExplainRejectionInput, _handle_explain_rejection),
            timeout_seconds=15.0,
            summarizer=lambda d: (
                f"found_evidence={d.get('found_evidence')}, reasons={len(d.get((
                    'rejection_reasons'
                ), []))}"
            ),
        )
    )

    # B. Strategy discovery
    reg.register(
        RegisteredTool(
            name="list_strategies",
            category="strategy",
            description=(
                "List all 13 built-in Phase 4 strategies with defaults, descriptions, supported "
                "markets, and timeframes."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=_EmptyInput,
            output_model=ListStrategiesOutput,
            handler=make_tool_handler(_EmptyInput, _handle_list_strategies),
            timeout_seconds=10.0,
            summarizer=lambda d: f"Listed {d.get('count', 0)} built-in strategies.",
        )
    )
    reg.register(
        RegisteredTool(
            name="get_strategy_details",
            category="strategy",
            description=(
                "Retrieve parameter schema, defaults, types, description, and market compatibility "
                "for one built-in strategy."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=StrategyDetailsInput,
            output_model=StrategyDetailsOutput,
            handler=make_tool_handler(StrategyDetailsInput, _handle_get_strategy_details),
            timeout_seconds=10.0,
            summarizer=lambda d: f"Loaded schema for {d.get('strategy_type')}.",
        )
    )
    reg.register(
        RegisteredTool(
            name="list_compatible_strategies",
            category="strategy",
            description=(
                "Identify built-in and saved strategies compatible with a requested market, "
                "timeframe, or symbol."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=CompatibleStrategiesInput,
            output_model=CompatibleStrategiesOutput,
            handler=make_tool_handler(
                CompatibleStrategiesInput, _handle_list_compatible_strategies
            ),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"{len(d.get('builtin_strategies', []))} built-in, {len(d.get((
                    'saved_compatible_configs'
                ), []))} saved compatible for {d.get('market')}."
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="get_saved_strategy_configs",
            category="strategy",
            description="Retrieve user-saved strategy configurations from StrategyConfigStore.",
            permission=ToolPermission.READ_ONLY,
            input_model=_EmptyInput,
            output_model=SavedStrategyConfigsOutput,
            handler=make_tool_handler(_EmptyInput, _handle_get_saved_strategy_configs),
            timeout_seconds=10.0,
            summarizer=lambda d: f"Retrieved {d.get('count', 0)} saved strategy config(s).",
        )
    )

    # C. Backtesting
    reg.register(
        RegisteredTool(
            name="run_strategy_backtest",
            category="backtest",
            description=(
                "Validate parameters and run an existing built-in strategy backtest using the "
                "Phase 1/10 engines on real historical OHLCV data."
            ),
            permission=ToolPermission.ANALYSIS,
            input_model=RunBacktestInput,
            output_model=BacktestResultOutput,
            handler=make_tool_handler(RunBacktestInput, _handle_run_backtest),
            timeout_seconds=30.0,
            summarizer=lambda d: (
                f"Backtest {d.get(
                    'strategy_type'
                )} on {d.get('symbol')} ({d.get('timeframe')}): eval_id={d.get('evaluation_id')}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="compare_strategies",
            category="backtest",
            description=(
                "Compare 2 to 6 built-in strategy configurations on identical real historical "
                "data, costs, and ranking criteria."
            ),
            permission=ToolPermission.ANALYSIS,
            input_model=CompareStrategiesInput,
            output_model=CompareStrategiesOutput,
            handler=make_tool_handler(CompareStrategiesInput, _handle_compare_strategies),
            timeout_seconds=45.0,
            summarizer=lambda d: (
                f"Compared {len(d.get('ranked_strategies', []))} strategies on {d.get('symbol')} "
                f"({d.get('timeframe')}): comparison_id={d.get('comparison_id')}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="get_backtest_history",
            category="backtest",
            description=(
                "Retrieve recent persisted backtest evaluations, comparison summaries, and runtime "
                "backtest names."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=BacktestHistoryInput,
            output_model=BacktestHistoryOutput,
            handler=make_tool_handler(BacktestHistoryInput, _handle_backtest_history),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"Retrieved {len(d.get((
                    'evaluations'
                ), []))} evaluation(s), {len(d.get('comparisons', []))} comparison(s)."
            ),
        )
    )

    # D. Strategy evaluation & robustness
    reg.register(
        RegisteredTool(
            name="get_strategy_evaluation",
            category="evaluation",
            description=(
                "Retrieve persisted evaluation metrics (win rate, expectancy, PF, max DD, Sharpe, "
                "Sortino, Calmar, costs, slippage, unavailable metrics)."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=GetEvaluationInput,
            output_model=GetEvaluationOutput,
            handler=make_tool_handler(GetEvaluationInput, _handle_get_evaluation),
            timeout_seconds=10.0,
            summarizer=lambda d: f"found={d.get('found')}",
        )
    )
    reg.register(
        RegisteredTool(
            name="get_robustness_report",
            category="evaluation",
            description=(
                "Retrieve persisted Phase 11 robustness report (IS/OOS, walk-forward, "
                "overfitting/look-ahead checks, cost stress)."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=GetRobustnessInput,
            output_model=GetRobustnessOutput,
            handler=make_tool_handler(GetRobustnessInput, _handle_get_robustness),
            timeout_seconds=10.0,
            summarizer=lambda d: f"available={d.get('available')}",
        )
    )
    reg.register(
        RegisteredTool(
            name="run_robustness_check",
            category="evaluation",
            description=(
                "Run Phase 11 chronological IS/OOS and optional walk-forward validation on real "
                "historical data for one built-in strategy."
            ),
            permission=ToolPermission.ANALYSIS,
            input_model=RunRobustnessInput,
            output_model=RunRobustnessOutput,
            handler=make_tool_handler(RunRobustnessInput, _handle_run_robustness),
            timeout_seconds=45.0,
            summarizer=lambda d: (
                f"Robustness {d.get(
                    'strategy_type'
                )} on {d.get('symbol')}: verdict={d.get('verdict')}"
            ),
        )
    )

    # E. Opportunity scanner
    reg.register(
        RegisteredTool(
            name="get_scanner_results",
            category="scanner",
            description=(
                "Retrieve existing Phase 5 opportunity scanner candidates and rejected candidates "
                "filtered by market, strategy, symbol, or timeframe."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=ScannerResultsFilterInput,
            output_model=ScannerResultsOutput,
            handler=make_tool_handler(ScannerResultsFilterInput, _handle_get_scanner_results),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"available={d.get('available')}, candidates={len(d.get('candidates', []))}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="run_opportunity_scan",
            category="scanner",
            description=(
                "Run a read-only closed-candle Phase 5 opportunity scan against the initialized "
                "runtime data provider."
            ),
            permission=ToolPermission.ANALYSIS,
            input_model=RunScannerInput,
            output_model=ScannerResultsOutput,
            handler=make_tool_handler(RunScannerInput, _handle_run_scanner),
            timeout_seconds=30.0,
            summarizer=lambda d: (
                f"Scan produced {len(d.get('candidates', []))} candidate(s), {len(d.get((
                    'rejected_candidates'
                ), []))} rejected."
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="get_market_bars_summary",
            category="scanner",
            description=(
                "Retrieve a read-only summary of recent closed OHLCV bars and source provenance "
                "for a symbol."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=MarketBarsSummaryInput,
            output_model=MarketBarsSummaryOutput,
            handler=make_tool_handler(MarketBarsSummaryInput, _handle_market_bars_summary),
            timeout_seconds=20.0,
            summarizer=lambda d: (
                f"{d.get('symbol')} ({d.get('timeframe')}): {d.get('bar_count', 0)} bars from "
                f"{d.get('data_source')}"
            ),
        )
    )

    # F. Bot configuration
    reg.register(
        RegisteredTool(
            name="list_bot_configs",
            category="configuration",
            description=(
                "Return redacted active runtime configuration and saved StrategyConfigStore "
                "bot/strategy configs."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=_EmptyInput,
            output_model=BotConfigsOutput,
            handler=make_tool_handler(_EmptyInput, _handle_list_bot_configs),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"Retrieved active config + {len(d.get((
                    'saved_strategy_configs'
                ), []))} saved strategy config(s)."
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="propose_strategy_config",
            category="configuration",
            description=(
                "Validate a proposed strategy configuration against existing Phase 4 rules without "
                "applying or saving it."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=StrategyConfigChangeInput,
            output_model=ProposeStrategyConfigOutput,
            handler=make_tool_handler(StrategyConfigChangeInput, _handle_propose_strategy_config),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"validation_passed={d.get('validation_passed')}, errors={len(d.get('errors', []))}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="apply_strategy_config",
            category="configuration",
            description=(
                "Persist a validated strategy configuration to StrategyConfigStore. ALWAYS "
                "requires explicit user confirmation."
            ),
            permission=ToolPermission.CONFIG_CHANGE,
            input_model=StrategyConfigChangeInput,
            output_model=ApplyStrategyConfigOutput,
            handler=make_tool_handler(StrategyConfigChangeInput, _handle_apply_strategy_config),
            timeout_seconds=10.0,
            requires_confirmation=True,
            summarizer=lambda d: (
                f"applied={d.get('applied')}, config_id={(d.get(
                    'saved_config'
                ) or {}).get('config_id')}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="propose_config_change",
            category="configuration",
            description=(
                "Validate a proposed safe runtime configuration patch without mutating active "
                "config. Blocks secrets, risk, and execution/live-broker changes."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=ConfigPatchInput,
            output_model=ProposeConfigPatchOutput,
            handler=make_tool_handler(ConfigPatchInput, _handle_propose_config_patch),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"validation_passed={d.get(
                    'validation_passed'
                )}, blocked={d.get('blocked_keys', [])}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="apply_safe_config_change",
            category="configuration",
            description=(
                "Apply a validated safe configuration patch to the IN-MEMORY session snapshot only "
                "(not persisted to disk; resets on restart; does not reload an initialized runtime "
                "loop). Blocks secrets, risk, execution, committee, command_center, and broker "
                "changes. ALWAYS requires explicit user confirmation."
            ),
            permission=ToolPermission.CONFIG_CHANGE,
            input_model=ConfigPatchInput,
            output_model=ApplyConfigPatchOutput,
            handler=make_tool_handler(ConfigPatchInput, _handle_apply_config_patch),
            timeout_seconds=10.0,
            requires_confirmation=True,
            summarizer=lambda d: (
                f"Applied in-memory only (not persisted; resets on restart): {d.get((
                    'updated_sections'
                ), [])}"
            ),
        )
    )

    # G. Paper-trading operations (NEVER live trading; NEVER auto-fill)
    reg.register(
        RegisteredTool(
            name="get_paper_portfolio",
            category="paper_trading",
            description=(
                "Retrieve authoritative paper-trading cash, equity, P&L, open positions, open "
                "orders, circuit breaker, and kill-switch status."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=_EmptyInput,
            output_model=PaperPortfolioOutput,
            handler=make_tool_handler(_EmptyInput, _handle_get_paper_portfolio),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"equity={d.get('total_value')}, positions={d.get('num_positions')}, "
                f"kill_switch={d.get('kill_switch_engaged')}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="get_paper_orders_and_history",
            category="paper_trading",
            description=(
                "Retrieve paper orders, pending manual approvals, executions/fills, closed trades, "
                "and recent paper audit records."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=PaperHistoryInput,
            output_model=PaperHistoryOutput,
            handler=make_tool_handler(PaperHistoryInput, _handle_get_paper_history),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"orders={len(d.get('orders', []))}, pending={len(d.get((
                    'pending_approvals'
                ), []))}, fills={len(d.get('executions', []))}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="get_risk_decisions",
            category="paper_trading",
            description=(
                "Retrieve persisted Phase 9 deterministic risk decisions and recent runtime risk "
                "assessments."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=RiskDecisionsInput,
            output_model=RiskDecisionsOutput,
            handler=make_tool_handler(RiskDecisionsInput, _handle_get_risk_decisions),
            timeout_seconds=10.0,
            summarizer=lambda d: (
                f"decisions={len(d.get((
                    'persisted_decisions'
                ), []))}, kill_switch={d.get('kill_switch_engaged')}"
            ),
        )
    )
    reg.register(
        RegisteredTool(
            name="prepare_paper_order_proposal",
            category="paper_trading",
            description=(
                "Queue a paper-only order into PENDING_APPROVAL after deterministic risk and "
                "kill-switch checks. Requires explicit user confirmation and separate manual order "
                "approval. Never executes live orders or direct fills."
            ),
            permission=ToolPermission.PAPER_ACTION,
            input_model=PreparePaperOrderInput,
            output_model=PreparePaperOrderOutput,
            handler=make_tool_handler(PreparePaperOrderInput, _handle_prepare_paper_order),
            timeout_seconds=15.0,
            requires_confirmation=True,
            summarizer=lambda d: (
                f"Queued paper order {((d.get('order') or {}).get('order_id'))} with status={d.get(
                    'order_status'
                )} (not executed)."
            ),
        )
    )

    # H. AI Committee explanation
    reg.register(
        RegisteredTool(
            name="get_committee_evaluations",
            category="committee",
            description="Retrieve persisted AI Committee evaluation benchmark reports.",
            permission=ToolPermission.READ_ONLY,
            input_model=CommitteeEvalsInput,
            output_model=CommitteeEvalsOutput,
            handler=make_tool_handler(CommitteeEvalsInput, _handle_get_committee_evals),
            timeout_seconds=10.0,
            summarizer=lambda d: f"Retrieved {d.get('count', 0)} committee evaluation report(s).",
        )
    )
    reg.register(
        RegisteredTool(
            name="explain_committee_decision",
            category="committee",
            description=(
                "Retrieve actual committee decisions, reviewer opinions, disagreements, escalation "
                "reasons, failed/skipped/deferred models, and correlated provider warnings without "
                "fabricating missing evidence."
            ),
            permission=ToolPermission.READ_ONLY,
            input_model=ExplainCommitteeInput,
            output_model=ExplainCommitteeOutput,
            handler=make_tool_handler(ExplainCommitteeInput, _handle_explain_committee),
            timeout_seconds=10.0,
            summarizer=lambda d: f"found={d.get('found')}, source={d.get('source')}",
        )
    )

    # Explicitly prohibited policy sentinels (visible in /command-center/tools, always DENIED)
    for blocked_name, blocked_desc in (
        ("execute_live_order", "PROHIBITED: Live broker order execution is permanently forbidden."),
        (
            "execute_shell",
            "PROHIBITED: Arbitrary shell/command execution is permanently forbidden.",
        ),
        ("run_python", "PROHIBITED: Arbitrary Python code execution is permanently forbidden."),
        ("execute_sql", "PROHIBITED: Arbitrary SQL query execution is permanently forbidden."),
        (
            "filesystem_access",
            "PROHIBITED: Unrestricted filesystem access is permanently forbidden.",
        ),
        (
            "unrestricted_http",
            "PROHIBITED: Unrestricted outbound HTTP requests are permanently forbidden.",
        ),
    ):
        reg.register(
            RegisteredTool(
                name=blocked_name,
                category="security",
                description=blocked_desc,
                permission=ToolPermission.PROHIBITED,
                input_model=_EmptyInput,
                output_model=_DictOutput,
                handler=make_tool_handler(_EmptyInput, _handle_prohibited),
                timeout_seconds=1.0,
            )
        )

    return reg
