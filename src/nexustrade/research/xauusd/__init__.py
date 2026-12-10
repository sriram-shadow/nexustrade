"""Isolated XAUUSD market-state, opportunity, and historical replay research add-on."""
from .decision import (
    AgentDecision,
    DecisionValidation,
    build_agent_context,
    candidate_key,
    validate_agent_decision,
)
from .engine import XAUUSDMarketStateEngine, validate_gold_bars
from .models import MarketState, Opportunity, RiskReview
from .portfolio import (
    CostModel,
    build_cost_sensitivity_report,
    simulate_sequential_portfolio,
)
from .replay import build_replay_report, evaluate_forward_outcome, replay_market_states
from .setups import (
    detect_breakout_retest,
    detect_opportunities,
    detect_sweep_reclaim,
    detect_trend_pullback,
    review_opportunity,
)

__all__ = [
    "AgentDecision",
    "CostModel",
    "DecisionValidation",
    "XAUUSDMarketStateEngine",
    "build_agent_context",
    "build_cost_sensitivity_report",
    "build_replay_report",
    "candidate_key",
    "MarketState",
    "Opportunity",
    "RiskReview",
    "detect_breakout_retest",
    "detect_opportunities",
    "detect_sweep_reclaim",
    "detect_trend_pullback",
    "evaluate_forward_outcome",
    "replay_market_states",
    "review_opportunity",
    "simulate_sequential_portfolio",
    "validate_agent_decision",
    "validate_gold_bars",
]
