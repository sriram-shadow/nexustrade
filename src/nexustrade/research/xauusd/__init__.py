"""Isolated XAUUSD market-state, opportunity, and historical replay research add-on."""
from .engine import XAUUSDMarketStateEngine, validate_gold_bars
from .models import MarketState, Opportunity, RiskReview
from .replay import evaluate_forward_outcome, replay_market_states
from .setups import detect_opportunities, review_opportunity

__all__ = [
    "XAUUSDMarketStateEngine",
    "MarketState",
    "Opportunity",
    "RiskReview",
    "detect_opportunities",
    "evaluate_forward_outcome",
    "replay_market_states",
    "review_opportunity",
    "validate_gold_bars",
]
