"""NexusTrade Phase 5 Opportunity Scanner public exports."""

from __future__ import annotations

from nexustrade.scanner.engine import OpportunityScanner
from nexustrade.scanner.models import (
    DEFAULT_STALE_AGE_SECONDS,
    MarketTrend,
    OpportunityCandidate,
    RejectedCandidate,
    RejectionReason,
    ScannerConfig,
    ScanResult,
    ScoreBreakdown,
    TrendClassification,
    WatchlistItem,
    build_candidate_id,
    watchlist_from_config,
)
from nexustrade.scanner.trend import classify_market_trend

__all__ = [
    "DEFAULT_STALE_AGE_SECONDS",
    "MarketTrend",
    "OpportunityCandidate",
    "OpportunityScanner",
    "RejectedCandidate",
    "RejectionReason",
    "ScanResult",
    "ScannerConfig",
    "ScoreBreakdown",
    "TrendClassification",
    "WatchlistItem",
    "build_candidate_id",
    "classify_market_trend",
    "watchlist_from_config",
]
