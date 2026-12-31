"""NexusTrade 2.0 — Integrated Autonomous End-to-End Paper Evaluation package.

Coordinates NexusTrade V2.3's seven independent virtual strategy sleeves with the
intelligence-led News Trading system under a single, paper-only, manual-approval-gated
portfolio coordinator with atomic SQLite capital reservations, portfolio-level risk
coordination, unified reconciliation, and causal historical/OOS evaluation.
"""

from nexustrade.integrated_paper.coordinator import IntegratedPaperCoordinator
from nexustrade.integrated_paper.models import (
    DEFAULT_INTEGRATED_DB_PATH,
    DEFAULT_NEWS_ALLOCATION_USD,
    CapitalReservationRecord,
    ConflictFinding,
    IntegratedAuditEvent,
    IntegratedCapitalPolicy,
    IntegratedPaperConfig,
    IntegratedPortfolioSnapshot,
    IntegratedProposalRecord,
    IntegratedProposalStatus,
    IntegratedReconciliationReport,
    ReservationStatus,
    RiskAssessmentRecord,
)
from nexustrade.integrated_paper.risk import (
    PortfolioRiskCoordinator,
    classify_sector,
    compute_return_correlation,
)
from nexustrade.integrated_paper.store import IntegratedPaperStore

__all__ = [
    "CapitalReservationRecord",
    "ConflictFinding",
    "DEFAULT_INTEGRATED_DB_PATH",
    "DEFAULT_NEWS_ALLOCATION_USD",
    "IntegratedAuditEvent",
    "IntegratedCapitalPolicy",
    "IntegratedPaperConfig",
    "IntegratedPaperCoordinator",
    "IntegratedPaperStore",
    "IntegratedPortfolioSnapshot",
    "IntegratedProposalRecord",
    "IntegratedProposalStatus",
    "IntegratedReconciliationReport",
    "PortfolioRiskCoordinator",
    "ReservationStatus",
    "RiskAssessmentRecord",
    "classify_sector",
    "compute_return_correlation",
]
