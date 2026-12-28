"""Phase 12 Realistic Paper Trading package."""

from nexustrade.paper_trading.broker_adapter import RealisticPaperBrokerAdapter
from nexustrade.paper_trading.engine import RealisticPaperTradingEngine
from nexustrade.paper_trading.models import (
    OHLCV_FILL_LIMITATION_NOTE,
    ClosedPaperTradeRecord,
    PaperAuditEvent,
    PaperCostModel,
    PaperExecutionRecord,
    PaperOrderRecord,
    PaperOrderStatus,
    PaperPerformanceSummary,
    PaperPositionRecord,
    PaperReconciliationReport,
    PaperTargetLeg,
)
from nexustrade.paper_trading.singleton import (
    PaperEngineConfigConflictError,
    get_shared_paper_engine,
    initialize_shared_paper_engine,
    is_shared_paper_engine_provisional,
    reset_shared_paper_engine,
    set_shared_paper_engine,
)
from nexustrade.paper_trading.store import PaperTradingStore

__all__ = [
    "OHLCV_FILL_LIMITATION_NOTE",
    "ClosedPaperTradeRecord",
    "PaperAuditEvent",
    "PaperCostModel",
    "PaperExecutionRecord",
    "PaperOrderRecord",
    "PaperOrderStatus",
    "PaperPerformanceSummary",
    "PaperPositionRecord",
    "PaperReconciliationReport",
    "PaperTargetLeg",
    "PaperTradingStore",
    "RealisticPaperBrokerAdapter",
    "RealisticPaperTradingEngine",
    "PaperEngineConfigConflictError",
    "get_shared_paper_engine",
    "initialize_shared_paper_engine",
    "is_shared_paper_engine_provisional",
    "reset_shared_paper_engine",
    "set_shared_paper_engine",
]
