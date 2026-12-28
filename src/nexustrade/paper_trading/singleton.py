"""Process-scoped authoritative singleton for the Phase 12 RealisticPaperTradingEngine."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from nexustrade.paper_trading.engine import RealisticPaperTradingEngine
from nexustrade.paper_trading.models import PaperCostModel
from nexustrade.paper_trading.store import PaperTradingStore
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.risk.portfolio_risk import PortfolioRiskConfig, RiskDecisionStore
from nexustrade.trade_validation.validator import SetupValidationStore

_LOCK = threading.RLock()
_SHARED_ENGINE: RealisticPaperTradingEngine | None = None


def get_shared_paper_engine(
    *,
    base_dir: str | Path | None = None,
    initial_cash: float = 100_000.0,
    cost_model: PaperCostModel | None = None,
    risk_config: PortfolioRiskConfig | None = None,
    shortable_markets: list[str] | None = None,
    data_provider: Any | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    india_rules: IndiaRiskRules | None = None,
    validation_store: SetupValidationStore | None = None,
    decision_store: RiskDecisionStore | None = None,
) -> RealisticPaperTradingEngine:
    """Return the single authoritative SQLite-backed RealisticPaperTradingEngine."""
    global _SHARED_ENGINE
    with _LOCK:
        if _SHARED_ENGINE is None:
            root = Path(base_dir or os.getenv("NEXUSTRADE_STATE_DIR") or ".nexustrade")
            _SHARED_ENGINE = RealisticPaperTradingEngine(
                initial_cash=initial_cash,
                cost_model=cost_model,
                risk_config=risk_config,
                shortable_markets=shortable_markets,
                store=PaperTradingStore(root / "paper_trading.sqlite3"),
                validation_store=validation_store
                or SetupValidationStore(root / "trade_validations.sqlite3"),
                decision_store=decision_store
                or RiskDecisionStore(root / "risk_decisions.sqlite3"),
                data_provider=data_provider,
                circuit_breaker=circuit_breaker,
                india_rules=india_rules,
            )
        elif data_provider is not None and _SHARED_ENGINE.data_provider is None:
            _SHARED_ENGINE._data_provider = data_provider
        return _SHARED_ENGINE


def set_shared_paper_engine(engine: RealisticPaperTradingEngine | None) -> None:
    """Replace the shared authoritative engine (used by runtime bootstrap and tests)."""
    global _SHARED_ENGINE
    with _LOCK:
        _SHARED_ENGINE = engine


def reset_shared_paper_engine() -> None:
    """Clear the shared engine reference (tests only; never deletes SQLite state)."""
    set_shared_paper_engine(None)
