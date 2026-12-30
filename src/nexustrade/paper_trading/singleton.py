"""Process-scoped authoritative singleton for the Phase 12 RealisticPaperTradingEngine.

Provides thread-safe, conflict-aware initialization so that:
- Pre-runtime API reads never permanently lock the runtime into unintended defaults.
- Runtime initialization applies configured initial capital, cost model, risk limits,
  shortable markets, SQLite store paths, and trusted data provider.
- Persisted trading records and account balances are never reset or silently overwritten.
- Incompatible configuration against an existing persisted/active account raises
  :class:`PaperEngineConfigConflictError` explicitly.
"""

from __future__ import annotations

import logging
import math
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

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_SHARED_ENGINE: RealisticPaperTradingEngine | None = None
_SHARED_ENGINE_DB_PATH: Path | None = None
_SHARED_ENGINE_IS_PROVISIONAL: bool = False
_SHARED_ENGINE_SHORTABLE: frozenset[str] = frozenset()


class PaperEngineConfigConflictError(RuntimeError):
    """Raised when runtime configuration conflicts with an active or persisted paper account."""


def _resolve_db_path(
    *,
    base_dir: str | Path | None = None,
    database_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Return ``(root_dir, resolved_paper_db_path)`` without creating files."""
    root = Path(base_dir or os.getenv("NEXUSTRADE_STATE_DIR") or ".nexustrade")
    db_path = Path(database_path) if database_path is not None else (root / "paper_trading.sqlite3")
    return root, db_path.resolve()


def _engine_has_trading_records(engine: RealisticPaperTradingEngine) -> bool:
    """
    Return True if the engine or its store holds ANY trading, balance, audit, or idempotency
    activity.
    """
    if (
        engine._orders
        or engine._executions
        or engine._positions
        or engine._closed_positions
        or engine._closed_trades
        or engine._audit
        or engine._idempotency_keys
        or engine._position_entry_fees
    ):
        return True
    if not math.isclose(engine._cash, engine._initial_cash, rel_tol=0.0, abs_tol=1e-6):
        return True
    for attr in (
        "_daily_pnl",
        "_realized_pnl_gross",
        "_realized_pnl_net",
        "_total_fees_paid",
        "_total_brokerage_fees",
        "_total_exchange_fees",
        "_total_taxes",
        "_total_slippage_cost",
        "_total_spread_cost",
    ):
        if abs(float(getattr(engine, attr, 0.0))) > 1e-9:
            return True
    if any(int(v or 0) > 0 for v in engine._counters.values()):
        return True
    if engine.store is not None and engine.store.has_persisted_activity():
        return True
    return False


def _store_has_trading_records(store: PaperTradingStore) -> bool:
    """Return True if the SQLite store contains ANY persisted activity."""
    return store.has_persisted_activity()


def _detect_config_conflicts(
    *,
    existing_engine: RealisticPaperTradingEngine,
    existing_db_path: Path | None,
    target_db_path: Path,
    initial_cash: float,
    cost_model: PaperCostModel | None,
    risk_config: PortfolioRiskConfig | None,
    shortable_markets: frozenset[str] | None,
) -> list[str]:
    """Return explicit human-readable conflict descriptions between active engine and new config."""
    conflicts: list[str] = []
    if existing_db_path is not None and existing_db_path != target_db_path:
        conflicts.append(
            f"database_path differs (active={existing_db_path}, requested={target_db_path})"
        )
    if not math.isclose(
        existing_engine._initial_cash, float(initial_cash), rel_tol=0.0, abs_tol=1e-6
    ):
        conflicts.append(
            f"initial_cash differs (active={existing_engine._initial_cash:.2f}, "
            f"requested={float(initial_cash):.2f})"
        )
    if (
        cost_model is not None
        and existing_engine.cost_model.model_dump() != cost_model.model_dump()
    ):
        conflicts.append(
            f"cost_model differs (active={existing_engine.cost_model.model_dump()}, "
            f"requested={cost_model.model_dump()})"
        )
    if (
        risk_config is not None
        and existing_engine._risk_config.model_dump() != risk_config.model_dump()
    ):
        conflicts.append(
            f"risk_config differs (active={existing_engine._risk_config.model_dump()}, "
            f"requested={risk_config.model_dump()})"
        )
    if (
        shortable_markets is not None
        and frozenset(existing_engine._shortable_markets) != shortable_markets
    ):
        conflicts.append(
            f"shortable_markets differs (active={sorted(existing_engine._shortable_markets)}, "
            f"requested={sorted(shortable_markets)})"
        )
    return conflicts


def _check_persisted_account_conflict(
    store: PaperTradingStore,
    *,
    db_path: Path,
    initial_cash: float,
) -> dict[str, Any] | None:
    """Validate requested initial_cash against an existing persisted account row."""
    acct = store.load_account()
    if acct is None:
        return None
    persisted_initial = float(acct["initial_cash"])
    if not math.isclose(persisted_initial, float(initial_cash), rel_tol=0.0, abs_tol=1e-6):
        raise PaperEngineConfigConflictError(
            f"Persisted paper account at {db_path} has initial_cash={persisted_initial:.2f}, "
            f"which conflicts with requested initial_cash={float(initial_cash):.2f}. "
            "Refusing to overwrite persisted account state."
        )
    return acct


def initialize_shared_paper_engine(
    *,
    base_dir: str | Path | None = None,
    database_path: str | Path | None = None,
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
    """Thread-safely initialize or reuse the single authoritative paper engine.

    Semantics:
    1. If no engine exists, creates and recovers from the target SQLite store.
       Raises :class:`PaperEngineConfigConflictError` if an existing persisted
       account conflicts with the requested ``initial_cash``.
    2. If only a provisional pre-runtime default engine exists (created by an API
       read before runtime startup) AND neither it nor disk has trading records,
       replaces it with the runtime-configured engine without losing data.
    3. If a runtime engine already exists (or a provisional engine already holds
       trading records), verifies configuration compatibility. Repeated
       identical initialization is idempotent; conflicting configuration raises
       :class:`PaperEngineConfigConflictError` without mutating balances or state.
    """
    global \
        _SHARED_ENGINE, \
        _SHARED_ENGINE_DB_PATH, \
        _SHARED_ENGINE_IS_PROVISIONAL, \
        _SHARED_ENGINE_SHORTABLE

    req_shortable = frozenset(
        m.strip().lower() for m in (shortable_markets or []) if m and m.strip()
    )
    root, target_db = _resolve_db_path(base_dir=base_dir, database_path=database_path)

    with _LOCK:
        if _SHARED_ENGINE is not None:
            can_replace_provisional = (
                _SHARED_ENGINE_IS_PROVISIONAL
                and not _engine_has_trading_records(_SHARED_ENGINE)
            )
            if not can_replace_provisional:
                conflicts = _detect_config_conflicts(
                    existing_engine=_SHARED_ENGINE,
                    existing_db_path=_SHARED_ENGINE_DB_PATH,
                    target_db_path=target_db,
                    initial_cash=initial_cash,
                    cost_model=cost_model,
                    risk_config=risk_config,
                    shortable_markets=req_shortable,
                )
                if conflicts:
                    raise PaperEngineConfigConflictError(
                        "Authoritative paper engine already initialized with incompatible "
                        "configuration: "
                        + "; ".join(conflicts)
                        + ". Refusing to overwrite active engine or persisted account state."
                    )
                if data_provider is not None:
                    _SHARED_ENGINE._data_provider = data_provider
                if validation_store is not None:
                    _SHARED_ENGINE._validation_store = validation_store
                if decision_store is not None:
                    _SHARED_ENGINE._decision_store = decision_store
                    _SHARED_ENGINE._risk_manager._store = decision_store
                if _SHARED_ENGINE_IS_PROVISIONAL:
                    _SHARED_ENGINE_IS_PROVISIONAL = False
                return _SHARED_ENGINE

            # Replacing a record-free provisional engine: verify target DB compatibility
            # BEFORE instantiating RealisticPaperTradingEngine (whose recovery path writes
            # a recovery audit event & counter).
            target_store = PaperTradingStore(target_db)
            promoting_empty_bootstrap_db = (
                target_db == _SHARED_ENGINE_DB_PATH
                and not _store_has_trading_records(target_store)
            )
            if not promoting_empty_bootstrap_db:
                _check_persisted_account_conflict(
                    target_store, db_path=target_db, initial_cash=initial_cash
                )
            logger.info(
                "Promoting provisional pre-runtime paper engine to configured runtime engine "
                "(db=%s, initial_cash=%.2f)",
                target_db,
                float(initial_cash),
            )
            if promoting_empty_bootstrap_db:
                engine = RealisticPaperTradingEngine(
                    initial_cash=initial_cash,
                    cost_model=cost_model,
                    risk_config=risk_config,
                    shortable_markets=sorted(req_shortable),
                    store=None,
                    validation_store=validation_store
                    or SetupValidationStore(root / "trade_validations.sqlite3"),
                    decision_store=decision_store
                    or RiskDecisionStore(root / "risk_decisions.sqlite3"),
                    data_provider=data_provider,
                    circuit_breaker=circuit_breaker,
                    india_rules=india_rules,
                )
                engine._store = target_store
                engine._persist_account()
            else:
                engine = RealisticPaperTradingEngine(
                    initial_cash=initial_cash,
                    cost_model=cost_model,
                    risk_config=risk_config,
                    shortable_markets=sorted(req_shortable),
                    store=target_store,
                    validation_store=validation_store
                    or SetupValidationStore(root / "trade_validations.sqlite3"),
                    decision_store=decision_store
                    or RiskDecisionStore(root / "risk_decisions.sqlite3"),
                    data_provider=data_provider,
                    circuit_breaker=circuit_breaker,
                    india_rules=india_rules,
                )
            _SHARED_ENGINE = engine
            _SHARED_ENGINE_DB_PATH = target_db
            _SHARED_ENGINE_IS_PROVISIONAL = False
            _SHARED_ENGINE_SHORTABLE = req_shortable
            return engine

        # Cold start: check persisted account before constructing engine.
        store = PaperTradingStore(target_db)
        _check_persisted_account_conflict(store, db_path=target_db, initial_cash=initial_cash)
        engine = RealisticPaperTradingEngine(
            initial_cash=initial_cash,
            cost_model=cost_model,
            risk_config=risk_config,
            shortable_markets=sorted(req_shortable),
            store=store,
            validation_store=validation_store
            or SetupValidationStore(root / "trade_validations.sqlite3"),
            decision_store=decision_store
            or RiskDecisionStore(root / "risk_decisions.sqlite3"),
            data_provider=data_provider,
            circuit_breaker=circuit_breaker,
            india_rules=india_rules,
        )
        _SHARED_ENGINE = engine
        _SHARED_ENGINE_DB_PATH = target_db
        _SHARED_ENGINE_IS_PROVISIONAL = False
        _SHARED_ENGINE_SHORTABLE = req_shortable
        return engine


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
    """Return the single authoritative paper engine.

    If called before runtime startup, creates a *provisional* engine backed by
    the default SQLite path so read/write API endpoints still work without
    permanently locking the runtime into default settings when no records exist.
    """
    global _SHARED_ENGINE, _SHARED_ENGINE_DB_PATH, _SHARED_ENGINE_IS_PROVISIONAL
    global _SHARED_ENGINE_SHORTABLE

    with _LOCK:
        if _SHARED_ENGINE is None:
            root, target_db = _resolve_db_path(base_dir=base_dir)
            store = PaperTradingStore(target_db)
            had_existing_account = store.load_account() is not None
            had_records = _store_has_trading_records(store)
            req_shortable = frozenset(
        m.strip().lower() for m in (shortable_markets or []) if m and m.strip()
    )
            engine = RealisticPaperTradingEngine(
                initial_cash=initial_cash,
                cost_model=cost_model,
                risk_config=risk_config,
                shortable_markets=sorted(req_shortable),
                store=store,
                validation_store=validation_store
                or SetupValidationStore(root / "trade_validations.sqlite3"),
                decision_store=decision_store
                or RiskDecisionStore(root / "risk_decisions.sqlite3"),
                data_provider=data_provider,
                circuit_breaker=circuit_breaker,
                india_rules=india_rules,
            )
            _SHARED_ENGINE = engine
            _SHARED_ENGINE_DB_PATH = target_db
            # Only provisional if no pre-existing persisted account or activity existed.
            _SHARED_ENGINE_IS_PROVISIONAL = not (had_existing_account or had_records)
            _SHARED_ENGINE_SHORTABLE = req_shortable
        elif data_provider is not None and _SHARED_ENGINE.data_provider is None:
            _SHARED_ENGINE._data_provider = data_provider
        return _SHARED_ENGINE


def is_shared_paper_engine_provisional() -> bool:
    """
    Return True if the current shared engine was provisionally bootstrapped before runtime init.
    """
    with _LOCK:
        return _SHARED_ENGINE is not None and _SHARED_ENGINE_IS_PROVISIONAL


def set_shared_paper_engine(
    engine: RealisticPaperTradingEngine | None,
    *,
    database_path: str | Path | None = None,
    provisional: bool = False,
) -> None:
    """Replace the shared authoritative engine (used by runtime bootstrap and tests)."""
    global _SHARED_ENGINE, _SHARED_ENGINE_DB_PATH, _SHARED_ENGINE_IS_PROVISIONAL
    global _SHARED_ENGINE_SHORTABLE
    with _LOCK:
        _SHARED_ENGINE = engine
        if engine is None:
            _SHARED_ENGINE_DB_PATH = None
            _SHARED_ENGINE_IS_PROVISIONAL = False
            _SHARED_ENGINE_SHORTABLE = frozenset()
        else:
            if database_path is not None:
                _SHARED_ENGINE_DB_PATH = Path(database_path).resolve()
            elif engine.store is not None:
                _SHARED_ENGINE_DB_PATH = engine.store._db_path.resolve()
            else:
                _SHARED_ENGINE_DB_PATH = None
            _SHARED_ENGINE_IS_PROVISIONAL = bool(provisional)
            _SHARED_ENGINE_SHORTABLE = frozenset(engine._shortable_markets)


def reset_shared_paper_engine() -> None:
    """Clear the shared engine reference (tests only; never deletes SQLite state)."""
    set_shared_paper_engine(None)
