"""Paper trading orchestrator — wires data → agents → risk → execution.

This is the single module that turns the test-only collection of components
into a running pipeline. It is intentionally thin: every step delegates to
existing implementations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

from nexustrade.agents.aggregator import SignalAggregator
from nexustrade.agents.executor import AgentExecutor
from nexustrade.agents.prompt_loader import PromptLoader
from nexustrade.core.config import NexusTradeConfig
from nexustrade.core.interfaces import (
    AgentInterface,
    BrokerBackendInterface,
    DataProviderInterface,
)
from nexustrade.core.models import (
    OHLCV,
    AgentSignal,
    CompositeSignal,
    MarketContext,
    Order,
    OrderSide,
    OrderType,
    PortfolioState,
    Position,
    SignalDirection,
)
from nexustrade.data.router import DataRouter
from nexustrade.execution.approval_auth import ApprovalAuthorizationRegistry
from nexustrade.execution.backends.paper import PaperBackend
from nexustrade.execution.engine import ExecutionEngine
from nexustrade.llm.router import LLMRouter
from nexustrade.paper_trading import (
    PaperCostModel,
    RealisticPaperBrokerAdapter,
    RealisticPaperTradingEngine,
    initialize_shared_paper_engine,
)
from nexustrade.paper_trading.engine import ExternalFillDiscrepancyError
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.engine import RiskEngine
from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.risk.portfolio_risk import (
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskDecision,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
)
from nexustrade.runtime.alerts import AlertDispatcher
from nexustrade.runtime.state import RuntimeState, TickSummary, get_runtime_state
from nexustrade.trade_validation.models import SetupValidationStatus, ValidatedTradePlan
from nexustrade.trade_validation.validator import SetupValidationStore

logger = logging.getLogger(__name__)

_INTERVAL_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def _interval_to_seconds(interval: str) -> int:
    return _INTERVAL_SECONDS.get(interval, 3600)


class PaperTradingLoop:
    """Asynchronous paper-trading orchestrator."""

    @property
    def manual_approval_required(self) -> bool:
        """Strategy and manual orders are queued; fills require explicit approval."""
        return True

    def __init__(
        self,
        config: NexusTradeConfig,
        config_path: str = "(in-memory)",
        state: RuntimeState | None = None,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.state = state or get_runtime_state()

        self.paper_engine: RealisticPaperTradingEngine | None = None
        self.data_provider: DataProviderInterface = self._build_data_provider()
        self.approval_registry = ApprovalAuthorizationRegistry()
        self.external_brokers: dict[str, BrokerBackendInterface] = {}
        self.alpaca_broker: Any | None = None
        self._broker_status: dict[str, dict[str, Any]] = {}
        self._unavailable_external_markets: dict[str, str] = {}
        self._approval_database_path = self._get_approval_database_path()
        self._risk_decision_store: RiskDecisionStore | None = None
        self._validation_store: SetupValidationStore | None = None
        self.broker: BrokerBackendInterface = self._build_broker()
        self.external_brokers = self._build_external_brokers()
        self.executor = AgentExecutor(mode=config.agents.execution_mode)
        self.aggregator = SignalAggregator(
            mode=config.agents.aggregation_mode,
            min_confidence=config.agents.min_confidence,
        )
        self.risk_engine = self._build_risk_engine()
        # RiskEngine owns the configured PreTradeValidator. Both automatic
        # and manual orders must pass this same validator before execution.
        self.pre_trade_validator = self.risk_engine.pre_trade
        # This project is intentionally paper-only. Never route through
        # TradingView or any live execution mode from runtime configuration.
        # RealisticPaperTradingEngine remains the single authoritative internal
        # ledger. When Alpaca paper is explicitly enabled and configured for a
        # market it supports (e.g. us_equity), market_broker_map routes approved
        # orders for that market to AlpacaBackend and reconciles confirmed fills
        # back into RealisticPaperTradingEngine. If Alpaca is enabled but
        # unconfigured, its markets are intentionally omitted so execution fails
        # visibly rather than silently falling back to another broker.
        registered_brokers: dict[str, BrokerBackendInterface] = {
            self.broker.name: self.broker,
            **self.external_brokers,
        }
        market_broker_map = {m: self.broker.name for m in self._market_names()}
        for entry in config.execution.brokers:
            if entry.name == "alpaca" and entry.enabled:
                if self.alpaca_broker is not None:
                    supported = set(self.alpaca_broker.supported_markets)
                    for mkt in entry.markets:
                        if mkt in supported:
                            market_broker_map[mkt] = "alpaca"
                else:
                    reason = (
                        self._broker_status.get("alpaca", {}).get("last_error")
                        or "Alpaca broker enabled but unconfigured"
                    )
                    for mkt in entry.markets:
                        if mkt == "us_equity":
                            market_broker_map.pop(mkt, None)
                            self._unavailable_external_markets[mkt] = reason
        self.execution_engine = ExecutionEngine(
            mode="python",
            brokers=registered_brokers,
            market_broker_map=market_broker_map,
        )

        self.llm_router = LLMRouter(config.llm)
        self.prompt_loader = PromptLoader()
        self.agents: list[AgentInterface] = self._build_agents()
        self.state.set_agents([
            {
                "name": a.name,
                "type": a.agent_type,
                "capabilities": a.get_capabilities(),
                "enabled": True,
            }
            for a in self.agents
        ])

        self.alerts = AlertDispatcher.from_config(self.state, config.notifications)
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._lifecycle_lock = asyncio.Lock()
        self.tick_seconds = _interval_to_seconds(config.scheduler.analysis_interval)
        # Automatic strategy signals are queued for explicit human approval.
        # Keep executable Order/CompositeSignal objects server-side only.
        self._pending_approvals: dict[str, dict[str, Any]] = {}
        self._approval_lock = asyncio.Lock()
        self._reconcile_lock = asyncio.Lock()
        self._reconcile_failures: dict[str, int] = {}
        self._reconcile_next_attempt: dict[str, float] = {}
        self._reconcile_backoff_seconds: float = 5.0
        self._reconcile_max_backoff_seconds: float = 300.0
        self._initialize_approval_store()

        snapshot = config.model_dump(mode="json")
        self.state.start(config_path, snapshot)
        restored_count = self._load_pending_approvals()
        if restored_count:
            self.state.record_audit(
                "order", "info",
                f"Restored {restored_count} pending paper approval(s) from SQLite",
            )
        self.state.set_risk_status({
            "circuit_breaker_active": False,
            "circuit_breaker_reason": None,
            "consecutive_losses": 0,
            "daily_loss_pct": 0.0,
            "max_daily_loss_pct": config.risk.circuit_breaker.max_daily_loss_pct,
        })

    # ------------------------------------------------------------------
    # builders
    # ------------------------------------------------------------------

    def _market_names(self) -> list[str]:
        return list(self.config.markets.keys()) or ["us_equity"]

    def _build_data_provider(self) -> DataProviderInterface:
        """Build the configured provider router with health-aware failover."""
        router = DataRouter.from_config(self.config.data)
        for entry in self.config.data.providers:
            if not entry.enabled:
                continue
            try:
                router.register_provider(
                    _instantiate_data_provider(entry.name, entry.config)
                )
            except Exception:
                logger.exception("Failed to build data provider %r", entry.name)

        if not router.providers:
            from nexustrade.data.adapters.yahoo import YahooFinanceAdapter
            router.register_provider(YahooFinanceAdapter({}))
        return router

    def _build_broker(self) -> BrokerBackendInterface:
        """Use the single authoritative RealisticPaperTradingEngine via adapter.

        Legacy ``PaperBackend`` is used only if explicitly opted in via
        ``name: legacy_paper`` in execution broker config.
        """
        for entry in self.config.execution.brokers:
            if not entry.enabled:
                continue
            cfg = entry.config or {}
            if entry.name == "legacy_paper":
                return PaperBackend(
                    initial_cash=float(cfg.get("initial_cash", 100_000.0)),
                    slippage_pct=float(cfg.get("slippage_pct", 0.001)),
                    commission_pct=float(cfg.get("commission_pct", 0.0005)),
                    database_path=cfg.get("database_path"),
                    shortable_markets=list(cfg.get("shortable_markets", [])),
                    short_margin_pct=float(cfg.get("short_margin_pct", 1.5)),
                )
            if entry.name in {"paper", "paper_broker"}:
                cost_model = PaperCostModel(
                    commission_pct=float(cfg.get("commission_pct", 0.0005)),
                    exchange_fee_pct=float(cfg.get("exchange_fee_pct", 0.0)),
                    tax_pct=float(cfg.get("tax_pct", 0.0)),
                    spread_pct=float(cfg.get("spread_pct", 0.0)),
                    slippage_pct=float(cfg.get("slippage_pct", 0.001)),
                    latency_ms=float(cfg.get("latency_ms", 0.0)),
                    short_margin_pct=float(cfg.get("short_margin_pct", 1.5)),
                )
                risk_cfg = PortfolioRiskConfig.from_nexus_risk_config(self.config.risk)
                db_path = cfg.get("database_path")
                engine = initialize_shared_paper_engine(
                    database_path=db_path,
                    initial_cash=float(cfg.get("initial_cash", 100_000.0)),
                    cost_model=cost_model,
                    risk_config=risk_cfg,
                    shortable_markets=list(cfg.get("shortable_markets", [])),
                    validation_store=self._get_validation_store() if db_path else None,
                    decision_store=self._get_decision_store() if db_path else None,
                    data_provider=self.data_provider,
                )
                self.paper_engine = engine
                return RealisticPaperBrokerAdapter(engine)
        engine = initialize_shared_paper_engine(data_provider=self.data_provider)
        self.paper_engine = engine
        return RealisticPaperBrokerAdapter(engine)

    def _build_external_brokers(self) -> dict[str, BrokerBackendInterface]:
        """Instantiate enabled external paper-only broker adapters (e.g. Alpaca paper).

        Preserves the internal SQLite RealisticPaperTradingEngine as the single
        authoritative ledger and never modifies or replaces OpenAlgo/Kite.
        """
        externals: dict[str, BrokerBackendInterface] = {}
        for entry in self.config.execution.brokers:
            if entry.name != "alpaca":
                continue
            if not entry.enabled:
                self._broker_status["alpaca"] = {
                    "broker": "alpaca",
                    "mode": "paper_only",
                    "paper": True,
                    "enabled": False,
                    "configured": False,
                    "registered": False,
                    "authoritative": False,
                    "endpoint": "https://paper-api.alpaca.markets",
                    "supported_markets": list(entry.markets),
                    "status": "disabled",
                    "last_error": None,
                }
                continue

            cfg = entry.config or {}
            if cfg.get("paper", True) is not True:
                raise ValueError(
                    "Alpaca broker configuration must remain paper=True; live trading is "
                    "prohibited."
                )

            from nexustrade.execution.backends.alpaca import AlpacaBackend

            api_key = str(
                cfg.get("api_key")
                or os.getenv("ALPACA_API_KEY")
                or os.getenv("APCA_API_KEY_ID")
                or ""
            ).strip()
            secret_key = str(
                cfg.get("secret_key")
                or os.getenv("ALPACA_SECRET_KEY")
                or os.getenv("APCA_API_SECRET_KEY")
                or ""
            ).strip()
            base_url = cfg.get("base_url")
            backend = AlpacaBackend(
                api_key=api_key,
                secret_key=secret_key,
                paper=True,
                base_url=str(base_url) if base_url else None,
                approval_registry=self.approval_registry,
            )
            if not backend.is_configured:
                err = (
                    "Alpaca broker enabled but credentials are missing (set ALPACA_API_KEY and "
                    "ALPACA_SECRET_KEY)."
                )
                logger.warning(err)
                self._broker_status["alpaca"] = {
                    **backend.status_snapshot(),
                    "enabled": True,
                    "registered": False,
                    "authoritative": False,
                    "status": "unconfigured",
                    "last_error": err,
                }
                continue

            self.alpaca_broker = backend
            externals["alpaca"] = backend
            self._broker_status["alpaca"] = {
                **backend.status_snapshot(),
                "enabled": True,
                "registered": True,
                "authoritative": False,
                "status": "configured",
            }
        return externals

    def _build_risk_engine(self) -> RiskEngine:
        cfg = {
            "max_daily_loss_pct": self.config.risk.circuit_breaker.max_daily_loss_pct,
            "max_consecutive_losses": self.config.risk.circuit_breaker.max_consecutive_losses,
            "max_open_positions": self.config.risk.circuit_breaker.max_open_positions,
            "cooldown_minutes": self.config.risk.circuit_breaker.cooldown_minutes,
            "max_position_pct": self.config.risk.max_position_pct,
            "max_portfolio_risk": self.config.risk.max_portfolio_risk,
            "risk_pct": self.config.risk.max_position_pct / 5.0,
            "atr_stop_multiple": 2.0,
            "atr_tp_multiple": 3.0,
        }
        cb = CircuitBreaker(cfg)
        return RiskEngine(circuit_breaker=cb, config=cfg)

    def _build_agents(self) -> list[AgentInterface]:
        """Instantiate implemented persona agents and deterministic baseline."""
        from nexustrade.agents.adapters.ai_hedge_fund import AIHedgeFundAgentGroup

        enabled_entries = [a for a in self.config.agents.enabled if a.enabled]
        enabled_names = [a.name for a in enabled_entries]
        agent_overrides = {
            entry.name: entry.llm_override
            for entry in enabled_entries
            if entry.llm_override
        }
        group = AIHedgeFundAgentGroup(self.prompt_loader, self.llm_router)
        persona_agents = group.create_agents(
            enabled_names=enabled_names or None,
            agent_overrides=agent_overrides,
        )
        agents: list[AgentInterface] = list(persona_agents)
        agents.append(_MomentumBaselineAgent())
        return agents

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def _get_decision_store(self) -> RiskDecisionStore:
        if self._risk_decision_store is not None:
            return self._risk_decision_store
        base_dir = (
            self._approval_database_path.parent
            if self._approval_database_path is not None
            else Path(os.getenv("NEXUSTRADE_STATE_DIR") or ".nexustrade")
        )
        self._risk_decision_store = RiskDecisionStore(base_dir / "risk_decisions.sqlite3")
        return self._risk_decision_store

    def _get_validation_store(self) -> SetupValidationStore:
        if self._validation_store is not None:
            return self._validation_store
        base_dir = (
            self._approval_database_path.parent
            if self._approval_database_path is not None
            else Path(os.getenv("NEXUSTRADE_STATE_DIR") or ".nexustrade")
        )
        self._validation_store = SetupValidationStore(base_dir / "trade_validations.sqlite3")
        return self._validation_store

    def _get_india_rules(self) -> IndiaRiskRules:
        configured = getattr(self.pre_trade_validator, "india_rules", None)
        if isinstance(configured, IndiaRiskRules):
            return configured
        cfg = getattr(self.risk_engine, "config", None)
        if isinstance(cfg, dict):
            lot_sizes = cfg.get("lot_sizes") or cfg.get("india_lot_sizes")
            if isinstance(lot_sizes, dict):
                return IndiaRiskRules({"lot_sizes": lot_sizes})
        return IndiaRiskRules()

    def _is_fno_instrument(
        self, symbol: str, market: str, explicit_is_fno: bool | None = None
    ) -> tuple[bool, str | None]:
        market_norm = (market or "").strip().lower()
        sym_u = (symbol or "").strip().upper()
        base_sym = sym_u.split(".")[0]
        configured_fno = market_norm == "india_fno"
        if not configured_fno:
            fno_mkt = (self.config.markets or {}).get("india_fno")
            if fno_mkt is not None:
                fno_syms = {str(s).strip().upper() for s in getattr(fno_mkt, "symbols", [])}
                if sym_u in fno_syms or base_sym in fno_syms:
                    configured_fno = True
        if not configured_fno and isinstance(getattr(self.risk_engine, "config", None), dict):
            fno_syms = {
                str(s).strip().upper()
                for s in self.risk_engine.config.get("fno_symbols", [])
            }
            if sym_u in fno_syms or base_sym in fno_syms:
                configured_fno = True

        if configured_fno and explicit_is_fno is False:
            return (
                False,
                "Contradictory constraint: is_fno=False cannot bypass F&O lot validation for "
                f"{symbol} ({market})",
            )
        if configured_fno:
            return True, None
        return bool(explicit_is_fno), None

    def _build_portfolio_risk_manager(
        self, *, store: RiskDecisionStore | None = None
    ) -> PortfolioRiskManager:
        risk_cfg = PortfolioRiskConfig.from_nexus_risk_config(self.config.risk)
        return PortfolioRiskManager(
            config=risk_cfg,
            circuit_breaker=self.risk_engine.circuit_breaker,
            india_rules=self._get_india_rules(),
            store=store,
        )

    def _build_market_constraints(
        self,
        symbol: str,
        market: str,
        *,
        is_fno: bool | None = None,
        lot_size: float | None = None,
        minimum_quantity: float | None = None,
        tick_size: float | None = None,
        shortable: bool | None = None,
    ) -> MarketConstraints:
        eff_shortable = shortable
        if eff_shortable is None:
            shortable_set: set[str] | frozenset[str] = getattr(
                self.broker, "_shortable_markets", set()
            )
            eff_shortable = (
                (market or "").strip().lower() in shortable_set if shortable_set else False
            )
        kwargs: dict[str, Any] = {
            "market": market,
            "shortable": bool(eff_shortable),
            "is_fno": bool(is_fno)
            if is_fno is not None
            else ((market or "").strip().lower() == "india_fno"),
        }
        if lot_size is not None:
            kwargs["lot_size"] = float(lot_size)
        if minimum_quantity is not None:
            kwargs["minimum_quantity"] = float(minimum_quantity)
        if tick_size is not None:
            kwargs["tick_size"] = float(tick_size)
        return MarketConstraints(**kwargs)

    @staticmethod
    def _has_valid_portfolio_snapshot(portfolio: Any) -> bool:
        if portfolio is None:
            return False
        for attr in ("total_value", "cash", "daily_pnl", "positions"):
            if not hasattr(portfolio, attr):
                return False
        for num_attr in ("total_value", "cash", "daily_pnl"):
            val = getattr(portfolio, num_attr)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                return False
        if float(portfolio.total_value) <= 0.0 or float(portfolio.cash) < 0.0:
            return False
        if not isinstance(portfolio.positions, list):
            return False
        return True

    def _expire_pending_approvals(self) -> None:
        """Discard unapproved strategy orders after 30 minutes."""
        now = datetime.now(UTC)
        expired = [
            approval_id
            for approval_id, item in self._pending_approvals.items()
            if now - datetime.fromisoformat(item["created_at"]) > timedelta(minutes=30)
        ]
        for approval_id in expired:
            item = self._pending_approvals[approval_id]
            try:
                self._delete_pending_approval(approval_id)
            except sqlite3.Error:
                logger.exception("Could not persist expiry of pending approval %s", approval_id)
                continue
            self._pending_approvals.pop(approval_id, None)
            self.state.record_audit(
                "order", "warn", f"Pending paper approval expired for {item['order'].symbol}",
                metadata={"approval_id": approval_id, "correlation_id": item["correlation_id"]},
            )

    def _get_approval_database_path(self) -> Path | None:
        """Return the configured durable store path for manual approval tickets."""
        for entry in self.config.execution.brokers:
            if entry.enabled and entry.name in {"paper", "paper_broker"}:
                raw_path = (entry.config or {}).get("approval_database_path")
                if raw_path:
                    return Path(str(raw_path)).expanduser()
        return None

    def _initialize_approval_store(self) -> None:
        if self._approval_database_path is None:
            return
        self._approval_database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._approval_database_path, timeout=5.0) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS pending_approvals ("
                "approval_id TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at TEXT NOT NULL)"
            )

    def _serialize_pending_approval(self, item: dict[str, Any]) -> str:
        return json.dumps({
            "order": item["order"].to_dict(),
            "composite": item["composite"].to_dict(),
            "market": item["market"],
            "correlation_id": item["correlation_id"],
            "created_at": item["created_at"],
        })

    def _deserialize_pending_approval(self, payload: str) -> dict[str, Any]:
        data = json.loads(payload)
        order_data = dict(data["order"])
        if order_data.get("legs"):
            order_data["legs"] = [Order(**leg) for leg in order_data["legs"]]
        order = Order(**order_data)

        composite_data = dict(data["composite"])
        timestamp = composite_data.get("timestamp")
        if isinstance(timestamp, str):
            composite_data["timestamp"] = datetime.fromisoformat(timestamp)
        composite_data["contributing_signals"] = [
            AgentSignal.from_dict(signal)
            for signal in composite_data.get("contributing_signals", [])
        ]
        composite = CompositeSignal(**composite_data)
        return {
            "order": order,
            "composite": composite,
            "market": str(data["market"]),
            "correlation_id": str(data["correlation_id"]),
            "created_at": str(data["created_at"]),
        }

    def _persist_pending_approval(self, approval_id: str, item: dict[str, Any]) -> None:
        if self._approval_database_path is None:
            return
        payload = self._serialize_pending_approval(item)
        with sqlite3.connect(self._approval_database_path, timeout=5.0) as conn:
            conn.execute(
                "INSERT INTO pending_approvals (approval_id, payload, created_at) "
                "VALUES (?, ?, ?) ON CONFLICT(approval_id) DO UPDATE SET "
                "payload=excluded.payload, created_at=excluded.created_at",
                (approval_id, payload, item["created_at"]),
            )

    def _delete_pending_approval(self, approval_id: str) -> None:
        if self._approval_database_path is None:
            return
        with sqlite3.connect(self._approval_database_path, timeout=5.0) as conn:
            conn.execute(
                "DELETE FROM pending_approvals WHERE approval_id = ?", (approval_id,)
            )

    def _load_pending_approvals(self) -> int:
        if self._approval_database_path is None:
            return 0
        with sqlite3.connect(self._approval_database_path, timeout=5.0) as conn:
            rows = conn.execute(
                "SELECT approval_id, payload FROM pending_approvals ORDER BY created_at"
            ).fetchall()
        restored = 0
        for approval_id, payload in rows:
            try:
                item = self._deserialize_pending_approval(payload)
                created_at = datetime.fromisoformat(item["created_at"])
                if datetime.now(UTC) - created_at > timedelta(minutes=30):
                    self._delete_pending_approval(approval_id)
                    continue
                self._pending_approvals[str(approval_id)] = item
                restored += 1
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                logger.exception(
                    "Skipping invalid persisted pending approval %s", approval_id
                )
        return restored

    def _find_pending_order(self, symbol: str, side: OrderSide) -> str | None:
        """Return the approval ID for an existing same-symbol, same-side order."""
        normalized_symbol = symbol.strip().casefold()
        for approval_id, item in self._pending_approvals.items():
            pending_order = item["order"]
            pending_side = pending_order.side
            if isinstance(pending_side, str):
                pending_side = OrderSide(pending_side.lower())
            if (
                pending_order.symbol.strip().casefold() == normalized_symbol
                and pending_side == side
            ):
                return approval_id
        return None

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        """Return safe, JSON-ready summaries; executable objects stay private."""
        self._expire_pending_approvals()
        return [
            {
                "approval_id": approval_id,
                "created_at": item["created_at"],
                "symbol": item["order"].symbol,
                "side": item["order"].side.value,
                "quantity": item["order"].quantity,
                "price": item["order"].price,
                "stop_loss": item["order"].stop_loss,
                "take_profit": item["order"].take_profit,
                "market": item["market"],
                "strategy_name": item["order"].strategy_name,
                "confidence": item["composite"].confidence,
                "reasoning": item["composite"].reasoning,
                "correlation_id": item["correlation_id"],
            }
            for approval_id, item in self._pending_approvals.items()
        ]

    async def reject_pending_approval(self, approval_id: str) -> dict[str, Any]:
        async with self._approval_lock:
            item = self._pending_approvals.get(approval_id)
            if item is not None:
                try:
                    self._delete_pending_approval(approval_id)
                except sqlite3.Error as exc:
                    raise RuntimeError("Could not safely persist pending-order rejection") from exc
                self._pending_approvals.pop(approval_id, None)
        if item is None:
            raise KeyError("Pending approval not found or already processed")
        order = item["order"]
        self.state.record_audit(
            "order", "warn", f"Paper order rejected by user: {order.side.value} "
            f"{order.quantity} {order.symbol}",
            metadata={"approval_id": approval_id, "correlation_id": item["correlation_id"]},
        )
        return {"approval_id": approval_id, "status": "rejected"}

    async def approve_pending_approval(
        self,
        approval_id: str,
        *,
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        """Revalidate a queued strategy order, then execute through the routed paper broker once."""
        from nexustrade.core.models import OrderStatus as CoreOrderStatus

        approver = (approved_by or "").strip() or "unspecified_server_caller"
        async with self._approval_lock:
            self._expire_pending_approvals()
            item = self._pending_approvals.get(approval_id)
            if item is None:
                raise KeyError("Pending approval not found, expired, or already processed")
            if self.state.kill_switch_engaged or self.state.is_paused:
                raise RuntimeError("Approval blocked: trading is paused or kill switch is engaged")

            order: Order = item["order"]
            composite: CompositeSignal = item["composite"]
            market = item["market"]
            correlation_id = item["correlation_id"]

            if market in self._unavailable_external_markets:
                raise RuntimeError(
                    f"Approval blocked: configured external broker for '{market}' is unavailable: "
                    f"{self._unavailable_external_markets[market]}"
                )

            set_symbol_market = getattr(self.data_provider, "set_symbol_market", None)
            if callable(set_symbol_market):
                set_symbol_market(order.symbol, market)

            # A market order must be explicitly re-approved if its quote moved.
            quote = await self.data_provider.get_quote(order.symbol)
            if quote is None or not math.isfinite(float(quote.last)) or quote.last <= 0:
                raise RuntimeError("Approval blocked: no valid fresh quote")
            latest_price = float(quote.last)
            if order.price is None or latest_price != float(order.price):
                order.price = latest_price
                self.state.update_quote(order.symbol, quote.to_dict())
                try:
                    self._persist_pending_approval(approval_id, item)
                except sqlite3.Error:
                    pass
                raise RuntimeError(
                    f"Quote changed to {latest_price:.8g}; review the updated order and approve "
                    "again"
                )
            self.state.update_quote(order.symbol, quote.to_dict())

            try:
                portfolio = await self._portfolio_snapshot()
            except Exception as exc:
                logger.exception("Approval portfolio snapshot failed for %s", order.symbol)
                raise RuntimeError(
                    "Approval blocked: could not fetch fresh portfolio snapshot"
                ) from exc
            if not self._has_valid_portfolio_snapshot(portfolio):
                raise RuntimeError(
                    "Approval blocked: fresh portfolio snapshot lacks required risk fields"
                )

            meta = dict(order.metadata or {})
            plan_id = meta.get("plan_id") or item.get("plan_id")
            decision_id = (
                meta.get("risk_decision_id") or meta.get("decision_id") or item.get("decision_id")
            )
            direction_str: str = "LONG" if order.side == OrderSide.BUY else "SHORT"
            explicit_is_fno_meta = (
                meta.get("is_fno") if isinstance(meta.get("is_fno"), bool) else None
            )
            eff_is_fno, fno_err = self._is_fno_instrument(
                order.symbol, market, explicit_is_fno_meta
            )
            if fno_err:
                raise RuntimeError(f"Approval blocked: {fno_err}")

            dec_store = self._get_decision_store() if (plan_id or decision_id) else None
            p9_manager = self._build_portfolio_risk_manager(store=None)
            prior_decision: PortfolioRiskDecision | None = None
            plan: ValidatedTradePlan | None = None

            if plan_id:
                plan = self._get_validation_store().load(str(plan_id))
                if plan is None:
                    raise RuntimeError(
                        f"Approval blocked: validated trade plan {plan_id!r} is missing or stale"
                    )
                if plan.status != SetupValidationStatus.VALID:
                    if decision_id and dec_store is not None:
                        prior = dec_store.load(str(decision_id))
                        if prior is not None:
                            dec_store.save(
                                prior.model_copy(
                                    update={
                                        "verdict": RiskVerdict.REJECTED,
                                        "rejection_reasons": [
                                            f"Trade plan status is {plan.status.value}"
                                        ],
                                    }
                                )
                            )
                    raise RuntimeError(
                        f"Approval blocked: trade plan {plan_id!r} has status {plan.status.value}"
                    )
                if (
                    plan.symbol.strip().upper() != order.symbol.strip().upper()
                    or plan.direction != direction_str
                ):
                    raise RuntimeError(
                        f"Approval blocked: trade plan {plan_id!r} does not match order "
                        f"{direction_str} {order.symbol}"
                    )

            if decision_id and dec_store is not None:
                prior_decision = dec_store.load(str(decision_id))
                if prior_decision is None:
                    raise RuntimeError(
                        f"Approval blocked: risk decision {decision_id!r} is missing or stale"
                    )
                if prior_decision.verdict in {RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW}:
                    raise RuntimeError(
                        f"Approval blocked: persisted risk decision {decision_id!r} has verdict "
                        f"{prior_decision.verdict.value}"
                    )
                if plan is not None and prior_decision.plan_id != plan.plan_id:
                    raise RuntimeError(
                        f"Approval blocked: risk decision {decision_id!r} does not match plan "
                        f"{plan.plan_id!r}"
                    )

            # Determine active constraints (always enforcing F&O for india_fno/configured symbols)
            if prior_decision is not None and prior_decision.constraints is not None:
                constraints = prior_decision.constraints
                if eff_is_fno and not constraints.is_fno:
                    constraints = constraints.model_copy(update={"is_fno": True})
            else:
                lot_meta = meta.get("lot_size")
                explicit_lot_meta = (
                    float(lot_meta)
                    if isinstance(lot_meta, (int, float))
                    and not isinstance(lot_meta, bool)
                    and (not eff_is_fno or float(lot_meta) > 1.0)
                    else None
                )
                constraints = self._build_market_constraints(
                    order.symbol,
                    market,
                    is_fno=eff_is_fno,
                    lot_size=explicit_lot_meta,
                )

            market_data: dict[str, Any] = {
                "current_price": latest_price,
                "is_fno": bool(constraints.is_fno),
            }
            if plan is not None:
                if plan.stop_loss is not None:
                    market_data["stop_loss_price"] = float(plan.stop_loss.stop_loss_price)
                refreshed = p9_manager.evaluate(
                    plan,
                    portfolio,
                    constraints=constraints,
                    market_data=market_data,
                    risk_per_trade_pct=(
                        prior_decision.requested_risk_per_trade_pct
                        if prior_decision is not None
                        else None
                    ),
                )
            else:
                if (
                    order.stop_loss is None
                    or isinstance(order.stop_loss, bool)
                    or not math.isfinite(float(order.stop_loss))
                    or float(order.stop_loss) <= 0.0
                ):
                    raise RuntimeError(
                        "Approval blocked: order lacks a valid structural stop_loss or validated "
                        "trade plan"
                    )
                market_data["stop_loss_price"] = float(order.stop_loss)
                refreshed = p9_manager.evaluate_order_proposal(
                    symbol=order.symbol,
                    market=market,
                    direction=direction_str,  # type: ignore[arg-type]
                    entry_price=latest_price,
                    stop_loss_price=float(order.stop_loss),
                    portfolio=portfolio,
                    take_profit_price=order.take_profit,
                    strategy_name=order.strategy_name or None,
                    plan_id=str(plan_id) if plan_id else None,
                    constraints=constraints,
                    market_data=market_data,
                    risk_per_trade_pct=(
                        prior_decision.requested_risk_per_trade_pct
                        if prior_decision is not None
                        else None
                    ),
                )

            if prior_decision is not None and dec_store is not None:
                refreshed = refreshed.model_copy(update={"decision_id": prior_decision.decision_id})
                dec_store.save(refreshed)

            if refreshed.verdict in {RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW}:
                reasons = (
                    "; "
                ).join(refreshed.rejection_reasons or refreshed.warnings or [refreshed.summary])
                self.state.record_audit(
                    "risk",
                    "warn",
                    f"Approval blocked for {order.symbol} ({refreshed.verdict.value}): {reasons}",
                    metadata={"approval_id": approval_id, "correlation_id": correlation_id},
                )
                raise RuntimeError(
                    f"Approval blocked by fresh risk revalidation ({refreshed.verdict.value}): "
                    f"{reasons}"
                )

            eff_constraints = refreshed.constraints or constraints
            eff_lot = float(eff_constraints.lot_size)
            eff_min_qty = float(eff_constraints.minimum_quantity)
            if refreshed.approved_quantity + 1e-9 < float(order.quantity):
                prev_qty = float(order.quantity)
                new_qty = float(refreshed.approved_quantity)
                order.quantity = new_qty
                try:
                    self._persist_pending_approval(approval_id, item)
                except sqlite3.Error:
                    pass
                self.state.record_audit(
                    "order",
                    "warn",
                    f"Pending quantity updated for {order.symbol}: {prev_qty:g} -> {new_qty:g}; "
                    "user must review and approve again",
                    metadata={"approval_id": approval_id, "correlation_id": correlation_id},
                )
                raise RuntimeError(
                    f"Approved quantity decreased from {prev_qty:g} to {new_qty:g} under fresh "
                    "risk evaluation; "
                    "review the updated order and approve again"
                )

            if float(order.quantity) < eff_min_qty or (
                eff_lot > 1.0
                and not math.isclose(float(order.quantity) % eff_lot, 0.0, abs_tol=1e-6)
            ):
                raise RuntimeError(
                    f"Approval blocked: order quantity {order.quantity} violates "
                    f"lot_size={eff_lot}, min={eff_min_qty}"
                )

            try:
                assessment = await self.risk_engine.assess(composite, portfolio, market_data)
            except Exception as exc:
                logger.exception("Approval risk recheck failed for %s", order.symbol)
                raise RuntimeError("Approval blocked: risk recheck failed") from exc
            if not assessment.approved or assessment.position_size + 1e-9 < order.quantity:
                raise RuntimeError(
                    "Approval blocked: current risk limits no longer support this quantity"
                )
            approved, warnings = await self._validate_order_before_execution(
                order, market_data, correlation_id
            )
            if not approved:
                raise RuntimeError(
                    "Approval blocked by pre-trade validation: " + "; ".join(warnings)
                )

            # Attach deterministic idempotency key and verified quote provenance.
            order.metadata.setdefault("client_order_id", f"nexus:{approval_id}")
            order.metadata.update({
                "quote_timestamp": quote.timestamp.isoformat(),
                "quote_source": quote.source,
                "quote_bid": float(quote.bid or 0.0),
                "quote_ask": float(quote.ask or 0.0),
                "quote_volume": float(quote.volume or 0.0),
            })
            # Consume the durable ticket before calling the broker. If a backend
            # fails after a partial side effect, retrying could duplicate a fill.
            try:
                self._delete_pending_approval(approval_id)
            except sqlite3.Error as exc:
                raise RuntimeError(
                    "Approval blocked: could not safely consume pending ticket"
                ) from exc
            self._pending_approvals.pop(approval_id, None)
            # Keep the authoritative paper engine pointed at the loop's active
            # validation/decision stores so plan-backed approvals stay consistent.
            if self.paper_engine is not None:
                if self._validation_store is not None:
                    self.paper_engine._validation_store = self._validation_store
                if self._risk_decision_store is not None:
                    self.paper_engine._decision_store = self._risk_decision_store
            selected_broker = self.execution_engine.get_broker(market)
            is_external = selected_broker.name != self.broker.name
            try:
                approval_token = self.approval_registry.issue_approval(
                    order,
                    approval_id=approval_id,
                    approved_by=approver,
                )
                order.metadata["_approval_token"] = approval_token
                fill = await self.execution_engine.execute(order, market=market)
            except Exception as exc:
                self.approval_registry.revoke(
                    approval_id=approval_id,
                    reason=f"Execution failed: {exc}",
                )
                order.metadata.pop("_approval_token", None)
                self.state.record_audit(
                    "error",
                    "error",
                    f"Approval {approval_id} consumed; execution outcome requires inspection: "
                    f"{exc}",
                    metadata={
                        "approval_id": approval_id,
                        "correlation_id": correlation_id,
                        "approved_by": approver,
                        "broker": selected_broker.name,
                    },
                )
                raise RuntimeError(
                    f"Approval consumed because {selected_broker.name} execution outcome may be "
                    "uncertain; "
                    "inspect account before retrying"
                ) from exc
            order.metadata.pop("_approval_token", None)

            if is_external:
                if fill.status == CoreOrderStatus.REJECTED:
                    self.state.record_audit(
                        "order",
                        "error",
                        f"External {fill.broker} paper order rejected (no internal fill created)",
                        metadata={
                            "approval_id": approval_id,
                            "external_order_id": fill.order_id,
                            "approved_by": approver,
                            "broker": fill.broker,
                        },
                    )
                    raise RuntimeError(
                        f"External {fill.broker} paper order {fill.order_id} was rejected; no "
                        "internal fill recorded."
                    )
                if fill.status == CoreOrderStatus.CANCELLED:
                    self.state.record_audit(
                        "order",
                        "warn",
                        f"External {fill.broker} paper order cancelled (no internal fill created)",
                        metadata={
                            "approval_id": approval_id,
                            "external_order_id": fill.order_id,
                            "approved_by": approver,
                            "broker": fill.broker,
                        },
                    )
                    return {
                        "approval_id": approval_id,
                        "status": "cancelled",
                        "broker": fill.broker,
                        "order_id": fill.order_id,
                        "external_order_id": fill.order_id,
                        "symbol": fill.symbol,
                        "side": fill.side.value,
                        "filled_qty": 0.0,
                        "avg_price": 0.0,
                        "approved_by": approver,
                        "execution_target": f"external_{fill.broker}_paper",
                        "authoritative_ledger": "realistic_paper_engine",
                    }
                if (
                    fill.status == CoreOrderStatus.PENDING
                    or fill.filled_qty <= 0.0
                    or fill.avg_price <= 0.0
                ):
                    # Durably track accepted/unfilled external order so restart-safe
                    # reconciliation resumes polling for asynchronous fills.
                    if self.paper_engine is not None and fill.order_id:
                        self.paper_engine.record_pending_external_order(
                            broker=fill.broker,
                            external_order_id=fill.order_id,
                            symbol=fill.symbol,
                            market=market,
                            side=fill.side.value,  # type: ignore[arg-type]
                            order_type=order.order_type.value,
                            requested_qty=float(order.quantity),
                            reference_price=order.price,
                            limit_price=order.price
                            if order.order_type.value in {"limit", "stop_limit"}
                            else None,
                            stop_loss=order.stop_loss,
                            take_profit=order.take_profit,
                            external_status=str(fill.metadata.get("alpaca_status") or "accepted"),
                            approval_id=approval_id,
                            approved_by=approver,
                            client_order_id=str(order.metadata.get("client_order_id") or ""),
                            submitted_at=fill.timestamp,
                        )
                    self.state.record_order(
                        order,
                        order_id=fill.order_id,
                        broker=fill.broker,
                        correlation_id=correlation_id,
                    )
                    self.state.record_audit(
                        "order",
                        "info",
                        f"External {fill.broker} paper order submitted and tracked for "
                        "reconciliation (no internal fill fabricated)",
                        metadata={
                            "approval_id": approval_id,
                            "external_order_id": fill.order_id,
                            "approved_by": approver,
                            "broker": fill.broker,
                        },
                    )
                    return {
                        "approval_id": approval_id,
                        "status": "submitted_pending_external_fill",
                        "broker": fill.broker,
                        "order_id": fill.order_id,
                        "external_order_id": fill.order_id,
                        "symbol": fill.symbol,
                        "side": fill.side.value,
                        "filled_qty": 0.0,
                        "avg_price": 0.0,
                        "approved_by": approver,
                        "pending_external_reconciliation": True,
                        "execution_target": f"external_{fill.broker}_paper",
                        "authoritative_ledger": "realistic_paper_engine",
                    }
                # Reconcile confirmed external fill (full or partial) into authoritative internal
                # ledger.
                is_partial = (
                    fill.status == CoreOrderStatus.PARTIAL
                    or fill.filled_qty + 1e-8 < float(order.quantity)
                )
                if self.paper_engine is not None:
                    self.paper_engine.record_external_paper_fill(
                        broker=fill.broker,
                        external_order_id=fill.order_id,
                        symbol=fill.symbol,
                        market=market,
                        side=fill.side.value,  # type: ignore[arg-type]
                        requested_qty=float(order.quantity),
                        cumulative_filled_qty=float(fill.filled_qty),
                        cumulative_avg_price=float(fill.avg_price),
                        stop_loss=order.stop_loss,
                        take_profit=order.take_profit,
                        is_partial=is_partial,
                        fees=float(fill.fees or 0.0),
                        approval_id=approval_id,
                        approved_by=approver,
                        client_order_id=str(order.metadata.get("client_order_id") or ""),
                        external_status=str(
                            fill.metadata.get("alpaca_status")
                            or ("partially_filled" if is_partial else "filled")
                        ),
                        executed_at=fill.timestamp,
                    )
                self.state.record_order(
                    order,
                    order_id=fill.order_id,
                    broker=fill.broker,
                    correlation_id=correlation_id,
                )
                self.state.record_fill(fill, correlation_id=correlation_id)
                await self._refresh_portfolio_snapshot()
                self.state.record_audit(
                    "order",
                    "info",
                    f"External {fill.broker} paper {(
                        'partial fill'
                    ) if is_partial else 'fill'} reconciled: "
                    f"{fill.side.value} {fill.filled_qty} {fill.symbol}",
                    metadata={
                        "approval_id": approval_id,
                        "external_order_id": fill.order_id,
                        "correlation_id": correlation_id,
                        "approved_by": approver,
                        "broker": fill.broker,
                        "is_partial": is_partial,
                    },
                )
                return {
                    "approval_id": approval_id,
                    "status": "partial" if is_partial else "filled",
                    "broker": fill.broker,
                    "order_id": fill.order_id,
                    "external_order_id": fill.order_id,
                    "symbol": fill.symbol,
                    "side": fill.side.value,
                    "filled_qty": fill.filled_qty,
                    "avg_price": fill.avg_price,
                    "fees": fill.fees,
                    "slippage": fill.slippage,
                    "correlation_id": correlation_id,
                    "approved_by": approver,
                    "execution_target": f"external_{fill.broker}_paper",
                    "authoritative_ledger": "realistic_paper_engine",
                }

            self.state.record_order(
                order, order_id=fill.order_id, broker=fill.broker,
                correlation_id=correlation_id,
            )
            self.state.record_fill(fill, correlation_id=correlation_id)
            await self._refresh_portfolio_snapshot()
            self.state.record_audit(
                "order", "info", f"Paper order approved and filled: {fill.side.value} "
                f"{fill.filled_qty} {fill.symbol}",
                metadata={
                    "approval_id": approval_id,
                    "correlation_id": correlation_id,
                    "approved_by": approver,
                    "broker": fill.broker,
                },
            )
            return {
                "approval_id": approval_id,
                "status": "filled",
                "broker": fill.broker,
                "order_id": fill.order_id,
                "symbol": fill.symbol,
                "side": fill.side.value,
                "filled_qty": fill.filled_qty,
                "avg_price": fill.avg_price,
                "fees": fill.fees,
                "slippage": fill.slippage,
                "correlation_id": correlation_id,
                "approved_by": approver,
                "execution_target": "internal_paper_ledger",
                "authoritative_ledger": "realistic_paper_engine",
            }

    async def run_strategy_pipeline(
        self,
        *,
        watchlist: list[Any],
        scanner_config: Any | None = None,
        run_committee: bool | None = None,
        committee_policy: str | None = None,
        strategy_config_ids: list[str] | None = None,
        max_stage: int = 5,
    ) -> Any:
        """
        Execute Strategy -> Scanner -> Context -> Committee -> Validator -> Risk ->
        PENDING_APPROVAL.
        """
        from nexustrade.runtime.pipeline import IntelligencePipeline
        from nexustrade.strategy import StrategyConfigStore, default_strategy_config_db_path
        from nexustrade.strategy.base import timeframe_duration

        if self.paper_engine is None:
            raise RuntimeError(
                "Authoritative RealisticPaperTradingEngine is not configured on this loop."
            )

        as_of = datetime.now(UTC)
        bars_by_key: dict[tuple[str, str], list[Any]] = {}
        tfs = list(getattr(scanner_config, "timeframes", None) or ["1h", "4h", "1d"])
        for item in watchlist:
            for tf in tfs:
                try:
                    start = as_of - timeframe_duration(tf) * 160
                    set_mkt = getattr(self.data_provider, "set_symbol_market", None)
                    if callable(set_mkt):
                        set_mkt(item.symbol, item.market)
                    bars = await self.data_provider.get_ohlcv(item.symbol, tf, start, as_of)
                    if bars:
                        bars_by_key[(item.symbol.upper(), tf)] = bars
                except Exception as exc:
                    logger.warning((
                        "Pipeline OHLCV fetch failed for %s (%s): %s"
                    ), item.symbol, tf, exc)

        from nexustrade.core.config import resolve_committee_config

        config_store = StrategyConfigStore(default_strategy_config_db_path())
        committee_cfg = resolve_committee_config(self.config)
        pipeline = IntelligencePipeline(
            paper_engine=self.paper_engine,
            strategy_config_store=config_store,
            llm_router=self.llm_router,
            committee_config=committee_cfg,
        )
        return await pipeline.run_on_bars(
            bars_by_key,
            watchlist=watchlist,
            scanner_config=scanner_config,
            run_committee=run_committee,
            committee_policy=committee_policy,  # type: ignore[arg-type]
            strategy_config_ids=strategy_config_ids,
            as_of=as_of,
            max_stage=max_stage,
        )

    async def start(self) -> None:
        """Spin up the periodic background tick loop without duplicate tasks."""
        async with self._lifecycle_lock:
            if self.is_running:
                logger.warning("PaperTradingLoop already running")
                return
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run(), name="paper_loop")
            self.state.record_audit("system", "info", "Paper trading loop started")

    async def stop(self) -> None:
        """Stop the loop gracefully."""
        async with self._lifecycle_lock:
            self._stop_event.set()
            task = self._task
            self._task = None
            if task is not None:
                try:
                    await asyncio.wait_for(task, timeout=5.0)
                except TimeoutError:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            self.state.stop()

    async def reconcile_pending_external_orders(
        self,
        *,
        max_orders: int = 20,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        """Bounded, restart-safe reconciliation of pending external Alpaca paper orders.

        - Guarded by ``self._reconcile_lock`` so concurrent workers cannot double-process.
        - Never resubmits uncertain orders; retrieves strictly by external/client order ID.
        - Reconciles only incremental newly confirmed fills from cumulative broker quantities.
        - Applies bounded exponential backoff on outages/rate limits while keeping records durable.
        """
        import time as _time

        summary: dict[str, Any] = {
            "checked": 0,
            "reconciled_fills": 0,
            "terminal_updates": 0,
            "unchanged": 0,
            "deferred_backoff": 0,
            "deferred_discrepancies": 0,
            "errors": 0,
            "skipped_locked": False,
        }
        if self.paper_engine is None or self.alpaca_broker is None:
            return summary

        if self._reconcile_lock.locked():
            summary["skipped_locked"] = True
            return summary

        async with self._reconcile_lock:
            now_m = _time.monotonic() if now_mono is None else float(now_mono)
            pending = self.paper_engine.list_pending_external_orders(broker="alpaca")[
                : max(1, int(max_orders))
            ]
            for order in pending:
                ext_id = str((order.metadata or {}).get("external_order_id") or "").strip()
                cid = str(order.client_order_id or (order.metadata or {}).get(
                    "client_order_id"
                ) or "").strip()
                track_key = ext_id or cid or order.order_id

                next_at = self._reconcile_next_attempt.get(track_key, 0.0)
                if now_m < next_at:
                    summary["deferred_backoff"] += 1
                    continue

                summary["checked"] += 1
                try:
                    data: dict[str, Any] | None = None
                    if ext_id:
                        data = await self.alpaca_broker.get_order(ext_id)
                    if data is None and cid:
                        data = await self.alpaca_broker.get_order_by_client_id(cid)
                    if data is None:
                        raise RuntimeError(f"External order {ext_id or cid} not found on Alpaca")
                except Exception as exc:
                    fails = self._reconcile_failures.get(track_key, 0) + 1
                    self._reconcile_failures[track_key] = fails
                    delay = min(
                        self._reconcile_max_backoff_seconds,
                        self._reconcile_backoff_seconds * (2 ** (fails - 1)),
                    )
                    self._reconcile_next_attempt[track_key] = now_m + delay
                    summary["errors"] += 1
                    logger.warning(
                        "Alpaca reconciliation deferred for %s (failure=%d, backoff=%.1fs): %s",
                        track_key,
                        fails,
                        delay,
                        exc,
                    )
                    continue

                resolved_ext_id = str(data.get("id") or ext_id)
                raw_status = str(data.get("status") or "").strip().lower()
                is_terminal = raw_status in {"canceled", "cancelled", "expired", "rejected"}
                prev_filled = float(order.filled_qty)
                req_qty = float(order.requested_qty)

                def _defer_with_discrepancy(
                    code: str,
                    detail: str,
                    *,
                    rep_qty: float | None = None,
                    rep_avg: float | None = None,
                ) -> None:
                    self.paper_engine.record_external_discrepancy(  # type: ignore[union-attr]
                        broker="alpaca",
                        external_order_id=resolved_ext_id,
                        code=code,
                        detail=detail,
                        reported_status=raw_status or None,
                        reported_cumulative_qty=rep_qty,
                        reported_avg_price=rep_avg,
                    )
                    fails = self._reconcile_failures.get(track_key, 0) + 1
                    self._reconcile_failures[track_key] = fails
                    delay = min(
                        self._reconcile_max_backoff_seconds,
                        self._reconcile_backoff_seconds * (2 ** (fails - 1)),
                    )
                    self._reconcile_next_attempt[track_key] = now_m + delay
                    summary["deferred_discrepancies"] += 1

                # Parse & validate cumulative filled quantity strictly (no NaN/inf/negative/bool).
                raw_filled = data.get("filled_qty")
                try:
                    if isinstance(raw_filled, bool):
                        raise ValueError("boolean filled_qty")
                    cum_filled = float(raw_filled) if raw_filled not in (None, "") else 0.0
                    if not math.isfinite(cum_filled) or cum_filled < 0.0:
                        raise ValueError("non-finite or negative filled_qty")
                except (TypeError, ValueError):
                    _defer_with_discrepancy(
                        "invalid_cumulative_qty",
                        f"Invalid filled_qty={raw_filled!r} reported for Alpaca order "
                        f"{resolved_ext_id}; retaining pending order.",
                    )
                    continue

                # Parse & validate optional cumulative average fill price strictly.
                raw_avg = data.get("filled_avg_price")
                cum_avg: float | None = None
                if raw_avg not in (None, ""):
                    try:
                        if isinstance(raw_avg, bool):
                            raise ValueError("boolean price")
                        parsed_avg = float(raw_avg)
                        if math.isfinite(parsed_avg) and parsed_avg > 0.0:
                            cum_avg = parsed_avg
                    except (TypeError, ValueError):
                        cum_avg = None

                # Guard 1: Never expand approved quantity on broker overfill!
                if cum_filled > req_qty + 1e-8:
                    _defer_with_discrepancy(
                        "overfill",
                        (
                            f"Broker overfill discrepancy on Alpaca order {resolved_ext_id}: "
                            f"approved_qty={req_qty}, broker_reported_cumulative_qty={cum_filled}. "
                            "Excess fill NOT applied; operator investigation required."
                        ),
                        rep_qty=cum_filled,
                        rep_avg=cum_avg,
                    )
                    continue

                # Guard 2: Reject impossible cumulative quantity regression!
                if cum_filled < prev_filled - 1e-8:
                    _defer_with_discrepancy(
                        "cumulative_qty_regression",
                        (
                            f"Cumulative quantity regression on Alpaca order {resolved_ext_id}: "
                            f"reconciled_filled_qty={prev_filled}, "
                            f"broker_reported_cumulative_qty={cum_filled}."
                        ),
                        rep_qty=cum_filled,
                        rep_avg=cum_avg,
                    )
                    continue

                did_fill = False
                if cum_filled > prev_filled + 1e-8:
                    # Guard 3: Never drop confirmed fills on terminal/open orders when price is
                    # missing!
                    if cum_avg is None:
                        _defer_with_discrepancy(
                            "missing_fill_price",
                            (
                                f"Unreconciled fill on Alpaca order {resolved_ext_id} "
                                f"(status={raw_status}, reconciled={prev_filled}, "
                                f"reported={cum_filled}) "
                                "deferred because filled_avg_price is missing or invalid."
                            ),
                            rep_qty=cum_filled,
                            rep_avg=None,
                        )
                        continue

                    # Keep status PARTIALLY_FILLED until terminal status update commits safely.
                    is_partial = cum_filled + 1e-8 < req_qty
                    try:
                        exec_rec = self.paper_engine.record_external_paper_fill(
                            broker="alpaca",
                            external_order_id=resolved_ext_id,
                            symbol=order.symbol,
                            market=order.market,
                            side=order.side,
                            requested_qty=req_qty,
                            cumulative_filled_qty=cum_filled,
                            cumulative_avg_price=cum_avg,
                            stop_loss=order.stop_loss,
                            take_profit=order.take_profit,
                            is_partial=is_partial,
                            approval_id=(order.metadata or {}).get("approval_id"),
                            approved_by=(order.metadata or {}).get("approved_by"),
                            client_order_id=cid or None,
                            external_status=raw_status,
                        )
                    except ExternalFillDiscrepancyError as exc:
                        _defer_with_discrepancy(
                            exc.code,
                            str(exc),
                            rep_qty=cum_filled,
                            rep_avg=cum_avg,
                        )
                        continue

                    if exec_rec is not None:
                        summary["reconciled_fills"] += 1
                        did_fill = True

                # Clear failure backoff on clean reconciliation progress.
                self._reconcile_failures.pop(track_key, None)
                self._reconcile_next_attempt.pop(track_key, None)

                if is_terminal:
                    term_map = {
                        "canceled": "cancelled",
                        "cancelled": "cancelled",
                        "expired": "expired",
                        "rejected": "rejected",
                    }
                    self.paper_engine.update_external_order_terminal_status(
                        broker="alpaca",
                        external_order_id=resolved_ext_id,
                        terminal_status=term_map[raw_status],  # type: ignore[arg-type]
                        reason=f"External Alpaca order status: {raw_status}",
                        broker_reported_filled_qty=cum_filled,
                    )
                    summary["terminal_updates"] += 1
                elif not did_fill:
                    summary["unchanged"] += 1

            if summary["reconciled_fills"] > 0:
                await self._refresh_portfolio_snapshot()
        return summary

    async def _run(self) -> None:
        """Periodic tick loop until stop_event fires.

        Outstanding external orders continue bounded reconciliation even while
        new trading is paused or the kill switch is engaged.
        """
        try:
            while not self._stop_event.is_set():
                try:
                    await self.reconcile_pending_external_orders()
                except Exception as exc:
                    logger.warning("Pending external order reconciliation failed: %s", exc)
                if self.state.kill_switch_engaged or self.state.is_paused:
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=1.0)
                    except TimeoutError:
                        pass
                    continue
                try:
                    await self.tick_once()
                except Exception as exc:
                    logger.exception("Tick failed: %s", exc)
                    self.state.record_audit("error", "error", f"Tick failed: {exc}")
                self.state.next_tick_at = (
                    datetime.now(UTC) + timedelta(seconds=self.tick_seconds)
                ).isoformat()
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(), timeout=self.tick_seconds
                    )
                except TimeoutError:
                    pass
        finally:
            self.state.is_running = False

    async def tick_once(self) -> TickSummary:
        """Run one full tick across all configured symbols."""
        correlation_id = uuid.uuid4().hex[:8]
        symbols = self._all_symbols()
        signals_emitted = 0
        composite_count = 0
        orders_placed = 0
        orders_blocked = 0
        orders_pending = 0
        error: str | None = None

        t0 = perf_counter()
        try:
            await self._refresh_portfolio_snapshot()
            for symbol, market in symbols:
                try:
                    composite = await self._run_symbol(symbol, market, correlation_id)
                    if composite is not None:
                        composite_count += 1
                        signals_emitted += len(composite.contributing_signals)
                        if composite.direction == SignalDirection.HOLD:
                            continue
                        placed = await self._maybe_execute(
                            composite, market, correlation_id
                        )
                        if placed == "pending":
                            orders_pending += 1
                        elif placed:
                            orders_placed += 1
                        else:
                            orders_blocked += 1
                except Exception as exc:
                    logger.exception("Symbol %s failed in tick %s", symbol, correlation_id)
                    self.state.record_audit(
                        "error", "error", f"Symbol {symbol} failed: {exc}",
                        metadata={"correlation_id": correlation_id},
                    )
            await self._refresh_portfolio_snapshot()
        except Exception as exc:
            error = str(exc)
            logger.exception("Tick %s failed", correlation_id)
        finally:
            summary = TickSummary(
                timestamp=datetime.now(UTC).isoformat(),
                correlation_id=correlation_id,
                symbols=[s for s, _ in symbols],
                signals_emitted=signals_emitted,
                composite_signals=composite_count,
                orders_placed=orders_placed,
                orders_blocked=orders_blocked,
                duration_ms=(perf_counter() - t0) * 1000.0,
                orders_pending=orders_pending,
                error=error,
            )
            self.state.record_tick(summary)
        return summary

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _all_symbols(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for market_name, market_cfg in self.config.markets.items():
            for sym in market_cfg.symbols:
                out.append((sym, market_name))
        return out

    async def _portfolio_snapshot(self) -> PortfolioState:
        """Read a fresh broker account/position snapshot for order validation."""
        account = await self.broker.get_account()
        positions = await self.broker.get_positions()
        return PortfolioState(
            cash=float(account.get("cash", 0.0)),
            positions=positions,
            total_value=float(account.get("total_value", 0.0)),
            daily_pnl=float(account.get("daily_pnl", 0.0)),
            total_pnl=float(account.get("total_pnl", 0.0)),
            open_orders=[],
            circuit_breaker_active=self.risk_engine.circuit_breaker.is_triggered,
        )

    async def _refresh_portfolio_snapshot(self) -> None:
        try:
            account = await self.broker.get_account()
            self.state.update_account(account)
            positions = await self.broker.get_positions()
            self.state.update_positions(positions)
            self.state.update_open_orders([])
        except Exception:
            logger.exception("Failed to refresh portfolio snapshot")

    async def _run_symbol(
        self, symbol: str, market: str, correlation_id: str
    ) -> CompositeSignal | None:
        """Build a context, run agents, and aggregate."""
        # Explicit market metadata is required for symbols such as NSE
        # tickers (for example, RELIANCE.NS) that cannot be inferred from
        # their textual format by the router.
        set_symbol_market = getattr(self.data_provider, "set_symbol_market", None)
        if callable(set_symbol_market):
            set_symbol_market(symbol, market)

        timeframe = (
            self.config.scheduler.timeframes[0]
            if self.config.scheduler.timeframes else "1d"
        )
        end = datetime.now(UTC)
        start = end - timedelta(days=180)
        try:
            bars = await self.data_provider.get_ohlcv(symbol, timeframe, start, end)
        except Exception:
            logger.exception("OHLCV fetch failed for %s", symbol)
            bars = []

        # Candle-only feeds (for example, Deriv's public Forex feed) can
        # support analysis, but must never be promoted into executable quotes.
        # Prefer a validated live quote; otherwise use a recent candle close
        # for agent context only and clear any older cached quote so that the
        # order path cannot accidentally reuse it.
        quote = None
        try:
            quote = await self.data_provider.get_quote(symbol)
            if (
                quote is None
                or not math.isfinite(float(quote.last))
                or quote.last <= 0
            ):
                quote = None
        except Exception as exc:
            logger.info((
                "No executable quote for %s; checking candle-only analysis: %s"
            ), symbol, exc)

        if quote is not None:
            current_price = float(quote.last)
            self.state.update_quote(symbol, quote.to_dict())
            mark_to_market = getattr(self.broker, "mark_to_market", None)
            if callable(mark_to_market):
                mark_to_market({symbol: current_price})
        else:
            self.state.clear_quote(symbol)
            latest_bar = bars[-1] if bars else None
            max_bar_age = max(_interval_to_seconds(timeframe) * 4, 15 * 60)
            bar_age = (
                (end - latest_bar.timestamp).total_seconds()
                if latest_bar is not None else float("inf")
            )
            if (
                latest_bar is None
                or not math.isfinite(float(latest_bar.close))
                or latest_bar.close <= 0
                or bar_age > max_bar_age
                or bar_age < -60
            ):
                self.state.record_audit(
                    "tick", "warn",
                    f"No fresh quote or recent candle available for {symbol}; analysis skipped",
                    metadata={"correlation_id": correlation_id},
                )
                return None
            current_price = float(latest_bar.close)
            self.state.record_audit(
                "tick",
                "info",
                f"Analysis-only candle price used for {symbol}; order placement disabled without a "
                "fresh quote",
                metadata={
                    "correlation_id": correlation_id,
                    "source": latest_bar.source,
                    "candle_timestamp": latest_bar.timestamp.isoformat(),
                },
            )

        portfolio = await self._portfolio_snapshot()
        context = MarketContext(
            symbol=symbol,
            current_price=current_price,
            ohlcv={timeframe: bars},
            technicals={},
            news=[],
            fundamentals={},
            sentiment_scores=[],
            factor_signals={},
            recent_signals=[],
            memory=[],
            portfolio=portfolio,
            config={"market": market},
        )
        signals = await self.executor.execute(self.agents, context)
        for sig in signals:
            self.state.record_signal(sig, symbol, correlation_id=correlation_id)
        if not signals:
            return None
        composite = self.aggregator.aggregate(signals, symbol)
        self.state.record_composite(composite, correlation_id=correlation_id)
        return composite

    async def _validate_order_before_execution(
        self,
        order: Order,
        market_data: dict[str, Any],
        correlation_id: str,
    ) -> tuple[bool, list[str]]:
        """Mandatory shared pre-trade gate for every paper order path."""
        try:
            portfolio = await self._portfolio_snapshot()
            approved, warnings = self.pre_trade_validator.validate(
                order, portfolio, market_data
            )
        except Exception as exc:
            logger.exception("Pre-trade validation failed closed for %s", order.symbol)
            warnings = [f"Pre-trade validation error: {exc}"]
            approved = False

        if not approved:
            message = "; ".join(warnings) or "Order rejected by pre-trade validation"
            self.state.record_audit(
                "risk", "warn", f"Pre-trade blocked {order.symbol}: {message}",
                metadata={"correlation_id": correlation_id},
            )
            await self.alerts.dispatch(
                "risk_blocked", f"Pre-trade blocked {order.symbol}",
                message, level="warning",
            )
        return approved, warnings

    async def _maybe_execute(
        self,
        composite: CompositeSignal,
        market: str,
        correlation_id: str,
    ) -> bool | str:
        """Validate and queue a strategy order; never execute it automatically."""
        from nexustrade.core.models import RiskAssessment

        try:
            portfolio = await self._portfolio_snapshot()
        except Exception:
            logger.exception("Could not obtain portfolio snapshot; blocking order")
            return False

        quote_dict = self.state.latest_quote.get(composite.symbol, {})
        try:
            current_price = float(quote_dict.get("last") or 0.0)
        except (TypeError, ValueError, OverflowError):
            current_price = float("nan")
        if not math.isfinite(current_price) or current_price <= 0:
            self.state.record_audit(
                "risk", "warn", f"No valid price for {composite.symbol} — skipping order",
                metadata={"correlation_id": correlation_id},
            )
            return False

        if not self._has_valid_portfolio_snapshot(portfolio):
            reason = "Portfolio snapshot is incomplete or invalid; refusing to size order"
            self.state.record_risk(
                RiskAssessment(
                    symbol=composite.symbol,
                    approved=False,
                    position_size=0.0,
                    stop_loss_price=current_price,
                    take_profit_price=current_price,
                    risk_reward_ratio=0.0,
                    max_loss_amount=0.0,
                    sizing_model=self.risk_engine.sizing_model.name,
                    warnings=[reason],
                ),
                correlation_id=correlation_id,
            )
            self.state.record_audit(
                "risk", "warn", reason, metadata={"correlation_id": correlation_id}
            )
            return False

        direction_str: str = (
            "LONG"
            if composite.direction in (SignalDirection.BUY, SignalDirection.STRONG_BUY)
            else "SHORT"
        )
        # Merge metadata cleanly from CompositeSignal (if attached) and contributing AgentSignals
        meta: dict[str, Any] = {}
        sig_plan_ids: set[str] = set()
        for sig in getattr(composite, "contributing_signals", []) or []:
            s_meta = getattr(sig, "metadata", None)
            if isinstance(s_meta, dict):
                if s_meta.get("plan_id"):
                    sig_plan_ids.add(str(s_meta["plan_id"]))
                for k in (
                    "stop_loss_price",
                    "stop_loss",
                    "take_profit_price",
                    "take_profit",
                    "atr",
                    "is_fno",
                    "lot_size",
                ):
                    if k in s_meta and s_meta[k] is not None and k not in meta:
                        meta[k] = s_meta[k]
        if len(sig_plan_ids) == 1:
            meta["plan_id"] = next(iter(sig_plan_ids))
        raw_comp_meta = getattr(composite, "metadata", None)
        if isinstance(raw_comp_meta, dict):
            meta.update(raw_comp_meta)
        plan_id = meta.get("plan_id")
        plan: ValidatedTradePlan | None = None
        structural_stop: float | None = None
        structural_tp: float | None = None

        if plan_id:
            plan = self._get_validation_store().load(str(plan_id))
            if (
                plan is None
                or plan.status != SetupValidationStatus.VALID
                or plan.stop_loss is None
                or plan.symbol.strip().upper() != composite.symbol.strip().upper()
                or plan.direction != direction_str
            ):
                reason = f"Strategy signal references missing or invalid trade plan {plan_id!r}"
                self.state.record_risk(
                    RiskAssessment(
                        symbol=composite.symbol,
                        approved=False,
                        position_size=0.0,
                        stop_loss_price=current_price,
                        take_profit_price=current_price,
                        risk_reward_ratio=0.0,
                        max_loss_amount=0.0,
                        sizing_model=self.risk_engine.sizing_model.name,
                        warnings=[reason],
                    ),
                    correlation_id=correlation_id,
                )
                self.state.record_audit(
                "risk", "warn", reason, metadata={"correlation_id": correlation_id}
            )
                return False
            structural_stop = float(plan.stop_loss.stop_loss_price)
            structural_tp = plan.targets[0].price if plan.targets else None
        else:
            raw_stop = (
                meta.get("stop_loss_price")
                if meta.get("stop_loss_price") is not None
                else meta.get("stop_loss")
            )
            if (
                raw_stop is not None
                and not isinstance(raw_stop, bool)
                and isinstance(raw_stop, (int, float))
                and math.isfinite(float(raw_stop))
                and float(raw_stop) > 0.0
            ):
                cand_stop = float(raw_stop)
                if (direction_str == "LONG" and cand_stop < current_price) or (
                    direction_str == "SHORT" and cand_stop > current_price
                ):
                    structural_stop = cand_stop
            raw_tp = (
                meta.get("take_profit_price")
                if meta.get("take_profit_price") is not None
                else meta.get("take_profit")
            )
            if (
                raw_tp is not None
                and not isinstance(raw_tp, bool)
                and isinstance(raw_tp, (int, float))
                and math.isfinite(float(raw_tp))
                and float(raw_tp) > 0.0
            ):
                structural_tp = float(raw_tp)

        if structural_stop is None:
            reason = (
                f"Blocked {composite.symbol}: missing valid structural stop-loss or validated "
                "trade plan; "
                "refusing to invent risk parameters"
            )
            self.state.record_risk(
                RiskAssessment(
                    symbol=composite.symbol,
                    approved=False,
                    position_size=0.0,
                    stop_loss_price=current_price,
                    take_profit_price=current_price,
                    risk_reward_ratio=0.0,
                    max_loss_amount=0.0,
                    sizing_model=self.risk_engine.sizing_model.name,
                    warnings=[reason],
                ),
                correlation_id=correlation_id,
            )
            self.state.record_audit(
                "risk", "warn", reason, metadata={"correlation_id": correlation_id}
            )
            await self.alerts.dispatch(
                "risk_blocked", f"Risk blocked {composite.symbol}", reason, level="warning"
            )
            return False

        eff_is_fno, fno_err = self._is_fno_instrument(
            composite.symbol,
            market,
            explicit_is_fno=meta.get("is_fno") if isinstance(meta.get("is_fno"), bool) else None,
        )
        if fno_err:
            self.state.record_audit(
                "risk", "warn", fno_err, metadata={"correlation_id": correlation_id}
            )
            return False

        lot_meta = meta.get("lot_size")
        constraints = self._build_market_constraints(
            composite.symbol,
            market,
            is_fno=eff_is_fno,
            lot_size=float(lot_meta)
            if isinstance(lot_meta, (int, float)) and not isinstance(lot_meta, bool)
            else None,
        )

        # Do not invent synthetic ATR defaults (such as 2% of price).
        market_data: dict[str, Any] = {
            "current_price": current_price,
            "stop_loss_price": structural_stop,
            "is_fno": bool(constraints.is_fno),
        }
        if (
            meta.get("atr") is not None
            and not isinstance(meta.get("atr"), bool)
            and isinstance(meta.get("atr"), (int, float))
            and math.isfinite(float(meta["atr"]))
            and float(meta["atr"]) > 0.0
        ):
            market_data["atr"] = float(meta["atr"])

        assessment = await self.risk_engine.assess(composite, portfolio, market_data)

        store = self._risk_decision_store
        p9_manager = self._build_portfolio_risk_manager(store=store)
        if plan is not None:
            p9_decision = p9_manager.evaluate(
                plan,
                portfolio,
                constraints=constraints,
                market_data=market_data,
            )
        else:
            p9_decision = p9_manager.evaluate_order_proposal(
                symbol=composite.symbol,
                market=market,
                direction=direction_str,  # type: ignore[arg-type]
                entry_price=current_price,
                stop_loss_price=structural_stop,
                portfolio=portfolio,
                take_profit_price=structural_tp,
                strategy_name="paper_loop",
                constraints=constraints,
                market_data=market_data,
            )

        p9_ok = p9_decision.verdict in {RiskVerdict.APPROVED, RiskVerdict.REDUCED}
        final_qty = (
            min(float(assessment.position_size), float(p9_decision.approved_quantity))
            if (assessment.approved and p9_ok)
            else 0.0
        )
        eff_constraints = p9_decision.constraints or constraints
        eff_lot = float(eff_constraints.lot_size)
        if eff_lot > 1.0 and final_qty > 0.0:
            final_qty = round(math.floor(final_qty / eff_lot) * eff_lot, 8)
        if not p9_ok or final_qty < float(eff_constraints.minimum_quantity) or final_qty <= 0.0:
            combined_warnings = list(getattr(assessment, "warnings", [])) + list(
                p9_decision.rejection_reasons or p9_decision.warnings
            )
            blocked_assessment = RiskAssessment(
                symbol=composite.symbol,
                approved=False,
                position_size=0.0,
                stop_loss_price=structural_stop,
                take_profit_price=structural_tp
                if structural_tp is not None
                else getattr(assessment, "take_profit_price", current_price),
                risk_reward_ratio=getattr(assessment, "risk_reward_ratio", 0.0),
                max_loss_amount=0.0,
                sizing_model=getattr(
                    assessment, "sizing_model", self.risk_engine.sizing_model.name
                ),
                risk_debate_summary=getattr(assessment, "risk_debate_summary", None),
                warnings=combined_warnings,
            )
            self.state.record_risk(blocked_assessment, correlation_id=correlation_id)
            cb = self.risk_engine.circuit_breaker
            self.state.set_risk_status({
                "circuit_breaker_active": cb.is_triggered,
                "circuit_breaker_reason": getattr(cb, "_trigger_reason", None),
                "consecutive_losses": cb._consecutive_losses,
                "daily_loss_pct": (
                    abs(min(0.0, cb._daily_pnl)) / portfolio.total_value
                    if portfolio.total_value > 0 else 0.0
                ),
                "max_daily_loss_pct": cb.max_daily_loss_pct,
            })
            await self.alerts.dispatch(
                "risk_blocked", f"Risk blocked {composite.symbol}",
                f"{', '.join(combined_warnings) or 'Phase 9 risk limits blocked trade'} "
                f"(direction={composite.direction.value}, "
                f"confidence={composite.confidence:.2f})",
                level="warning",
            )
            return False

        self.state.record_risk(assessment, correlation_id=correlation_id)

        cb = self.risk_engine.circuit_breaker
        self.state.set_risk_status({
            "circuit_breaker_active": cb.is_triggered,
            "circuit_breaker_reason": getattr(cb, "_trigger_reason", None),
            "consecutive_losses": cb._consecutive_losses,
            "daily_loss_pct": (
                abs(min(0.0, cb._daily_pnl)) / portfolio.total_value
                if portfolio.total_value > 0 else 0.0
            ),
            "max_daily_loss_pct": cb.max_daily_loss_pct,
        })

        side = (
            OrderSide.BUY
            if composite.direction in (SignalDirection.BUY, SignalDirection.STRONG_BUY)
            else OrderSide.SELL
        )
        order_meta: dict[str, Any] = {
            "correlation_id": correlation_id,
            "composite_direction": composite.direction.value,
            "composite_confidence": composite.confidence,
            "market": market,
            "is_fno": bool(eff_constraints.is_fno),
            "lot_size": eff_lot,
            "paper_only": True,
            "manual_approval_required": True,
        }
        if plan is not None:
            order_meta["plan_id"] = plan.plan_id
        if store is not None:
            order_meta["risk_decision_id"] = p9_decision.decision_id

        order = Order(
            symbol=composite.symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=float(final_qty),
            price=current_price,
            stop_loss=structural_stop,
            take_profit=structural_tp
            if structural_tp is not None
            else getattr(assessment, "take_profit_price", None),
            strategy_name="paper_loop",
            metadata=order_meta,
        )

        approved, warnings = await self._validate_order_before_execution(
            order, market_data, correlation_id
        )
        if not approved:
            return False

        approval_id = uuid.uuid4().hex
        async with self._approval_lock:
            self._expire_pending_approvals()
            duplicate_id = self._find_pending_order(order.symbol, order.side)
            if duplicate_id is not None:
                self.state.record_audit(
                    "order", "warn",
                    f"Duplicate strategy order blocked: {side.value} {order.symbol} "
                    f"already has pending approval {duplicate_id}",
                    metadata={
                        "correlation_id": correlation_id,
                        "existing_approval_id": duplicate_id,
                    },
                )
                return False
            if len(self._pending_approvals) >= 200:
                self.state.record_audit(
                    "order", "warn",
                    "Pending approval queue is full; new strategy order was not queued",
                    metadata={"correlation_id": correlation_id},
                )
                return False
            pending_item = {
                "order": order,
                "composite": composite,
                "market": market,
                "correlation_id": correlation_id,
                "created_at": datetime.now(UTC).isoformat(),
            }
            try:
                self._persist_pending_approval(approval_id, pending_item)
            except sqlite3.Error:
                logger.exception("Could not persist strategy approval for %s", order.symbol)
                return False
            self._pending_approvals[approval_id] = pending_item
        self.state.record_audit(
            "order", "info", f"Paper order awaiting manual approval: "
            f"{side.value} {order.quantity} {order.symbol}",
            metadata={"approval_id": approval_id, "correlation_id": correlation_id},
        )
        await self.alerts.dispatch(
            "approval_required", f"Approval required: {order.symbol}",
            f"{side.value.upper()} {order.quantity} @ {current_price:.4f}. "
            f"No simulated order will be filled until you approve it.",
            level="warning",
        )
        return "pending"


def _instantiate_data_provider(name: str, cfg: dict[str, Any]) -> DataProviderInterface:
    """Instantiate a known data provider by name.

    Provider imports stay lazy so optional integrations do not become
    mandatory dependencies for users who do not configure them.
    """
    if name == "yahoo":
        from nexustrade.data.adapters.yahoo import YahooFinanceAdapter
        return YahooFinanceAdapter(cfg)
    if name == "deriv":
        from nexustrade.data.adapters.deriv import DerivForexAdapter
        return DerivForexAdapter(cfg)
    if name == "biquote":
        from nexustrade.data.adapters.biquote import BiquoteGoldAdapter
        return BiquoteGoldAdapter(cfg)
    if name == "alpaca":
        from nexustrade.data.adapters.alpaca import AlpacaMarketDataAdapter
        return AlpacaMarketDataAdapter(cfg)
    if name == "ccxt":
        from nexustrade.data.adapters.ccxt_data import CCXTDataAdapter
        exchange_id = str(cfg.get("exchange_id", "binance"))
        exchange_config = cfg.get("config", {})
        return CCXTDataAdapter(exchange_id=exchange_id, config=exchange_config)
    if name == "openbb":
        from nexustrade.data.adapters.openbb_adapter import OpenBBAdapter
        return OpenBBAdapter(cfg)
    if name == "tradingview_mcp":
        from nexustrade.data.adapters.tradingview_mcp import TradingViewMCPAdapter
        return TradingViewMCPAdapter(cfg)
    if name in {"broker_data", "broker_data_mcx"}:
        import os

        from nexustrade.data.adapters.broker_data import BrokerDataAdapter
        is_mcx = name == "broker_data_mcx"
        return BrokerDataAdapter(
            host=str(
                cfg.get("host")
                or os.getenv("OPENALGO_HOST")
                or "http://localhost:5000"
            ),
            api_key=str(
                cfg.get("api_key")
                or os.getenv("OPENALGO_API_KEY")
                or ""
            ),
            exchange=str(cfg.get("exchange") or ("MCX" if is_mcx else "NSE")),
            market="india_commodity" if is_mcx else None,
            provider_name="broker_data_mcx" if is_mcx else "broker_data",
        )
    raise ValueError(f"Unknown data provider: {name}")


class _MomentumBaselineAgent(AgentInterface):
    """Simple momentum baseline requiring no LLM or GPU."""

    @property
    def name(self) -> str:
        return "momentum_baseline"

    @property
    def agent_type(self) -> str:
        return "deterministic"

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "requires_vision": False,
            "requires_gpu": False,
            "requires_llm": False,
            "supported_markets": ["us_equity", "crypto", "forex", "india_equity"],
        }

    async def analyze(self, context: MarketContext) -> AgentSignal:
        bars: list[OHLCV] = []
        for tf_bars in context.ohlcv.values():
            if len(tf_bars) > len(bars):
                bars = tf_bars
        if len(bars) < 20 or context.current_price <= 0:
            return AgentSignal(
                direction=SignalDirection.HOLD,
                confidence=0.5,
                reasoning="Not enough history for momentum baseline",
                agent_name=self.name,
                agent_type=self.agent_type,
            )
        sma = sum(b.close for b in bars[-20:]) / 20.0
        spread = (context.current_price - sma) / sma
        if spread > 0.02:
            direction = SignalDirection.BUY
            conf = min(0.7, 0.55 + abs(spread))
            why = f"Price {context.current_price:.2f} is {spread:.1%} above SMA20={sma:.2f}"
        elif spread < -0.02:
            direction = SignalDirection.SELL
            conf = min(0.7, 0.55 + abs(spread))
            why = f"Price {context.current_price:.2f} is {abs(spread):.1%} below SMA20={sma:.2f}"
        else:
            direction = SignalDirection.HOLD
            conf = 0.55
            why = f"Price {context.current_price:.2f} within 2% of SMA20={sma:.2f}"
        return AgentSignal(
            direction=direction,
            confidence=conf,
            reasoning=why,
            agent_name=self.name,
            agent_type=self.agent_type,
            metadata={"sma_20": sma, "spread_pct": spread * 100},
        )


_LOOP: PaperTradingLoop | None = None
_LOOP_LOCK = asyncio.Lock()


async def get_or_create_loop(
    config: NexusTradeConfig, config_path: str = "(in-memory)"
) -> PaperTradingLoop:
    global _LOOP
    async with _LOOP_LOCK:
        if _LOOP is None:
            _LOOP = PaperTradingLoop(config, config_path=config_path)
        return _LOOP


def get_running_loop() -> PaperTradingLoop | None:
    return _LOOP


def reset_loop() -> None:
    """Reset the singleton (tests only)."""
    global _LOOP
    _LOOP = None


async def submit_manual_order(
    symbol: str,
    side: str,
    quantity: float,
    price: float | None = None,
    market: str = "us_equity",
    *,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    plan_id: str | None = None,
    is_fno: bool | None = None,
    lot_size: float | None = None,
) -> dict[str, Any]:
    """Queue a user-submitted paper order for explicit approval; never fill here."""
    loop = get_running_loop()
    if loop is None:
        raise RuntimeError("Paper trading loop is not running. Start it first.")
    if loop.state.kill_switch_engaged or loop.state.is_paused:
        raise RuntimeError("Manual order blocked: trading is paused or kill switch is engaged.")

    normalized_side = side.strip().lower() if isinstance(side, str) else ""
    if normalized_side not in {"buy", "sell"}:
        raise ValueError("Order side must be 'buy' or 'sell'.")
    try:
        requested_quantity = float(quantity)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Order quantity must be finite and positive.") from exc
    if not math.isfinite(requested_quantity) or requested_quantity <= 0:
        raise ValueError("Order quantity must be finite and positive.")

    eff_is_fno, fno_err = loop._is_fno_instrument(symbol, market, explicit_is_fno=is_fno)
    if fno_err:
        raise ValueError(fno_err)

    quote_dict = loop.state.latest_quote.get(symbol)
    if price is None:
        quote = await loop.data_provider.get_quote(symbol)
        quote_dict = quote.to_dict() if quote else {}
        if quote_dict:
            loop.state.update_quote(symbol, quote_dict)

    try:
        px = float(price) if price is not None else float((quote_dict or {}).get("last") or 0.0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Could not determine a valid price for order.") from exc
    if not math.isfinite(px) or px <= 0:
        raise ValueError("Could not determine a valid price for order.")

    direction = SignalDirection.BUY if normalized_side == "buy" else SignalDirection.SELL
    direction_str: str = "LONG" if normalized_side == "buy" else "SHORT"

    portfolio = await loop._portfolio_snapshot()
    if not loop._has_valid_portfolio_snapshot(portfolio):
        raise ValueError(
            "Manual order rejected: portfolio snapshot lacks required risk fields"
        )

    plan: ValidatedTradePlan | None = None
    structural_stop: float | None = None
    eff_take_profit: float | None = take_profit

    if plan_id:
        plan = loop._get_validation_store().load(str(plan_id))
        if plan is None:
            raise ValueError(f"Manual order rejected: trade plan {plan_id!r} not found")
        if plan.status != SetupValidationStatus.VALID:
            raise ValueError(
                f"Manual order rejected: trade plan {plan_id!r} has status {plan.status.value}"
            )
        if plan.symbol.strip().upper() != symbol.strip().upper() or plan.direction != direction_str:
            raise ValueError(
                f"Manual order rejected: trade plan {plan_id!r} does not match {direction_str} "
                f"{symbol}"
            )
        if plan.stop_loss is None or not math.isfinite(float(plan.stop_loss.stop_loss_price)):
            raise ValueError(
                f"Manual order rejected: trade plan {plan_id!r} lacks a valid structural stop"
            )
        structural_stop = float(plan.stop_loss.stop_loss_price)
        if eff_take_profit is None and plan.targets:
            eff_take_profit = float(plan.targets[0].price)
    elif stop_loss is not None:
        if (
            isinstance(stop_loss, bool)
            or not math.isfinite(float(stop_loss))
            or float(stop_loss) <= 0.0
        ):
            raise ValueError("Manual order rejected: stop_loss must be finite and positive")
        cand_stop = float(stop_loss)
        if (direction_str == "LONG" and cand_stop >= px) or (
            direction_str == "SHORT" and cand_stop <= px
        ):
            raise ValueError(
                f"Manual order rejected: structural stop_loss ({cand_stop}) is on the wrong side "
                f"of price ({px}) for {direction_str}"
            )
        structural_stop = cand_stop
    else:
        raise ValueError(
            "Manual order rejected: valid structural stop_loss or validated plan_id is required; "
            "will not invent stop-loss risk"
        )

    composite = CompositeSignal(
        symbol=symbol,
        direction=direction,
        confidence=0.99,
        contributing_signals=[],
        aggregation_mode="manual",
        reasoning="User-submitted manual order; awaiting explicit approval",
        timestamp=datetime.now(UTC),
    )
    correlation_id = uuid.uuid4().hex[:8]
    constraints = loop._build_market_constraints(
        symbol,
        market,
        is_fno=eff_is_fno,
        lot_size=lot_size,
    )
    market_data: dict[str, Any] = {
        "current_price": px,
        "stop_loss_price": structural_stop,
        "is_fno": bool(constraints.is_fno),
    }

    # Validate against existing RiskEngine AND deterministic Phase 9 PortfolioRiskManager.
    assessment = await loop.risk_engine.assess(composite, portfolio, market_data)
    if not assessment.approved:
        reason = "; ".join(assessment.warnings) or "Risk engine rejected manual order."
        loop.state.record_audit(
            "risk", "warn", f"Manual order blocked for {symbol}: {reason}",
            metadata={"correlation_id": correlation_id},
        )
        raise ValueError(f"Manual order rejected by risk engine: {reason}")
    if float(getattr(assessment, "position_size", 0.0)) + 1e-9 < requested_quantity:
        raise ValueError("Manual order quantity exceeds the current risk-approved position size.")

    store = loop._risk_decision_store
    p9_manager = loop._build_portfolio_risk_manager(store=store)
    if plan is not None:
        p9_decision = p9_manager.evaluate(
            plan,
            portfolio,
            constraints=constraints,
            market_data=market_data,
        )
    else:
        p9_decision = p9_manager.evaluate_order_proposal(
            symbol=symbol,
            market=market,
            direction=direction_str,  # type: ignore[arg-type]
            entry_price=px,
            stop_loss_price=structural_stop,
            portfolio=portfolio,
            take_profit_price=eff_take_profit,
            strategy_name="manual",
            constraints=constraints,
            market_data=market_data,
        )

    if p9_decision.verdict in {RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW}:
        reason = (
            "; "
        ).join(p9_decision.rejection_reasons or p9_decision.warnings) or p9_decision.summary
        loop.state.record_audit(
            "risk", "warn", f"Manual order blocked by Phase 9 risk controls for {symbol}: {reason}",
            metadata={"correlation_id": correlation_id},
        )
        raise ValueError(f"Manual order rejected by portfolio risk controls: {reason}")

    eff_constraints = p9_decision.constraints or constraints
    eff_lot = float(eff_constraints.lot_size)
    eff_min_qty = float(eff_constraints.minimum_quantity)
    if requested_quantity < eff_min_qty or (
        eff_lot > 1.0 and not math.isclose(requested_quantity % eff_lot, 0.0, abs_tol=1e-6)
    ):
        raise ValueError(
            f"Manual order rejected: quantity {requested_quantity} violates lot_size={eff_lot}, "
            f"minimum_quantity={eff_min_qty}"
        )
    if requested_quantity > p9_decision.approved_quantity + 1e-9:
        raise ValueError(
            f"Manual order quantity {requested_quantity} exceeds Phase 9 risk-approved quantity "
            f"{p9_decision.approved_quantity}."
        )

    order_meta: dict[str, Any] = {
        "correlation_id": correlation_id,
        "manual": True,
        "market": market,
        "is_fno": bool(eff_constraints.is_fno),
        "lot_size": eff_lot,
        "paper_only": True,
        "manual_approval_required": True,
    }
    if plan is not None:
        order_meta["plan_id"] = plan.plan_id
    if store is not None:
        order_meta["risk_decision_id"] = p9_decision.decision_id

    order = Order(
        symbol=symbol,
        side=OrderSide.BUY if normalized_side == "buy" else OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=requested_quantity,
        price=px,
        stop_loss=structural_stop,
        take_profit=eff_take_profit,
        strategy_name="manual",
        metadata=order_meta,
    )
    approved, warnings = await loop._validate_order_before_execution(
        order, market_data, correlation_id
    )
    if not approved:
        raise ValueError(
            "Manual order rejected by pre-trade validation: "
            + ("; ".join(warnings) or "order not approved")
        )

    approval_id = uuid.uuid4().hex
    async with loop._approval_lock:
        loop._expire_pending_approvals()
        duplicate_id = loop._find_pending_order(order.symbol, order.side)
        if duplicate_id is not None:
            loop.state.record_audit(
                "order", "warn",
                f"Duplicate manual order blocked: {normalized_side} {symbol} "
                f"already has pending approval {duplicate_id}",
                metadata={
                    "correlation_id": correlation_id,
                    "existing_approval_id": duplicate_id,
                },
            )
            raise ValueError(
                f"A {normalized_side.upper()} order for {symbol} is already awaiting approval. "
                "Review or reject the existing ticket before submitting another."
            )
        if len(loop._pending_approvals) >= 200:
            raise RuntimeError("Pending approval queue is full; manual order was not queued.")
        pending_item = {
            "order": order,
            "composite": composite,
            "market": market,
            "correlation_id": correlation_id,
            "created_at": datetime.now(UTC).isoformat(),
        }
        try:
            loop._persist_pending_approval(approval_id, pending_item)
        except sqlite3.Error as exc:
            logger.exception("Could not persist manual approval for %s", symbol)
            raise RuntimeError(
                "Manual order was not queued because durable approval storage failed"
            ) from exc
        loop._pending_approvals[approval_id] = pending_item

    loop.state.record_audit(
        "order", "info",
        f"Manual paper order awaiting approval: {normalized_side} "
        f"{requested_quantity} {symbol}",
        metadata={"approval_id": approval_id, "correlation_id": correlation_id},
    )
    await loop.alerts.dispatch(
        "approval_required",
        f"Approval required: manual {symbol}",
        f"{normalized_side.upper()} {requested_quantity} @ {px:.4f}. "
        "No simulated order will be filled until you approve it.",
        level="warning",
    )
    return {
        "approval_id": approval_id,
        "status": "pending",
        "symbol": symbol,
        "side": normalized_side,
        "quantity": requested_quantity,
        "price": px,
        "market": market,
        "correlation_id": correlation_id,
    }


__all__ = [
    "PaperTradingLoop",
    "get_or_create_loop",
    "get_running_loop",
    "reset_loop",
    "submit_manual_order",
    "Position",
]
