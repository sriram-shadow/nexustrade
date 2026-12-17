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
import sqlite3
import uuid
from pathlib import Path
from datetime import UTC, datetime, timedelta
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
from nexustrade.execution.backends.paper import PaperBackend
from nexustrade.execution.engine import ExecutionEngine
from nexustrade.llm.router import LLMRouter
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.engine import RiskEngine
from nexustrade.runtime.alerts import AlertDispatcher
from nexustrade.runtime.state import RuntimeState, TickSummary, get_runtime_state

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

        self.data_provider: DataProviderInterface = self._build_data_provider()
        self.broker: BrokerBackendInterface = self._build_broker()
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
        self.execution_engine = ExecutionEngine(
            mode="python",
            brokers={self.broker.name: self.broker},
            market_broker_map={m: self.broker.name for m in self._market_names()},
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
        self.tick_seconds = _interval_to_seconds(config.scheduler.analysis_interval)
        # Automatic strategy signals are queued for explicit human approval.
        # Keep executable Order/CompositeSignal objects server-side only.
        self._pending_approvals: dict[str, dict[str, Any]] = {}
        self._approval_lock = asyncio.Lock()
        self._approval_database_path = self._get_approval_database_path()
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
        """Default to PaperBackend; honor first enabled paper broker if specified."""
        for entry in self.config.execution.brokers:
            if not entry.enabled:
                continue
            if entry.name in {"paper", "paper_broker"}:
                cfg = entry.config or {}
                return PaperBackend(
                    initial_cash=float(cfg.get("initial_cash", 100_000.0)),
                    slippage_pct=float(cfg.get("slippage_pct", 0.001)),
                    commission_pct=float(cfg.get("commission_pct", 0.0005)),
                    database_path=cfg.get("database_path"),
                    shortable_markets=list(cfg.get("shortable_markets", [])),
                    short_margin_pct=float(cfg.get("short_margin_pct", 1.5)),
                )
        return PaperBackend()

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

    async def approve_pending_approval(self, approval_id: str) -> dict[str, Any]:
        """Revalidate a queued strategy order, then simulate its fill once."""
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

            set_symbol_market = getattr(self.data_provider, "set_symbol_market", None)
            if callable(set_symbol_market):
                set_symbol_market(order.symbol, market)

            # A market order must be explicitly re-approved if its quote moved.
            quote = await self.data_provider.get_quote(order.symbol)
            if quote is None or not math.isfinite(float(quote.last)) or quote.last <= 0:
                raise RuntimeError("Approval blocked: no valid fresh quote")
            latest_price = float(quote.last)
            if latest_price != float(order.price):
                order.price = latest_price
                self.state.update_quote(order.symbol, quote.to_dict())
                raise RuntimeError(
                    f"Quote changed to {latest_price:.8g}; review the updated order and approve again"
                )
            self.state.update_quote(order.symbol, quote.to_dict())
            market_data = {"current_price": latest_price, "atr": latest_price * 0.02}

            try:
                portfolio = await self._portfolio_snapshot()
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

            # Consume the durable ticket before calling the broker. If a backend
            # fails after a partial side effect, retrying could duplicate a fill.
            try:
                self._delete_pending_approval(approval_id)
            except sqlite3.Error as exc:
                raise RuntimeError("Approval blocked: could not safely consume pending ticket") from exc
            self._pending_approvals.pop(approval_id, None)
            try:
                fill = await self.execution_engine.execute(order, market=market)
            except Exception as exc:
                self.state.record_audit(
                    "error", "error",
                    f"Approval {approval_id} consumed; execution outcome requires inspection: {exc}",
                    metadata={"approval_id": approval_id, "correlation_id": correlation_id},
                )
                raise RuntimeError(
                    "Approval consumed because execution outcome may be uncertain; inspect paper account before retrying"
                ) from exc

            self.state.record_order(
                order, order_id=fill.order_id, broker=fill.broker,
                correlation_id=correlation_id,
            )
            self.state.record_fill(fill, correlation_id=correlation_id)
            await self._refresh_portfolio_snapshot()
            self.state.record_audit(
                "order", "info", f"Paper order approved and filled: {fill.side.value} "
                f"{fill.filled_qty} {fill.symbol}",
                metadata={"approval_id": approval_id, "correlation_id": correlation_id},
            )
            return {
                "approval_id": approval_id,
                "status": "filled",
                "order_id": fill.order_id,
                "symbol": fill.symbol,
                "side": fill.side.value,
                "filled_qty": fill.filled_qty,
                "avg_price": fill.avg_price,
                "fees": fill.fees,
                "slippage": fill.slippage,
                "correlation_id": correlation_id,
            }

    async def start(self) -> None:
        """Spin up the periodic background tick loop."""
        if self.is_running:
            logger.warning("PaperTradingLoop already running")
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run(), name="paper_loop")
        self.state.record_audit("system", "info", "Paper trading loop started")

    async def stop(self) -> None:
        """Stop the loop gracefully."""
        self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except asyncio.TimeoutError:
                self._task.cancel()
        self._task = None
        self.state.stop()

    async def _run(self) -> None:
        """Periodic tick loop until stop_event fires."""
        try:
            while not self._stop_event.is_set():
                if self.state.kill_switch_engaged or self.state.is_paused:
                    await asyncio.sleep(1)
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
                except asyncio.TimeoutError:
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
            logger.info("No executable quote for %s; checking candle-only analysis: %s", symbol, exc)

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
                "tick", "info",
                f"Analysis-only candle price used for {symbol}; order placement disabled without a fresh quote",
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

        market_data: dict[str, Any] = {
            "current_price": current_price,
            "atr": current_price * 0.02,
        }
        assessment = await self.risk_engine.assess(composite, portfolio, market_data)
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

        if not assessment.approved or assessment.position_size <= 0:
            await self.alerts.dispatch(
                "risk_blocked", f"Risk blocked {composite.symbol}",
                f"{', '.join(assessment.warnings) or 'No warnings'} "
                f"(direction={composite.direction.value}, "
                f"confidence={composite.confidence:.2f})",
                level="warning",
            )
            return False

        side = (
            OrderSide.BUY
            if composite.direction in (SignalDirection.BUY, SignalDirection.STRONG_BUY)
            else OrderSide.SELL
        )
        order = Order(
            symbol=composite.symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=float(assessment.position_size),
            price=current_price,
            stop_loss=assessment.stop_loss_price,
            take_profit=assessment.take_profit_price,
            strategy_name="paper_loop",
            metadata={
                "correlation_id": correlation_id,
                "composite_direction": composite.direction.value,
                "composite_confidence": composite.confidence,
                "market": market,
            },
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
    market_data: dict[str, Any] = {"current_price": px, "atr": px * 0.02}

    # Validate the exact requested quantity; never silently resize a manual ticket.
    portfolio = await loop._portfolio_snapshot()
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

    order = Order(
        symbol=symbol,
        side=OrderSide.BUY if normalized_side == "buy" else OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=requested_quantity,
        price=px,
        strategy_name="manual",
        metadata={
            "correlation_id": correlation_id,
            "manual": True,
            "market": market,
        },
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
            raise RuntimeError("Manual order was not queued because durable approval storage failed") from exc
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
