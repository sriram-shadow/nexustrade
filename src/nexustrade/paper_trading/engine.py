"""Phase 12 Realistic Paper Trading Engine.

Integrates validated Phase 8 trade plans, Phase 9 deterministic portfolio risk
controls, explicit manual approval, realistic fill/cost simulation, multi-target
partial exits, trailing stops, live quote validation, SQLite restart recovery,
and exact portfolio/ledger reconciliation.

Strict safety guarantees:
- Paper trading only (never executes real broker orders).
- Mandatory explicit manual approval for every new order.
- Deterministic Phase 9 PortfolioRiskManager retains final veto; revalidated
  immediately before execution using a fresh portfolio snapshot.
- Missing, stale, invalid, or inverted market data fails closed.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal, TypeGuard

from nexustrade.core.models import (
    OHLCV,
    Order,
    OrderSide,
    OrderType,
    PortfolioState,
    Position,
    Quote,
)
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
from nexustrade.paper_trading.store import PaperTradingStore
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.risk.portfolio_risk import (
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskDecision,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
)
from nexustrade.trade_validation.models import ValidatedTradePlan
from nexustrade.trade_validation.validator import SetupValidationStore

logger = logging.getLogger(__name__)

_TERMINAL_ORDER_STATUSES = {
    PaperOrderStatus.FILLED,
    PaperOrderStatus.CANCELLED,
    PaperOrderStatus.REJECTED,
    PaperOrderStatus.EXPIRED,
}


_ACTIVE_DISCREPANCY_KEYS: tuple[str, ...] = (
    "reconciliation_discrepancy",
    "discrepancy_code",
    "last_discrepancy_signature",
    "discrepancy_recorded_at",
    "reported_cumulative_qty",
    "reported_avg_price",
)


def _clear_active_discrepancy_metadata(
    meta: dict[str, Any],
    *,
    expected_signature: str | None = None,
    clear_pending_status: bool = True,
) -> bool:
    """Clear stale active discrepancy keys without touching historical audit records.

    If ``expected_signature`` is provided and does not match the currently stored
    ``last_discrepancy_signature``, nothing is cleared so a newer discrepancy is
    never accidentally erased.
    """
    current_sig = meta.get("last_discrepancy_signature")
    if expected_signature is not None and current_sig != expected_signature:
        return False
    cleared = False
    for key in _ACTIVE_DISCREPANCY_KEYS:
        if key in meta:
            meta.pop(key, None)
            cleared = True
    if clear_pending_status and "pending_external_status" in meta:
        meta.pop("pending_external_status", None)
        cleared = True
    return cleared


def _to_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def _is_pos_finite(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


class _DuplicateIdempotencyError(Exception):
    """Internal control-flow sentinel when SQLite rejects a duplicate idempotency key."""


class ExternalFillDiscrepancyError(ValueError):
    """
    Raised when broker-reported fill data conflicts with approved order or accounting invariants.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        external_order_id: str,
        approved_qty: float | None = None,
        reported_qty: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.external_order_id = external_order_id
        self.approved_qty = approved_qty
        self.reported_qty = reported_qty


class RealisticPaperTradingEngine:
    """Deterministic, auditable, SQLite-recoverable realistic paper-trading engine."""

    def __init__(
        self,
        *,
        initial_cash: float = 100_000.0,
        cost_model: PaperCostModel | None = None,
        risk_config: PortfolioRiskConfig | None = None,
        shortable_markets: Sequence[str] | None = None,
        store: PaperTradingStore | None = None,
        validation_store: SetupValidationStore | None = None,
        decision_store: RiskDecisionStore | None = None,
        data_provider: Any | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        india_rules: IndiaRiskRules | None = None,
    ) -> None:
        if not _is_pos_finite(initial_cash):
            raise ValueError("initial_cash must be finite and > 0")

        self._initial_cash = float(initial_cash)
        self._cash = float(initial_cash)
        self._daily_pnl = 0.0
        self._daily_pnl_date = datetime.now(UTC).date().isoformat()
        self._realized_pnl_gross = 0.0
        self._realized_pnl_net = 0.0
        self._total_fees_paid = 0.0
        self._total_brokerage_fees = 0.0
        self._total_exchange_fees = 0.0
        self._total_taxes = 0.0
        self._total_slippage_cost = 0.0
        self._total_spread_cost = 0.0

        self._cost_model = cost_model or PaperCostModel()
        self._risk_config = risk_config or PortfolioRiskConfig()
        self._shortable_markets = {m.strip().lower() for m in (shortable_markets or []) if m}
        self._store = store
        self._validation_store = validation_store
        self._decision_store = decision_store
        self._data_provider = data_provider
        self._circuit_breaker = circuit_breaker or CircuitBreaker(
            {
                "max_daily_loss_pct": self._risk_config.max_daily_loss_pct,
                "max_consecutive_losses": self._risk_config.max_consecutive_losses,
                "max_open_positions": self._risk_config.max_open_positions,
                "cooldown_minutes": self._risk_config.cooldown_minutes,
            }
        )
        self._india_rules = india_rules or IndiaRiskRules()
        self._risk_manager = PortfolioRiskManager(
            config=self._risk_config,
            circuit_breaker=self._circuit_breaker,
            india_rules=self._india_rules,
            store=self._decision_store,
        )

        self._orders: dict[str, PaperOrderRecord] = {}
        self._executions: list[PaperExecutionRecord] = []
        self._positions: dict[str, PaperPositionRecord] = {}  # keyed by UPPER symbol (open only)
        # Remaining unallocated cash fees for open positions.
        self._position_entry_fees: dict[str, float] = {}
        self._closed_positions: list[PaperPositionRecord] = []
        self._closed_trades: list[ClosedPaperTradeRecord] = []
        self._audit: list[PaperAuditEvent] = []
        self._idempotency_keys: set[str] = set()
        self._exec_lock = threading.RLock()
        self._counters: dict[str, int] = {
            "orders_submitted": 0,
            "orders_approved": 0,
            "orders_rejected": 0,
            "orders_cancelled": 0,
            "orders_expired": 0,
            "fills_total": 0,
            "partial_fills_count": 0,
            "provider_failures_count": 0,
            "execution_errors_count": 0,
            "recovery_events_count": 0,
        }

        if self._store is not None:
            self._recover_from_store()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def paper_only(self) -> Literal[True]:
        return True

    @property
    def manual_approval_required(self) -> Literal[True]:
        return True

    @property
    def _total_costs_paid(self) -> float:
        return self._total_fees_paid + self._total_slippage_cost + self._total_spread_cost

    @property
    def cost_model(self) -> PaperCostModel:
        return self._cost_model

    @property
    def risk_manager(self) -> PortfolioRiskManager:
        return self._risk_manager

    @property
    def store(self) -> PaperTradingStore | None:
        return self._store

    # ------------------------------------------------------------------
    # Persistence & Recovery
    # ------------------------------------------------------------------

    def _account_payload(self) -> dict[str, Any]:
        return {
            "initial_cash": self._initial_cash,
            "cash": self._cash,
            "daily_pnl": self._daily_pnl,
            "daily_pnl_date": self._daily_pnl_date,
            "realized_pnl_gross": self._realized_pnl_gross,
            "realized_pnl_net": self._realized_pnl_net,
            "total_fees_paid": self._total_fees_paid,
            "total_brokerage_fees": self._total_brokerage_fees,
            "total_exchange_fees": self._total_exchange_fees,
            "total_taxes": self._total_taxes,
            "total_slippage_cost": self._total_slippage_cost,
            "total_spread_cost": self._total_spread_cost,
            "position_entry_fees": dict(self._position_entry_fees),
            "counters": dict(self._counters),
        }

    def _persist_account(self) -> None:
        if self._store is not None:
            self._store.save_account(self._account_payload())

    def _audit_event(
        self,
        event_type: str,
        detail: str,
        *,
        level: Literal["info", "warn", "error"] = "info",
        symbol: str | None = None,
        order_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> PaperAuditEvent:
        event = PaperAuditEvent(
            event_id=uuid.uuid4().hex[:16],
            event_type=event_type,
            level=level,
            symbol=symbol,
            order_id=order_id,
            detail=detail,
            metadata=dict(metadata or {}),
            timestamp=timestamp or datetime.now(UTC),
        )
        self._audit.append(event)
        if self._store is not None:
            self._store.save_audit(event)
        log_fn = logger.error if level == (
            "error"
        ) else (logger.warning if level == "warn" else logger.info)
        log_fn("[paper:%s] %s (symbol=%s, order=%s)", event_type, detail, symbol, order_id)
        return event

    def _recover_from_store(self) -> None:
        assert self._store is not None
        acct = self._store.load_account()
        if acct is None:
            self._persist_account()
            return

        self._initial_cash = float(acct["initial_cash"])
        self._cash = float(acct["cash"])
        self._daily_pnl = float(acct.get("daily_pnl", 0.0))
        self._daily_pnl_date = str(
            acct.get("daily_pnl_date", datetime.now(UTC).date().isoformat())
        )
        self._realized_pnl_gross = float(acct.get("realized_pnl_gross", 0.0))
        self._realized_pnl_net = float(acct.get("realized_pnl_net", 0.0))
        self._total_fees_paid = float(acct.get("total_fees_paid", 0.0))
        self._total_brokerage_fees = float(acct.get("total_brokerage_fees", 0.0))
        self._total_exchange_fees = float(acct.get("total_exchange_fees", 0.0))
        self._total_taxes = float(acct.get("total_taxes", 0.0))
        self._total_slippage_cost = float(acct.get("total_slippage_cost", 0.0))
        self._total_spread_cost = float(acct.get("total_spread_cost", 0.0))
        self._position_entry_fees = {
            str(k).upper(): float(v)
            for k, v in dict(acct.get("position_entry_fees", {})).items()
        }
        stored_counters = dict(acct.get("counters", {}))
        for key in self._counters:
            if key in stored_counters:
                self._counters[key] = int(stored_counters[key])

        for order in self._store.list_orders(limit=1000):
            self._orders[order.order_id] = order

        self._executions = self._store.list_executions(limit=2000)

        self._positions = {}
        self._closed_positions = []
        for pos in self._store.list_positions(include_closed=True):
            if pos.status == "open" and pos.quantity != 0:
                self._positions[pos.symbol.strip().upper()] = pos
            else:
                self._closed_positions.append(pos)

        self._closed_trades = self._store.list_closed_trades(limit=2000)
        self._audit = list(reversed(self._store.list_audit(limit=1000)))
        self._roll_daily_pnl_date()

        self._counters["recovery_events_count"] += 1
        self._persist_account()
        self._audit_event(
            "recovery",
            (
                f"Recovered paper engine state: cash={self._cash:.2f}, "
                f"open_positions={len(self._positions)}, orders={len(self._orders)}, "
                f"executions={len(self._executions)}"
            ),
        )

    def _roll_daily_pnl_date(self, now: datetime | None = None) -> None:
        today = (now or datetime.now(UTC)).date().isoformat()
        if today != self._daily_pnl_date:
            self._daily_pnl = 0.0
            self._daily_pnl_date = today

    # ------------------------------------------------------------------
    # Quote & Provider Validation
    # ------------------------------------------------------------------

    def validate_quote(
        self,
        quote: Quote | None,
        *,
        expected_symbol: str | None = None,
        as_of: datetime | None = None,
    ) -> Quote:
        """Validate quote integrity, provenance, bid/ask ordering, and freshness."""
        if quote is None:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                "Missing/None quote received; failing closed.",
                level="error",
                symbol=expected_symbol,
            )
            raise ValueError("Quote is missing; refusing to fabricate price or execute.")

        sym = str(getattr(quote, "symbol", "") or "").strip()
        if not sym:
            raise ValueError("Quote symbol is missing.")
        if expected_symbol and sym.upper() != expected_symbol.strip().upper():
            raise ValueError(
                f"Quote symbol mismatch: expected {expected_symbol}, got {sym}."
            )

        source = str(getattr(quote, "source", "") or "").strip()
        if not source:
            raise ValueError(f"Quote for {sym} is missing provider source provenance.")

        if not _is_pos_finite(getattr(quote, "last", None)):
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"Invalid last price ({quote.last!r}) for {sym} from {source}.",
                level="error",
                symbol=sym,
            )
            raise ValueError(f"Invalid quote last price ({quote.last!r}) for {sym}.")

        bid = float(quote.bid) if quote.bid is not None else 0.0
        ask = float(quote.ask) if quote.ask is not None else 0.0
        if not math.isfinite(bid) or not math.isfinite(ask) or bid < 0.0 or ask < 0.0:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"Non-finite or negative bid/ask ({bid!r}/{ask!r}) for {sym}.",
                level="error",
                symbol=sym,
            )
            raise ValueError(f"Invalid bid/ask ({bid!r}/{ask!r}) for {sym}.")
        if bid > 0.0 and ask > 0.0 and ask < bid:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"Inverted quote for {sym}: bid={bid} > ask={ask}.",
                level="error",
                symbol=sym,
            )
            raise ValueError(f"Inverted quote for {sym}: bid ({bid}) > ask ({ask}).")

        now = _to_utc(as_of or datetime.now(UTC))
        q_ts = _to_utc(quote.timestamp)
        age_sec = (now - q_ts).total_seconds()
        if age_sec > self._cost_model.max_quote_age_seconds:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                (
                    f"Stale quote for {sym} from {source}: age={age_sec:.1f}s "
                    f"> max={self._cost_model.max_quote_age_seconds:.1f}s."
                ),
                level="warn",
                symbol=sym,
            )
            raise ValueError(
                f"Stale quote for {sym} (age {age_sec:.1f}s > "
                f"{self._cost_model.max_quote_age_seconds:.1f}s)."
            )
        if age_sec < -60.0:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"Future-dated quote for {sym} ({q_ts.isoformat()} vs {now.isoformat()}).",
                level="error",
                symbol=sym,
            )
            raise ValueError(f"Future-dated quote rejected for {sym} (no lookahead).")

        return quote

    @property
    def data_provider(self) -> Any | None:
        return self._data_provider

    def _fetch_provider_quote(
        self,
        symbol: str,
        *,
        as_of: datetime | None = None,
        data_provider: Any | None = None,
    ) -> Quote:
        provider = data_provider if data_provider is not None else self._data_provider
        if provider is None:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"No data_provider configured and no quote supplied for {symbol}.",
                level="error",
                symbol=symbol,
            )
            raise RuntimeError(f"No live market-data provider configured for {symbol}.")

        getter = getattr(provider, "get_quote", None)
        if getter is None:
            raise RuntimeError("Configured data_provider does not expose get_quote().")

        try:
            raw = getter(symbol)
            if inspect.isawaitable(raw):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    awaitable = raw

                    async def _await_quote() -> Any:
                        return await awaitable

                    raw = asyncio.run(_await_quote())
                else:
                    raise RuntimeError(
                        "Cannot synchronously await async data_provider.get_quote() inside an "
                        "active event loop; "
                        "use approve_and_execute_async() or process_symbol_from_provider_async()."
                    )
        except Exception as exc:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"Provider outage/error fetching quote for {symbol}: {exc}",
                level="error",
                symbol=symbol,
            )
            raise RuntimeError(f"Market-data provider failure for {symbol}: {exc}") from exc

        return self.validate_quote(raw, expected_symbol=symbol, as_of=as_of)

    async def _fetch_provider_quote_async(
        self,
        symbol: str,
        *,
        as_of: datetime | None = None,
        data_provider: Any | None = None,
    ) -> Quote:
        provider = data_provider if data_provider is not None else self._data_provider
        if provider is None:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"No data_provider configured and no quote supplied for {symbol}.",
                level="error",
                symbol=symbol,
            )
            raise RuntimeError(f"No live market-data provider configured for {symbol}.")

        getter = getattr(provider, "get_quote", None)
        if getter is None:
            raise RuntimeError("Configured data_provider does not expose get_quote().")
        try:
            raw = getter(symbol)
            if inspect.isawaitable(raw):
                raw = await raw
        except Exception as exc:
            self._counters["provider_failures_count"] += 1
            self._persist_account()
            self._audit_event(
                "provider_failure",
                f"Provider outage/error fetching quote for {symbol}: {exc}",
                level="error",
                symbol=symbol,
            )
            raise RuntimeError(f"Market-data provider failure for {symbol}: {exc}") from exc

        return self.validate_quote(raw, expected_symbol=symbol, as_of=as_of)

    # ------------------------------------------------------------------
    # Portfolio State Snapshot
    # ------------------------------------------------------------------

    def get_portfolio_state(self) -> PortfolioState:
        """Return a fresh core PortfolioState snapshot for Phase 9 risk checks."""
        self._roll_daily_pnl_date()
        core_positions: list[Position] = []
        positions_value = 0.0
        for pos in self._positions.values():
            if pos.status != "open" or pos.quantity == 0:
                continue
            positions_value += pos.quantity * pos.current_price
            core_positions.append(
                Position(
                    symbol=pos.symbol,
                    quantity=pos.quantity,
                    avg_entry_price=pos.avg_entry_price,
                    current_price=pos.current_price,
                    unrealized_pnl=pos.unrealized_pnl,
                    realized_pnl=pos.realized_pnl,
                    broker="paper",
                    market=pos.market,
                )
            )
        open_core_orders = [
            Order(
                symbol=o.symbol,
                side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                order_type=OrderType(o.order_type),
                quantity=o.remaining_qty,
                price=o.limit_price or o.reference_price,
                stop_price=o.stop_price,
                take_profit=o.take_profit,
                stop_loss=o.stop_loss,
            )
            for o in self._orders.values()
            if o.status in (PaperOrderStatus.OPEN, PaperOrderStatus.PARTIALLY_FILLED)
            and o.remaining_qty > 0
        ]
        total_value = self._cash + positions_value
        streak = 0
        for trade in reversed(self._closed_trades):
            if trade.net_pnl < 0:
                streak += 1
            elif trade.net_pnl > 0:
                break
        return PortfolioState(
            cash=round(self._cash, 6),
            positions=core_positions,
            total_value=round(total_value, 6),
            daily_pnl=round(self._daily_pnl, 6),
            total_pnl=round(total_value - self._initial_cash, 6),
            open_orders=open_core_orders,
            consecutive_losses=streak,
            circuit_breaker_active=self._circuit_breaker.is_triggered,
        )

    def _compute_open_position_risks(self) -> dict[str, float]:
        risks: dict[str, float] = {}
        for sym_u, pos in self._positions.items():
            if pos.status != "open" or pos.quantity == 0 or pos.stop_loss is None:
                continue
            dist = abs(pos.current_price - pos.stop_loss)
            risks[sym_u] = dist * abs(pos.quantity)
        return risks

    # ------------------------------------------------------------------
    # Cost & Fill Pricing
    # ------------------------------------------------------------------

    def _compute_fill_economics(
        self,
        *,
        side: Literal["buy", "sell"],
        order_type: Literal["market", "limit", "stop", "stop_limit"],
        qty: float,
        quote: Quote,
        limit_price: float | None = None,
        stop_price: float | None = None,
        stop_triggered: bool = False,
        gap_open_price: float | None = None,
    ) -> dict[str, float]:
        """Calculate fill price, spread cost, slippage, brokerage, exchange fees, and tax.

        Shared by both execution and pre-fill Phase 9 risk revalidation so risk checks
        always evaluate the exact simulated fill price.
        """
        cm = self._cost_model
        bid = float(quote.bid) if quote.bid is not None else 0.0
        ask = float(quote.ask) if quote.ask is not None else 0.0
        has_book = bid > 0.0 and ask >= bid > 0.0

        if gap_open_price is not None and _is_pos_finite(gap_open_price):
            ref_price = float(gap_open_price)
            spread_px = ref_price
            spread_cost = 0.0
        elif has_book:
            ref_price = 0.5 * (bid + ask)
            spread_px = ask if side == "buy" else bid
            spread_cost = abs(spread_px - ref_price) * qty
        else:
            ref_price = float(quote.last)
            half_spread = ref_price * (cm.spread_pct / 2.0)
            spread_px = (
                (ref_price + half_spread) if side == "buy" else max(1e-8, ref_price - half_spread)
            )
            spread_cost = half_spread * qty

        # For untriggered stop/stop_limit orders, project from the trigger threshold when beyond
        # market.
        base_px = spread_px
        if (
            order_type in ("stop", "stop_limit")
            and not stop_triggered
            and gap_open_price is None
            and stop_price is not None
            and _is_pos_finite(stop_price)
        ):
            stop_f = float(stop_price)
            base_px = max(spread_px, stop_f) if side == "buy" else min(spread_px, stop_f)

        if order_type in ("limit", "stop_limit") and limit_price is not None:
            # Limit orders never fill worse than their limit price and incur no extra adverse
            # slippage.
            if side == "buy":
                fill_price = min(float(limit_price), base_px)
            else:
                fill_price = max(float(limit_price), base_px)
            slippage_cost = 0.0
        else:
            slip_px = base_px * cm.slippage_pct
            if side == "buy":
                fill_price = base_px + slip_px
            else:
                fill_price = max(1e-8, base_px - slip_px)
            slippage_cost = abs(fill_price - base_px) * qty

        notional = fill_price * qty
        brokerage_fee = notional * cm.commission_pct
        exchange_fee = notional * cm.exchange_fee_pct
        tax_fee = notional * cm.tax_pct
        cash_fees = brokerage_fee + exchange_fee + tax_fee
        total_cost = cash_fees + slippage_cost + spread_cost

        return {
            "reference_price": ref_price,
            "fill_price": fill_price,
            "notional": notional,
            "spread_cost": spread_cost,
            "slippage_cost": slippage_cost,
            "brokerage_fee": brokerage_fee,
            "exchange_fee": exchange_fee,
            "tax_fee": tax_fee,
            "cash_fees": cash_fees,
            "total_cost": total_cost,
        }

    # ------------------------------------------------------------------
    # Constraint & Risk Helpers
    # ------------------------------------------------------------------

    def _build_constraints(
        self,
        *,
        market: str,
        is_fno: bool | None = None,
        lot_size: float | None = None,
        minimum_quantity: float | None = None,
        tick_size: float | None = None,
        shortable: bool | None = None,
    ) -> MarketConstraints:
        mkt = market.strip().lower()
        if mkt == "india_fno" and is_fno is False:
            raise ValueError(
                "Contradictory input: is_fno=False cannot override F&O validation for "
                "market='india_fno'."
            )
        eff_shortable = (
            bool(shortable) if shortable is not None else (mkt in self._shortable_markets)
        )
        kwargs: dict[str, Any] = {
            "market": mkt,
            "shortable": eff_shortable,
            "is_fno": True if mkt == "india_fno" else bool(is_fno or False),
        }
        if lot_size is not None:
            kwargs["lot_size"] = float(lot_size)
        if minimum_quantity is not None:
            kwargs["minimum_quantity"] = float(minimum_quantity)
        if tick_size is not None:
            kwargs["tick_size"] = float(tick_size)
        return MarketConstraints(**kwargs)

    def _validate_plan_order_consistency(
        self,
        plan: ValidatedTradePlan,
        *,
        symbol: str,
        market: str,
        side: Literal["buy", "sell"],
        timeframe: str,
        stop_loss: float | None,
        take_profit: float | None,
        targets: list[PaperTargetLeg] | None = None,
    ) -> tuple[float, float | None, list[PaperTargetLeg]]:
        """Enforce strict consistency between a validated plan and order parameters.

        Requires the validated plan to carry a finite positive structural stop-loss
        and never substitutes a caller-supplied stop-loss. Returns authoritative
        ``(stop_loss, take_profit, targets)`` derived directly from the validated plan.
        Raises ``ValueError`` on any missing, invalid, or mismatched value.
        """
        if plan.symbol.strip().upper() != symbol.strip().upper():
            raise ValueError(
                f"Trade plan symbol ({plan.symbol}) does not match order symbol ({symbol})."
            )
        if plan.market.strip().lower() != market.strip().lower():
            raise ValueError(
                f"Trade plan market ({plan.market}) does not match order market ({market})."
            )
        expected_side = "buy" if plan.direction == "LONG" else "sell"
        if side != expected_side:
            raise ValueError(
                f"Order side ({side}) contradicts trade plan direction ({plan.direction})."
            )
        if plan.timeframe.strip().lower() != timeframe.strip().lower():
            raise ValueError(
                f"Trade plan timeframe ({plan.timeframe}) does not match order timeframe "
                f"({timeframe})."
            )

        if plan.stop_loss is None:
            raise ValueError(
                f"Validated trade plan {plan.plan_id!r} is missing a structural stop-loss; "
                "cannot substitute a caller-supplied stop_loss."
            )
        raw_plan_sl = plan.stop_loss.stop_loss_price
        if not _is_pos_finite(raw_plan_sl):
            raise ValueError(
                f"Validated trade plan {plan.plan_id!r} has an invalid structural stop_loss "
                f"({raw_plan_sl!r})."
            )
        plan_sl = float(raw_plan_sl)
        if stop_loss is not None and (
            not _is_pos_finite(stop_loss)
            or not math.isclose(float(stop_loss), plan_sl, rel_tol=1e-9, abs_tol=1e-6)
        ):
            raise ValueError(
                f"Order stop_loss ({stop_loss}) does not match validated trade plan "
                f"stop_loss ({plan_sl})."
            )

        plan_target_legs = [
            PaperTargetLeg(
                label=t.label,
                price=float(t.price),
                exit_pct=float(t.partial_exit_pct),
            )
            for t in (plan.targets or [])
            if _is_pos_finite(t.price) and 0.0 < float(t.partial_exit_pct) <= 1.0
        ]
        if targets:
            if len(targets) != len(plan_target_legs):
                raise ValueError(
                    f"Order targets count ({len(targets)}) does not match validated trade plan "
                    f"targets count ({len(plan_target_legs)})."
                )
            for supplied, expected in zip(targets, plan_target_legs, strict=True):
                if (
                    supplied.label != expected.label
                    or not math.isclose(
                        float(supplied.price), expected.price, rel_tol=1e-9, abs_tol=1e-6
                    )
                    or not math.isclose(
                        float(supplied.exit_pct),
                        expected.exit_pct,
                        rel_tol=1e-9,
                        abs_tol=1e-6,
                    )
                ):
                    raise ValueError(
                        f"Order target leg ({supplied.label}@{supplied.price}) does not match "
                        f"validated trade plan target ({expected.label}@{expected.price})."
                    )

        plan_tp: float | None = (
            float(plan_target_legs[0].price)
            if plan_target_legs
            else (
                float(plan.targets[0].price)
                if plan.targets and _is_pos_finite(plan.targets[0].price)
                else None
            )
        )
        if take_profit is not None:
            if plan_tp is None:
                raise ValueError(
                    "Order take_profit was supplied, but validated trade plan defines no profit "
                    "targets."
                )
            if not math.isclose(float(take_profit), plan_tp, rel_tol=1e-9, abs_tol=1e-6):
                raise ValueError(
                    f"Order take_profit ({take_profit}) does not match validated trade plan "
                    f"primary target ({plan_tp})."
                )

        return plan_sl, plan_tp, plan_target_legs

    def _evaluate_risk_for_order(
        self,
        *,
        symbol: str,
        market: str,
        side: Literal["buy", "sell"],
        entry_price: float | None,
        stop_loss: float | None,
        take_profit: float | None,
        targets: list[PaperTargetLeg] | None = None,
        plan_id: str | None,
        constraints: MarketConstraints,
        timeframe: str = "1d",
        risk_per_trade_pct: float | None = None,
    ) -> tuple[PortfolioRiskDecision, ValidatedTradePlan | None]:
        portfolio = self.get_portfolio_state()
        open_risks = self._compute_open_position_risks()
        recent_pnls = [t.net_pnl for t in self._closed_trades[-20:]]

        if plan_id is not None:
            if self._validation_store is None:
                raise ValueError(
                    f"Cannot verify plan_id={plan_id!r}: no SetupValidationStore configured."
                )
            plan = self._validation_store.load(plan_id)
            if plan is None:
                raise ValueError(f"Validated trade plan {plan_id!r} not found.")
            plan_sl, plan_tp, _ = self._validate_plan_order_consistency(
                plan,
                symbol=symbol,
                market=market,
                side=side,
                timeframe=timeframe,
                stop_loss=stop_loss,
                take_profit=take_profit,
                targets=targets,
            )
            if (
                plan_sl is not None
                and plan.stop_loss is not None
                and entry_price is not None
                and _is_pos_finite(entry_price)
            ):
                projected_entry = float(entry_price)
                stop_px = plan_sl
                if (plan.direction == "LONG" and stop_px >= projected_entry) or (
                    plan.direction == "SHORT" and stop_px <= projected_entry
                ):
                    return (
                        self._risk_manager.evaluate_order_proposal(
                            symbol=plan.symbol.strip().upper(),
                            market=plan.market.strip().lower(),
                            direction=plan.direction,
                            entry_price=projected_entry,
                            stop_loss_price=stop_px,
                            take_profit_price=plan_tp,
                            portfolio=portfolio,
                            timeframe=plan.timeframe,
                            plan_id=plan.plan_id,
                            constraints=constraints,
                            open_position_risks=open_risks,
                            recent_trade_pnls=recent_pnls,
                            risk_per_trade_pct=risk_per_trade_pct,
                        ),
                        plan,
                    )
                proj_dist = abs(projected_entry - stop_px)
                updated_stop = plan.stop_loss.model_copy(
                    update={
                        "distance": proj_dist,
                        "risk_pct": proj_dist / projected_entry,
                    }
                )
                plan = plan.model_copy(
                    update={
                        "entry_price": projected_entry,
                        "stop_loss": updated_stop,
                    }
                )
            decision = self._risk_manager.evaluate(
                plan,
                portfolio,
                constraints=constraints,
                open_position_risks=open_risks,
                recent_trade_pnls=recent_pnls,
                risk_per_trade_pct=risk_per_trade_pct,
            )
            return decision, plan

        direction: Literal["LONG", "SHORT"] = "LONG" if side == "buy" else "SHORT"
        decision = self._risk_manager.evaluate_order_proposal(
            symbol=symbol,
            market=market,
            direction=direction,
            entry_price=entry_price,
            stop_loss_price=stop_loss,
            take_profit_price=take_profit,
            portfolio=portfolio,
            timeframe=timeframe,
            constraints=constraints,
            open_position_risks=open_risks,
            recent_trade_pnls=recent_pnls,
            risk_per_trade_pct=risk_per_trade_pct,
        )
        return decision, None

    # ------------------------------------------------------------------
    # Order Submission (ALWAYS enters PENDING_APPROVAL)
    # ------------------------------------------------------------------

    def submit_order_for_approval(
        self,
        *,
        symbol: str,
        side: Literal["buy", "sell"],
        quantity: float | None = None,
        order_type: Literal["market", "limit", "stop", "stop_limit"] = "market",
        market: str = "us_equity",
        reference_price: float | None = None,
        limit_price: float | None = None,
        stop_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        trailing_stop_distance: float | None = None,
        targets: list[PaperTargetLeg] | None = None,
        plan_id: str | None = None,
        is_fno: bool | None = None,
        lot_size: float | None = None,
        minimum_quantity: float | None = None,
        tick_size: float | None = None,
        shortable: bool | None = None,
        risk_per_trade_pct: float | None = None,
        timeframe: str = "1d",
        client_order_id: str | None = None,
        expires_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PaperOrderRecord:
        """Create a pending manual-approval paper order validated by Phase 9 risk controls.

        Never auto-executes. Returns a persisted PaperOrderRecord (PENDING_APPROVAL or REJECTED).
        """
        sym = (symbol or "").strip().upper()
        if not sym:
            raise ValueError("symbol must be non-empty")
        if side not in ("buy", "sell"):
            raise ValueError(f"Unsupported side: {side!r}")
        if order_type not in ("market", "limit", "stop", "stop_limit"):
            raise ValueError(f"Unsupported order_type: {order_type!r}")

        # Idempotency check on client_order_id
        if client_order_id:
            idem_key = f"submit:{client_order_id}"
            existing_id = self._store.lookup_idempotency_key(idem_key) if self._store else None
            if existing_id and existing_id in self._orders:
                return self._orders[existing_id]
            for existing in self._orders.values():
                if existing.client_order_id == client_order_id:
                    return existing

        if quantity is not None and not _is_pos_finite(quantity):
            raise ValueError(f"quantity must be finite and > 0 (got {quantity!r})")
        if order_type in ("limit", "stop_limit") and not _is_pos_finite(limit_price):
            raise ValueError(f"{order_type} order requires a finite positive limit_price")
        if order_type in ("stop", "stop_limit") and not _is_pos_finite(stop_price):
            raise ValueError(f"{order_type} order requires a finite positive stop_price")
        if trailing_stop_distance is not None and not _is_pos_finite(trailing_stop_distance):
            raise ValueError("trailing_stop_distance must be finite and > 0")

        now = datetime.now(UTC)
        mkt = market.strip().lower()
        constraints = self._build_constraints(
            market=mkt,
            is_fno=is_fno,
            lot_size=lot_size,
            minimum_quantity=minimum_quantity,
            tick_size=tick_size,
            shortable=shortable,
        )

        # Determine entry reference for risk evaluation without fabricating prices
        eval_entry = reference_price
        if eval_entry is None and order_type == "limit":
            eval_entry = limit_price
        elif eval_entry is None and order_type in ("stop", "stop_limit"):
            eval_entry = stop_price if order_type == "stop" else limit_price

        decision, plan = self._evaluate_risk_for_order(
            symbol=sym,
            market=mkt,
            side=side,
            entry_price=eval_entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            targets=targets,
            plan_id=plan_id,
            constraints=constraints,
            timeframe=timeframe,
            risk_per_trade_pct=risk_per_trade_pct,
        )

        order_id = f"po_{uuid.uuid4().hex[:14]}"
        self._counters["orders_submitted"] += 1

        eff_sl: float | None
        if plan is not None:
            plan_sl, plan_tp, eff_targets = self._validate_plan_order_consistency(
                plan,
                symbol=sym,
                market=mkt,
                side=side,
                timeframe=timeframe,
                stop_loss=stop_loss,
                take_profit=take_profit,
                targets=targets,
            )
            eff_sl = plan_sl if plan_sl is not None else decision.stop_loss_price
            eff_tp = plan_tp
        else:
            eff_targets = list(targets or [])
            eff_sl = stop_loss if stop_loss is not None else (
                decision.stop_loss_price if decision.stop_loss_price is not None else None
            )
            eff_tp = take_profit if take_profit is not None else (
                eff_targets[0].price if eff_targets else None
            )
        eff_lot = (
            float(decision.constraints.lot_size)
            if decision.constraints
            else float(constraints.lot_size)
        )
        eff_fno = (
            bool(decision.constraints.is_fno)
            if decision.constraints
            else bool(constraints.is_fno)
        )
        eff_ref = eval_entry if eval_entry is not None else decision.entry_price

        order_meta = dict(metadata or {})
        order_meta["timeframe"] = timeframe
        order_meta["risk_verdict"] = decision.verdict.value
        if risk_per_trade_pct is not None:
            order_meta["risk_per_trade_pct"] = float(risk_per_trade_pct)
        if shortable is not None:
            order_meta["shortable"] = bool(shortable)
        if tick_size is not None:
            order_meta["tick_size"] = float(tick_size)
        if minimum_quantity is not None:
            order_meta["minimum_quantity"] = float(minimum_quantity)
        if lot_size is not None:
            order_meta["explicit_lot_size"] = float(lot_size)

        if decision.verdict in (RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW):
            reason = (
                "; ".join(decision.rejection_reasons)
                if decision.rejection_reasons
                else decision.summary
            )
            order = PaperOrderRecord(
                order_id=order_id,
                client_order_id=client_order_id,
                plan_id=plan_id,
                risk_decision_id=decision.decision_id,
                symbol=sym,
                market=mkt,
                side=side,
                order_type=order_type,
                requested_qty=float(quantity or 0.0),
                remaining_qty=0.0,
                reference_price=eff_ref,
                limit_price=limit_price,
                stop_price=stop_price,
                stop_loss=eff_sl,
                take_profit=eff_tp,
                trailing_stop_distance=trailing_stop_distance,
                targets=eff_targets,
                is_fno=eff_fno,
                lot_size=eff_lot,
                status=PaperOrderStatus.REJECTED,
                rejection_reason=reason,
                created_at=now,
                updated_at=now,
                expires_at=_to_utc(expires_at) if expires_at else None,
                metadata=order_meta,
            )
            self._counters["orders_rejected"] += 1
            self._orders[order_id] = order
            if self._store:
                self._store.save_order(order)
                if client_order_id:
                    self._store.register_idempotency_key(f"submit:{client_order_id}", order_id)
            self._persist_account()
            self._audit_event(
                "order_rejected",
                f"Risk rejected {side.upper()} {sym}: {reason}",
                level="warn",
                symbol=sym,
                order_id=order_id,
            )
            return order

        # Determine approved quantity honoring lot_size and minimum_quantity
        req_qty = float(quantity) if quantity is not None else float(decision.approved_quantity)
        if req_qty > decision.approved_quantity + 1e-8:
            reason = (
                f"Requested quantity ({req_qty}) exceeds deterministic risk-approved "
                f"quantity ({decision.approved_quantity})."
            )
            order = PaperOrderRecord(
                order_id=order_id,
                client_order_id=client_order_id,
                plan_id=plan_id,
                risk_decision_id=decision.decision_id,
                symbol=sym,
                market=mkt,
                side=side,
                order_type=order_type,
                requested_qty=req_qty,
                remaining_qty=0.0,
                reference_price=eff_ref,
                limit_price=limit_price,
                stop_price=stop_price,
                stop_loss=eff_sl,
                take_profit=eff_tp,
                trailing_stop_distance=trailing_stop_distance,
                targets=eff_targets,
                is_fno=eff_fno,
                lot_size=eff_lot,
                status=PaperOrderStatus.REJECTED,
                rejection_reason=reason,
                created_at=now,
                updated_at=now,
                expires_at=_to_utc(expires_at) if expires_at else None,
                metadata=order_meta,
            )
            self._counters["orders_rejected"] += 1
            self._orders[order_id] = order
            if self._store:
                self._store.save_order(order)
                if client_order_id:
                    self._store.register_idempotency_key(f"submit:{client_order_id}", order_id)
            self._persist_account()
            self._audit_event(
                "order_rejected",
                f"Order quantity exceeded risk cap for {sym}: {reason}",
                level="warn",
                symbol=sym,
                order_id=order_id,
            )
            return order

        if eff_lot > 1.0 and not math.isclose(req_qty % eff_lot, 0.0, abs_tol=1e-6):
            reason = f"Quantity ({req_qty}) is not a multiple of lot_size ({eff_lot}) for {sym}."
            order = PaperOrderRecord(
                order_id=order_id,
                client_order_id=client_order_id,
                plan_id=plan_id,
                risk_decision_id=decision.decision_id,
                symbol=sym,
                market=mkt,
                side=side,
                order_type=order_type,
                requested_qty=req_qty,
                remaining_qty=0.0,
                reference_price=eff_ref,
                limit_price=limit_price,
                stop_price=stop_price,
                stop_loss=eff_sl,
                take_profit=eff_tp,
                trailing_stop_distance=trailing_stop_distance,
                targets=eff_targets,
                is_fno=eff_fno,
                lot_size=eff_lot,
                status=PaperOrderStatus.REJECTED,
                rejection_reason=reason,
                created_at=now,
                updated_at=now,
                expires_at=_to_utc(expires_at) if expires_at else None,
                metadata=order_meta,
            )
            self._counters["orders_rejected"] += 1
            self._orders[order_id] = order
            if self._store:
                self._store.save_order(order)
            self._persist_account()
            self._audit_event(
                "order_rejected",
                reason,
                level="warn",
                symbol=sym,
                order_id=order_id,
            )
            return order

        order = PaperOrderRecord(
            order_id=order_id,
            client_order_id=client_order_id,
            plan_id=plan_id,
            risk_decision_id=decision.decision_id,
            symbol=sym,
            market=mkt,
            side=side,
            order_type=order_type,
            requested_qty=round(req_qty, 8),
            remaining_qty=round(req_qty, 8),
            reference_price=eff_ref,
            limit_price=limit_price,
            stop_price=stop_price,
            stop_loss=eff_sl,
            take_profit=eff_tp,
            trailing_stop_distance=trailing_stop_distance,
            targets=eff_targets,
            is_fno=eff_fno,
            lot_size=eff_lot,
            status=PaperOrderStatus.PENDING_APPROVAL,
            created_at=now,
            updated_at=now,
            expires_at=_to_utc(expires_at) if expires_at else None,
            metadata=order_meta,
        )
        self._orders[order_id] = order
        if self._store:
            self._store.save_order(order)
            if client_order_id:
                self._store.register_idempotency_key(f"submit:{client_order_id}", order_id)
        self._persist_account()
        self._audit_event(
            "order_submitted",
            (
                f"Submitted {order_type.upper()} {side.upper()} {req_qty} {sym} "
                f"for mandatory manual approval (risk_verdict={decision.verdict.value})."
            ),
            symbol=sym,
            order_id=order_id,
            metadata={"plan_id": plan_id, "risk_decision_id": decision.decision_id},
        )
        return order

    # ------------------------------------------------------------------
    # Manual Approval & Revalidation Gate
    # ------------------------------------------------------------------

    def _project_execution_price(
        self,
        order: PaperOrderRecord,
        quote: Quote,
        *,
        gap_open_price: float | None = None,
    ) -> float:
        """Return the exact simulated fill price used by _compute_fill_economics."""
        econ = self._compute_fill_economics(
            side=order.side,
            order_type=order.order_type,
            qty=max(float(order.remaining_qty), 1.0),
            quote=quote,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            stop_triggered=bool(order.metadata.get("stop_triggered", False)),
            gap_open_price=gap_open_price,
        )
        return float(econ["fill_price"])

    def _revalidate_order_risk_or_block(
        self,
        order: PaperOrderRecord,
        quote: Quote,
        *,
        entry_price: float | None = None,
        gap_open_price: float | None = None,
        now: datetime,
        context_label: str,
    ) -> PortfolioRiskDecision:
        """Revalidate an order against a fresh portfolio snapshot and Phase 9 risk controls.

        Uses the exact projected simulated execution price (bid/ask spread, adverse slippage,
        limit protection, and stop trigger/gap-through behavior). Updates the order and raises
        RuntimeError if REJECTED, NEEDS_REVIEW, or if safe remaining quantity decreased.
        """
        constraints = self._build_constraints(
            market=order.market,
            is_fno=order.is_fno,
            lot_size=order.metadata.get("explicit_lot_size"),
            minimum_quantity=order.metadata.get("minimum_quantity"),
            tick_size=order.metadata.get("tick_size"),
            shortable=order.metadata.get("shortable"),
        )
        if entry_price is not None and _is_pos_finite(entry_price):
            eff_entry = float(entry_price)
        else:
            eff_entry = self._project_execution_price(
                order,
                quote,
                gap_open_price=gap_open_price,
            )
        decision, _ = self._evaluate_risk_for_order(
            symbol=order.symbol,
            market=order.market,
            side=order.side,
            entry_price=eff_entry,
            stop_loss=order.stop_loss,
            take_profit=order.take_profit,
            targets=order.targets,
            plan_id=order.plan_id,
            constraints=constraints,
            timeframe=str(order.metadata.get("timeframe", "1d")),
            risk_per_trade_pct=order.metadata.get("risk_per_trade_pct"),
        )

        if decision.verdict in (RiskVerdict.REJECTED, RiskVerdict.NEEDS_REVIEW):
            reason = (
                "; ".join(decision.rejection_reasons)
                if decision.rejection_reasons
                else decision.summary
            )
            order.status = PaperOrderStatus.REJECTED
            order.rejection_reason = f"{context_label} revalidation rejected: {reason}"
            order.risk_decision_id = decision.decision_id
            order.remaining_qty = 0.0
            order.reapproval_required = False
            order.updated_at = now
            self._counters["orders_rejected"] += 1
            self._save_order(order)
            self._persist_account()
            self._audit_event(
                "risk_revalidation_rejected",
                order.rejection_reason,
                level="warn",
                symbol=order.symbol,
                order_id=order.order_id,
                metadata={"context": context_label, "risk_decision_id": decision.decision_id},
            )
            raise RuntimeError(order.rejection_reason)

        # Never silently fill a changed quantity!
        if decision.approved_quantity < order.remaining_qty - 1e-8:
            old_qty = order.remaining_qty
            order.requested_qty = round(order.filled_qty + decision.approved_quantity, 8)
            order.remaining_qty = round(decision.approved_quantity, 8)
            order.risk_decision_id = decision.decision_id
            order.reapproval_required = True
            order.status = PaperOrderStatus.PENDING_APPROVAL
            order.updated_at = now
            order.metadata["previous_requested_qty"] = old_qty
            self._save_order(order)
            self._persist_account()
            self._audit_event(
                "reapproval_required",
                (
                    f"{context_label}: risk-approved quantity decreased from {old_qty} to "
                    f"{decision.approved_quantity} for {order.symbol}; explicit re-approval "
                    "required."
                ),
                level="warn",
                symbol=order.symbol,
                order_id=order.order_id,
                metadata={"context": context_label, "risk_decision_id": decision.decision_id},
            )
            raise RuntimeError(
                f"Safe quantity decreased from {old_qty} to {decision.approved_quantity}; "
                "explicit re-approval of the updated quantity is required."
            )

        order.risk_decision_id = decision.decision_id
        return decision

    def approve_and_execute(
        self,
        order_id: str,
        *,
        quote: Quote | None = None,
        data_provider: Any | None = None,
        max_fill_qty: float | None = None,
        idempotency_key: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[PaperOrderRecord, PaperExecutionRecord | None]:
        """Manually approve a pending order, revalidate Phase 9 risk, and fill if marketable."""
        with self._exec_lock:
            now = _to_utc(as_of or datetime.now(UTC))
            order = self._orders.get(order_id)
            if order is None:
                raise ValueError(f"Paper order {order_id!r} not found.")

            if idempotency_key:
                already = idempotency_key in self._idempotency_keys or (
                    self._store is not None
                    and self._store.lookup_idempotency_key(idempotency_key) is not None
                )
                if already:
                    self._audit_event(
                        "duplicate_ignored",
                        "Duplicate approval/execution request ignored for "
                        f"idempotency_key={idempotency_key}.",
                        level="warn",
                        symbol=order.symbol,
                        order_id=order_id,
                    )
                    return order, None

            if order.status in _TERMINAL_ORDER_STATUSES:
                raise ValueError(
                    f"Cannot approve order {order_id}: already in terminal status "
                    f"'{order.status.value}'."
                )
            if order.status != PaperOrderStatus.PENDING_APPROVAL:
                raise ValueError(
                    f"Order {order_id} is already approved/active (status='{order.status.value}')."
                )

            if order.expires_at is not None and now >= _to_utc(order.expires_at):
                order.status = PaperOrderStatus.EXPIRED
                order.updated_at = now
                order.rejection_reason = "Order expired before manual approval."
                self._counters["orders_expired"] += 1
                self._save_order(order)
                self._persist_account()
                self._audit_event(
                    "order_expired",
                    f"Order {order_id} expired before approval.",
                    level="warn",
                    symbol=order.symbol,
                    order_id=order_id,
                )
                raise ValueError(order.rejection_reason)

            # Obtain & validate fresh market quote (fail closed on outage/stale/inverted!)
            val_quote = (
                self.validate_quote(quote, expected_symbol=order.symbol, as_of=now)
                if quote is not None
                else self._fetch_provider_quote(
                    order.symbol, as_of=now, data_provider=data_provider
                )
            )

            # Revalidate Phase 9 deterministic risk against fresh portfolio snapshot
            decision = self._revalidate_order_risk_or_block(
                order,
                val_quote,
                now=now,
                context_label="Final-approval",
            )

            # Approved!
            order.approval_id = f"apr_{uuid.uuid4().hex[:12]}"
            order.risk_decision_id = decision.decision_id
            order.reapproval_required = False
            order.provider_source = val_quote.source
            order.quote_timestamp = _to_utc(val_quote.timestamp).isoformat()
            order.updated_at = now
            order.status = (
                PaperOrderStatus.OPEN
                if order.filled_qty <= 0
                else PaperOrderStatus.PARTIALLY_FILLED
            )
            self._counters["orders_approved"] += 1
            self._save_order(order)
            self._audit_event(
                "order_approved",
                f"Manually approved {order.side.upper()} {order.remaining_qty} {order.symbol} "
                f"(approval_id={order.approval_id}).",
                symbol=order.symbol,
                order_id=order_id,
            )

            execution: PaperExecutionRecord | None = None
            if self._is_order_marketable(order, val_quote):
                execution = self._execute_order_fill(
                    order,
                    val_quote,
                    max_fill_qty=max_fill_qty,
                    as_of=now,
                    idempotency_key=idempotency_key,
                    revalidate_risk=False,
                )
            else:
                if idempotency_key:
                    self._idempotency_keys.add(idempotency_key)
                    if self._store:
                        self._store.register_idempotency_key(idempotency_key, order_id)
                self._persist_account()

            return order, execution

    async def approve_and_execute_async(
        self,
        order_id: str,
        *,
        quote: Quote | None = None,
        data_provider: Any | None = None,
        max_fill_qty: float | None = None,
        idempotency_key: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[PaperOrderRecord, PaperExecutionRecord | None]:
        """Async wrapper that safely awaits trusted data_provider.get_quote()."""
        now = _to_utc(as_of or datetime.now(UTC))
        order = self._orders.get(order_id)
        if order is None:
            raise ValueError(f"Paper order {order_id!r} not found.")
        val_quote = (
            self.validate_quote(quote, expected_symbol=order.symbol, as_of=now)
            if quote is not None
            else await self._fetch_provider_quote_async(
                order.symbol, as_of=now, data_provider=data_provider
            )
        )
        return self.approve_and_execute(
            order_id,
            quote=val_quote,
            max_fill_qty=max_fill_qty,
            idempotency_key=idempotency_key,
            as_of=now,
        )

    async def process_symbol_from_provider_async(
        self,
        symbol: str,
        *,
        data_provider: Any | None = None,
        max_fill_qty: float | None = None,
        as_of: datetime | None = None,
    ) -> tuple[Quote, list[PaperExecutionRecord]]:
        """Fetch a fresh quote from a trusted provider and process resting orders/exits."""
        now = _to_utc(as_of or datetime.now(UTC))
        sym_u = symbol.strip().upper()
        if not sym_u:
            raise ValueError("symbol must be non-empty.")
        val_quote = await self._fetch_provider_quote_async(
            sym_u, as_of=now, data_provider=data_provider
        )
        executions = self.process_quote(
            sym_u,
            val_quote,
            max_fill_qty=max_fill_qty,
            as_of=now,
        )
        return val_quote, executions

    def _is_order_marketable(
        self,
        order: PaperOrderRecord,
        quote: Quote,
        *,
        bar: OHLCV | None = None,
    ) -> bool:
        bid = float(quote.bid) if quote.bid is not None and quote.bid > 0 else float(quote.last)
        ask = float(quote.ask) if quote.ask is not None and quote.ask > 0 else float(quote.last)
        low = float(bar.low) if bar is not None else float(quote.last)
        high = float(bar.high) if bar is not None else float(quote.last)

        if order.order_type == "market":
            return True

        if order.order_type == "limit":
            assert order.limit_price is not None
            if order.side == "buy":
                return (ask <= order.limit_price) or (bar is not None and low <= order.limit_price)
            return (bid >= order.limit_price) or (bar is not None and high >= order.limit_price)

        if order.order_type == "stop":
            assert order.stop_price is not None
            if order.side == "buy":
                return (quote.last >= order.stop_price) or (
                    bar is not None and high >= order.stop_price
                )
            return (quote.last <= order.stop_price) or (bar is not None and low <= order.stop_price)

        # stop_limit
        assert order.stop_price is not None and order.limit_price is not None
        triggered = bool(order.metadata.get("stop_triggered", False))
        if not triggered:
            if order.side == "buy":
                triggered = (quote.last >= order.stop_price) or (
                    bar is not None and high >= order.stop_price
                )
            else:
                triggered = (quote.last <= order.stop_price) or (
                    bar is not None and low <= order.stop_price
                )
            if triggered:
                order.metadata["stop_triggered"] = True
                self._save_order(order)
        if not triggered:
            return False
        if order.side == "buy":
            return (ask <= order.limit_price) or (bar is not None and low <= order.limit_price)
        return (bid >= order.limit_price) or (bar is not None and high >= order.limit_price)

    # ------------------------------------------------------------------
    # Execution Engine (Partial fills, Cash, Short Margin, Accounting)
    # ------------------------------------------------------------------

    def _determine_fill_qty(
        self,
        order: PaperOrderRecord,
        quote: Quote,
        *,
        max_fill_qty: float | None = None,
    ) -> float:
        qty = float(order.remaining_qty)
        if max_fill_qty is not None:
            if not _is_pos_finite(max_fill_qty):
                raise ValueError(f"max_fill_qty must be finite and > 0 (got {max_fill_qty!r})")
            qty = min(qty, float(max_fill_qty))
        part = self._cost_model.max_volume_participation_pct
        if (
            part is not None
            and quote.volume is not None
            and math.isfinite(quote.volume)
            and quote.volume > 0
        ):
            cap = float(quote.volume) * part
            if order.lot_size > 1.0:
                cap = math.floor(cap / order.lot_size) * order.lot_size
            qty = min(qty, cap)
        if order.lot_size > 1.0 and qty < order.remaining_qty:
            qty = math.floor(qty / order.lot_size) * order.lot_size
        return round(qty, 8)

    def _execute_order_fill(
        self,
        order: PaperOrderRecord,
        quote: Quote,
        *,
        max_fill_qty: float | None = None,
        gap_open_price: float | None = None,
        as_of: datetime | None = None,
        idempotency_key: str | None = None,
        revalidate_risk: bool = True,
        context_label: str = "Pre-fill",
        simulation_note: str = "Simulated paper fill (no real broker order).",
    ) -> PaperExecutionRecord | None:
        with self._exec_lock:
            now = _to_utc(as_of or datetime.now(UTC))
            if (
                order.status in _TERMINAL_ORDER_STATUSES
                or order.status == PaperOrderStatus.PENDING_APPROVAL
            ):
                raise RuntimeError(
                    f"Order {order.order_id} is not eligible for execution "
                    f"(status='{order.status.value}')."
                )

            if revalidate_risk:
                self._revalidate_order_risk_or_block(
                    order,
                    quote,
                    gap_open_price=gap_open_price,
                    now=now,
                    context_label=context_label,
                )

            fill_qty = self._determine_fill_qty(order, quote, max_fill_qty=max_fill_qty)
            if fill_qty <= 0.0:
                self._audit_event(
                    "fill_skipped",
                    f"Available liquidity yielded 0 fill qty for {order.symbol}; order remains "
                    "open.",
                    level="warn",
                    symbol=order.symbol,
                    order_id=order.order_id,
                )
                return None

            return self._execute_order_fill_locked(
                order,
                quote,
                fill_qty=fill_qty,
                gap_open_price=gap_open_price,
                now=now,
                idempotency_key=idempotency_key,
                simulation_note=simulation_note,
            )

    def _execute_order_fill_locked(
        self,
        order: PaperOrderRecord,
        quote: Quote,
        *,
        fill_qty: float,
        gap_open_price: float | None = None,
        now: datetime,
        idempotency_key: str | None = None,
        simulation_note: str = "Simulated paper fill (no real broker order).",
    ) -> PaperExecutionRecord:

        sym_u = order.symbol.strip().upper()
        old_pos = self._positions.get(sym_u)
        old_qty = old_pos.quantity if old_pos else 0.0

        # Short-selling guard
        if order.side == "sell" and fill_qty > max(old_qty, 0.0):
            if order.market.lower() not in self._shortable_markets:
                reason = (
                    f"Short selling is disabled for market '{order.market}'; "
                    f"cannot sell {fill_qty} {sym_u} with long qty {max(old_qty, 0.0)}."
                )
                order.status = PaperOrderStatus.REJECTED
                order.rejection_reason = reason
                order.remaining_qty = 0.0
                order.updated_at = now
                self._counters["orders_rejected"] += 1
                self._counters["execution_errors_count"] += 1
                self._save_order(order)
                self._persist_account()
                self._audit_event((
                    "execution_error"
                ), reason, level="error", symbol=sym_u, order_id=order.order_id)
                raise RuntimeError(reason)

        econ = self._compute_fill_economics(
            side=order.side,
            order_type=order.order_type,
            qty=fill_qty,
            quote=quote,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            stop_triggered=bool(order.metadata.get("stop_triggered", False)),
            gap_open_price=gap_open_price,
        )
        fill_price = econ["fill_price"]
        notional = econ["notional"]
        cash_fees = econ["cash_fees"]

        # Cash validation for BUY
        if order.side == "buy" and (notional + cash_fees) > self._cash + 1e-8:
            reason = (
                f"Insufficient cash: need {notional + cash_fees:.2f}, have {self._cash:.2f}."
            )
            order.status = PaperOrderStatus.REJECTED
            order.rejection_reason = reason
            order.remaining_qty = 0.0
            order.updated_at = now
            self._counters["orders_rejected"] += 1
            self._counters["execution_errors_count"] += 1
            self._save_order(order)
            self._persist_account()
            self._audit_event((
                "execution_error"
            ), reason, level="error", symbol=sym_u, order_id=order.order_id)
            raise RuntimeError(reason)

        # Short margin validation
        projected_qty = old_qty + (fill_qty if order.side == "buy" else -fill_qty)
        if projected_qty < 0:
            existing_margin = sum(
                abs(p.quantity) * p.current_price * self._cost_model.short_margin_pct
                for p in self._positions.values()
                if p.quantity < 0
            )
            required_margin = 0.0
            for psym, pos in self._positions.items():
                if psym == sym_u:
                    continue
                if pos.quantity < 0:
                    required_margin += (
                        abs(pos.quantity) * pos.current_price * self._cost_model.short_margin_pct
                    )
            required_margin += abs(projected_qty) * fill_price * self._cost_model.short_margin_pct
            if required_margin > existing_margin and required_margin > self._cash + 1e-8:
                reason = (
                    f"Insufficient cash for short margin: need {required_margin:.2f}, "
                    f"have {self._cash:.2f}."
                )
                order.status = PaperOrderStatus.REJECTED
                order.rejection_reason = reason
                order.remaining_qty = 0.0
                order.updated_at = now
                self._counters["orders_rejected"] += 1
                self._counters["execution_errors_count"] += 1
                self._save_order(order)
                self._persist_account()
                self._audit_event((
                    "execution_error"
                ), reason, level="error", symbol=sym_u, order_id=order.order_id)
                raise RuntimeError(reason)

        # Apply cash, fees, and position transition
        if order.side == "buy":
            self._cash -= notional + cash_fees
        else:
            self._cash += notional - cash_fees

        self._total_fees_paid += cash_fees
        self._total_brokerage_fees += econ["brokerage_fee"]
        self._total_exchange_fees += econ["exchange_fee"]
        self._total_taxes += econ["tax_fee"]
        self._total_slippage_cost += econ["slippage_cost"]
        self._total_spread_cost += econ["spread_cost"]

        exec_id = f"ex_{uuid.uuid4().hex[:14]}"
        realized_gross, realized_net = self._apply_position_fill(
            symbol=sym_u,
            market=order.market,
            side=order.side,
            qty=fill_qty,
            fill_price=fill_price,
            cash_fees=cash_fees,
            total_cost=econ["total_cost"],
            order=order,
            execution_id=exec_id,
            provider_source=quote.source,
            quote_timestamp=_to_utc(quote.timestamp).isoformat(),
            exit_reason=None,
            now=now,
        )

        self._realized_pnl_gross += realized_gross
        self._realized_pnl_net += realized_net
        self._roll_daily_pnl_date(now)
        self._daily_pnl += realized_gross - cash_fees

        prev_filled = order.filled_qty
        new_filled = round(prev_filled + fill_qty, 8)
        new_remaining = round(max(0.0, order.requested_qty - new_filled), 8)
        if order.avg_fill_price is None or prev_filled == 0.0:
            order.avg_fill_price = fill_price
        else:
            order.avg_fill_price = (
                order.avg_fill_price * prev_filled + fill_price * fill_qty
            ) / new_filled
        order.filled_qty = new_filled
        order.remaining_qty = new_remaining
        order.total_fees += cash_fees
        order.total_slippage += econ["slippage_cost"]
        order.total_spread_cost += econ["spread_cost"]
        order.provider_source = quote.source
        order.quote_timestamp = _to_utc(quote.timestamp).isoformat()
        order.updated_at = now
        is_partial = new_remaining > 1e-8
        order.status = PaperOrderStatus.PARTIALLY_FILLED if is_partial else PaperOrderStatus.FILLED

        execution = PaperExecutionRecord(
            execution_id=exec_id,
            order_id=order.order_id,
            symbol=sym_u,
            market=order.market,
            side=order.side,
            filled_qty=fill_qty,
            remaining_qty_after=new_remaining,
            fill_price=fill_price,
            reference_price=econ["reference_price"],
            bid=quote.bid if quote.bid and quote.bid > 0 else None,
            ask=quote.ask if quote.ask and quote.ask > 0 else None,
            spread_cost=econ["spread_cost"],
            slippage_cost=econ["slippage_cost"],
            brokerage_fee=econ["brokerage_fee"],
            exchange_fee=econ["exchange_fee"],
            tax_fee=econ["tax_fee"],
            total_cost=econ["total_cost"],
            latency_ms=self._cost_model.latency_ms,
            provider_source=quote.source,
            quote_timestamp=_to_utc(quote.timestamp).isoformat(),
            executed_at=now,
            realized_pnl_gross=realized_gross,
            realized_pnl_net=realized_net,
            is_partial=is_partial,
            simulation_note=simulation_note,
        )
        self._executions.append(execution)
        self._counters["fills_total"] += 1
        if is_partial:
            self._counters["partial_fills_count"] += 1

        if idempotency_key:
            self._idempotency_keys.add(idempotency_key)
            if self._store:
                self._store.register_idempotency_key(idempotency_key, order.order_id)

        self._save_order(order)
        if self._store:
            self._store.save_execution(execution)
        self._persist_account()
        self._audit_event(
            "partial_fill" if is_partial else "order_filled",
            (
                f"{'Partial fill' if is_partial else 'Filled'} {order.side.upper()} "
                f"{fill_qty} {sym_u} @ {fill_price:.4f} (remaining={new_remaining}, "
                f"fees={cash_fees:.4f}, slip={econ['slippage_cost']:.4f}, "
                f"spread={econ['spread_cost']:.4f}, source={quote.source})."
            ),
            symbol=sym_u,
            order_id=order.order_id,
            metadata={"execution_id": exec_id, "latency_ms": self._cost_model.latency_ms},
        )
        return execution

    def record_pending_external_order(
        self,
        *,
        broker: str,
        external_order_id: str,
        symbol: str,
        market: str,
        side: Literal["buy", "sell"],
        order_type: str = "market",
        requested_qty: float,
        reference_price: float | None = None,
        limit_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        external_status: str = "accepted",
        approval_id: str | None = None,
        approved_by: str | None = None,
        client_order_id: str | None = None,
        submitted_at: datetime | None = None,
    ) -> PaperOrderRecord:
        """Persist an accepted/unfilled external paper order for restart-safe reconciliation."""
        if not _is_pos_finite(requested_qty):
            raise ValueError("Pending external order requires finite positive requested_qty")
        if not external_order_id or not str(external_order_id).strip():
            raise ValueError("Pending external order requires a non-empty external_order_id")

        with self._exec_lock:
            now = _to_utc(submitted_at or datetime.now(UTC))
            sym_u = symbol.strip().upper()
            internal_oid = f"ext_{external_order_id}"
            existing = self._orders.get(internal_oid)
            if existing is not None:
                return existing

            safe_otype = order_type if order_type in {"market", "limit", "stop", (
                "stop_limit"
            )} else "market"
            order = PaperOrderRecord(
                order_id=internal_oid,
                client_order_id=client_order_id,
                symbol=sym_u,
                market=market,
                side=side,
                order_type=safe_otype,  # type: ignore[arg-type]
                requested_qty=round(float(requested_qty), 8),
                filled_qty=0.0,
                remaining_qty=round(float(requested_qty), 8),
                reference_price=float(reference_price) if _is_pos_finite(reference_price) else None,
                limit_price=float(limit_price) if _is_pos_finite(limit_price) else None,
                stop_loss=float(stop_loss) if _is_pos_finite(stop_loss) else None,
                take_profit=float(take_profit) if _is_pos_finite(take_profit) else None,
                status=PaperOrderStatus.OPEN,
                provider_source=f"{broker}_paper",
                quote_timestamp=now.isoformat(),
                created_at=now,
                updated_at=now,
                approved_at=now,
                metadata={
                    "execution_broker": broker,
                    "external_order_id": str(external_order_id),
                    "external_status": external_status,
                    "external_paper": True,
                    "pending_external_reconciliation": True,
                    "initial_submitted_at": now.isoformat(),
                    "approval_id": approval_id,
                    "approved_by": approved_by,
                    "client_order_id": client_order_id,
                    "reconciled_into_internal_ledger": True,
                },
            )
            audit_ev = PaperAuditEvent(
                event_id=uuid.uuid4().hex[:16],
                event_type="external_order_pending_reconciliation",
                level="info",
                symbol=sym_u,
                order_id=internal_oid,
                detail=(
                    f"Recorded pending external {broker} paper order {external_order_id} "
                    f"({side.upper()} {requested_qty} {sym_u}, status={external_status})"
                ),
                metadata={
                    "execution_broker": broker,
                    "external_order_id": str(external_order_id),
                    "external_status": external_status,
                    "approval_id": approval_id,
                    "approved_by": approved_by,
                    "client_order_id": client_order_id,
                },
                timestamp=now,
            )
            if self._store is not None:
                self._store.save_external_order_with_audit_atomically(
                    order=order, audit_event=audit_ev
                )
            self._orders[internal_oid] = order
            self._audit.append(audit_ev)
            self._counters["orders_submitted"] += 1
            self._counters["orders_approved"] += 1
            return order

    def list_pending_external_orders(self, *, broker: str | None = None) -> list[PaperOrderRecord]:
        """Return durable external orders still awaiting reconciliation."""
        with self._exec_lock:
            out: list[PaperOrderRecord] = []
            for order in self._orders.values():
                meta = order.metadata or {}
                if not meta.get("pending_external_reconciliation"):
                    continue
                if order.status not in (PaperOrderStatus.OPEN, PaperOrderStatus.PARTIALLY_FILLED):
                    continue
                if broker and str(meta.get("execution_broker") or "").lower() != broker.lower():
                    continue
                out.append(order)
            out.sort(key=lambda o: o.created_at)
            return out

    def record_external_discrepancy(
        self,
        *,
        broker: str,
        external_order_id: str,
        code: str,
        detail: str,
        reported_status: str | None = None,
        reported_cumulative_qty: float | None = None,
        reported_avg_price: float | None = None,
        dedup_signature: str | None = None,
    ) -> bool:
        """Persist a visible, deduplicated reconciliation discrepancy on a pending external order.

        Returns ``True`` if a new discrepancy record/audit event was persisted,
        or ``False`` if the identical discrepancy signature was already recorded.
        Never discards the pending order or mutates cash/positions/filled_qty.
        """
        with self._exec_lock:
            internal_oid = f"ext_{external_order_id}"
            order = self._orders.get(internal_oid)
            if order is None:
                return False

            meta = dict(order.metadata or {})
            sig = dedup_signature or (
                f"{code}:{reported_status}:{reported_cumulative_qty}:{reported_avg_price}"
            )
            if meta.get("last_discrepancy_signature") == sig:
                return False

            now = datetime.now(UTC)
            meta["reconciliation_discrepancy"] = detail
            meta["discrepancy_code"] = code
            meta["last_discrepancy_signature"] = sig
            meta["discrepancy_recorded_at"] = now.isoformat()
            meta["pending_external_reconciliation"] = True
            if reported_status:
                meta["pending_external_status"] = reported_status
                meta["external_status"] = reported_status
            if reported_cumulative_qty is not None:
                meta["reported_cumulative_qty"] = reported_cumulative_qty
            if reported_avg_price is not None:
                meta["reported_avg_price"] = reported_avg_price
            meta["approved_qty"] = float(order.requested_qty)

            updated_order = order.model_copy(update={"metadata": meta, "updated_at": now})
            audit_ev = PaperAuditEvent(
                event_id=uuid.uuid4().hex[:16],
                event_type="external_reconciliation_discrepancy",
                level="error",
                symbol=updated_order.symbol,
                order_id=internal_oid,
                detail=detail,
                metadata={
                    "execution_broker": broker,
                    "external_order_id": str(external_order_id),
                    "discrepancy_code": code,
                    "approved_qty": float(order.requested_qty),
                    "reconciled_filled_qty": float(order.filled_qty),
                    "reported_status": reported_status,
                    "reported_cumulative_qty": reported_cumulative_qty,
                    "reported_avg_price": reported_avg_price,
                },
                timestamp=now,
            )
            if self._store is not None:
                self._store.save_external_order_with_audit_atomically(
                    order=updated_order, audit_event=audit_ev
                )
            self._orders[internal_oid] = updated_order
            self._audit.append(audit_ev)
            return True

    def update_external_order_terminal_status(
        self,
        *,
        broker: str,
        external_order_id: str,
        terminal_status: Literal["cancelled", "rejected", "expired"],
        reason: str = "",
        broker_reported_filled_qty: float | None = None,
        updated_at: datetime | None = None,
    ) -> PaperOrderRecord | None:
        """Close a pending external order cleanly without fabricating or losing any fill."""
        with self._exec_lock:
            internal_oid = f"ext_{external_order_id}"
            order = self._orders.get(internal_oid)
            if order is None:
                return None
            if order.status in _TERMINAL_ORDER_STATUSES:
                return order

            if broker_reported_filled_qty is not None:
                if (
                    isinstance(broker_reported_filled_qty, bool)
                    or not math.isfinite(float(broker_reported_filled_qty))
                    or float(broker_reported_filled_qty) < 0.0
                ):
                    raise ExternalFillDiscrepancyError(
                        f"Cannot finalize terminal status '{terminal_status}' for "
                        f"{external_order_id}: "
                        f"invalid broker_reported_filled_qty={broker_reported_filled_qty!r}",
                        code="invalid_cumulative_qty",
                        external_order_id=str(external_order_id),
                        approved_qty=float(order.requested_qty),
                    )
                if float(broker_reported_filled_qty) > float(order.filled_qty) + 1e-8:
                    raise ExternalFillDiscrepancyError(
                        f"Refusing to finalize '{terminal_status}' for {external_order_id}: "
                        f"broker reports {float(broker_reported_filled_qty)} filled shares but "
                        "only "
                        f"{float(order.filled_qty)} are reconciled internally.",
                        code="unreconciled_terminal_fill",
                        external_order_id=str(external_order_id),
                        approved_qty=float(order.requested_qty),
                        reported_qty=float(broker_reported_filled_qty),
                    )

            now = _to_utc(updated_at or datetime.now(UTC))
            status_map = {
                "cancelled": PaperOrderStatus.CANCELLED,
                "rejected": PaperOrderStatus.REJECTED,
                "expired": PaperOrderStatus.EXPIRED,
            }
            updated_meta = dict(order.metadata or {})
            prior_sig = updated_meta.get("last_discrepancy_signature")
            _clear_active_discrepancy_metadata(
                updated_meta,
                expected_signature=str(prior_sig) if prior_sig is not None else None,
                clear_pending_status=True,
            )
            updated_meta["external_status"] = terminal_status
            updated_meta["pending_external_reconciliation"] = False
            updated_order = order.model_copy(
                update={
                    "status": status_map[terminal_status],
                    "remaining_qty": 0.0,
                    "rejection_reason": reason or f"External {broker} status: {terminal_status}",
                    "updated_at": now,
                    "metadata": updated_meta,
                }
            )
            audit_ev = PaperAuditEvent(
                event_id=uuid.uuid4().hex[:16],
                event_type=f"external_order_{terminal_status}",
                level="warn" if terminal_status != "rejected" else "error",
                symbol=updated_order.symbol,
                order_id=internal_oid,
                detail=(
                    f"External {broker} paper order {external_order_id} reached terminal status "
                    f"{terminal_status} (filled_qty={updated_order.filled_qty}; no fabricated "
                    "fill)."
                ),
                metadata={
                    "execution_broker": broker,
                    "external_order_id": str(external_order_id),
                    "terminal_status": terminal_status,
                    "prior_filled_qty": updated_order.filled_qty,
                },
                timestamp=now,
            )
            if self._store is not None:
                self._store.save_external_order_with_audit_atomically(
                    order=updated_order, audit_event=audit_ev
                )
            self._orders[internal_oid] = updated_order
            self._audit.append(audit_ev)
            return updated_order

    def record_external_paper_fill(
        self,
        *,
        broker: str,
        external_order_id: str,
        symbol: str,
        market: str,
        side: Literal["buy", "sell"],
        requested_qty: float,
        filled_qty: float | None = None,
        cumulative_filled_qty: float | None = None,
        avg_price: float | None = None,
        cumulative_avg_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        is_partial: bool | None = None,
        fees: float = 0.0,
        approval_id: str | None = None,
        approved_by: str | None = None,
        client_order_id: str | None = None,
        fill_id: str | None = None,
        external_status: str | None = None,
        executed_at: datetime | None = None,
    ) -> PaperExecutionRecord | None:
        """Transaction-safely reconcile a confirmed external paper-broker fill.

        Supports cumulative broker reporting via ``cumulative_filled_qty`` (e.g.
        3 -> 6 -> 10 records incremental fills 3, 3, and 4 only). All writes
        (idempotency, order, execution, positions, closed trades, account, and
        audit event) execute inside ONE SQLite ``BEGIN IMMEDIATE`` transaction;
        on any failure, both SQLite and in-memory state roll back cleanly.
        """
        if not _is_pos_finite(requested_qty):
            raise ValueError("External fill requires finite positive requested_qty")
        if not external_order_id or not str(external_order_id).strip():
            raise ValueError("External fill requires a non-empty external_order_id")
        if cumulative_filled_qty is None and filled_qty is None:
            raise ValueError("Either cumulative_filled_qty or filled_qty must be provided")

        with self._exec_lock:
            sym_u = symbol.strip().upper()
            now = _to_utc(executed_at or datetime.now(UTC))
            internal_oid = f"ext_{external_order_id}"
            existing_order = self._orders.get(internal_oid)
            prev_filled = float(existing_order.filled_qty) if existing_order is not None else 0.0
            prev_avg = (
                float(existing_order.avg_fill_price)
                if (existing_order is not None and existing_order.avg_fill_price is not None)
                else 0.0
            )
            # Preserve the original approved/requested quantity as IMMUTABLE.
            # Never expand requested_qty to match an unexpected broker overfill.
            req_q = (
                round(float(existing_order.requested_qty), 8)
                if existing_order is not None
                else round(float(requested_qty), 8)
            )

            # Determine incremental quantity and strictly validated fill price.
            if cumulative_filled_qty is not None:
                if (
                    isinstance(cumulative_filled_qty, bool)
                    or not math.isfinite(float(cumulative_filled_qty))
                    or float(cumulative_filled_qty) < 0.0
                ):
                    raise ExternalFillDiscrepancyError(
                        f"Invalid cumulative_filled_qty for {external_order_id}: "
                        f"{cumulative_filled_qty!r}",
                        code="invalid_cumulative_qty",
                        external_order_id=str(external_order_id),
                        approved_qty=req_q,
                    )
                cum_q = round(float(cumulative_filled_qty), 8)
                if cum_q > req_q + 1e-8:
                    raise ExternalFillDiscrepancyError(
                        f"Broker overfill detected for {external_order_id}: "
                        f"reported cumulative_filled_qty={cum_q} exceeds approved_qty={req_q}. "
                        "Refusing to expand approved quantity or apply excess fill.",
                        code="overfill",
                        external_order_id=str(external_order_id),
                        approved_qty=req_q,
                        reported_qty=cum_q,
                    )
                if cum_q < prev_filled - 1e-8:
                    raise ExternalFillDiscrepancyError(
                        f"Cumulative quantity regression detected for {external_order_id}: "
                        f"reported cumulative_filled_qty={cum_q} is below reconciled "
                        f"filled_qty={prev_filled}.",
                        code="cumulative_qty_regression",
                        external_order_id=str(external_order_id),
                        approved_qty=req_q,
                        reported_qty=cum_q,
                    )
                inc_q = round(cum_q - prev_filled, 8)
                if inc_q <= 1e-8:
                    return None  # Already reconciled up to this cumulative quantity.
                cum_px = cumulative_avg_price if cumulative_avg_price is not None else avg_price
                if not _is_pos_finite(cum_px):
                    raise ExternalFillDiscrepancyError(
                        f"Missing or invalid average fill price for {external_order_id}: "
                        f"{cum_px!r}",
                        code="missing_fill_price",
                        external_order_id=str(external_order_id),
                        approved_qty=req_q,
                        reported_qty=cum_q,
                    )
                cum_px_f = float(cum_px)
                if prev_filled > 1e-8 and prev_avg > 0.0:
                    inc_notional = (cum_q * cum_px_f) - (prev_filled * prev_avg)
                    if not math.isfinite(inc_notional) or inc_notional <= 1e-8:
                        raise ExternalFillDiscrepancyError(
                            f"Inconsistent cumulative average price for {external_order_id}: "
                            f"computed incremental_notional={inc_notional!r} for delta_qty={inc_q} "
                            f"(prev={prev_filled}@{prev_avg}, new={cum_q}@{cum_px_f}).",
                            code="invalid_incremental_notional",
                            external_order_id=str(external_order_id),
                            approved_qty=req_q,
                            reported_qty=cum_q,
                        )
                    inc_px = round(inc_notional / inc_q, 8)
                    if not _is_pos_finite(inc_px):
                        raise ExternalFillDiscrepancyError(
                            f"Derived incremental fill price is invalid for {external_order_id}: "
                            f"{inc_px!r}",
                            code="invalid_incremental_notional",
                            external_order_id=str(external_order_id),
                            approved_qty=req_q,
                            reported_qty=cum_q,
                        )
                else:
                    inc_px = cum_px_f
                new_filled = cum_q
                new_avg = cum_px_f
                rem_q = round(max(0.0, req_q - new_filled), 8)
                idem_key = (
                    f"ext_fill:{broker}:{external_order_id}:id:{fill_id}"
                    if fill_id
                    else (
                        f"ext_fill:{broker}:{external_order_id}:"
                        f"cum:{new_filled:.8f}:rem:{rem_q:.8f}"
                    )
                )
            else:
                if not _is_pos_finite(filled_qty) or not _is_pos_finite(avg_price):
                    raise ExternalFillDiscrepancyError(
                        "External fill requires finite positive filled_qty and avg_price for "
                        f"{external_order_id}",
                        code="invalid_fill_data",
                        external_order_id=str(external_order_id),
                        approved_qty=req_q,
                    )
                inc_q = round(float(filled_qty), 8)
                inc_px = float(avg_price)
                new_filled = round(prev_filled + inc_q, 8)
                if new_filled > req_q + 1e-8:
                    raise ExternalFillDiscrepancyError(
                        f"Broker overfill detected for {external_order_id}: "
                        f"new cumulative filled_qty={new_filled} exceeds approved_qty={req_q}. "
                        "Refusing to expand approved quantity or apply excess fill.",
                        code="overfill",
                        external_order_id=str(external_order_id),
                        approved_qty=req_q,
                        reported_qty=new_filled,
                    )
                if prev_filled > 1e-8 and prev_avg > 0.0:
                    new_avg = ((prev_avg * prev_filled) + (inc_px * inc_q)) / new_filled
                else:
                    new_avg = inc_px
                rem_q = round(max(0.0, req_q - new_filled), 8)
                idem_key = (
                    f"ext_fill:{broker}:{external_order_id}:id:{fill_id}"
                    if fill_id
                    else (
                        f"ext_fill:{broker}:{external_order_id}:"
                        f"inc:{new_filled:.8f}:rem:{rem_q:.8f}"
                    )
                )

            if idem_key in self._idempotency_keys or (
                self._store is not None and self._store.lookup_idempotency_key(idem_key)
            ):
                return None

            eff_partial = (
                bool(is_partial or rem_q > 1e-8)
                if is_partial is not None
                else (rem_q > 1e-8)
            )
            cash_fees = max(0.0, float(fees))
            notional = inc_q * inc_px

            # Snapshot in-memory state so any SQLite failure rolls back cleanly.
            snap_cash = self._cash
            snap_daily_pnl = self._daily_pnl
            snap_daily_date = self._daily_pnl_date
            snap_gross = self._realized_pnl_gross
            snap_net = self._realized_pnl_net
            snap_fees = self._total_fees_paid
            snap_brok = self._total_brokerage_fees
            snap_entry_fees = dict(self._position_entry_fees)
            snap_counters = dict(self._counters)
            snap_order = (
                existing_order.model_copy(deep=True) if existing_order is not None else None
            )
            snap_pos = (
                self._positions[sym_u].model_copy(deep=True)
                if sym_u in self._positions
                else None
            )
            snap_closed_pos_len = len(self._closed_positions)
            snap_closed_trades_len = len(self._closed_trades)
            snap_exec_len = len(self._executions)
            snap_audit_len = len(self._audit)

            collected_positions: list[PaperPositionRecord] = []
            collected_trades: list[ClosedPaperTradeRecord] = []

            try:
                if existing_order is None:
                    order = PaperOrderRecord(
                        order_id=internal_oid,
                        client_order_id=client_order_id,
                        symbol=sym_u,
                        market=market,
                        side=side,
                        order_type="market",
                        requested_qty=req_q,
                        filled_qty=0.0,
                        remaining_qty=req_q,
                        reference_price=inc_px,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        status=PaperOrderStatus.OPEN,
                        provider_source=f"{broker}_paper",
                        quote_timestamp=now.isoformat(),
                        created_at=now,
                        updated_at=now,
                        approved_at=now,
                        metadata={
                            "execution_broker": broker,
                            "external_order_id": str(external_order_id),
                            "external_status": external_status
                            or ("partially_filled" if eff_partial else "filled"),
                            "external_paper": True,
                            "pending_external_reconciliation": eff_partial,
                            "approval_id": approval_id,
                            "approved_by": approved_by,
                            "client_order_id": client_order_id,
                            "reconciled_into_internal_ledger": True,
                        },
                    )
                    self._orders[internal_oid] = order
                    self._counters["orders_submitted"] += 1
                    self._counters["orders_approved"] += 1
                else:
                    order = existing_order

                if side == "buy":
                    self._cash -= notional + cash_fees
                else:
                    self._cash += notional - cash_fees

                self._total_fees_paid += cash_fees
                self._total_brokerage_fees += cash_fees

                exec_id = f"ex_{uuid.uuid4().hex[:14]}"
                realized_gross, realized_net = self._apply_position_fill(
                    symbol=sym_u,
                    market=market,
                    side=side,
                    qty=inc_q,
                    fill_price=inc_px,
                    cash_fees=cash_fees,
                    total_cost=cash_fees,
                    order=order,
                    execution_id=exec_id,
                    provider_source=f"{broker}_paper",
                    quote_timestamp=now.isoformat(),
                    exit_reason=None,
                    now=now,
                    persist=False,
                    collected_positions=collected_positions,
                    collected_closed_trades=collected_trades,
                )
                self._realized_pnl_gross += realized_gross
                self._realized_pnl_net += realized_net
                self._roll_daily_pnl_date(now)
                self._daily_pnl += realized_gross - cash_fees

                order.filled_qty = new_filled
                order.remaining_qty = rem_q
                order.avg_fill_price = new_avg
                order.total_fees += cash_fees
                order.status = (
                    PaperOrderStatus.PARTIALLY_FILLED if eff_partial else PaperOrderStatus.FILLED
                )
                order.updated_at = now
                updated_meta = dict(order.metadata or {})
                prior_sig = updated_meta.get("last_discrepancy_signature")
                resolved_ext_status = external_status or (
                    "partially_filled" if eff_partial else "filled"
                )
                # Clear stale active discrepancy metadata only after this clean fill
                # reconciles, guarding by signature so a newer discrepancy is preserved.
                _clear_active_discrepancy_metadata(
                    updated_meta,
                    expected_signature=str(prior_sig) if prior_sig is not None else None,
                    clear_pending_status=(
                        resolved_ext_status not in {"canceled", "cancelled", "expired", "rejected"}
                        or not eff_partial
                    ),
                )
                updated_meta["execution_broker"] = broker
                updated_meta["external_order_id"] = str(external_order_id)
                updated_meta["external_status"] = resolved_ext_status
                updated_meta["pending_external_reconciliation"] = eff_partial
                if approval_id and not updated_meta.get("approval_id"):
                    updated_meta["approval_id"] = approval_id
                if approved_by and not updated_meta.get("approved_by"):
                    updated_meta["approved_by"] = approved_by
                order.metadata = updated_meta

                execution = PaperExecutionRecord(
                    execution_id=exec_id,
                    order_id=internal_oid,
                    symbol=sym_u,
                    market=market,
                    side=side,
                    filled_qty=inc_q,
                    remaining_qty_after=rem_q,
                    fill_price=inc_px,
                    reference_price=new_avg,
                    spread_cost=0.0,
                    slippage_cost=0.0,
                    brokerage_fee=cash_fees,
                    exchange_fee=0.0,
                    tax_fee=0.0,
                    total_cost=cash_fees,
                    latency_ms=0.0,
                    provider_source=f"{broker}_paper",
                    quote_timestamp=now.isoformat(),
                    executed_at=now,
                    realized_pnl_gross=realized_gross,
                    realized_pnl_net=realized_net,
                    is_partial=eff_partial,
                    simulation_note=(
                        f"Reconciled external {broker} paper fill "
                        f"(external_order_id={external_order_id}, cum_qty={new_filled}, "
                        f"approved_by={updated_meta.get('approved_by') or 'unknown'})."
                    ),
                )
                self._counters["fills_total"] += 1
                if eff_partial:
                    self._counters["partial_fills_count"] += 1

                audit_ev = PaperAuditEvent(
                    event_id=uuid.uuid4().hex[:16],
                    event_type="external_partial_fill_reconciled"
                    if eff_partial
                    else "external_fill_reconciled",
                    level="info",
                    symbol=sym_u,
                    order_id=internal_oid,
                    detail=(
                        f"Reconciled {broker} paper {'partial fill' if eff_partial else 'fill'}: "
                        f"{side.upper()} {inc_q} {sym_u} @ {inc_px:.4f} (cum={new_filled}/{req_q}, "
                        f"external_order_id={external_order_id})"
                    ),
                    metadata={
                        "execution_broker": broker,
                        "external_order_id": str(external_order_id),
                        "cumulative_filled_qty": new_filled,
                        "incremental_filled_qty": inc_q,
                        "approval_id": updated_meta.get("approval_id"),
                        "approved_by": updated_meta.get("approved_by"),
                        "client_order_id": order.client_order_id,
                        "is_partial": eff_partial,
                        "idem_key": idem_key,
                    },
                    timestamp=now,
                )

                if self._store is not None:
                    committed = self._store.apply_external_fill_atomically(
                        idem_key=idem_key,
                        order=order,
                        execution=execution,
                        positions=collected_positions,
                        closed_trades=collected_trades,
                        account_state=self._account_payload(),
                        audit_event=audit_ev,
                    )
                    if not committed:
                        raise _DuplicateIdempotencyError()

                self._executions.append(execution)
                self._audit.append(audit_ev)
                self._idempotency_keys.add(idem_key)
                return execution
            except _DuplicateIdempotencyError:
                self._cash = snap_cash
                self._daily_pnl = snap_daily_pnl
                self._daily_pnl_date = snap_daily_date
                self._realized_pnl_gross = snap_gross
                self._realized_pnl_net = snap_net
                self._total_fees_paid = snap_fees
                self._total_brokerage_fees = snap_brok
                self._position_entry_fees = snap_entry_fees
                self._counters = snap_counters
                if snap_order is None:
                    self._orders.pop(internal_oid, None)
                else:
                    self._orders[internal_oid] = snap_order
                if snap_pos is None:
                    self._positions.pop(sym_u, None)
                else:
                    self._positions[sym_u] = snap_pos
                del self._closed_positions[snap_closed_pos_len:]
                del self._closed_trades[snap_closed_trades_len:]
                del self._executions[snap_exec_len:]
                del self._audit[snap_audit_len:]
                return None
            except Exception:
                self._cash = snap_cash
                self._daily_pnl = snap_daily_pnl
                self._daily_pnl_date = snap_daily_date
                self._realized_pnl_gross = snap_gross
                self._realized_pnl_net = snap_net
                self._total_fees_paid = snap_fees
                self._total_brokerage_fees = snap_brok
                self._position_entry_fees = snap_entry_fees
                self._counters = snap_counters
                if snap_order is None:
                    self._orders.pop(internal_oid, None)
                else:
                    self._orders[internal_oid] = snap_order
                if snap_pos is None:
                    self._positions.pop(sym_u, None)
                else:
                    self._positions[sym_u] = snap_pos
                del self._closed_positions[snap_closed_pos_len:]
                del self._closed_trades[snap_closed_trades_len:]
                del self._executions[snap_exec_len:]
                del self._audit[snap_audit_len:]
                raise

    def _apply_position_fill(
        self,
        *,
        symbol: str,
        market: str,
        side: Literal["buy", "sell"],
        qty: float,
        fill_price: float,
        cash_fees: float,
        total_cost: float,
        order: PaperOrderRecord | None,
        execution_id: str,
        provider_source: str,
        quote_timestamp: str,
        exit_reason: str | None,
        now: datetime,
        persist: bool = True,
        collected_positions: list[PaperPositionRecord] | None = None,
        collected_closed_trades: list[ClosedPaperTradeRecord] | None = None,
    ) -> tuple[float, float]:
        """Update position state and return (realized_pnl_gross, realized_pnl_net_of_cash_fees)."""
        delta = qty if side == "buy" else -qty
        pos = self._positions.get(symbol)

        if pos is None or pos.quantity == 0:
            new_pos = PaperPositionRecord(
                position_id=f"pos_{uuid.uuid4().hex[:12]}",
                symbol=symbol,
                market=market,
                side="LONG" if delta > 0 else "SHORT",
                quantity=round(delta, 8),
                initial_quantity=round(abs(delta), 8),
                avg_entry_price=fill_price,
                current_price=fill_price,
                market_value=delta * fill_price,
                unrealized_pnl=0.0,
                realized_pnl=0.0,
                accumulated_costs=total_cost,
                stop_loss=order.stop_loss if order else None,
                take_profit=order.take_profit if order else None,
                trailing_stop_distance=order.trailing_stop_distance if order else None,
                highest_price=fill_price,
                lowest_price=fill_price,
                targets=[t.model_copy() for t in order.targets] if order else [],
                plan_id=order.plan_id if order else None,
                risk_decision_id=order.risk_decision_id if order else None,
                provider_source=provider_source,
                last_quote_timestamp=quote_timestamp,
                status="open",
                opened_at=now,
                updated_at=now,
            )
            self._positions[symbol] = new_pos
            self._position_entry_fees[symbol] = cash_fees
            if collected_positions is not None:
                collected_positions.append(new_pos)
            if persist and self._store:
                self._store.save_position(new_pos)
            return 0.0, 0.0

        old_qty = pos.quantity
        new_qty = round(old_qty + delta, 8)
        same_dir = old_qty * delta > 0
        pos.accumulated_costs += total_cost
        pos.current_price = fill_price
        pos.provider_source = provider_source
        pos.last_quote_timestamp = quote_timestamp
        pos.updated_at = now
        pos.highest_price = max(pos.highest_price or fill_price, fill_price)
        pos.lowest_price = min(pos.lowest_price or fill_price, fill_price)

        if same_dir:
            pos.avg_entry_price = (
                pos.avg_entry_price * abs(old_qty) + fill_price * abs(delta)
            ) / abs(new_qty)
            pos.quantity = new_qty
            pos.initial_quantity = round(
                (pos.initial_quantity if pos.initial_quantity is not None else abs(old_qty))
                + abs(delta),
                8,
            )
            pos.market_value = new_qty * fill_price
            pos.unrealized_pnl = (fill_price - pos.avg_entry_price) * new_qty
            self._position_entry_fees[symbol] = (
                self._position_entry_fees.get(symbol, 0.0) + cash_fees
            )
            if order is not None:
                if order.stop_loss is not None:
                    pos.stop_loss = order.stop_loss
                if order.take_profit is not None:
                    pos.take_profit = order.take_profit
                if order.trailing_stop_distance is not None:
                    pos.trailing_stop_distance = order.trailing_stop_distance
            if collected_positions is not None:
                collected_positions.append(pos)
            if persist and self._store:
                self._store.save_position(pos)
            return 0.0, 0.0

        # Reducing, closing, or flipping
        closing_qty = min(abs(old_qty), abs(delta))
        gross_pnl = (fill_price - pos.avg_entry_price) * closing_qty
        if old_qty < 0:
            gross_pnl = -gross_pnl

        entry_fee_pool = self._position_entry_fees.get(symbol, 0.0)
        entry_fee_alloc = entry_fee_pool * (closing_qty / abs(old_qty)) if abs(old_qty) > 0 else 0.0
        exit_fee_alloc = cash_fees * (closing_qty / qty)
        trade_fees = entry_fee_alloc + exit_fee_alloc
        net_trade_pnl = gross_pnl - trade_fees

        closed_trade = ClosedPaperTradeRecord(
            trade_id=f"tr_{uuid.uuid4().hex[:12]}",
            position_id=pos.position_id,
            order_id=order.order_id if order else None,
            execution_id=execution_id,
            symbol=symbol,
            market=pos.market,
            side="LONG" if old_qty > 0 else "SHORT",
            quantity=closing_qty,
            entry_price=pos.avg_entry_price,
            exit_price=fill_price,
            gross_pnl=gross_pnl,
            total_costs=trade_fees,
            net_pnl=net_trade_pnl,
            exit_reason=exit_reason or "manual_exit",
            plan_id=pos.plan_id,
            risk_decision_id=pos.risk_decision_id,
            opened_at=pos.opened_at,
            closed_at=now,
        )
        self._closed_trades.append(closed_trade)
        if collected_closed_trades is not None:
            collected_closed_trades.append(closed_trade)
        if persist and self._store:
            self._store.save_closed_trade(closed_trade)

        pos.realized_pnl += net_trade_pnl
        if abs(new_qty) <= 1e-8:
            pos.quantity = 0.0
            pos.market_value = 0.0
            pos.unrealized_pnl = 0.0
            pos.status = "closed"
            pos.closed_at = now
            self._positions.pop(symbol, None)
            self._position_entry_fees.pop(symbol, None)
            self._closed_positions.append(pos)
            if collected_positions is not None:
                collected_positions.append(pos)
            if persist and self._store:
                self._store.save_position(pos)
        elif old_qty * new_qty > 0:
            # Partial reduction
            pos.quantity = new_qty
            pos.market_value = new_qty * fill_price
            pos.unrealized_pnl = (fill_price - pos.avg_entry_price) * new_qty
            self._position_entry_fees[symbol] = max(0.0, entry_fee_pool - entry_fee_alloc)
            if collected_positions is not None:
                collected_positions.append(pos)
            if persist and self._store:
                self._store.save_position(pos)
        else:
            # Flipped position: close old record and open new record for remainder
            old_closed = pos.model_copy(
                update={
                    "quantity": 0.0,
                    "market_value": 0.0,
                    "unrealized_pnl": 0.0,
                    "status": "closed",
                    "closed_at": now,
                }
            )
            self._closed_positions.append(old_closed)
            if collected_positions is not None:
                collected_positions.append(old_closed)
            if persist and self._store:
                self._store.save_position(old_closed)
            rem_fee = max(0.0, cash_fees - exit_fee_alloc)
            new_pos = PaperPositionRecord(
                position_id=f"pos_{uuid.uuid4().hex[:12]}",
                symbol=symbol,
                market=market,
                side="LONG" if new_qty > 0 else "SHORT",
                quantity=new_qty,
                initial_quantity=round(abs(new_qty), 8),
                avg_entry_price=fill_price,
                current_price=fill_price,
                market_value=new_qty * fill_price,
                unrealized_pnl=0.0,
                realized_pnl=0.0,
                accumulated_costs=rem_fee,
                stop_loss=order.stop_loss if order else None,
                take_profit=order.take_profit if order else None,
                trailing_stop_distance=order.trailing_stop_distance if order else None,
                highest_price=fill_price,
                lowest_price=fill_price,
                targets=[t.model_copy() for t in order.targets] if order else [],
                plan_id=order.plan_id if order else None,
                risk_decision_id=order.risk_decision_id if order else None,
                provider_source=provider_source,
                last_quote_timestamp=quote_timestamp,
                status="open",
                opened_at=now,
                updated_at=now,
            )
            self._positions[symbol] = new_pos
            self._position_entry_fees[symbol] = rem_fee
            if collected_positions is not None:
                collected_positions.append(new_pos)
            if persist and self._store:
                self._store.save_position(new_pos)

        return gross_pnl, net_trade_pnl

    def _close_position_fraction(
        self,
        pos: PaperPositionRecord,
        close_qty: float,
        quote: Quote,
        *,
        exit_reason: str,
        gap_open_price: float | None = None,
        as_of: datetime | None = None,
        simulation_note: str = "Simulated protective exit (no real broker order).",
    ) -> PaperExecutionRecord:
        now = _to_utc(as_of or datetime.now(UTC))
        qty = min(abs(pos.quantity), float(close_qty))
        close_side: Literal["buy", "sell"] = "sell" if pos.quantity > 0 else "buy"
        econ = self._compute_fill_economics(
            side=close_side,
            order_type="stop" if "stop" in exit_reason else "market",
            qty=qty,
            quote=quote,
            gap_open_price=gap_open_price,
        )
        fill_price = econ["fill_price"]
        notional = econ["notional"]
        cash_fees = econ["cash_fees"]

        if close_side == "sell":
            self._cash += notional - cash_fees
        else:
            self._cash -= notional + cash_fees

        self._total_fees_paid += cash_fees
        self._total_brokerage_fees += econ["brokerage_fee"]
        self._total_exchange_fees += econ["exchange_fee"]
        self._total_taxes += econ["tax_fee"]
        self._total_slippage_cost += econ["slippage_cost"]
        self._total_spread_cost += econ["spread_cost"]

        exec_id = f"ex_{uuid.uuid4().hex[:14]}"
        rem_after = round(max(0.0, abs(pos.quantity) - qty), 8)
        realized_gross, realized_net = self._apply_position_fill(
            symbol=pos.symbol.upper(),
            market=pos.market,
            side=close_side,
            qty=qty,
            fill_price=fill_price,
            cash_fees=cash_fees,
            total_cost=econ["total_cost"],
            order=None,
            execution_id=exec_id,
            provider_source=quote.source,
            quote_timestamp=_to_utc(quote.timestamp).isoformat(),
            exit_reason=exit_reason,
            now=now,
        )

        self._realized_pnl_gross += realized_gross
        self._realized_pnl_net += realized_net
        self._roll_daily_pnl_date(now)
        self._daily_pnl += realized_gross - cash_fees

        execution = PaperExecutionRecord(
            execution_id=exec_id,
            order_id=f"auto_{exit_reason}_{pos.position_id}",
            symbol=pos.symbol.upper(),
            market=pos.market,
            side=close_side,
            filled_qty=qty,
            remaining_qty_after=rem_after,
            fill_price=fill_price,
            reference_price=econ["reference_price"],
            bid=quote.bid if quote.bid and quote.bid > 0 else None,
            ask=quote.ask if quote.ask and quote.ask > 0 else None,
            spread_cost=econ["spread_cost"],
            slippage_cost=econ["slippage_cost"],
            brokerage_fee=econ["brokerage_fee"],
            exchange_fee=econ["exchange_fee"],
            tax_fee=econ["tax_fee"],
            total_cost=econ["total_cost"],
            latency_ms=self._cost_model.latency_ms,
            provider_source=quote.source,
            quote_timestamp=_to_utc(quote.timestamp).isoformat(),
            executed_at=now,
            realized_pnl_gross=realized_gross,
            realized_pnl_net=realized_net,
            is_partial=rem_after > 1e-8,
            exit_reason=exit_reason,
            simulation_note=simulation_note,
        )
        self._executions.append(execution)
        self._counters["fills_total"] += 1
        if execution.is_partial:
            self._counters["partial_fills_count"] += 1
        if self._store:
            self._store.save_execution(execution)
        self._persist_account()
        self._audit_event(
            "protective_exit",
            (
                f"Executed {exit_reason} for {qty} {pos.symbol} @ {fill_price:.4f} "
                f"(gross={realized_gross:.2f}, net={realized_net:.2f}, rem={rem_after})."
            ),
            symbol=pos.symbol,
            metadata={"execution_id": exec_id, "exit_reason": exit_reason},
        )
        return execution

    # ------------------------------------------------------------------
    # Order Cancellation & Expiry
    # ------------------------------------------------------------------

    def cancel_order(self, order_id: str, *, reason: str = "User cancelled") -> PaperOrderRecord:
        order = self._orders.get(order_id)
        if order is None:
            raise ValueError(f"Paper order {order_id!r} not found.")
        if order.status in _TERMINAL_ORDER_STATUSES:
            raise ValueError(
                f"Cannot cancel order {order_id}: already in terminal status "
                f"'{order.status.value}'."
            )
        order.status = PaperOrderStatus.CANCELLED
        order.cancel_reason = reason
        order.remaining_qty = 0.0
        order.updated_at = datetime.now(UTC)
        self._counters["orders_cancelled"] += 1
        self._save_order(order)
        self._persist_account()
        self._audit_event(
            "order_cancelled",
            f"Cancelled order {order_id} ({order.symbol}): {reason}",
            symbol=order.symbol,
            order_id=order_id,
        )
        return order

    def expire_stale_orders(self, *, as_of: datetime | None = None) -> list[PaperOrderRecord]:
        now = _to_utc(as_of or datetime.now(UTC))
        expired: list[PaperOrderRecord] = []
        for order in list(self._orders.values()):
            if order.status in _TERMINAL_ORDER_STATUSES:
                continue
            if order.expires_at is not None and now >= _to_utc(order.expires_at):
                order.status = PaperOrderStatus.EXPIRED
                order.rejection_reason = "Order reached expires_at timestamp."
                order.remaining_qty = 0.0
                order.updated_at = now
                self._counters["orders_expired"] += 1
                self._save_order(order)
                expired.append(order)
                self._audit_event(
                    "order_expired",
                    f"Expired order {order.order_id} ({order.symbol}).",
                    level="warn",
                    symbol=order.symbol,
                    order_id=order.order_id,
                )
        if expired:
            self._persist_account()
        return expired

    def _save_order(self, order: PaperOrderRecord) -> None:
        self._orders[order.order_id] = order
        if self._store is not None:
            self._store.save_order(order)

    # ------------------------------------------------------------------
    # Live Quote & OHLCV Bar Processing (Stops, Targets, Trailing Stops)
    # ------------------------------------------------------------------

    def _ratchet_trailing_stop(self, pos: PaperPositionRecord, price: float) -> bool:
        """Ratchet trailing stop favorably only; return True if trailing stop moved."""
        pos.highest_price = max(pos.highest_price or price, price)
        pos.lowest_price = min(pos.lowest_price or price, price)
        dist = pos.trailing_stop_distance
        if dist is None or dist <= 0.0:
            return False
        if pos.quantity > 0:
            candidate = pos.highest_price - dist
            if pos.stop_loss is None or candidate > pos.stop_loss:
                pos.stop_loss = candidate
                return True
        else:
            candidate = pos.lowest_price + dist
            if pos.stop_loss is None or candidate < pos.stop_loss:
                pos.stop_loss = candidate
                return True
        return False

    def process_quote(
        self,
        symbol: str,
        quote: Quote,
        *,
        max_fill_qty: float | None = None,
        as_of: datetime | None = None,
    ) -> list[PaperExecutionRecord]:
        """
        Validate quote, trigger eligible resting orders with fresh risk checks, and execute SL/TP
        exits.
        """
        with self._exec_lock:
            return self._process_quote_locked(
                symbol,
                quote,
                max_fill_qty=max_fill_qty,
                as_of=as_of,
            )

    def _process_quote_locked(
        self,
        symbol: str,
        quote: Quote,
        *,
        max_fill_qty: float | None = None,
        as_of: datetime | None = None,
    ) -> list[PaperExecutionRecord]:
        now = _to_utc(as_of or datetime.now(UTC))
        sym_u = symbol.strip().upper()
        val_quote = self.validate_quote(quote, expected_symbol=sym_u, as_of=now)
        self.expire_stale_orders(as_of=now)
        executions: list[PaperExecutionRecord] = []

        # 1. Trigger eligible resting approved orders (revalidating Phase 9 risk before EVERY fill)
        for order in list(self._orders.values()):
            if order.symbol.upper() != sym_u:
                continue
            if order.status not in (PaperOrderStatus.OPEN, PaperOrderStatus.PARTIALLY_FILLED):
                continue
            if self._is_order_marketable(order, val_quote):
                try:
                    ex = self._execute_order_fill(
                        order,
                        val_quote,
                        max_fill_qty=max_fill_qty,
                        as_of=now,
                        revalidate_risk=True,
                        context_label="Resting-order quote fill",
                    )
                    if ex is not None:
                        executions.append(ex)
                except RuntimeError as exc:
                    logger.warning("Resting order %s fill rejected: %s", order.order_id, exc)

        # 2. Mark position, ratchet trailing stop, check SL first then targets then TP
        pos = self._positions.get(sym_u)
        if pos is not None and pos.status == "open" and pos.quantity != 0:
            px = float(val_quote.last)
            pos.current_price = px
            pos.market_value = pos.quantity * px
            pos.unrealized_pnl = (px - pos.avg_entry_price) * pos.quantity
            pos.provider_source = val_quote.source
            pos.last_quote_timestamp = _to_utc(val_quote.timestamp).isoformat()
            pos.updated_at = now
            trailed = self._ratchet_trailing_stop(pos, px)
            if self._store:
                self._store.save_position(pos)

            # Stop-loss check FIRST
            if pos.stop_loss is not None:
                hit_sl = (pos.quantity > 0 and px <= pos.stop_loss) or (
                    pos.quantity < 0 and px >= pos.stop_loss
                )
                if hit_sl:
                    reason = (
                        "trailing_stop"
                    ) if (trailed or pos.trailing_stop_distance) else "stop_loss"
                    executions.append(
                        self._close_position_fraction(
                            pos,
                            abs(pos.quantity),
                            val_quote,
                            exit_reason=reason,
                            as_of=now,
                        )
                    )
                    return executions

            # Multi-target partial exits
            for leg in list(pos.targets):
                if leg.triggered:
                    continue
                if sym_u not in self._positions:
                    break
                cur_pos = self._positions[sym_u]
                hit_leg = (cur_pos.quantity > 0 and px >= leg.price) or (
                    cur_pos.quantity < 0 and px <= leg.price
                )
                if hit_leg:
                    leg.triggered = True
                    base_qty = (
                        cur_pos.initial_quantity
                        if cur_pos.initial_quantity is not None
                        else abs(cur_pos.quantity)
                    )
                    exit_qty = round(min(abs(cur_pos.quantity), base_qty * leg.exit_pct), 8)
                    if exit_qty <= 0.0:
                        continue
                    executions.append(
                        self._close_position_fraction(
                            cur_pos,
                            exit_qty,
                            val_quote,
                            exit_reason=f"target_{leg.label}",
                            as_of=now,
                        )
                    )

            # Full take-profit fallback if still open
            if sym_u in self._positions:
                cur_pos = self._positions[sym_u]
                if cur_pos.take_profit is not None and not cur_pos.targets:
                    hit_tp = (cur_pos.quantity > 0 and px >= cur_pos.take_profit) or (
                        cur_pos.quantity < 0 and px <= cur_pos.take_profit
                    )
                    if hit_tp:
                        executions.append(
                            self._close_position_fraction(
                                cur_pos,
                                abs(cur_pos.quantity),
                                val_quote,
                                exit_reason="take_profit",
                                as_of=now,
                            )
                        )

        return executions

    def process_bar(
        self,
        bar: OHLCV,
        *,
        max_fill_qty: float | None = None,
    ) -> list[PaperExecutionRecord]:
        """Process one closed OHLCV bar with gap fills, fresh risk checks, and stop-first rules.

        Documents OHLCV limitations explicitly on every generated execution record.
        """
        with self._exec_lock:
            return self._process_bar_locked(bar, max_fill_qty=max_fill_qty)

    def _process_bar_locked(
        self,
        bar: OHLCV,
        *,
        max_fill_qty: float | None = None,
    ) -> list[PaperExecutionRecord]:
        for name, val in (
            ("open", bar.open),
            ("high", bar.high),
            ("low", bar.low),
            ("close", bar.close),
        ):
            if not _is_pos_finite(val):
                raise ValueError(f"Invalid OHLCV {name}={val!r} for {bar.symbol}")
        if bar.low > bar.high or bar.open < bar.low - 1e-8 or bar.open > bar.high + 1e-8:
            raise ValueError(f"Inconsistent OHLCV bounds for {bar.symbol}")
        if bar.close < bar.low - 1e-8 or bar.close > bar.high + 1e-8:
            raise ValueError(f"Inconsistent OHLCV close for {bar.symbol}")

        bar_ts = _to_utc(bar.timestamp)
        sym_u = bar.symbol.strip().upper()
        self.expire_stale_orders(as_of=bar_ts)
        executions: list[PaperExecutionRecord] = []

        bar_quote = Quote(
            symbol=sym_u,
            bid=0.0,
            ask=0.0,
            last=float(bar.close),
            volume=float(bar.volume),
            timestamp=bar_ts,
            source=bar.source or "ohlcv_bar",
        )

        # 1. Trigger eligible resting orders against bar OHLC
        for order in list(self._orders.values()):
            if order.symbol.upper() != sym_u:
                continue
            if order.status not in (PaperOrderStatus.OPEN, PaperOrderStatus.PARTIALLY_FILLED):
                continue
            if self._is_order_marketable(order, bar_quote, bar=bar):
                gap_px: float | None = None
                if order.order_type == "limit" and order.limit_price is not None:
                    if order.side == "buy" and bar.open <= order.limit_price:
                        gap_px = float(bar.open)
                    elif order.side == "sell" and bar.open >= order.limit_price:
                        gap_px = float(bar.open)
                elif order.order_type == "stop" and order.stop_price is not None:
                    if order.side == "buy" and bar.open >= order.stop_price:
                        gap_px = float(bar.open)
                    elif order.side == "sell" and bar.open <= order.stop_price:
                        gap_px = float(bar.open)
                    else:
                        gap_px = float(order.stop_price)
                try:
                    ex = self._execute_order_fill(
                        order,
                        bar_quote,
                        max_fill_qty=max_fill_qty,
                        gap_open_price=gap_px,
                        as_of=bar_ts,
                        revalidate_risk=True,
                        context_label="Resting-order bar fill",
                        simulation_note=OHLCV_FILL_LIMITATION_NOTE,
                    )
                    if ex is not None:
                        executions.append(ex)
                except RuntimeError as exc:
                    logger.warning("Bar-triggered order %s rejected: %s", order.order_id, exc)

        # 2. Check open position SL (gap-through & conservative stop-first!) then targets/TP
        pos = self._positions.get(sym_u)
        if pos is not None and pos.status == "open" and pos.quantity != 0:
            is_long = pos.quantity > 0
            # Check gap-through stop at open BEFORE ratcheting trailing stop with bar high/low
            if pos.stop_loss is not None:
                gap_sl = (is_long and bar.open <= pos.stop_loss) or (
                    not is_long and bar.open >= pos.stop_loss
                )
                if gap_sl:
                    executions.append(
                        self._close_position_fraction(
                            pos,
                            abs(pos.quantity),
                            bar_quote,
                            exit_reason="stop_loss_gap",
                            gap_open_price=float(bar.open),
                            as_of=bar_ts,
                            simulation_note=OHLCV_FILL_LIMITATION_NOTE,
                        )
                    )
                    return executions

            # Intrabar stop-loss check FIRST (conservative tie-breaking if both SL & TP touched!)
            if pos.stop_loss is not None:
                hit_sl = (is_long and bar.low <= pos.stop_loss) or (
                    not is_long and bar.high >= pos.stop_loss
                )
                if hit_sl:
                    executions.append(
                        self._close_position_fraction(
                            pos,
                            abs(pos.quantity),
                            bar_quote,
                            exit_reason="stop_loss",
                            gap_open_price=float(pos.stop_loss),
                            as_of=bar_ts,
                            simulation_note=OHLCV_FILL_LIMITATION_NOTE,
                        )
                    )
                    return executions

            # Check targets / take profit
            for leg in list(pos.targets):
                if leg.triggered or sym_u not in self._positions:
                    continue
                cur_pos = self._positions[sym_u]
                gap_tp = (is_long and bar.open >= leg.price) or (
                    not is_long and bar.open <= leg.price
                )
                hit_tp = (is_long and bar.high >= leg.price) or (
                    not is_long and bar.low <= leg.price
                )
                if gap_tp or hit_tp:
                    leg.triggered = True
                    base_qty = (
                        cur_pos.initial_quantity
                        if cur_pos.initial_quantity is not None
                        else abs(cur_pos.quantity)
                    )
                    exit_qty = round(min(abs(cur_pos.quantity), base_qty * leg.exit_pct), 8)
                    fill_anchor = float(bar.open) if gap_tp else float(leg.price)
                    executions.append(
                        self._close_position_fraction(
                            cur_pos,
                            exit_qty,
                            bar_quote,
                            exit_reason=f"target_{leg.label}",
                            gap_open_price=fill_anchor,
                            as_of=bar_ts,
                            simulation_note=OHLCV_FILL_LIMITATION_NOTE,
                        )
                    )

            if sym_u in self._positions:
                cur_pos = self._positions[sym_u]
                if cur_pos.take_profit is not None and not cur_pos.targets:
                    gap_tp = (is_long and bar.open >= cur_pos.take_profit) or (
                        not is_long and bar.open <= cur_pos.take_profit
                    )
                    hit_tp = (is_long and bar.high >= cur_pos.take_profit) or (
                        not is_long and bar.low <= cur_pos.take_profit
                    )
                    if gap_tp or hit_tp:
                        fill_anchor = float(bar.open) if gap_tp else float(cur_pos.take_profit)
                        executions.append(
                            self._close_position_fraction(
                                cur_pos,
                                abs(cur_pos.quantity),
                                bar_quote,
                                exit_reason="take_profit",
                                gap_open_price=fill_anchor,
                                as_of=bar_ts,
                                simulation_note=OHLCV_FILL_LIMITATION_NOTE,
                            )
                        )
                        return executions

            # Mark to market & ratchet trailing stop after surviving the bar
            if sym_u in self._positions:
                cur_pos = self._positions[sym_u]
                px = float(bar.close)
                cur_pos.current_price = px
                cur_pos.market_value = cur_pos.quantity * px
                cur_pos.unrealized_pnl = (px - cur_pos.avg_entry_price) * cur_pos.quantity
                cur_pos.provider_source = bar_quote.source
                cur_pos.last_quote_timestamp = bar_ts.isoformat()
                cur_pos.updated_at = bar_ts
                self._ratchet_trailing_stop(cur_pos, float(bar.high) if is_long else float(bar.low))
                if self._store:
                    self._store.save_position(cur_pos)

        return executions

    # ------------------------------------------------------------------
    # Reconciliation, Queries & Observability
    # ------------------------------------------------------------------

    def reconcile_portfolio(self) -> PaperReconciliationReport:
        """Verify cash/equity ledger consistency and order-to-execution fill totals."""
        now = datetime.now(UTC)
        positions_mv = sum(p.quantity * p.current_price for p in self._positions.values())
        unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        total_equity = self._cash + positions_mv
        expected_equity = (
            self._initial_cash
            + self._realized_pnl_gross
            + unrealized
            - self._total_fees_paid
        )
        discrepancy = total_equity - expected_equity

        fill_sums: dict[str, float] = {}
        for ex in self._executions:
            if ex.order_id.startswith("auto_"):
                continue
            fill_sums[ex.order_id] = round(fill_sums.get(ex.order_id, 0.0) + ex.filled_qty, 8)

        mismatches: list[str] = []
        for oid, order in self._orders.items():
            exec_sum = fill_sums.get(oid, 0.0)
            if abs(exec_sum - order.filled_qty) > 1e-6:
                mismatches.append(
                    f"Order {oid}: recorded filled_qty={order.filled_qty} != "
                    f"sum(executions)={exec_sum}"
                )

        warnings: list[str] = []
        if abs(discrepancy) > 1e-3:
            warnings.append(f"Equity discrepancy detected: {discrepancy:.6f}")

        open_orders = sum(
            1
            for o in self._orders.values()
            if o.status in (PaperOrderStatus.OPEN, PaperOrderStatus.PARTIALLY_FILLED)
        )
        pending = sum(
            1 for o in self._orders.values() if o.status == PaperOrderStatus.PENDING_APPROVAL
        )
        reconciled = abs(discrepancy) <= 1e-3 and not mismatches

        return PaperReconciliationReport(
            reconciled=reconciled,
            initial_cash=round(self._initial_cash, 6),
            cash=round(self._cash, 6),
            positions_market_value=round(positions_mv, 6),
            total_equity=round(total_equity, 6),
            expected_equity_from_ledger=round(expected_equity, 6),
            equity_discrepancy=round(discrepancy, 6),
            realized_pnl_total=round(self._realized_pnl_net, 6),
            unrealized_pnl_total=round(unrealized, 6),
            total_costs_paid=round(self._total_costs_paid, 6),
            open_positions_count=len(self._positions),
            open_orders_count=open_orders,
            pending_approvals_count=pending,
            order_fill_mismatches=mismatches,
            warnings=warnings,
            checked_at=now,
        )

    def get_performance_summary(self) -> PaperPerformanceSummary:
        """Return performance metrics and execution observability counters (None if undefined)."""
        positions_val = sum(p.quantity * p.current_price for p in self._positions.values())
        unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        total_equity = self._cash + positions_val
        ret_pct = ((total_equity - self._initial_cash) / self._initial_cash) * 100.0

        wins = [t.net_pnl for t in self._closed_trades if t.net_pnl > 0]
        losses = [t.net_pnl for t in self._closed_trades if t.net_pnl < 0]
        n_trades = len(self._closed_trades)

        win_rate_pct = (len(wins) / n_trades * 100.0) if n_trades > 0 else None
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else None
        expectancy = (
            (sum(t.net_pnl for t in self._closed_trades) / n_trades) if n_trades > 0 else None
        )
        avg_win = (gross_win / len(wins)) if wins else None
        avg_loss = (sum(losses) / len(losses)) if losses else None

        return PaperPerformanceSummary(
            initial_cash=round(self._initial_cash, 6),
            cash=round(self._cash, 6),
            positions_value=round(positions_val, 6),
            total_equity=round(total_equity, 6),
            total_return_pct=round(ret_pct, 6),
            realized_pnl=round(self._realized_pnl_net, 6),
            unrealized_pnl=round(unrealized, 6),
            total_costs_paid=round(self._total_costs_paid, 6),
            total_brokerage_fees=round(self._total_brokerage_fees, 6),
            total_exchange_fees=round(self._total_exchange_fees, 6),
            total_taxes=round(self._total_taxes, 6),
            total_slippage_cost=round(self._total_slippage_cost, 6),
            total_spread_cost=round(self._total_spread_cost, 6),
            closed_trades=n_trades,
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate_pct=round(win_rate_pct, 4) if win_rate_pct is not None else None,
            profit_factor=round(profit_factor, 4) if profit_factor is not None else None,
            expectancy_per_trade=round(expectancy, 4) if expectancy is not None else None,
            avg_win=round(avg_win, 4) if avg_win is not None else None,
            avg_loss=round(avg_loss, 4) if avg_loss is not None else None,
            orders_submitted=self._counters["orders_submitted"],
            orders_approved=self._counters["orders_approved"],
            orders_rejected=self._counters["orders_rejected"],
            orders_cancelled=self._counters["orders_cancelled"],
            orders_expired=self._counters["orders_expired"],
            fills_total=self._counters["fills_total"],
            partial_fills_count=self._counters["partial_fills_count"],
            provider_failures_count=self._counters["provider_failures_count"],
            execution_errors_count=self._counters["execution_errors_count"],
            recovery_events_count=self._counters["recovery_events_count"],
        )

    def get_order(self, order_id: str) -> PaperOrderRecord | None:
        return self._orders.get(order_id)

    def list_orders(
        self,
        *,
        status: PaperOrderStatus | None = None,
        symbol: str | None = None,
        limit: int = 200,
    ) -> list[PaperOrderRecord]:
        items = list(self._orders.values())
        if status is not None:
            items = [o for o in items if o.status == status]
        if symbol:
            s = symbol.strip().upper()
            items = [o for o in items if o.symbol.upper() == s]
        items.sort(key=lambda o: o.created_at, reverse=True)
        return items[: max(1, min(int(limit), 1000))]

    def list_executions(
        self,
        *,
        order_id: str | None = None,
        symbol: str | None = None,
        limit: int = 500,
    ) -> list[PaperExecutionRecord]:
        items = list(self._executions)
        if order_id:
            items = [e for e in items if e.order_id == order_id]
        if symbol:
            s = symbol.strip().upper()
            items = [e for e in items if e.symbol.upper() == s]
        return items[-max(1, min(int(limit), 2000)) :]

    def list_positions(
        self,
        *,
        include_closed: bool = False,
        symbol: str | None = None,
    ) -> list[PaperPositionRecord]:
        items = list(self._positions.values())
        if include_closed:
            items.extend(self._closed_positions)
        if symbol:
            s = symbol.strip().upper()
            items = [p for p in items if p.symbol.upper() == s]
        items.sort(key=lambda p: p.opened_at)
        return items

    def list_closed_trades(
        self,
        *,
        symbol: str | None = None,
        limit: int = 500,
    ) -> list[ClosedPaperTradeRecord]:
        items = list(self._closed_trades)
        if symbol:
            s = symbol.strip().upper()
            items = [t for t in items if t.symbol.upper() == s]
        items.sort(key=lambda t: t.closed_at, reverse=True)
        return items[: max(1, min(int(limit), 2000))]

    def list_audit(
        self,
        *,
        event_type: str | None = None,
        limit: int = 200,
    ) -> list[PaperAuditEvent]:
        items = list(self._audit)
        if event_type:
            items = [a for a in items if a.event_type == event_type]
        items.sort(key=lambda a: a.timestamp, reverse=True)
        return items[: max(1, min(int(limit), 1000))]
