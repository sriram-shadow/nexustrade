"""NexusTrade V2.3 — Isolated Virtual Seven-Sleeve Paper Ledger Engine.

Strictly paper-only, manual-approval-gated, SQLite-backed virtual ledger with:
  - Seven independent capital sleeves ($14,285.71 each, $0.03 rounding reserve = $100,000.00).
  - Zero cross-strategy duplicate suppression.
  - Zero cross-sleeve borrowing, zero negative cash, zero live broker execution paths.
  - Opposing virtual long/short positions preserved even when broker exposure nets.
  - Continuous mark-to-market short-notional cap (<= 100%) with automatic costed trims.
  - Configurable minimum free-cash operating reserve (default max($250, 5% of sleeve equity)).
  - Separate unencumbered cash-interest tracking (excluded from trading P&L / equity).
  - Portfolio emergency pause, manual resume, and kill switch (no permanent DD liquidation).
"""

from __future__ import annotations

import math
import sqlite3
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.virtual_sleeves.models import (
    DEFAULT_DB_PATH,
    SLEEVE_METADATA,
    BrokerNettedExposureRow,
    EquitySnapshot,
    OrderIntent,
    OrderSide,
    OrderType,
    ReconciliationReport,
    ShortTrimEventRecord,
    TrimTriggerReason,
    VirtualAuditEvent,
    VirtualClosedTradeRecord,
    VirtualExecutionFill,
    VirtualOrderRecord,
    VirtualOrderStatus,
    VirtualPortfolioState,
    VirtualPositionRecord,
    VirtualSleeveConfig,
    VirtualSleeveState,
)
from nexustrade.virtual_sleeves.store import VirtualSleeveStore


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _is_entry_intent(intent: OrderIntent) -> bool:
    return intent in ("enter_long", "enter_short")


def _expected_side_for_intent(intent: OrderIntent) -> OrderSide:
    if intent in ("enter_long", "exit_short", "auto_trim_short"):
        return "buy"
    return "sell"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class VirtualSevenSleeveEngine:
    """Authoritative engine for the isolated virtual seven-sleeve paper ledger."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        config: VirtualSleeveConfig | None = None,
        *,
        auto_initialize: bool = True,
    ) -> None:
        self._store = VirtualSleeveStore(db_path)
        self._config: VirtualSleeveConfig
        self._portfolio: VirtualPortfolioState
        self._sleeves: dict[str, VirtualSleeveState]
        self._positions: list[VirtualPositionRecord]

        if self._store.is_initialized():
            self.reload()
        elif auto_initialize:
            self.initialize(config or VirtualSleeveConfig())
        else:
            raise RuntimeError(
                f"Virtual sleeve ledger at {self._store.db_path} is not initialized."
            )

    @property
    def store(self) -> VirtualSleeveStore:
        return self._store

    @property
    def config(self) -> VirtualSleeveConfig:
        return self._config

    @property
    def portfolio_state(self) -> VirtualPortfolioState:
        return self._portfolio

    def reload(self) -> None:
        """Reload authoritative state from SQLite (for restart recovery)."""
        cfg = self._store.load_config()
        port = self._store.load_portfolio_state()
        if cfg is None or port is None:
            raise RuntimeError("Virtual sleeve ledger store is missing config or portfolio state.")
        self._config = cfg
        self._portfolio = port
        self._sleeves = self._store.load_sleeves()
        self._positions = self._store.load_positions()
        self._refresh_sleeve_aggregates_in_memory()

    def initialize(
        self,
        config: VirtualSleeveConfig,
        *,
        now: datetime | None = None,
    ) -> VirtualPortfolioState:
        """Initialize a brand-new isolated ledger. Fails if already initialized."""
        if self._store.is_initialized():
            raise RuntimeError(
                f"Ledger at {self._store.db_path} is already initialized; refusing to overwrite."
            )
        ts = _ensure_utc(now or _utc_now())
        rem = config.rounding_reserve_cash()
        portfolio = VirtualPortfolioState(
            created_at=ts,
            updated_at=ts,
            initial_capital=config.initial_capital,
            rounding_reserve_cash=rem,
            portfolio_paused=config.default_portfolio_paused,
            pause_reason=(
                "Initial infrastructure state — awaiting explicit approval to activate."
                if config.default_portfolio_paused
                else "Activated explicitly at initialization."
            ),
            paused_at=ts if config.default_portfolio_paused else None,
            paused_by="system_init",
            signal_processing_active=config.default_signal_processing_active,
            kill_switch_active=False,
        )
        sleeves: dict[str, VirtualSleeveState] = {}
        with self._store.transaction() as conn:
            self._store.save_config(conn, config)
            self._store.save_portfolio_state(conn, portfolio)
            for sid in config.sleeve_ids:
                meta = SLEEVE_METADATA.get(
                    sid,
                    {
                        "name": sid,
                        "direction": "long_short",
                        "description": "Virtual strategy sleeve.",
                    },
                )
                sl = VirtualSleeveState(
                    sleeve_id=sid,
                    strategy_name=meta["name"],
                    direction=meta["direction"],
                    description=meta["description"],
                    initial_capital=config.sleeve_initial_capital,
                    free_cash=config.sleeve_initial_capital,
                    peak_equity=config.sleeve_initial_capital,
                    min_free_cash_seen=config.sleeve_initial_capital,
                )
                sleeves[sid] = sl
                self._store.save_sleeve(conn, sl)
            self._store.save_audit(
                conn,
                VirtualAuditEvent(
                    event_id=_new_id("aud"),
                    timestamp=ts,
                    event_type="ledger_initialized",
                    severity="info",
                    message=(
                        f"Initialized V2.3 isolated 7-sleeve paper ledger "
                        f"(${config.initial_capital:,.2f}; "
                        f"7 × ${config.sleeve_initial_capital:,.2f} + ${rem:.2f} reserve; "
                        f"paused={portfolio.portfolio_paused}, paper_only=True)."
                    ),
                    details={
                        "sleeve_ids": list(config.sleeve_ids),
                        "min_free_cash_reserve_usd": config.min_free_cash_reserve_usd,
                        "min_free_cash_reserve_pct": config.min_free_cash_reserve_pct,
                        "short_cap_limit_pct": config.short_cap_limit_pct,
                        "manual_approval_required": True,
                    },
                ),
            )
        self._config = config
        self._portfolio = portfolio
        self._sleeves = sleeves
        self._positions = []
        return portfolio

    # ------------------------------------------------------------------
    # Safety & cross-sleeve isolation guards
    # ------------------------------------------------------------------

    def attempt_cross_sleeve_transfer(
        self,
        from_sleeve: str,
        to_sleeve: str,
        amount: float,
    ) -> None:
        """Explicitly forbidden: sleeves never lend or transfer cash to each other."""
        raise PermissionError(
            f"Cross-sleeve transfer/borrowing ({from_sleeve} -> {to_sleeve}, ${amount:,.2f}) "
            "is prohibited in NexusTrade V2.3."
        )

    def pause_portfolio(
        self,
        reason: str,
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualPortfolioState:
        """Emergency pause: blocks new entries and approvals; allows exits & risk trims."""
        ts = _ensure_utc(now or _utc_now())
        clean_reason = reason.strip() or "Manual emergency pause"
        self._portfolio.portfolio_paused = True
        self._portfolio.signal_processing_active = False
        self._portfolio.pause_reason = clean_reason
        self._portfolio.paused_at = ts
        self._portfolio.paused_by = actor
        self._portfolio.updated_at = ts
        try:
            with self._store.transaction() as conn:
                self._store.save_portfolio_state(conn, self._portfolio)
                self._store.save_audit(
                    conn,
                    VirtualAuditEvent(
                        event_id=_new_id("aud"),
                        timestamp=ts,
                        event_type="portfolio_paused",
                        severity="warning",
                        message=f"Portfolio paused by {actor}: {clean_reason}",
                    ),
                )
        except Exception:
            self.reload()
            raise
        return self._portfolio

    def resume_portfolio(
        self,
        actor: str = "operator",
        *,
        confirm: bool = False,
        now: datetime | None = None,
    ) -> VirtualPortfolioState:
        """Manual resume only. Blocked unless confirm=True and kill switch is inactive."""
        if not confirm:
            raise ValueError("Manual resume requires confirm=True.")
        if self._portfolio.kill_switch_active:
            raise PermissionError("Cannot resume portfolio while kill switch is active.")
        ts = _ensure_utc(now or _utc_now())
        self._portfolio.portfolio_paused = False
        self._portfolio.pause_reason = ""
        self._portfolio.paused_at = None
        self._portfolio.paused_by = actor
        self._portfolio.updated_at = ts
        try:
            with self._store.transaction() as conn:
                self._store.save_portfolio_state(conn, self._portfolio)
                self._store.save_audit(
                    conn,
                    VirtualAuditEvent(
                        event_id=_new_id("aud"),
                        timestamp=ts,
                        event_type="portfolio_resumed",
                        severity="info",
                        message=(
                            f"Portfolio manually resumed by {actor} "
                            "(signal processing still off)."
                        ),
                    ),
                )
        except Exception:
            self.reload()
            raise
        return self._portfolio

    def activate_kill_switch(
        self,
        reason: str,
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualPortfolioState:
        """Engage kill switch: pauses portfolio & cancels pending approval entry orders."""
        ts = _ensure_utc(now or _utc_now())
        clean_reason = reason.strip() or "Kill switch engaged"
        self._portfolio.kill_switch_active = True
        self._portfolio.kill_switch_reason = clean_reason
        self._portfolio.kill_switch_at = ts
        self._portfolio.portfolio_paused = True
        self._portfolio.signal_processing_active = False
        self._portfolio.pause_reason = f"Kill switch: {clean_reason}"
        self._portfolio.paused_at = ts
        self._portfolio.paused_by = actor
        self._portfolio.updated_at = ts
        cancelled = 0
        try:
            with self._store.transaction() as conn:
                self._store.save_portfolio_state(conn, self._portfolio)
                for order in self._store.load_orders():
                    if _is_entry_intent(order.intent) and order.status in (
                        VirtualOrderStatus.PENDING_APPROVAL,
                        VirtualOrderStatus.OPEN,
                        VirtualOrderStatus.PARTIALLY_FILLED,
                    ):
                        order.status = VirtualOrderStatus.CANCELLED
                        order.cancel_reason = f"Kill switch engaged: {clean_reason}"
                        self._store.save_order(conn, order)
                        cancelled += 1
                self._store.save_audit(
                    conn,
                    VirtualAuditEvent(
                        event_id=_new_id("aud"),
                        timestamp=ts,
                        event_type="kill_switch_activated",
                        severity="critical",
                        message=f"Kill switch activated by {actor}: {clean_reason}",
                        details={"cancelled_entry_orders": cancelled},
                    ),
                )
        except Exception:
            self.reload()
            raise
        return self._portfolio

    def reset_kill_switch(
        self,
        actor: str = "operator",
        *,
        confirm: bool = False,
        now: datetime | None = None,
    ) -> VirtualPortfolioState:
        """Clear kill switch while keeping portfolio paused for deliberate manual resume."""
        if not confirm:
            raise ValueError("Resetting kill switch requires confirm=True.")
        ts = _ensure_utc(now or _utc_now())
        self._portfolio.kill_switch_active = False
        self._portfolio.kill_switch_reason = None
        self._portfolio.kill_switch_at = None
        self._portfolio.pause_reason = (
            f"Kill switch cleared by {actor}; manual resume still required."
        )
        self._portfolio.updated_at = ts
        with self._store.transaction() as conn:
            self._store.save_portfolio_state(conn, self._portfolio)
            self._store.save_audit(
                conn,
                VirtualAuditEvent(
                    event_id=_new_id("aud"),
                    timestamp=ts,
                    event_type="kill_switch_reset",
                    severity="warning",
                    message=f"Kill switch cleared by {actor}; portfolio remains paused.",
                ),
            )
        return self._portfolio

    def pause_sleeve_entries(
        self,
        sleeve_id: str,
        reason: str,
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualSleeveState:
        sl = self._require_sleeve(sleeve_id)
        ts = _ensure_utc(now or _utc_now())
        sl.entry_paused = True
        sl.entry_pause_reason = reason.strip() or f"Paused by {actor}"
        with self._store.transaction() as conn:
            self._store.save_sleeve(conn, sl)
            self._store.save_audit(
                conn,
                VirtualAuditEvent(
                    event_id=_new_id("aud"),
                    timestamp=ts,
                    event_type="sleeve_entries_paused",
                    sleeve_id=sleeve_id,
                    severity="warning",
                    message=(
                        f"Sleeve {sleeve_id} entries paused by {actor}: {sl.entry_pause_reason}"
                    ),
                ),
            )
        return sl

    def resume_sleeve_entries(
        self,
        sleeve_id: str,
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualSleeveState:
        sl = self._require_sleeve(sleeve_id)
        ts = _ensure_utc(now or _utc_now())
        sl.entry_paused = False
        sl.entry_pause_reason = None
        with self._store.transaction() as conn:
            self._store.save_sleeve(conn, sl)
            self._store.save_audit(
                conn,
                VirtualAuditEvent(
                    event_id=_new_id("aud"),
                    timestamp=ts,
                    event_type="sleeve_entries_resumed",
                    sleeve_id=sleeve_id,
                    severity="info",
                    message=f"Sleeve {sleeve_id} entries manually resumed by {actor}.",
                ),
            )
        return sl

    # ------------------------------------------------------------------
    # Internal accounting helpers
    # ------------------------------------------------------------------

    def _require_sleeve(self, sleeve_id: str) -> VirtualSleeveState:
        if sleeve_id not in self._sleeves:
            raise KeyError(f"Unknown sleeve_id: {sleeve_id!r}")
        return self._sleeves[sleeve_id]

    def _positions_for(self, sleeve_id: str) -> list[VirtualPositionRecord]:
        return [p for p in self._positions if p.sleeve_id == sleeve_id]

    def _refresh_sleeve_aggregates_in_memory(self) -> None:
        for sid, sl in self._sleeves.items():
            pos_list = self._positions_for(sid)
            long_mv = sum(p.market_notional for p in pos_list if p.side == "long")
            short_not = sum(p.market_notional for p in pos_list if p.side == "short")
            long_unr = sum(p.unrealized_pnl for p in pos_list if p.side == "long")
            short_unr = sum(p.unrealized_pnl for p in pos_list if p.side == "short")
            sl.long_market_value = long_mv
            sl.short_notional = short_not
            sl.long_unrealized_pnl = long_unr
            sl.short_unrealized_pnl = short_unr
            sl.unrealized_pnl = long_unr + short_unr
            eq = sl.trading_equity
            sl.peak_equity = max(sl.peak_equity, eq)
            dd = ((sl.peak_equity - eq) / sl.peak_equity * 100.0) if sl.peak_equity > 0 else 0.0
            sl.current_drawdown_pct = max(dd, 0.0)
            sl.max_drawdown_pct = max(sl.max_drawdown_pct, sl.current_drawdown_pct)
            sl.min_free_cash_seen = min(sl.min_free_cash_seen, sl.free_cash)

    def _sleeve_short_pct(self, sid: str) -> float:
        sl = self._sleeves[sid]
        eq = sl.trading_equity
        return (sl.short_notional / eq * 100.0) if eq > 0 else 0.0

    def _total_trading_equity(self) -> float:
        return self._portfolio.rounding_reserve_cash + sum(
            sl.trading_equity for sl in self._sleeves.values()
        )

    def _total_cash_interest(self) -> float:
        return sum(sl.cash_interest_accrued for sl in self._sleeves.values())

    def _validate_entry_risk(
        self,
        sl: VirtualSleeveState,
        symbol: str,
        intent: OrderIntent,
        est_notional: float,
        est_cash_fees: float,
    ) -> tuple[str | None, str | None]:
        """Return (rejection_reason, counter_field) if entry breaches sleeve/portfolio rules."""
        if self._portfolio.kill_switch_active:
            return "kill_switch_active", "risk_blocks"
        if self._portfolio.portfolio_paused:
            return "portfolio_paused", "risk_blocks"
        if sl.entry_paused:
            return f"sleeve_entry_paused: {sl.entry_pause_reason or 'paused'}", "risk_blocks"
        if intent == "enter_short" and sl.direction == "long_only":
            return f"sleeve_{sl.sleeve_id}_is_long_only", "risk_blocks"

        pos_list = self._positions_for(sl.sleeve_id)
        desired_side = "long" if intent == "enter_long" else "short"
        if any(p.symbol == symbol and p.side == desired_side for p in pos_list):
            return "same_sleeve_position_already_open", "risk_blocks"
        if any(p.symbol == symbol and p.side != desired_side for p in pos_list):
            return "same_sleeve_opposing_position_open", "risk_blocks"
        if len(pos_list) >= self._config.max_positions_per_sleeve:
            return "sleeve_max_positions_reached", "risk_blocks"

        eq = sl.trading_equity
        if est_notional > eq * self._config.max_symbol_pct_of_sleeve + 1e-6:
            return (
                f"exceeds_max_symbol_pct ({self._config.max_symbol_pct_of_sleeve * 100:.1f}%)",
                "risk_blocks",
            )

        # Enforce strict operating free-cash reserve floor (never $0.01!)
        req_reserve = self._config.required_reserve_for(eq)
        post_free = sl.free_cash - (est_notional + est_cash_fees)
        if post_free < -1e-9:
            return (
                f"insufficient_free_cash (have ${sl.free_cash:,.2f}, "
                f"need ${est_notional + est_cash_fees:,.2f})",
                "reserve_blocks",
            )
        if post_free < req_reserve - 1e-6:
            return (
                f"below_min_free_cash_reserve (post ${post_free:,.2f} < "
                f"reserve ${req_reserve:,.2f})",
                "reserve_blocks",
            )

        # Continuous strict short-notional cap at entry
        if intent == "enter_short":
            cap_usd = eq * (self._config.short_cap_limit_pct / 100.0)
            if (
                sl.short_notional >= cap_usd - 1e-9
                or (sl.short_notional + est_notional) > cap_usd + 1e-6
            ):
                return (
                    f"short_notional_cap_exceeded "
                    f"(current ${sl.short_notional:,.2f} + ${est_notional:,.2f} > "
                    f"${cap_usd:,.2f})",
                    "short_cap_blocks",
                )
        return None, None

    def _compute_fill_costs(
        self,
        market: str,
        order_side: OrderSide,
        qty: float,
        reference_price: float,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Return (fill_px, comm, spread_cost, slip_cost, stt, fx, total_cash_fee)."""
        comm_r, half_spread_r, slip_r, stt_r, fx_r, _ = self._config.cost_model.scaled_rates(market)
        if order_side == "buy":
            fill_px = reference_price * (1.0 + half_spread_r + slip_r)
        else:
            fill_px = reference_price * (1.0 - half_spread_r - slip_r)
        notional = qty * fill_px
        comm = notional * comm_r
        stt = notional * stt_r
        fx = notional * fx_r
        spread_cost = qty * reference_price * half_spread_r
        slip_cost = qty * reference_price * slip_r
        total_cash_fee = comm + stt + fx
        return fill_px, comm, spread_cost, slip_cost, stt, fx, total_cash_fee

    def _record_audit(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        message: str,
        *,
        timestamp: datetime,
        sleeve_id: str | None = None,
        symbol: str | None = None,
        severity: str = "info",
        details: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> bool:
        return self._store.save_audit(
            conn,
            VirtualAuditEvent(
                event_id=_new_id("aud"),
                timestamp=timestamp,
                event_type=event_type,
                sleeve_id=sleeve_id,
                symbol=symbol,
                severity=severity,  # type: ignore[arg-type]
                message=message,
                details=details or {},
                idempotency_key=idempotency_key,
            ),
        )

    # ------------------------------------------------------------------
    # Order lifecycle (manual approval mandatory; never fills at signal close)
    # ------------------------------------------------------------------

    def submit_signal_order(
        self,
        *,
        sleeve_id: str,
        symbol: str,
        market: str,
        intent: OrderIntent,
        qty: float,
        reference_price: float,
        signal_time: datetime,
        order_time: datetime | None = None,
        order_type: OrderType = "market",
        limit_price: float | None = None,
        stop_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        max_hold_bars: int | None = None,
        fractional: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> VirtualOrderRecord:
        """Create a simulated paper order in PENDING_APPROVAL (or REJECTED if invalid).

        Cross-strategy duplicate suppression is intentionally DISABLED: independent
        sleeves may submit orders for the same symbol concurrently.
        """
        sl = self._require_sleeve(sleeve_id)
        sig_ts = _ensure_utc(signal_time)
        ord_ts = _ensure_utc(order_time or sig_ts)
        if ord_ts < sig_ts:
            raise ValueError("order_time must be >= signal_time (no lookahead allowed).")

        side = _expected_side_for_intent(intent)
        meta = dict(metadata or {})
        meta.setdefault("reference_price", reference_price)
        order = VirtualOrderRecord(
            order_id=_new_id("ord"),
            sleeve_id=sleeve_id,
            symbol=symbol.upper().strip(),
            market=market,
            side=side,
            intent=intent,
            order_type=order_type,
            fractional=fractional,
            requested_qty=qty,
            remaining_qty=max(qty, 0.0),
            limit_price=limit_price,
            stop_price=stop_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            max_hold_bars=max_hold_bars,
            status=VirtualOrderStatus.PENDING_APPROVAL,
            signal_time=sig_ts,
            order_time=ord_ts,
            metadata=meta,
        )

        reject_reason: str | None = None
        counter_field: str | None = None
        if not math.isfinite(qty) or qty <= 0:
            reject_reason, counter_field = "invalid_quantity", "risk_blocks"
        elif not fractional and abs(qty - round(qty)) > 1e-9:
            reject_reason, counter_field = "fractional_qty_not_allowed_for_symbol", "risk_blocks"
        elif not math.isfinite(reference_price) or reference_price <= 0:
            reject_reason, counter_field = "invalid_reference_price", "risk_blocks"
        elif order_type == "limit" and (
            limit_price is None or not math.isfinite(limit_price) or limit_price <= 0
        ):
            reject_reason, counter_field = "invalid_limit_price", "risk_blocks"
        elif stop_loss is not None and (
            not math.isfinite(stop_loss)
            or stop_loss <= 0
            or (intent == "enter_long" and stop_loss >= reference_price)
            or (intent == "enter_short" and stop_loss <= reference_price)
        ):
            reject_reason, counter_field = "invalid_stop_loss", "risk_blocks"
        elif take_profit is not None and (
            not math.isfinite(take_profit)
            or take_profit <= 0
            or (intent == "enter_long" and take_profit <= reference_price)
            or (intent == "enter_short" and take_profit >= reference_price)
        ):
            reject_reason, counter_field = "invalid_take_profit", "risk_blocks"
        elif _is_entry_intent(intent):
            # Reject duplicate pending/open entry for the exact SAME sleeve+symbol only.
            # Cross-sleeve duplicate suppression remains strictly DISABLED.
            same_sleeve_active = any(
                o.sleeve_id == sleeve_id
                and o.symbol == order.symbol
                and _is_entry_intent(o.intent)
                and o.status
                in (
                    VirtualOrderStatus.PENDING_APPROVAL,
                    VirtualOrderStatus.OPEN,
                    VirtualOrderStatus.PARTIALLY_FILLED,
                )
                for o in self._store.load_orders()
            )
            if same_sleeve_active:
                reject_reason, counter_field = "same_sleeve_active_order_exists", "risk_blocks"
            else:
                fill_px, _, _, _, _, _, cash_fee = self._compute_fill_costs(
                    market, side, qty, reference_price
                )
                reject_reason, counter_field = self._validate_entry_risk(
                    sl, order.symbol, intent, qty * fill_px, cash_fee
                )
        elif intent in ("exit_long", "exit_short"):
            target_side = "long" if intent == "exit_long" else "short"
            matching = [
                p
                for p in self._positions_for(sleeve_id)
                if p.symbol == order.symbol and p.side == target_side
            ]
            if not matching:
                reject_reason = f"no_open_{target_side}_position_to_exit"
            elif qty > sum(p.qty for p in matching) + 1e-9:
                reject_reason = "exit_qty_exceeds_open_position"

        with self._store.transaction() as conn:
            if reject_reason is not None:
                order.status = VirtualOrderStatus.REJECTED
                order.rejection_reason = reject_reason
                if counter_field == "short_cap_blocks":
                    sl.short_cap_blocks += 1
                elif counter_field == "reserve_blocks":
                    sl.reserve_blocks += 1
                elif counter_field == "risk_blocks":
                    sl.risk_blocks += 1
                self._store.save_sleeve(conn, sl)
                self._record_audit(
                    conn,
                    "order_rejected",
                    f"Order {order.order_id} ({sleeve_id} {intent} {order.symbol}) "
                    f"rejected: {reject_reason}",
                    timestamp=ord_ts,
                    sleeve_id=sleeve_id,
                    symbol=order.symbol,
                    severity="warning",
                )
            else:
                self._record_audit(
                    conn,
                    "order_submitted_pending_approval",
                    f"Simulated order {order.order_id} ({sleeve_id} {intent} {qty:g} "
                    f"{order.symbol}) awaiting manual approval.",
                    timestamp=ord_ts,
                    sleeve_id=sleeve_id,
                    symbol=order.symbol,
                    severity="info",
                )
            self._store.save_order(conn, order)
        return order

    def approve_order(
        self,
        order_id: str,
        approved_by: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualOrderRecord:
        """Manually approve a PENDING_APPROVAL order -> OPEN."""
        ts = _ensure_utc(now or _utc_now())
        order = self._find_order(order_id)
        if order.status != VirtualOrderStatus.PENDING_APPROVAL:
            raise ValueError(
                f"Order {order_id} cannot be approved from status {order.status.value!r}."
            )
        if _is_entry_intent(order.intent):
            if self._portfolio.kill_switch_active:
                raise PermissionError("Cannot approve entry order while kill switch is active.")
            if self._portfolio.portfolio_paused:
                raise PermissionError("Cannot approve entry order while portfolio is paused.")
            sl = self._require_sleeve(order.sleeve_id)
            if sl.entry_paused:
                raise PermissionError(f"Cannot approve entry order: sleeve {sl.sleeve_id} paused.")
            ref_px = order.limit_price or float(order.metadata.get("reference_price", 0.0))
            if ref_px > 0:
                fill_px, _, _, _, _, _, cash_fee = self._compute_fill_costs(
                    order.market, order.side, order.requested_qty, ref_px
                )
                rej, _ = self._validate_entry_risk(
                    sl, order.symbol, order.intent, order.requested_qty * fill_px, cash_fee
                )
                if rej is not None:
                    raise PermissionError(f"Cannot approve entry order {order_id}: {rej}")
            else:
                desired_side = "long" if order.intent == "enter_long" else "short"
                if any(
                    p.symbol == order.symbol and p.side == desired_side
                    for p in self._positions_for(sl.sleeve_id)
                ):
                    raise PermissionError(
                        f"Cannot approve entry order {order_id}: same_sleeve_position_already_open"
                    )

        order.status = VirtualOrderStatus.OPEN
        order.approved_by = approved_by
        order.approved_at = ts
        with self._store.transaction() as conn:
            self._store.save_order(conn, order)
            self._record_audit(
                conn,
                "order_approved",
                f"Order {order.order_id} manually approved by {approved_by}.",
                timestamp=ts,
                sleeve_id=order.sleeve_id,
                symbol=order.symbol,
            )
        return order

    def reject_order(
        self,
        order_id: str,
        reason: str = "Manually rejected",
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualOrderRecord:
        ts = _ensure_utc(now or _utc_now())
        order = self._find_order(order_id)
        if order.status not in (
            VirtualOrderStatus.PENDING_APPROVAL,
            VirtualOrderStatus.OPEN,
        ):
            raise ValueError(
                f"Order {order_id} cannot be rejected from status {order.status.value!r}."
            )
        order.status = VirtualOrderStatus.REJECTED
        order.rejection_reason = f"{reason} (by {actor})"
        with self._store.transaction() as conn:
            self._store.save_order(conn, order)
            self._record_audit(
                conn,
                "order_rejected",
                f"Order {order.order_id} rejected by {actor}: {reason}",
                timestamp=ts,
                sleeve_id=order.sleeve_id,
                symbol=order.symbol,
                severity="warning",
            )
        return order

    def cancel_order(
        self,
        order_id: str,
        reason: str = "Manually cancelled",
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> VirtualOrderRecord:
        ts = _ensure_utc(now or _utc_now())
        order = self._find_order(order_id)
        if order.status not in (
            VirtualOrderStatus.PENDING_APPROVAL,
            VirtualOrderStatus.OPEN,
            VirtualOrderStatus.PARTIALLY_FILLED,
        ):
            raise ValueError(
                f"Order {order_id} cannot be cancelled from status {order.status.value!r}."
            )
        order.status = VirtualOrderStatus.CANCELLED
        order.cancel_reason = f"{reason} (by {actor})"
        with self._store.transaction() as conn:
            self._store.save_order(conn, order)
            self._record_audit(
                conn,
                "order_cancelled",
                f"Order {order.order_id} cancelled by {actor}: {reason}",
                timestamp=ts,
                sleeve_id=order.sleeve_id,
                symbol=order.symbol,
            )
        return order

    def _find_order(self, order_id: str) -> VirtualOrderRecord:
        for order in self._store.load_orders():
            if order.order_id == order_id:
                return order
        raise KeyError(f"Unknown order_id: {order_id!r}")

    def execute_order_fill(
        self,
        order_id: str,
        *,
        market_price: float,
        fill_time: datetime,
        available_volume: float | None = None,
        bar_open: float | None = None,
        simulate_gap: bool = False,
        force_partial_qty: float | None = None,
        fail_reason: str | None = None,
        reject_on_failure: bool = False,
    ) -> VirtualExecutionFill | None:
        """Simulate executing an OPEN or PARTIALLY_FILLED approved order.

        Enforces:
          - fill_time strictly > signal_time (never assumes fill at signal close!).
          - Manual approval already granted (status must be OPEN or PARTIALLY_FILLED).
          - Partial fills via available_volume participation cap or force_partial_qty.
          - Market gaps via bar_open when simulate_gap=True.
          - Explicit failure simulation without mutating cash or positions.
          - Full V2.2.1 transaction costs, reserve floor, and short-cap protection.
        """
        order = self._find_order(order_id)
        sl = self._require_sleeve(order.sleeve_id)
        f_ts = _ensure_utc(fill_time)

        if order.status not in (VirtualOrderStatus.OPEN, VirtualOrderStatus.PARTIALLY_FILLED):
            raise PermissionError(
                f"Order {order_id} is {order.status.value!r}; manual approval required before fill."
            )
        if f_ts <= order.signal_time:
            raise ValueError(
                "fill_time must be strictly after signal_time "
                "(cannot assume fill at historical signal close)."
            )
        if f_ts < order.order_time:
            raise ValueError("fill_time cannot precede order_time.")

        # Simulated broker/venue execution failure
        if fail_reason is not None:
            with self._store.transaction() as conn:
                if reject_on_failure:
                    order.status = VirtualOrderStatus.REJECTED
                    order.rejection_reason = f"simulated_execution_failure: {fail_reason}"
                    self._store.save_order(conn, order)
                self._record_audit(
                    conn,
                    "execution_failed",
                    f"Simulated execution failed for {order.order_id}: {fail_reason}",
                    timestamp=f_ts,
                    sleeve_id=order.sleeve_id,
                    symbol=order.symbol,
                    severity="warning",
                    details={"reject_on_failure": reject_on_failure},
                )
            return None

        if not math.isfinite(market_price) or market_price <= 0:
            raise ValueError("market_price must be finite and positive.")

        # Reference price & gap handling
        ref_px = market_price
        gap_applied = False
        if simulate_gap and bar_open is not None and math.isfinite(bar_open) and bar_open > 0:
            ref_px = bar_open
            gap_applied = abs(bar_open - market_price) > 1e-9

        # Limit order marketability check
        if order.order_type == "limit" and order.limit_price is not None:
            if order.side == "buy" and ref_px > order.limit_price:
                return None
            if order.side == "sell" and ref_px < order.limit_price:
                return None

        # Determine fill quantity (supporting partial fills)
        fill_qty = order.remaining_qty
        if force_partial_qty is not None:
            if not math.isfinite(force_partial_qty) or force_partial_qty <= 0:
                raise ValueError("force_partial_qty must be positive and finite.")
            fill_qty = min(fill_qty, force_partial_qty)
        elif available_volume is not None:
            if available_volume <= 0:
                return None
            cap_q = available_volume * self._config.cost_model.max_volume_participation_pct
            if not order.fractional:
                cap_q = float(int(cap_q))
            if cap_q <= 0:
                return None
            fill_qty = min(fill_qty, cap_q)

        if not order.fractional:
            fill_qty = float(int(fill_qty))
        if fill_qty <= 0:
            return None

        fill_px, comm, spread_c, slip_c, stt, fx, cash_fees = self._compute_fill_costs(
            order.market, order.side, fill_qty, ref_px
        )
        is_partial = fill_qty < order.remaining_qty - 1e-9

        try:
            with self._store.transaction() as conn:
                if _is_entry_intent(order.intent):
                    notional = fill_qty * fill_px
                    # For subsequent partial fills of the same order, allow adding to that leg.
                    pos_list = self._positions_for(sl.sleeve_id)
                    desired_side = "long" if order.intent == "enter_long" else "short"
                    existing_same = [
                        p for p in pos_list if p.symbol == order.symbol and p.side == desired_side
                    ]
                    is_partial_continuation = bool(
                        order.filled_qty > 0 and existing_same
                    )
                    if is_partial_continuation:
                        rej, cfield = self._validate_partial_entry_continuation(
                            sl,
                            order.intent,
                            notional,
                            cash_fees,
                            existing_notional=existing_same[0].market_notional,
                        )
                    else:
                        rej, cfield = self._validate_entry_risk(
                            sl, order.symbol, order.intent, notional, cash_fees
                        )
                    if rej is not None:
                        order.status = VirtualOrderStatus.REJECTED
                        order.rejection_reason = rej
                        if cfield == "short_cap_blocks":
                            sl.short_cap_blocks += 1
                        elif cfield == "reserve_blocks":
                            sl.reserve_blocks += 1
                        elif cfield == "risk_blocks":
                            sl.risk_blocks += 1
                        self._store.save_order(conn, order)
                        self._store.save_sleeve(conn, sl)
                        self._record_audit(
                            conn,
                            "order_rejected_at_fill",
                            f"Order {order.order_id} rejected at fill time: {rej}",
                            timestamp=f_ts,
                            sleeve_id=sl.sleeve_id,
                            symbol=order.symbol,
                            severity="warning",
                        )
                        return None

                    sl.free_cash -= notional + cash_fees
                    if desired_side == "short":
                        sl.locked_collateral += notional
                        coll_add = notional
                    else:
                        coll_add = 0.0
                    sl.cost_base_total += comm + spread_c + slip_c
                    sl.cost_india_stt_total += stt
                    sl.cost_fx_total += fx

                    if existing_same:
                        pos = existing_same[0]
                        new_qty = pos.qty + fill_qty
                        pos.avg_entry_price = (
                            (pos.avg_entry_price * pos.qty) + (fill_px * fill_qty)
                        ) / new_qty
                        pos.raw_entry_price = (
                            (pos.raw_entry_price * pos.qty) + (ref_px * fill_qty)
                        ) / new_qty
                        pos.qty = new_qty
                        pos.initial_qty += fill_qty
                        pos.current_price = ref_px
                        pos.collateral_locked += coll_add
                        pos.entry_comm += comm
                        pos.entry_spread += spread_c
                        pos.entry_slip += slip_c
                        pos.entry_stt += stt
                        pos.entry_fx += fx
                        pos.updated_at = f_ts
                    else:
                        pos = VirtualPositionRecord(
                            position_id=_new_id("pos"),
                            sleeve_id=sl.sleeve_id,
                            symbol=order.symbol,
                            market=order.market,
                            side=desired_side,  # type: ignore[arg-type]
                            qty=fill_qty,
                            initial_qty=fill_qty,
                            fractional=order.fractional,
                            raw_entry_price=ref_px,
                            avg_entry_price=fill_px,
                            current_price=ref_px,
                            collateral_locked=coll_add,
                            entry_comm=comm,
                            entry_spread=spread_c,
                            entry_slip=slip_c,
                            entry_stt=stt,
                            entry_fx=fx,
                            stop_loss=order.stop_loss,
                            take_profit=order.take_profit,
                            max_hold_bars=order.max_hold_bars,
                            entry_signal_time=order.signal_time,
                            entry_order_time=order.order_time,
                            entry_fill_time=f_ts,
                            updated_at=f_ts,
                        )
                        self._positions.append(pos)
                    self._store.save_position(conn, pos)
                    realized_gross = 0.0
                    realized_net = 0.0
                else:
                    target_side = "long" if order.intent == "exit_long" else "short"
                    pos_list = [
                        p
                        for p in self._positions_for(sl.sleeve_id)
                        if p.symbol == order.symbol and p.side == target_side
                    ]
                    if not pos_list:
                        order.status = VirtualOrderStatus.REJECTED
                        order.rejection_reason = f"no_open_{target_side}_position_to_exit"
                        self._store.save_order(conn, order)
                        return None
                    pos = pos_list[0]
                    actual_qty = min(fill_qty, pos.qty)
                    if actual_qty != fill_qty:
                        fill_qty = actual_qty
                        fill_px, comm, spread_c, slip_c, stt, fx, cash_fees = (
                            self._compute_fill_costs(
                                order.market, order.side, fill_qty, ref_px
                            )
                        )
                    realized_gross, realized_net = self._close_position_slice_in_tx(
                        conn,
                        sl,
                        pos,
                        close_qty=fill_qty,
                        raw_px=ref_px,
                        fill_px=fill_px,
                        ex_comm=comm,
                        ex_spread=spread_c,
                        ex_slip=slip_c,
                        ex_stt=stt,
                        ex_fx=fx,
                        ex_cash_fees=cash_fees,
                        fill_time=f_ts,
                        exit_reason=str(order.metadata.get("exit_reason", order.intent)),
                    )

                # Update order state
                prev_filled = order.filled_qty
                new_filled = prev_filled + fill_qty
                order.avg_fill_price = (
                    ((order.avg_fill_price or 0.0) * prev_filled) + (fill_px * fill_qty)
                ) / new_filled
                order.filled_qty = new_filled
                order.remaining_qty = max(order.requested_qty - new_filled, 0.0)
                if order.remaining_qty < 1e-9:
                    order.remaining_qty = 0.0
                    order.status = VirtualOrderStatus.FILLED
                    is_partial = False
                else:
                    order.status = VirtualOrderStatus.PARTIALLY_FILLED
                    is_partial = True
                if order.first_fill_time is None:
                    order.first_fill_time = f_ts
                order.last_fill_time = f_ts
                order.total_tx_cost += comm + spread_c + slip_c + stt + fx

                fill = VirtualExecutionFill(
                    fill_id=_new_id("fill"),
                    order_id=order.order_id,
                    sleeve_id=order.sleeve_id,
                    symbol=order.symbol,
                    market=order.market,
                    side=order.side,
                    intent=order.intent,
                    qty=fill_qty,
                    remaining_qty_after=order.remaining_qty,
                    reference_price=ref_px,
                    fill_price=fill_px,
                    is_partial=is_partial,
                    gap_applied=gap_applied,
                    commission_cost=comm,
                    spread_cost=spread_c,
                    slippage_cost=slip_c,
                    india_stt_cost=stt,
                    fx_conv_cost=fx,
                    total_tx_cost=comm + spread_c + slip_c + stt + fx,
                    realized_pnl_gross=realized_gross,
                    realized_pnl_net=realized_net,
                    signal_time=order.signal_time,
                    order_time=order.order_time,
                    fill_time=f_ts,
                    note=(
                        "Simulated gap fill (no live broker order)."
                        if gap_applied
                        else "Simulated paper fill — not a live broker execution."
                    ),
                )
                self._refresh_sleeve_aggregates_in_memory()
                self._store.save_order(conn, order)
                self._store.save_execution(conn, fill)
                self._store.save_sleeve(conn, sl)
                self._record_audit(
                    conn,
                    "order_partially_filled" if is_partial else "order_filled",
                    f"Simulated {'partial ' if is_partial else ''}fill {fill.fill_id}: "
                    f"{sl.sleeve_id} {order.intent} {fill_qty:g} {order.symbol} @ ${fill_px:,.4f}"
                    + (" [GAP]" if gap_applied else ""),
                    timestamp=f_ts,
                    sleeve_id=sl.sleeve_id,
                    symbol=order.symbol,
                )
        except Exception:
            self.reload()
            raise
        return fill

    def _validate_partial_entry_continuation(
        self,
        sl: VirtualSleeveState,
        intent: OrderIntent,
        add_notional: float,
        add_cash_fees: float,
        *,
        existing_notional: float = 0.0,
    ) -> tuple[str | None, str | None]:
        """Validate subsequent partial fill of an already-open entry order."""
        if self._portfolio.kill_switch_active:
            return "kill_switch_active", "risk_blocks"
        if self._portfolio.portfolio_paused:
            return "portfolio_paused", "risk_blocks"
        if sl.entry_paused:
            return f"sleeve_entry_paused: {sl.entry_pause_reason or 'paused'}", "risk_blocks"
        eq = sl.trading_equity
        if (existing_notional + add_notional) > eq * self._config.max_symbol_pct_of_sleeve + 1e-6:
            return (
                f"exceeds_max_symbol_pct ({self._config.max_symbol_pct_of_sleeve * 100:.1f}%)",
                "risk_blocks",
            )
        req_reserve = self._config.required_reserve_for(eq)
        post_free = sl.free_cash - (add_notional + add_cash_fees)
        if post_free < -1e-9:
            return "insufficient_free_cash", "reserve_blocks"
        if post_free < req_reserve - 1e-6:
            return (
                f"below_min_free_cash_reserve (post ${post_free:,.2f} < "
                f"reserve ${req_reserve:,.2f})",
                "reserve_blocks",
            )
        if intent == "enter_short":
            cap_usd = eq * (self._config.short_cap_limit_pct / 100.0)
            if (sl.short_notional + add_notional) > cap_usd + 1e-6:
                return "short_notional_cap_exceeded", "short_cap_blocks"
        return None, None

    def _close_position_slice_in_tx(
        self,
        conn: sqlite3.Connection,
        sl: VirtualSleeveState,
        pos: VirtualPositionRecord,
        *,
        close_qty: float,
        raw_px: float,
        fill_px: float,
        ex_comm: float,
        ex_spread: float,
        ex_slip: float,
        ex_stt: float,
        ex_fx: float,
        ex_cash_fees: float,
        fill_time: datetime,
        exit_reason: str,
    ) -> tuple[float, float]:
        full_qty = pos.qty
        frac = min(close_qty / full_qty, 1.0)
        qty = full_qty if abs(close_qty - full_qty) < 1e-9 else close_qty

        en_comm_s = pos.entry_comm * frac
        en_spread_s = pos.entry_spread * frac
        en_slip_s = pos.entry_slip * frac
        en_stt_s = pos.entry_stt * frac
        en_fx_s = pos.entry_fx * frac
        borrow_s = pos.accrued_borrow * frac
        coll_s = pos.collateral_locked * frac

        if pos.side == "long":
            sl.free_cash += qty * fill_px - ex_cash_fees
            g_after_slip = (fill_px - pos.avg_entry_price) * qty
            raw_gross = (raw_px - pos.raw_entry_price) * qty
        else:
            sl.locked_collateral -= coll_s
            if abs(sl.locked_collateral) < 1e-9:
                sl.locked_collateral = 0.0
            g_after_slip = (pos.avg_entry_price - fill_px) * qty
            sl.free_cash += coll_s + g_after_slip - ex_cash_fees
            raw_gross = (pos.raw_entry_price - raw_px) * qty

        sl.cost_base_total += ex_comm + ex_spread + ex_slip
        sl.cost_india_stt_total += ex_stt
        sl.cost_fx_total += ex_fx

        base_cost = en_comm_s + en_spread_s + en_slip_s + ex_comm + ex_spread + ex_slip
        stt_total = en_stt_s + ex_stt
        fx_total = en_fx_s + ex_fx
        # Borrow fee already deducted daily from free_cash; include in net_pnl for reconciliation.
        net_pnl = g_after_slip - en_comm_s - en_stt_s - en_fx_s - ex_cash_fees - borrow_s

        sl.realized_trading_pnl += net_pnl
        sl.trade_count += 1
        if net_pnl > 0:
            sl.win_count += 1

        trade = VirtualClosedTradeRecord(
            trade_id=_new_id("trd"),
            position_id=pos.position_id,
            sleeve_id=sl.sleeve_id,
            symbol=pos.symbol,
            market=pos.market,
            side=pos.side,
            qty=qty,
            raw_entry_price=pos.raw_entry_price,
            avg_entry_price=pos.avg_entry_price,
            raw_exit_price=raw_px,
            exit_fill_price=fill_px,
            gross_pnl=raw_gross,
            base_cost=base_cost,
            india_stt_cost=stt_total,
            fx_conv_cost=fx_total,
            borrow_cost=borrow_s,
            total_cost=base_cost + stt_total + fx_total + borrow_s,
            net_pnl=net_pnl,
            exit_reason=exit_reason,
            entry_signal_time=pos.entry_signal_time,
            entry_order_time=pos.entry_order_time,
            entry_fill_time=pos.entry_fill_time,
            exit_fill_time=fill_time,
        )
        self._store.save_closed_trade(conn, trade)

        if qty >= full_qty - 1e-9:
            self._positions.remove(pos)
            self._store.delete_position(conn, pos.position_id)
        else:
            pos.qty = full_qty - qty
            pos.collateral_locked -= coll_s
            pos.entry_comm -= en_comm_s
            pos.entry_spread -= en_spread_s
            pos.entry_slip -= en_slip_s
            pos.entry_stt -= en_stt_s
            pos.entry_fx -= en_fx_s
            pos.accrued_borrow -= borrow_s
            pos.updated_at = fill_time
            self._store.save_position(conn, pos)

        return raw_gross, net_pnl

    # ------------------------------------------------------------------
    # Daily mark-to-market, borrow accrual, continuous short-cap trim & cash yield
    # ------------------------------------------------------------------

    def mark_to_market(
        self,
        prices: dict[str, float],
        *,
        as_of: datetime | None = None,
        accrue_short_borrow: bool = True,
        tbill_annual_rate: float | None = None,
        record_snapshot: bool = True,
    ) -> list[ShortTrimEventRecord]:
        """Run daily EOD mark-to-market, borrow fees, auto short-cap trim, and cash yield."""
        ts = _ensure_utc(as_of or _utc_now())
        if tbill_annual_rate is not None:
            if not math.isfinite(tbill_annual_rate) or tbill_annual_rate < 0:
                raise ValueError("tbill_annual_rate must be finite and >= 0")
            self._portfolio.last_tbill_annual_rate = float(tbill_annual_rate)
        rate = self._portfolio.last_tbill_annual_rate
        daily_tbill = rate / 252.0
        accrual_date = ts.date().isoformat()
        already_accrued_today = self._portfolio.last_accrual_date == accrual_date

        trims: list[ShortTrimEventRecord] = []
        accrued_interest_total = 0.0
        accrued_interest_entry_ids: list[str] = []
        try:
            with self._store.transaction() as conn:
                # 1) Mark open virtual positions (never netting opposing legs!)
                for pos in self._positions:
                    if pos.symbol in prices:
                        px = float(prices[pos.symbol])
                        if not math.isfinite(px) or px <= 0:
                            raise ValueError(f"Invalid mark price for {pos.symbol}: {px}")
                        pos.current_price = px
                        pos.updated_at = ts
                        self._store.save_position(conn, pos)

                # 2) Accrue daily short-borrow / overnight funding fee (once per date!)
                if accrue_short_borrow and not already_accrued_today:
                    for pos in self._positions:
                        if pos.side == "short":
                            sl = self._sleeves[pos.sleeve_id]
                            _, _, _, _, _, borrow_pa = self._config.cost_model.scaled_rates(
                                pos.market
                            )
                            b_fee = pos.market_notional * (borrow_pa / 252.0)
                            pos.accrued_borrow += b_fee
                            sl.free_cash -= b_fee
                            sl.cost_short_borrow_total += b_fee
                            self._store.save_position(conn, pos)

                self._refresh_sleeve_aggregates_in_memory()

                # 3) Continuous short-exposure cap & negative-cash auto-trim (never borrow!)
                limit_pct = self._config.short_cap_limit_pct
                target_frac = self._config.short_cap_trim_target_pct / 100.0
                for sid in self._config.sleeve_ids:
                    sl = self._sleeves[sid]
                    pre_pct = self._sleeve_short_pct(sid)
                    sl.max_short_pre_trim_pct = max(sl.max_short_pre_trim_pct, pre_pct)

                    guard = 0
                    while (
                        (
                            sl.short_notional > 0
                            and (sl.trading_equity <= 0 or self._sleeve_short_pct(sid) > limit_pct)
                        )
                        or sl.free_cash < -1e-9
                    ) and guard < 25:
                        guard += 1
                        shorts = [p for p in self._positions_for(sid) if p.side == "short"]
                        if not shorts:
                            break
                        shorts.sort(key=lambda p: p.market_notional, reverse=True)
                        target = shorts[0]
                        mk = target.current_price
                        eq_now = sl.trading_equity
                        sh_now = sl.short_notional
                        pre_short_pct_now = (sh_now / eq_now * 100.0) if eq_now > 0 else 999.99
                        pre_free = sl.free_cash
                        trigger: TrimTriggerReason = (
                            "negative_cash_guard"
                            if pre_free < -1e-9
                            else "short_cap_breach"
                        )
                        if eq_now <= 0:
                            excess_not = target.qty * mk
                        else:
                            excess_not = max(sh_now - eq_now * target_frac, 0.0)
                        if pre_free < 0:
                            excess_not = max(excess_not, abs(pre_free) * 2.0 + 100.0)
                        raw_q = min(excess_not / mk, target.qty)
                        if target.fractional:
                            trim_q = raw_q
                        else:
                            trim_q = min(float(math.ceil(raw_q)), target.qty)
                        if trim_q <= 0:
                            break

                        fill_px, comm, spread_c, slip_c, stt, fx, cash_fees = (
                            self._compute_fill_costs(target.market, "buy", trim_q, mk)
                        )
                        self._close_position_slice_in_tx(
                            conn,
                            sl,
                            target,
                            close_qty=trim_q,
                            raw_px=mk,
                            fill_px=fill_px,
                            ex_comm=comm,
                            ex_spread=spread_c,
                            ex_slip=slip_c,
                            ex_stt=stt,
                            ex_fx=fx,
                            ex_cash_fees=cash_fees,
                            fill_time=ts,
                            exit_reason=f"auto_trim_{trigger}",
                        )
                        self._refresh_sleeve_aggregates_in_memory()
                        tx_cost = comm + spread_c + slip_c + stt + fx
                        sl.cost_trim_total += tx_cost
                        sl.trim_count += 1
                        post_short_pct_now = self._sleeve_short_pct(sid)
                        ev = ShortTrimEventRecord(
                            trim_id=_new_id("trim"),
                            sleeve_id=sid,
                            symbol=target.symbol,
                            market=target.market,
                            trigger_reason=trigger,
                            trim_qty=trim_q,
                            reference_price=mk,
                            fill_price=fill_px,
                            tx_cost=tx_cost,
                            pre_short_pct=round(pre_short_pct_now, 4),
                            post_short_pct=round(post_short_pct_now, 4),
                            pre_free_cash=round(pre_free, 4),
                            post_free_cash=round(sl.free_cash, 4),
                            timestamp=ts,
                        )
                        trims.append(ev)
                        self._store.save_trim_event(conn, ev)
                        self._record_audit(
                            conn,
                            "short_cap_auto_trim",
                            f"Auto-trimmed {trim_q:g} {target.symbol} in {sid} ({trigger}): "
                            f"short {pre_short_pct_now:.2f}% -> {post_short_pct_now:.2f}%, "
                            f"tx cost ${tx_cost:.2f}.",
                            timestamp=ts,
                            sleeve_id=sid,
                            symbol=target.symbol,
                            severity="warning",
                        )

                    post_pct = self._sleeve_short_pct(sid)
                    sl.max_short_post_trim_pct = max(sl.max_short_post_trim_pct, post_pct)
                    if post_pct > limit_pct + 0.001 or sl.free_cash < -1e-4:
                        self._record_audit(
                            conn,
                            "invariant_breach_post_trim",
                            f"CRITICAL: {sid} post-trim short={post_pct:.2f}% "
                            f"free_cash=${sl.free_cash:.2f}",
                            timestamp=ts,
                            sleeve_id=sid,
                            severity="critical",
                        )

                    # Soft drawdown entry halt (never permanently liquidates!)
                    halt_dd = self._config.sleeve_entry_halt_dd_pct
                    if (
                        halt_dd is not None
                        and not sl.entry_paused
                        and sl.current_drawdown_pct >= halt_dd
                    ):
                        sl.entry_paused = True
                        sl.entry_pause_reason = (
                            f"Temporary entry pause: drawdown {sl.current_drawdown_pct:.2f}% "
                            f">= {halt_dd:.2f}% (positions preserved; manual resume required)."
                        )
                        self._record_audit(
                            conn,
                            "sleeve_soft_dd_pause",
                            sl.entry_pause_reason,
                            timestamp=ts,
                            sleeve_id=sid,
                            severity="warning",
                        )

                    # 4) Separate historical T-Bill cash yield (once per date, free_cash ONLY!)
                    if not already_accrued_today and daily_tbill > 0 and sl.free_cash > 0:
                        interest = sl.free_cash * daily_tbill
                        sl.cash_interest_accrued += interest
                        int_id = _new_id("int")
                        accrued_interest_total += interest
                        accrued_interest_entry_ids.append(int_id)
                        self._store.save_cash_interest(
                            conn,
                            entry_id=int_id,
                            sleeve_id=sid,
                            timestamp_iso=ts.isoformat(),
                            amount_usd=interest,
                            annual_rate_pct=rate * 100.0,
                            free_cash_basis=sl.free_cash,
                        )

                    self._store.save_sleeve(conn, sl)

                self._portfolio.last_mark_at = ts
                if accrue_short_borrow or (daily_tbill > 0):
                    self._portfolio.last_accrual_date = accrual_date
                self._portfolio.updated_at = ts
                self._store.save_portfolio_state(conn, self._portfolio)

                snap_id: str | None = None
                if record_snapshot:
                    rec = self._build_reconciliation(ts)
                    tot_eq = self._total_trading_equity()
                    tot_long = sum(sl.long_market_value for sl in self._sleeves.values())
                    tot_short = sum(sl.short_notional for sl in self._sleeves.values())
                    gross_pct = ((tot_long + tot_short) / tot_eq * 100.0) if tot_eq > 0 else 0.0
                    net_pct = ((tot_long - tot_short) / tot_eq * 100.0) if tot_eq > 0 else 0.0
                    max_sh = max(
                        (self._sleeve_short_pct(sid) for sid in self._config.sleeve_ids),
                        default=0.0,
                    )
                    prior_snaps = self._store.load_snapshots()
                    peak = max(
                        [self._config.initial_capital, tot_eq]
                        + [s.trading_equity for s in prior_snaps]
                    )
                    dd_pct = ((peak - tot_eq) / peak * 100.0) if peak > 0 else 0.0
                    snap_id = _new_id("snap")
                    snap = EquitySnapshot(
                        snapshot_id=snap_id,
                        timestamp=ts,
                        trading_equity=tot_eq,
                        total_free_cash=sum(sl.free_cash for sl in self._sleeves.values()),
                        total_locked_collateral=sum(
                            sl.locked_collateral for sl in self._sleeves.values()
                        ),
                        total_cash_interest=self._total_cash_interest(),
                        gross_exposure_pct=gross_pct,
                        net_exposure_pct=net_pct,
                        max_sleeve_short_pct=max_sh,
                        drawdown_pct=max(dd_pct, 0.0),
                        tbill_annual_rate_pct=rate * 100.0,
                        reconcile_error=max(
                            rec.trading_equity_reconcile_err, rec.trade_ledger_reconcile_err
                        ),
                        sleeve_equities={
                            sid: round(self._sleeves[sid].trading_equity, 4)
                            for sid in self._config.sleeve_ids
                        },
                        sleeve_short_pcts={
                            sid: round(self._sleeve_short_pct(sid), 4)
                            for sid in self._config.sleeve_ids
                        },
                    )
                    self._store.save_snapshot(conn, snap)

                # Reliable idempotent audit logging for MTM and cash-interest accrual.
                mtm_ref = snap_id or ts.isoformat()
                self._record_audit(
                    conn,
                    "mtm_updated",
                    f"MTM update completed ({len(prices)} marks, {len(trims)} trims, "
                    f"snapshot={snap_id or 'none'}).",
                    timestamp=ts,
                    severity="warning" if trims else "info",
                    details={
                        "snapshot_id": snap_id,
                        "accrual_date": accrual_date,
                        "symbols_marked": len(prices),
                        "trims_count": len(trims),
                        "already_accrued_today": already_accrued_today,
                    },
                    idempotency_key=f"mtm:{mtm_ref}",
                )
                if accrued_interest_total > 0:
                    self._record_audit(
                        conn,
                        "cash_interest_accrued",
                        f"Separate T-bill cash interest accrued for {accrual_date}: "
                        f"${accrued_interest_total:.4f} ({rate * 100.0:.3f}% ann., "
                        f"{len(accrued_interest_entry_ids)} sleeves).",
                        timestamp=ts,
                        severity="info",
                        details={
                            "snapshot_id": snap_id,
                            "accrual_date": accrual_date,
                            "annual_rate_pct": round(rate * 100.0, 6),
                            "total_interest_usd": round(accrued_interest_total, 6),
                            "entry_ids": accrued_interest_entry_ids,
                        },
                        idempotency_key=f"cash_interest:{accrual_date}",
                    )
        except Exception:
            self.reload()
            raise
        return trims

    # ------------------------------------------------------------------
    # Reporting, broker-netted view & reconciliation
    # ------------------------------------------------------------------

    def broker_netted_exposure(self) -> list[BrokerNettedExposureRow]:
        """Show aggregate netted broker exposure alongside preserved opposing virtual legs."""
        by_sym: dict[str, list[VirtualPositionRecord]] = defaultdict(list)
        for p in self._positions:
            by_sym[p.symbol].append(p)
        rows: list[BrokerNettedExposureRow] = []
        for sym in sorted(by_sym):
            legs = by_sym[sym]
            l_qty = sum(p.qty for p in legs if p.side == "long")
            s_qty = sum(p.qty for p in legs if p.side == "short")
            l_not = sum(p.market_notional for p in legs if p.side == "long")
            s_not = sum(p.market_notional for p in legs if p.side == "short")
            l_sls = sorted({p.sleeve_id for p in legs if p.side == "long"})
            s_sls = sorted({p.sleeve_id for p in legs if p.side == "short"})
            rows.append(
                BrokerNettedExposureRow(
                    symbol=sym,
                    virtual_long_qty=l_qty,
                    virtual_short_qty=s_qty,
                    broker_net_qty=l_qty - s_qty,
                    long_sleeves=l_sls,
                    short_sleeves=s_sls,
                    has_opposing_virtual_legs=bool(l_sls and s_sls),
                    gross_virtual_notional=l_not + s_not,
                    net_broker_notional=l_not - s_not,
                )
            )
        return rows

    def _build_reconciliation(self, ts: datetime) -> ReconciliationReport:
        self._refresh_sleeve_aggregates_in_memory()
        sum_sl_eq = sum(sl.trading_equity for sl in self._sleeves.values())
        tot_eq = self._portfolio.rounding_reserve_cash + sum_sl_eq
        tot_real = sum(sl.realized_trading_pnl for sl in self._sleeves.values())
        tot_unr = sum(sl.unrealized_pnl for sl in self._sleeves.values())
        tot_int = self._total_cash_interest()

        # Check 1: portfolio equity == sum(sleeves) + rounding reserve
        eq_err = abs(tot_eq - (sum_sl_eq + self._portfolio.rounding_reserve_cash))

        # Check 2: exact double-entry trade ledger reconciliation:
        # initial_capital + sum(realized_net_pnl) + sum(open unrealized)
        #   - sum(open entry cash fees + open accrued borrow) == trading_equity
        open_entry_cash_fees = sum(
            p.entry_comm + p.entry_stt + p.entry_fx + p.accrued_borrow for p in self._positions
        )
        expected_eq = self._config.initial_capital + tot_real + tot_unr - open_entry_cash_fees
        trade_err = abs(tot_eq - expected_eq)

        neg_cash = [sid for sid, sl in self._sleeves.items() if sl.free_cash < -1e-4]
        short_breach = [
            sid
            for sid in self._config.sleeve_ids
            if self._sleeve_short_pct(sid) > self._config.short_cap_limit_pct + 0.001
        ]
        coll_mismatch = []
        reserve_warn = []
        for sid in self._config.sleeve_ids:
            sl = self._sleeves[sid]
            expected_coll = sum(
                p.collateral_locked for p in self._positions_for(sid) if p.side == "short"
            )
            if abs(sl.locked_collateral - expected_coll) > 1e-4:
                coll_mismatch.append(sid)
            if sl.free_cash < self._config.required_reserve_for(sl.trading_equity) - 1e-4:
                reserve_warn.append(sid)

        opp_syms = [r.symbol for r in self.broker_netted_exposure() if r.has_opposing_virtual_legs]

        checks = {
            "paper_only_enforced": self._config.paper_only and self._portfolio.paper_only,
            "manual_approval_enforced": (
                self._config.manual_approval_required and self._portfolio.manual_approval_required
            ),
            "live_execution_disabled": (
                not self._config.live_execution_enabled
                and not self._portfolio.live_execution_enabled
            ),
            "no_duplicate_suppression": not self._config.cross_strategy_duplicate_suppression,
            "no_cross_sleeve_borrowing": not self._config.allow_cross_sleeve_borrowing,
            "no_negative_cash": not neg_cash,
            "short_cap_respected": not short_breach,
            "short_collateral_exact": not coll_mismatch,
            "equity_reconciles": eq_err < 1e-4,
            "trade_ledger_reconciles": trade_err < 0.01,
        }
        return ReconciliationReport(
            checked_at=ts,
            all_ok=all(checks.values()),
            initial_capital=self._config.initial_capital,
            trading_equity=tot_eq,
            sum_sleeve_equity=sum_sl_eq,
            rounding_reserve_cash=self._portfolio.rounding_reserve_cash,
            total_realized_trading_pnl=tot_real,
            total_unrealized_pnl=tot_unr,
            total_cash_interest_separate=tot_int,
            trading_equity_reconcile_err=eq_err,
            trade_ledger_reconcile_err=trade_err,
            negative_cash_sleeves=neg_cash,
            short_cap_breach_sleeves=short_breach,
            collateral_mismatch_sleeves=coll_mismatch,
            reserve_warning_sleeves=reserve_warn,
            opposing_virtual_symbols=opp_syms,
            checks=checks,
        )

    def reconcile(self, *, now: datetime | None = None) -> ReconciliationReport:
        return self._build_reconciliation(_ensure_utc(now or _utc_now()))

    def sleeve_summaries(self) -> list[dict[str, Any]]:
        self._refresh_sleeve_aggregates_in_memory()
        rows: list[dict[str, Any]] = []
        for sid in self._config.sleeve_ids:
            sl = self._sleeves[sid]
            eq = sl.trading_equity
            pnl = eq - sl.initial_capital
            ret_pct = (pnl / sl.initial_capital * 100.0) if sl.initial_capital > 0 else 0.0
            sh_pct = self._sleeve_short_pct(sid)
            long_pct = (sl.long_market_value / eq * 100.0) if eq > 0 else 0.0
            gross_pct = long_pct + sh_pct
            req_res = self._config.required_reserve_for(eq)
            wr_pct = (sl.win_count / sl.trade_count * 100.0) if sl.trade_count > 0 else 0.0
            rows.append(
                {
                    "sleeve_id": sid,
                    "strategy_name": sl.strategy_name,
                    "direction": sl.direction,
                    "initial_capital": sl.initial_capital,
                    "trading_equity": eq,
                    "trading_pnl": pnl,
                    "return_pct": ret_pct,
                    "realized_pnl": sl.realized_trading_pnl,
                    "unrealized_pnl": sl.unrealized_pnl,
                    "free_cash": sl.free_cash,
                    "min_reserve_required": req_res,
                    "reserve_headroom": sl.free_cash - req_res,
                    "locked_collateral": sl.locked_collateral,
                    "cash_interest_separate": sl.cash_interest_accrued,
                    "current_dd_pct": sl.current_drawdown_pct,
                    "max_dd_pct": sl.max_drawdown_pct,
                    "long_exposure_pct": long_pct,
                    "short_exposure_pct": sh_pct,
                    "gross_exposure_pct": gross_pct,
                    "max_short_pre_trim_pct": sl.max_short_pre_trim_pct,
                    "max_short_post_trim_pct": sl.max_short_post_trim_pct,
                    "open_positions": len(self._positions_for(sid)),
                    "trades": sl.trade_count,
                    "win_rate_pct": wr_pct,
                    "cost_base": sl.cost_base_total,
                    "cost_india_stt": sl.cost_india_stt_total,
                    "cost_fx": sl.cost_fx_total,
                    "cost_short_borrow": sl.cost_short_borrow_total,
                    "cost_trim": sl.cost_trim_total,
                    "cost_total": (
                        sl.cost_base_total
                        + sl.cost_india_stt_total
                        + sl.cost_fx_total
                        + sl.cost_short_borrow_total
                    ),
                    "trims": sl.trim_count,
                    "short_cap_blocks": sl.short_cap_blocks,
                    "reserve_blocks": sl.reserve_blocks,
                    "risk_blocks": sl.risk_blocks,
                    "entry_paused": sl.entry_paused,
                    "entry_pause_reason": sl.entry_pause_reason,
                }
            )
        return rows

    def portfolio_summary(self) -> dict[str, Any]:
        rec = self.reconcile()
        tot_eq = rec.trading_equity
        tot_free = sum(sl.free_cash for sl in self._sleeves.values())
        tot_lock = sum(sl.locked_collateral for sl in self._sleeves.values())
        tot_long = sum(sl.long_market_value for sl in self._sleeves.values())
        tot_short = sum(sl.short_notional for sl in self._sleeves.values())
        tot_int = rec.total_cash_interest_separate
        tot_cost_base = sum(sl.cost_base_total for sl in self._sleeves.values())
        tot_cost_stt = sum(sl.cost_india_stt_total for sl in self._sleeves.values())
        tot_cost_fx = sum(sl.cost_fx_total for sl in self._sleeves.values())
        tot_cost_borrow = sum(sl.cost_short_borrow_total for sl in self._sleeves.values())
        tot_cost_trim = sum(sl.cost_trim_total for sl in self._sleeves.values())
        tot_trades = sum(sl.trade_count for sl in self._sleeves.values())
        tot_wins = sum(sl.win_count for sl in self._sleeves.values())
        tot_trims = sum(sl.trim_count for sl in self._sleeves.values())
        orders = self._store.load_orders()
        pending_orders = sum(
            1 for o in orders if o.status == VirtualOrderStatus.PENDING_APPROVAL
        )
        open_orders = sum(
            1
            for o in orders
            if o.status in (VirtualOrderStatus.OPEN, VirtualOrderStatus.PARTIALLY_FILLED)
        )
        snaps = self._store.load_snapshots()
        peak = max(
            [self._config.initial_capital, tot_eq] + [s.trading_equity for s in snaps]
        )
        dd_pct = ((peak - tot_eq) / peak * 100.0) if peak > 0 else 0.0
        max_dd_pct = max([dd_pct] + [s.drawdown_pct for s in snaps])
        return {
            "portfolio_id": self._portfolio.portfolio_id,
            "initial_capital": self._config.initial_capital,
            "trading_equity": tot_eq,
            "trading_pnl": tot_eq - self._config.initial_capital,
            "trading_return_pct": (tot_eq - self._config.initial_capital)
            / self._config.initial_capital
            * 100.0,
            "rounding_reserve_cash": self._portfolio.rounding_reserve_cash,
            "total_free_cash": tot_free,
            "total_locked_collateral": tot_lock,
            "total_cash_interest_separate": tot_int,
            "combined_with_interest": tot_eq + tot_int,
            "long_market_value": tot_long,
            "short_notional": tot_short,
            "gross_exposure_pct": ((tot_long + tot_short) / tot_eq * 100.0) if tot_eq > 0 else 0.0,
            "net_exposure_pct": ((tot_long - tot_short) / tot_eq * 100.0) if tot_eq > 0 else 0.0,
            "max_sleeve_short_pct": max(
                (self._sleeve_short_pct(sid) for sid in self._config.sleeve_ids), default=0.0
            ),
            "current_dd_pct": max(dd_pct, 0.0),
            "max_dd_pct": max(max_dd_pct, 0.0),
            "cost_base": tot_cost_base,
            "cost_india_stt": tot_cost_stt,
            "cost_fx": tot_cost_fx,
            "cost_short_borrow": tot_cost_borrow,
            "cost_trim": tot_cost_trim,
            "cost_total": tot_cost_base + tot_cost_stt + tot_cost_fx + tot_cost_borrow,
            "trades": tot_trades,
            "win_rate_pct": (tot_wins / tot_trades * 100.0) if tot_trades > 0 else 0.0,
            "open_positions": len(self._positions),
            "pending_approval_orders": pending_orders,
            "open_or_partial_orders": open_orders,
            "trim_events": tot_trims,
            "portfolio_paused": self._portfolio.portfolio_paused,
            "pause_reason": self._portfolio.pause_reason,
            "signal_processing_active": self._portfolio.signal_processing_active,
            "kill_switch_active": self._portfolio.kill_switch_active,
            "last_mark_at": (
                self._portfolio.last_mark_at.isoformat() if self._portfolio.last_mark_at else None
            ),
            "last_tbill_annual_rate_pct": self._portfolio.last_tbill_annual_rate * 100.0,
            "paper_only": self._portfolio.paper_only,
            "manual_approval_required": self._portfolio.manual_approval_required,
            "live_execution_enabled": self._portfolio.live_execution_enabled,
            "reconcile_all_ok": rec.all_ok,
            "reconcile_error": max(
                rec.trading_equity_reconcile_err, rec.trade_ledger_reconcile_err
            ),
        }
