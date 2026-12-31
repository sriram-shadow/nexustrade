"""Supervised paper-trading engine consuming approved structured theses & reviews."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime

from nexustrade.news_trading.models import (
    AIEventAssessment,
    CommitteeReviewRecord,
    EventTradeThesis,
    NewsEventRecord,
    NewsPaperAuditEvent,
    NewsPaperOrderRecord,
    NewsPaperOrderStatus,
    NewsPaperPositionRecord,
    NewsPaperState,
    default_news_cost_profiles,
)
from nexustrade.news_trading.store import NewsTradingStore


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class NewsPaperTradingEngine:
    """Isolated, supervised, paper-only order & approval engine linked to news events."""

    def __init__(self, store: NewsTradingStore, *, initial_capital: float = 100_000.0) -> None:
        self._store = store
        self._costs = default_news_cost_profiles()
        existing = self._store.load_paper_state()
        if existing is None:
            now = _utc_now()
            state = NewsPaperState(
                initial_capital=initial_capital, free_cash=initial_capital, updated_at=now
            )
            with self._store.transaction() as conn:
                self._store.save_paper_state(conn, state)
                self._store.save_paper_audit(
                    conn,
                    NewsPaperAuditEvent(
                        audit_id=_new_id("naud"),
                        timestamp=now,
                        event_type="news_paper_initialized",
                        message=(
                            f"Initialized supervised news paper account (${initial_capital:,.2f}); "
                            "paused=True, manual_approval_required=True, live_execution=False."
                        ),
                    ),
                )
            self._state = state
        else:
            self._state = existing

    @property
    def state(self) -> NewsPaperState:
        loaded = self._store.load_paper_state()
        if loaded is not None:
            self._state = loaded
        return self._state

    def pause(self, reason: str, actor: str = "operator") -> NewsPaperState:
        now = _utc_now()
        st = self.state
        st.paused = True
        st.pause_reason = reason.strip() or "Manual pause"
        st.updated_at = now
        with self._store.transaction() as conn:
            self._store.save_paper_state(conn, st)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="news_paper_paused",
                    severity="warning",
                    message=f"Paused by {actor}: {st.pause_reason}",
                ),
            )
        return st

    def resume(self, actor: str = "operator", *, confirm: bool = False) -> NewsPaperState:
        if not confirm:
            raise ValueError("Manual resume requires confirm=True.")
        st = self.state
        if st.kill_switch_active:
            raise PermissionError("Cannot resume while kill switch is active.")
        now = _utc_now()
        st.paused = False
        st.pause_reason = ""
        st.updated_at = now
        with self._store.transaction() as conn:
            self._store.save_paper_state(conn, st)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="news_paper_resumed",
                    message=f"Manually resumed by {actor} (manual approval still mandatory).",
                ),
            )
        return st

    def activate_kill_switch(self, reason: str, actor: str = "operator") -> NewsPaperState:
        now = _utc_now()
        st = self.state
        st.kill_switch_active = True
        st.kill_switch_reason = reason.strip() or "Kill switch engaged"
        st.paused = True
        st.pause_reason = f"Kill switch: {st.kill_switch_reason}"
        st.updated_at = now
        cancelled = 0
        with self._store.transaction() as conn:
            self._store.save_paper_state(conn, st)
            for order in self._store.load_paper_orders():
                if order.status in (
                    NewsPaperOrderStatus.PENDING_APPROVAL,
                    NewsPaperOrderStatus.OPEN,
                ):
                    order.status = NewsPaperOrderStatus.CANCELLED
                    order.rejection_reason = f"Kill switch: {st.kill_switch_reason}"
                    self._store.save_paper_order(conn, order)
                    cancelled += 1
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="news_kill_switch_activated",
                    severity="critical",
                    message=f"Kill switch activated by {actor}: {st.kill_switch_reason}",
                    details={"cancelled_orders": cancelled},
                ),
            )
        return st

    def reset_kill_switch(
        self, actor: str = "operator", *, confirm: bool = False
    ) -> NewsPaperState:
        if not confirm:
            raise ValueError("Resetting kill switch requires confirm=True.")
        now = _utc_now()
        st = self.state
        st.kill_switch_active = False
        st.kill_switch_reason = None
        st.pause_reason = f"Kill switch cleared by {actor}; manual resume required."
        st.updated_at = now
        with self._store.transaction() as conn:
            self._store.save_paper_state(conn, st)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="news_kill_switch_reset",
                    severity="warning",
                    message=f"Kill switch reset by {actor}; account stays paused.",
                ),
            )
        return st

    def propose_from_thesis_and_review(
        self,
        event: NewsEventRecord,
        thesis: EventTradeThesis,
        committee_review: CommitteeReviewRecord,
        *,
        qty: float,
        reference_price: float,
        max_position_pct: float = 0.15,
        max_stop_distance_pct: float = 0.25,
        min_confidence: float = 0.50,
    ) -> NewsPaperOrderRecord:
        """Create a PENDING_APPROVAL proposal ONLY from a committee-cleared thesis.

        Uses event-specific thesis stop/target prices when valid, bounded by
        portfolio-level safety caps. Enforces idempotency per (event_id, thesis_id).
        """
        if thesis.entry_recommendation == "ABSTAIN" or thesis.direction_decision == "abstain":
            raise ValueError("Cannot propose trade order for an ABSTAIN thesis.")
        if committee_review.thesis_id != thesis.thesis_id:
            raise ValueError("committee_review.thesis_id does not match thesis.thesis_id.")
        if committee_review.recommendation != "APPROVE_FOR_MANUAL_REVIEW":
            raise PermissionError(
                f"Committee review recommendation is {committee_review.recommendation!r}; "
                "must be APPROVE_FOR_MANUAL_REVIEW."
            )
        sym = thesis.symbol or event.primary_symbol
        if not sym:
            raise ValueError("Thesis/event has no mapped primary symbol.")
        if (
            not math.isfinite(qty)
            or qty <= 0
            or not math.isfinite(reference_price)
            or reference_price <= 0
        ):
            raise ValueError("qty and reference_price must be positive and finite.")

        idem_key = f"{event.event_id}:{thesis.thesis_id}"
        for existing in self._store.load_paper_orders():
            if existing.idempotency_key == idem_key and existing.status in (
                NewsPaperOrderStatus.PENDING_APPROVAL,
                NewsPaperOrderStatus.OPEN,
                NewsPaperOrderStatus.FILLED,
            ):
                return existing

        intent = "enter_long" if thesis.direction_decision == "long" else "enter_short"
        side = "buy" if intent == "enter_long" else "sell"

        # Prefer thesis-specific stop-loss/take-profit levels inside portfolio safety limits.
        sl_px = thesis.stop_loss_price
        tp_px = thesis.take_profit_price
        reject_reason: str | None = None
        if sl_px is None or not math.isfinite(sl_px) or sl_px <= 0:
            reject_reason = "missing_thesis_stop_loss"
        elif intent == "enter_long" and sl_px >= reference_price:
            reject_reason = "invalid_long_stop_loss_above_entry"
        elif intent == "enter_short" and sl_px <= reference_price:
            reject_reason = "invalid_short_stop_loss_below_entry"
        else:
            sl_dist_pct = abs(reference_price - sl_px) / reference_price
            if sl_dist_pct > max_stop_distance_pct:
                reject_reason = (
                    f"stop_distance_exceeds_cap ({sl_dist_pct:.2%} > {max_stop_distance_pct:.2%})"
                )

        st = self.state
        if reject_reason is None:
            if st.kill_switch_active:
                reject_reason = "kill_switch_active"
            elif st.paused:
                reject_reason = "paper_account_paused"
            elif committee_review.confidence < min_confidence:
                reject_reason = (
                    f"committee_confidence_below_threshold "
                    f"({committee_review.confidence:.2f} < {min_confidence:.2f})"
                )
            elif qty * reference_price > st.initial_capital * max_position_pct:
                reject_reason = "position_exceeds_max_position_pct"
            elif qty * reference_price > st.free_cash * 0.90:
                reject_reason = "insufficient_free_cash_buffer"

        now = _utc_now()
        order = NewsPaperOrderRecord(
            order_id=_new_id("nord"),
            event_id=event.event_id,
            assessment_id=thesis.thesis_id,
            thesis_id=thesis.thesis_id,
            committee_review_id=committee_review.review_id,
            idempotency_key=idem_key,
            symbol=sym,
            market=event.primary_market.value,
            side=side,  # type: ignore[arg-type]
            intent=intent,  # type: ignore[arg-type]
            qty=qty,
            reference_price=reference_price,
            stop_loss=round(sl_px, 4) if (sl_px is not None and math.isfinite(sl_px)) else None,
            take_profit=round(tp_px, 4) if (tp_px is not None and math.isfinite(tp_px)) else None,
            reason=thesis.causal_explanation[:500],
            confidence=committee_review.confidence,
            status=(
                NewsPaperOrderStatus.REJECTED
                if reject_reason
                else NewsPaperOrderStatus.PENDING_APPROVAL
            ),
            rejection_reason=reject_reason,
            event_published_at=_ensure_utc(event.published_at),
            proposed_at=now,
        )
        with self._store.transaction() as conn:
            self._store.save_paper_order(conn, order)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="thesis_proposal_rejected"
                    if reject_reason
                    else "thesis_proposal_created",
                    event_id=event.event_id,
                    thesis_id=thesis.thesis_id,
                    committee_review_id=committee_review.review_id,
                    order_id=order.order_id,
                    symbol=order.symbol,
                    severity="warning" if reject_reason else "info",
                    message=(
                        f"Thesis proposal {order.order_id} ({intent} {qty:g} {sym}) "
                        + (
                            f"rejected: {reject_reason}"
                            if reject_reason
                            else "awaiting manual approval."
                        )
                    ),
                ),
            )
        return order

    def propose_from_assessment(
        self,
        event: NewsEventRecord,
        assessment: AIEventAssessment,
        *,
        qty: float,
        reference_price: float,
        stop_loss_pct: float = 0.04,
        take_profit_pct: float = 0.08,
        min_confidence: float = 0.50,
    ) -> NewsPaperOrderRecord:
        """Legacy helper preserved for backward compatibility with existing tests."""
        now = _utc_now()
        if assessment.direction_decision == "abstain":
            raise ValueError("Cannot propose trade order for an abstained assessment.")
        if not event.primary_symbol:
            raise ValueError("Event has no mapped primary symbol.")
        if (
            not math.isfinite(qty)
            or qty <= 0
            or not math.isfinite(reference_price)
            or reference_price <= 0
        ):
            raise ValueError("qty and reference_price must be positive and finite.")

        st = self.state
        side = "buy" if assessment.direction_decision == "long" else "sell"
        intent = "enter_long" if assessment.direction_decision == "long" else "enter_short"
        sl_px = (
            reference_price * (1.0 - stop_loss_pct)
            if intent == "enter_long"
            else reference_price * (1.0 + stop_loss_pct)
        )
        tp_px = (
            reference_price * (1.0 + take_profit_pct)
            if intent == "enter_long"
            else reference_price * (1.0 - take_profit_pct)
        )
        order = NewsPaperOrderRecord(
            order_id=_new_id("nord"),
            event_id=event.event_id,
            assessment_id=assessment.assessment_id,
            symbol=event.primary_symbol,
            market=event.primary_market.value,
            side=side,  # type: ignore[arg-type]
            intent=intent,  # type: ignore[arg-type]
            qty=qty,
            reference_price=reference_price,
            stop_loss=round(sl_px, 4),
            take_profit=round(tp_px, 4),
            reason=assessment.explanation,
            confidence=assessment.confidence,
            status=NewsPaperOrderStatus.PENDING_APPROVAL,
            event_published_at=_ensure_utc(event.published_at),
            proposed_at=now,
        )

        reject_reason: str | None = None
        if st.kill_switch_active:
            reject_reason = "kill_switch_active"
        elif st.paused:
            reject_reason = "paper_account_paused"
        elif assessment.confidence < min_confidence:
            reject_reason = (
                f"confidence_below_threshold ({assessment.confidence:.2f} < {min_confidence:.2f})"
            )
        elif qty * reference_price > st.free_cash * 0.90:
            reject_reason = "insufficient_free_cash_buffer"

        with self._store.transaction() as conn:
            if reject_reason is not None:
                order.status = NewsPaperOrderStatus.REJECTED
                order.rejection_reason = reject_reason
            self._store.save_paper_order(conn, order)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="proposal_rejected" if reject_reason else "proposal_created",
                    event_id=event.event_id,
                    assessment_id=assessment.assessment_id,
                    order_id=order.order_id,
                    symbol=order.symbol,
                    severity="warning" if reject_reason else "info",
                    message=(
                        f"Proposal {order.order_id} ({intent} {qty:g} {order.symbol}) "
                        + (
                            f"rejected: {reject_reason}"
                            if reject_reason
                            else "awaiting manual approval."
                        )
                    ),
                ),
            )
        return order

    def _find_order(self, order_id: str) -> NewsPaperOrderRecord:
        for order in self._store.load_paper_orders():
            if order.order_id == order_id:
                return order
        raise KeyError(f"Unknown paper order_id: {order_id!r}")

    def approve_order(self, order_id: str, approved_by: str = "operator") -> NewsPaperOrderRecord:
        order = self._find_order(order_id)
        if order.status != NewsPaperOrderStatus.PENDING_APPROVAL:
            raise ValueError(f"Order {order_id} is {order.status.value!r}, not pending_approval.")
        st = self.state
        if st.kill_switch_active:
            raise PermissionError("Cannot approve order while kill switch is active.")
        if st.paused:
            raise PermissionError("Cannot approve order while paper account is paused.")
        now = _utc_now()
        order.status = NewsPaperOrderStatus.OPEN
        order.approved_by = approved_by
        order.approved_at = now
        with self._store.transaction() as conn:
            self._store.save_paper_order(conn, order)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="order_manually_approved",
                    event_id=order.event_id,
                    assessment_id=order.assessment_id,
                    thesis_id=order.thesis_id,
                    committee_review_id=order.committee_review_id,
                    order_id=order.order_id,
                    symbol=order.symbol,
                    message=f"Order {order.order_id} manually approved by {approved_by}.",
                ),
            )
        return order

    def reject_order(
        self, order_id: str, reason: str = "Rejected by operator"
    ) -> NewsPaperOrderRecord:
        order = self._find_order(order_id)
        if order.status not in (NewsPaperOrderStatus.PENDING_APPROVAL, NewsPaperOrderStatus.OPEN):
            raise ValueError(f"Cannot reject order {order_id} from {order.status.value!r}.")
        now = _utc_now()
        order.status = NewsPaperOrderStatus.REJECTED
        order.rejection_reason = reason
        with self._store.transaction() as conn:
            self._store.save_paper_order(conn, order)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=now,
                    event_type="order_manually_rejected",
                    event_id=order.event_id,
                    assessment_id=order.assessment_id,
                    thesis_id=order.thesis_id,
                    committee_review_id=order.committee_review_id,
                    order_id=order.order_id,
                    symbol=order.symbol,
                    severity="warning",
                    message=f"Order {order.order_id} rejected: {reason}",
                ),
            )
        return order

    def fill_approved_order(
        self,
        order_id: str,
        *,
        market_price: float,
        fill_time: datetime | None = None,
    ) -> NewsPaperOrderRecord:
        """Simulate filling an already manually approved OPEN paper order."""
        order = self._find_order(order_id)
        if order.status != NewsPaperOrderStatus.OPEN:
            raise PermissionError(
                f"Order {order_id} is {order.status.value!r}; explicit manual approval required."
            )
        f_ts = _ensure_utc(fill_time or _utc_now())
        if f_ts <= order.event_published_at:
            raise ValueError("fill_time must be strictly after event_published_at.")
        if not math.isfinite(market_price) or market_price <= 0:
            raise ValueError("market_price must be positive and finite.")

        cp = self._costs.get(order.market, self._costs["us_equity"])
        hs = cp.spread_pct / 2.0
        fill_px = (
            market_price * (1.0 + hs + cp.slippage_pct)
            if order.side == "buy"
            else market_price * (1.0 - hs - cp.slippage_pct)
        )
        notional = order.qty * fill_px
        cash_fee = notional * (
            cp.commission_pct + cp.statutory_tax_per_side_pct + cp.fx_conv_per_side_pct
        )
        slip_cost = abs(fill_px - market_price) * order.qty
        st = self.state
        if notional + cash_fee > st.free_cash + 1e-9:
            raise ValueError("Insufficient free cash for simulated fill.")

        st.free_cash -= notional + cash_fee
        st.total_costs += cash_fee + slip_cost
        if order.intent == "enter_short":
            st.locked_collateral += notional
            coll = notional
        else:
            coll = 0.0
        st.updated_at = f_ts

        order.fill_price = fill_px
        order.filled_at = f_ts
        order.tx_cost = cash_fee + slip_cost
        order.status = NewsPaperOrderStatus.FILLED

        pos = NewsPaperPositionRecord(
            position_id=_new_id("npos"),
            event_id=order.event_id,
            order_id=order.order_id,
            symbol=order.symbol,
            market=order.market,
            side="long" if order.intent == "enter_long" else "short",
            qty=order.qty,
            avg_entry_price=fill_px,
            current_price=market_price,
            collateral_locked=coll,
            entry_cash_fee=cash_fee,
            stop_loss=order.stop_loss,
            take_profit=order.take_profit,
            opened_at=f_ts,
        )
        with self._store.transaction() as conn:
            self._store.save_paper_state(conn, st)
            self._store.save_paper_order(conn, order)
            self._store.save_paper_position(conn, pos)
            self._store.save_paper_audit(
                conn,
                NewsPaperAuditEvent(
                    audit_id=_new_id("naud"),
                    timestamp=f_ts,
                    event_type="simulated_paper_fill",
                    event_id=order.event_id,
                    assessment_id=order.assessment_id,
                    thesis_id=order.thesis_id,
                    committee_review_id=order.committee_review_id,
                    order_id=order.order_id,
                    symbol=order.symbol,
                    message=(
                        f"Simulated fill {order.order_id}: {order.intent} {order.qty:g} "
                        f"{order.symbol} @ ${fill_px:,.4f} (tx cost ${order.tx_cost:.2f})."
                    ),
                ),
            )
        return order

    def reconcile_account(self) -> dict[str, object]:
        """Verify free cash + open position cost basis + realized P&L == initial capital."""
        st = self.state
        positions = self._store.load_paper_positions()
        orders = self._store.load_paper_orders()
        open_cost = sum(p.qty * p.avg_entry_price + p.entry_cash_fee for p in positions)
        expected_cash = st.initial_capital + st.realized_pnl - open_cost
        cash_diff = abs(st.free_cash - expected_cash)
        locked_expected = sum(p.collateral_locked for p in positions if p.side == "short")
        coll_diff = abs(st.locked_collateral - locked_expected)
        return {
            "ok": cash_diff < 1e-4 and coll_diff < 1e-4,
            "free_cash": round(st.free_cash, 4),
            "expected_free_cash": round(expected_cash, 4),
            "cash_diff": round(cash_diff, 6),
            "locked_collateral_diff": round(coll_diff, 6),
            "open_positions": len(positions),
            "filled_orders": sum(1 for o in orders if o.status == NewsPaperOrderStatus.FILLED),
            "pending_approvals": sum(
                1 for o in orders if o.status == NewsPaperOrderStatus.PENDING_APPROVAL
            ),
            "paper_only": st.paper_only,
            "manual_approval_required": st.manual_approval_required,
            "live_execution_enabled": st.live_execution_enabled,
        }
