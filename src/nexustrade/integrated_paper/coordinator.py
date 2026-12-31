"""Unified autonomous paper evaluation coordinator for V2.3 + News Trading.

Connects:
  - VirtualSevenSleeveEngine (7 independent strategy sleeves, zero dup suppression)
  - NewsTradingStore + NewsIntelligenceOrchestrator + NewsPaperTradingEngine
  - PortfolioRiskCoordinator (shared exposure/concentration/conflict checks)
  - IntegratedPaperStore (atomic SQLite reservations, approval claims, audits)

Safety guarantees (non-overridable):
  - paper_only = True, manual_approval_required = True, live_execution_enabled = False
  - Starts paused by default; explicit confirm=True manual resume required
  - Kill switch cascades across coordinator, V2.3, and News Trading simultaneously
  - Committee reviews ONLY actionable ENTER_NOW news theses (never routine strategies)
  - Cross-sleeve borrowing/transfers unconditionally raise PermissionError
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nexustrade.core.models import OHLCV
from nexustrade.integrated_paper.models import (
    DEFAULT_INTEGRATED_DB_PATH,
    IntegratedControlState,
    IntegratedCycleRunRecord,
    IntegratedPaperConfig,
    IntegratedPortfolioSnapshot,
    IntegratedProposalRecord,
    IntegratedProposalStatus,
    IntegratedReconciliationReport,
    ReservationStatus,
)
from nexustrade.integrated_paper.risk import ExposureLeg, PortfolioRiskCoordinator
from nexustrade.integrated_paper.store import IntegratedPaperStore
from nexustrade.news_trading.models import (
    CommitteeReviewRecord,
    EventTradeThesis,
    NewsEventRecord,
    NewsPaperOrderStatus,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.pipeline import NewsIntelligenceOrchestrator
from nexustrade.news_trading.store import NewsTradingStore
from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import (
    CandidateSignal,
    VirtualOrderStatus,
    VirtualSleeveConfig,
    VirtualSleeveCostModel,
)
from nexustrade.virtual_sleeves.poller import (
    V221_UNIVERSE,
    ControlledSignalPoller,
    compute_proposal_qty,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class IntegratedPaperCoordinator:
    """Single runtime coordinator unifying V2.3 sleeves and News Trading."""

    def __init__(
        self,
        *,
        integrated_db_path: str | Path = DEFAULT_INTEGRATED_DB_PATH,
        v23_db_path: str | Path = ".nexustrade/integrated_paper/v2_3_sleeves.sqlite3",
        news_db_path: str | Path = ".nexustrade/integrated_paper/news_trading.sqlite3",
        config: IntegratedPaperConfig | None = None,
        news_orchestrator: NewsIntelligenceOrchestrator | None = None,
        cost_multiplier: float = 1.0,
    ) -> None:
        self._store = IntegratedPaperStore(integrated_db_path)
        existing_cfg = self._store.load_config()
        existing_state = self._store.load_state()
        if existing_cfg is not None and existing_state is not None:
            self._config = existing_cfg
            self._state = existing_state
        else:
            cfg = config or IntegratedPaperConfig()
            now = _utc_now()
            state = IntegratedControlState(
                created_at=now,
                updated_at=now,
                paused=cfg.default_paused,
                pause_reason=(
                    "Initial integrated state — manual resume required."
                    if cfg.default_paused
                    else "Activated explicitly at initialization."
                ),
            )
            with self._store.transaction() as conn:
                self._store.save_config(conn, cfg)
                self._store.save_state(conn, state)
            self._config = cfg
            self._state = state
            self._store.record_audit_event(
                "integrated_initialized",
                (
                    f"Initialized integrated paper coordinator "
                    f"(${cfg.capital_policy.portfolio_initial_capital:,.2f}: "
                    f"V2.3 ${cfg.capital_policy.effective_v23_capital:,.2f} + "
                    f"News ${cfg.capital_policy.effective_news_capital:,.2f}; "
                    f"paused={state.paused}, paper_only=True)."
                ),
                now=now,
            )

        pol = self._config.capital_policy
        v23_cfg = VirtualSleeveConfig(
            initial_capital=pol.effective_v23_capital,
            sleeve_initial_capital=pol.effective_v23_sleeve_capital,
            sleeve_ids=pol.sleeve_ids,
            default_portfolio_paused=self._config.default_paused,
            cost_model=VirtualSleeveCostModel(cost_multiplier=cost_multiplier),
        )
        self._v23 = VirtualSevenSleeveEngine(v23_db_path, v23_cfg, auto_initialize=True)
        self._news_store = NewsTradingStore(news_db_path)
        self._news_paper = NewsPaperTradingEngine(
            self._news_store, initial_capital=pol.effective_news_capital
        )
        self._news_orch = news_orchestrator
        self._poller = ControlledSignalPoller(self._v23)
        self._risk = PortfolioRiskCoordinator(self._config)

        # Startup crash/restart recovery (idempotent, never creates duplicate trades).
        self._recovered_cycles = self._store.recover_interrupted_cycles()
        self._recovered_reservations = self._store.recover_expired_reservations()
        self._recovered_queue = sum(self._news_store.recover_stale_in_progress().values())
        if self._recovered_cycles or self._recovered_reservations or self._recovered_queue:
            self._store.record_audit_event(
                "startup_recovery",
                (
                    f"Recovered {self._recovered_cycles} interrupted cycle(s), "
                    f"{self._recovered_reservations} expired reservation(s), "
                    f"{self._recovered_queue} stale news queue item(s)."
                ),
                severity="warning",
            )

    @property
    def store(self) -> IntegratedPaperStore:
        return self._store

    @property
    def v23(self) -> VirtualSevenSleeveEngine:
        return self._v23

    @property
    def news_store(self) -> NewsTradingStore:
        return self._news_store

    @property
    def news_paper(self) -> NewsPaperTradingEngine:
        return self._news_paper

    @property
    def risk(self) -> PortfolioRiskCoordinator:
        return self._risk

    @property
    def config(self) -> IntegratedPaperConfig:
        return self._config

    @property
    def state(self) -> IntegratedControlState:
        loaded = self._store.load_state()
        if loaded is not None:
            self._state = loaded
        return self._state

    # ------------------------------------------------------------------
    # Unified safety & control surface
    # ------------------------------------------------------------------

    def attempt_cross_sleeve_transfer(
        self, from_origin: str, to_origin: str, amount: float
    ) -> None:
        """Unconditionally prohibited across sleeves and between V2.3 and News."""
        raise PermissionError(
            f"Cross-sleeve / cross-bucket transfer ({from_origin} -> {to_origin}, "
            f"${amount:,.2f}) is prohibited in NexusTrade integrated paper evaluation."
        )

    def pause_all(
        self,
        reason: str,
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> IntegratedControlState:
        ts = _ensure_utc(now or _utc_now())
        clean = reason.strip() or "Manual emergency pause"
        st = self.state
        st.paused = True
        st.pause_reason = clean
        st.paused_by = actor
        st.updated_at = ts
        with self._store.transaction() as conn:
            self._store.save_state(conn, st)
        self._v23.pause_portfolio(clean, actor=actor, now=ts)
        self._news_paper.pause(clean, actor=actor)
        self._store.record_audit_event(
            "integrated_paused",
            f"All systems paused by {actor}: {clean}",
            severity="warning",
            now=ts,
        )
        return st

    def resume_all(
        self,
        actor: str = "operator",
        *,
        confirm: bool = False,
        now: datetime | None = None,
    ) -> IntegratedControlState:
        if not confirm:
            raise ValueError("Manual resume requires confirm=True.")
        st = self.state
        if (
            st.kill_switch_active
            or self._v23.portfolio_state.kill_switch_active
            or self._news_paper.state.kill_switch_active
        ):
            raise PermissionError("Cannot resume while kill switch is active.")
        ts = _ensure_utc(now or _utc_now())
        st.paused = False
        st.pause_reason = ""
        st.paused_by = actor
        st.updated_at = ts
        with self._store.transaction() as conn:
            self._store.save_state(conn, st)
        self._v23.resume_portfolio(actor=actor, confirm=True, now=ts)
        self._news_paper.resume(actor=actor, confirm=True)
        self._store.record_audit_event(
            "integrated_resumed",
            f"All systems manually resumed by {actor} (manual approval still required).",
            now=ts,
        )
        return st

    def activate_kill_switch(
        self,
        reason: str,
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """Engage kill switch across coordinator + V2.3 + News and release reservations."""
        ts = _ensure_utc(now or _utc_now())
        clean = reason.strip() or "Kill switch engaged"
        st = self.state
        st.kill_switch_active = True
        st.kill_switch_reason = clean
        st.kill_switch_at = ts
        st.paused = True
        st.pause_reason = f"Kill switch: {clean}"
        st.paused_by = actor
        st.updated_at = ts
        with self._store.transaction() as conn:
            self._store.save_state(conn, st)

        self._v23.activate_kill_switch(clean, actor=actor, now=ts)
        self._news_paper.activate_kill_switch(clean, actor=actor)

        cancelled_props = 0
        released_res = 0
        for prop in self._store.load_proposals(limit=1000):
            if prop.status in (
                IntegratedProposalStatus.PENDING_APPROVAL,
                IntegratedProposalStatus.APPROVED,
                IntegratedProposalStatus.PARTIALLY_FILLED,
            ) and prop.intent in ("enter_long", "enter_short"):
                prop.status = IntegratedProposalStatus.CANCELLED
                prop.rejection_reason = f"Kill switch: {clean}"
                prop.updated_at = ts
                self._store.update_proposal(prop)
                cancelled_props += 1
                if prop.reservation_id:
                    res = self._store.transition_reservation(
                        prop.reservation_id,
                        ReservationStatus.CANCELLED,
                        now=ts,
                        note=f"Cancelled by kill switch: {clean}",
                    )
                    if res is not None:
                        released_res += 1

        self._store.record_audit_event(
            "integrated_kill_switch_activated",
            f"Kill switch activated by {actor}: {clean} "
            f"(cancelled={cancelled_props}, released_res={released_res}).",
            severity="critical",
            now=ts,
        )
        return {
            "cancelled_proposals": cancelled_props,
            "released_reservations": released_res,
        }

    def reset_kill_switch(
        self,
        actor: str = "operator",
        *,
        confirm: bool = False,
        now: datetime | None = None,
    ) -> IntegratedControlState:
        if not confirm:
            raise ValueError("Resetting kill switch requires confirm=True.")
        ts = _ensure_utc(now or _utc_now())
        st = self.state
        st.kill_switch_active = False
        st.kill_switch_reason = None
        st.kill_switch_at = None
        st.pause_reason = f"Kill switch cleared by {actor}; manual resume required."
        st.updated_at = ts
        with self._store.transaction() as conn:
            self._store.save_state(conn, st)
        self._v23.reset_kill_switch(actor=actor, confirm=True, now=ts)
        self._news_paper.reset_kill_switch(actor=actor, confirm=True)
        self._store.record_audit_event(
            "integrated_kill_switch_reset",
            f"Kill switch cleared by {actor}; all systems remain paused.",
            severity="warning",
            now=ts,
        )
        return st

    # ------------------------------------------------------------------
    # Portfolio exposure snapshot helper
    # ------------------------------------------------------------------

    def _current_exposure_legs(self) -> list[ExposureLeg]:
        legs: list[ExposureLeg] = []
        # Open V2.3 positions
        for p in self._v23.store.load_positions():
            legs.append(
                ExposureLeg(
                    origin_type="virtual_sleeve",
                    origin_id=p.sleeve_id,
                    symbol=p.symbol,
                    side=p.side,
                    notional=p.market_notional,
                )
            )
        # Open News Trading positions
        for np in self._news_store.load_paper_positions():
            legs.append(
                ExposureLeg(
                    origin_type="news_trading",
                    origin_id="news_trading",
                    symbol=np.symbol,
                    side=np.side,
                    notional=np.qty * np.current_price,
                    event_id=np.event_id,
                )
            )
        # Pending / approved / partial integrated entry proposals
        for prop in self._store.load_proposals(limit=1000):
            if prop.status in (
                IntegratedProposalStatus.PENDING_APPROVAL,
                IntegratedProposalStatus.APPROVED,
            ) and prop.intent in ("enter_long", "enter_short"):
                legs.append(
                    ExposureLeg(
                        origin_type=prop.origin_type,
                        origin_id=prop.origin_id,
                        symbol=prop.symbol,
                        side="long" if prop.intent == "enter_long" else "short",
                        notional=prop.estimated_notional,
                        is_pending=True,
                        event_id=prop.event_id,
                    )
                )
        return legs

    def _combined_trading_equity(self) -> float:
        v23_eq = float(self._v23.portfolio_summary()["trading_equity"])
        news_st = self._news_paper.state
        news_pos = self._news_store.load_paper_positions()
        news_unr = sum(
            (p.current_price - p.avg_entry_price) * p.qty
            if p.side == "long"
            else (p.avg_entry_price - p.current_price) * p.qty
            for p in news_pos
        )
        news_cost_basis = sum(p.qty * p.avg_entry_price for p in news_pos if p.side == "long")
        news_eq = news_st.free_cash + news_st.locked_collateral + news_cost_basis + news_unr
        return v23_eq + news_eq

    def _news_trading_equity(self) -> float:
        news_st = self._news_paper.state
        news_pos = self._news_store.load_paper_positions()
        news_unr = sum(
            (p.current_price - p.avg_entry_price) * p.qty
            if p.side == "long"
            else (p.avg_entry_price - p.current_price) * p.qty
            for p in news_pos
        )
        news_cost_basis = sum(p.qty * p.avg_entry_price for p in news_pos if p.side == "long")
        return news_st.free_cash + news_st.locked_collateral + news_cost_basis + news_unr

    # ------------------------------------------------------------------
    # Proposal submission with portfolio risk + atomic reservation
    # ------------------------------------------------------------------

    def submit_strategy_signal(
        self,
        sig: CandidateSignal,
        *,
        cycle_id: str | None = None,
        qty_override: float | None = None,
        return_series_by_symbol: dict[str, list[float]] | None = None,
        now: datetime | None = None,
    ) -> IntegratedProposalRecord:
        """Process a single V2.3 sleeve signal through unified risk + atomic reservation.

        Routine strategy signals NEVER invoke the AI committee.
        Independent sleeves are NEVER suppressed for trading the same symbol.
        """
        ts = _ensure_utc(now or _utc_now())
        idem_key = f"vs:{sig.sleeve_id}:{sig.symbol}:{sig.action}:{sig.signal_time.isoformat()}"
        for existing in self._store.load_proposals(limit=1000):
            if existing.idempotency_key == idem_key:
                return existing

        meta = V221_UNIVERSE.get(sig.symbol, {"fractional": False})
        fractional = bool(meta["fractional"])
        if sig.action in ("enter_long", "enter_short"):
            qty = (
                qty_override
                if qty_override is not None
                else compute_proposal_qty(self._v23, sig, fractional=fractional)
            )
        else:
            side_needed = "long" if sig.action == "exit_long" else "short"
            qty = sum(
                p.qty
                for p in self._v23.store.load_positions()
                if p.sleeve_id == sig.sleeve_id
                and p.symbol == sig.symbol
                and p.side == side_needed
            )

        sl_row = next(
            s for s in self._v23.sleeve_summaries() if s["sleeve_id"] == sig.sleeve_id
        )
        active_res = self._store.active_reserved_by_origin().get(sig.sleeve_id, 0.0)
        legs = self._current_exposure_legs()
        rsk = self._risk.evaluate_candidate(
            origin_type="virtual_sleeve",
            origin_id=sig.sleeve_id,
            symbol=sig.symbol,
            market=sig.market,
            intent=sig.action,
            qty=qty,
            reference_price=sig.reference_close,
            stop_loss=sig.stop_loss,
            portfolio_equity=self._combined_trading_equity(),
            existing_legs=legs,
            bucket_available_cash=float(sl_row["free_cash"]),
            bucket_reserved_usd=active_res,
            bucket_min_reserve_usd=float(sl_row["min_reserve_required"]),
            kill_switch_active=self.state.kill_switch_active
            or self._v23.portfolio_state.kill_switch_active,
            paused=self.state.paused or self._v23.portfolio_state.portfolio_paused,
            return_series_by_symbol=return_series_by_symbol,
            now=ts,
        )
        self._store.save_risk_assessment(rsk)

        side = "buy" if sig.action in ("enter_long", "exit_short") else "sell"
        est_notional = round(qty * sig.reference_close, 4)

        if not rsk.allowed:
            blk_reasons = "; ".join(f.detail for f in rsk.findings if f.blocking)
            prop = IntegratedProposalRecord(
                proposal_id=_new_id("iprop"),
                idempotency_key=idem_key,
                cycle_id=cycle_id,
                origin_type="virtual_sleeve",
                origin_id=sig.sleeve_id,
                symbol=sig.symbol.upper().strip(),
                market=sig.market,
                side=side,  # type: ignore[arg-type]
                intent=sig.action,
                qty=qty,
                reference_price=sig.reference_close,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                estimated_notional=est_notional,
                status=IntegratedProposalStatus.BLOCKED_BY_RISK,
                conflict_findings=rsk.findings,
                rejection_reason=blk_reasons or "blocked_by_portfolio_risk",
                signal_time=_ensure_utc(sig.signal_time),
                created_at=ts,
                updated_at=ts,
            )
            self._store.save_proposal(prop)
            self._store.record_audit_event(
                "proposal_blocked_by_risk",
                f"Sleeve {sig.sleeve_id} {sig.action} {sig.symbol} blocked: {blk_reasons}",
                severity="warning",
                origin_type="virtual_sleeve",
                origin_id=sig.sleeve_id,
                symbol=sig.symbol,
                now=ts,
            )
            return prop

        res_id: str | None = None
        if sig.action in ("enter_long", "enter_short"):
            ok_res, res_rec, res_err = self._store.try_reserve_capital(
                idempotency_key=f"res:{idem_key}",
                origin_type="virtual_sleeve",
                origin_id=sig.sleeve_id,
                symbol=sig.symbol,
                market=sig.market,
                side=side,
                amount_usd=est_notional,
                available_cash_usd=float(sl_row["free_cash"]),
                min_reserve_floor_usd=float(sl_row["min_reserve_required"]),
                expires_at=ts + timedelta(hours=48),
                now=ts,
                note=f"Reserved for {sig.sleeve_id} {sig.action} {sig.symbol}",
            )
            if not ok_res or res_rec is None:
                prop = IntegratedProposalRecord(
                    proposal_id=_new_id("iprop"),
                    idempotency_key=idem_key,
                    cycle_id=cycle_id,
                    origin_type="virtual_sleeve",
                    origin_id=sig.sleeve_id,
                    symbol=sig.symbol.upper().strip(),
                    market=sig.market,
                    side=side,  # type: ignore[arg-type]
                    intent=sig.action,
                    qty=qty,
                    reference_price=sig.reference_close,
                    stop_loss=sig.stop_loss,
                    take_profit=sig.take_profit,
                    estimated_notional=est_notional,
                    status=IntegratedProposalStatus.BLOCKED_BY_RISK,
                    conflict_findings=rsk.findings,
                    rejection_reason=res_err or "reservation_failed",
                    signal_time=_ensure_utc(sig.signal_time),
                    created_at=ts,
                    updated_at=ts,
                )
                self._store.save_proposal(prop)
                return prop
            res_id = res_rec.reservation_id

        ord_rec = self._v23.submit_signal_order(
            sleeve_id=sig.sleeve_id,
            symbol=sig.symbol,
            market=sig.market,
            intent=sig.action,
            qty=qty,
            reference_price=sig.reference_close,
            signal_time=sig.signal_time,
            order_time=max(ts, _ensure_utc(sig.signal_time)),
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            max_hold_bars=sig.max_hold_bars,
            fractional=fractional,
            metadata={"source": "integrated_coordinator", "cycle_id": cycle_id},
        )
        if ord_rec.status != VirtualOrderStatus.PENDING_APPROVAL:
            if res_id is not None:
                self._store.transition_reservation(
                    res_id, ReservationStatus.RELEASED, now=ts, note=ord_rec.rejection_reason
                )
            prop = IntegratedProposalRecord(
                proposal_id=_new_id("iprop"),
                idempotency_key=idem_key,
                cycle_id=cycle_id,
                origin_type="virtual_sleeve",
                origin_id=sig.sleeve_id,
                underlying_order_id=ord_rec.order_id,
                symbol=sig.symbol.upper().strip(),
                market=sig.market,
                side=side,  # type: ignore[arg-type]
                intent=sig.action,
                qty=qty,
                reference_price=sig.reference_close,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                estimated_notional=est_notional,
                status=IntegratedProposalStatus.REJECTED,
                conflict_findings=rsk.findings,
                rejection_reason=ord_rec.rejection_reason,
                signal_time=_ensure_utc(sig.signal_time),
                created_at=ts,
                updated_at=ts,
            )
            self._store.save_proposal(prop)
            return prop

        prop = IntegratedProposalRecord(
            proposal_id=_new_id("iprop"),
            idempotency_key=idem_key,
            cycle_id=cycle_id,
            origin_type="virtual_sleeve",
            origin_id=sig.sleeve_id,
            underlying_order_id=ord_rec.order_id,
            reservation_id=res_id,
            symbol=sig.symbol.upper().strip(),
            market=sig.market,
            side=side,  # type: ignore[arg-type]
            intent=sig.action,
            qty=qty,
            reference_price=sig.reference_close,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            estimated_notional=est_notional,
            status=IntegratedProposalStatus.PENDING_APPROVAL,
            conflict_findings=rsk.findings,
            signal_time=_ensure_utc(sig.signal_time),
            created_at=ts,
            updated_at=ts,
        )
        self._store.save_proposal(prop)
        return prop

    def submit_news_thesis_proposal(
        self,
        event: NewsEventRecord,
        thesis: EventTradeThesis,
        review: CommitteeReviewRecord,
        *,
        qty: float,
        reference_price: float,
        cycle_id: str | None = None,
        return_series_by_symbol: dict[str, list[float]] | None = None,
        now: datetime | None = None,
    ) -> IntegratedProposalRecord:
        """Gate a committee-cleared ENTER_NOW news thesis through portfolio risk & reservation."""
        ts = _ensure_utc(now or _utc_now())
        sym = (thesis.symbol or event.primary_symbol or "").upper().strip()
        idem_key = f"news:{event.event_id}:{thesis.thesis_id}"
        for existing in self._store.load_proposals(limit=1000):
            if existing.idempotency_key == idem_key:
                return existing

        intent = "enter_long" if thesis.direction_decision == "long" else "enter_short"
        side = "buy" if intent == "enter_long" else "sell"
        est_notional = round(qty * reference_price, 4)

        news_st = self._news_paper.state
        active_res = self._store.active_reserved_by_origin().get("news_trading", 0.0)
        news_open_cnt = len(self._news_store.load_paper_positions())
        legs = self._current_exposure_legs()

        rsk = self._risk.evaluate_candidate(
            origin_type="news_trading",
            origin_id="news_trading",
            symbol=sym,
            market=event.primary_market.value,
            intent=intent,
            qty=qty,
            reference_price=reference_price,
            stop_loss=thesis.stop_loss_price,
            portfolio_equity=self._combined_trading_equity(),
            existing_legs=legs,
            bucket_available_cash=news_st.free_cash,
            bucket_reserved_usd=active_res,
            bucket_min_reserve_usd=news_st.free_cash * 0.10,
            news_open_positions_count=news_open_cnt,
            event_id=event.event_id,
            kill_switch_active=self.state.kill_switch_active or news_st.kill_switch_active,
            paused=self.state.paused or news_st.paused,
            return_series_by_symbol=return_series_by_symbol,
            now=ts,
        )
        self._store.save_risk_assessment(rsk)

        if not rsk.allowed:
            blk_reasons = "; ".join(f.detail for f in rsk.findings if f.blocking)
            prop = IntegratedProposalRecord(
                proposal_id=_new_id("iprop"),
                idempotency_key=idem_key,
                cycle_id=cycle_id,
                origin_type="news_trading",
                origin_id="news_trading",
                event_id=event.event_id,
                thesis_id=thesis.thesis_id,
                committee_review_id=review.review_id,
                evidence_snapshot_hash=thesis.evidence_snapshot_hash,
                symbol=sym,
                market=event.primary_market.value,
                side=side,  # type: ignore[arg-type]
                intent=intent,  # type: ignore[arg-type]
                qty=qty,
                reference_price=reference_price,
                stop_loss=thesis.stop_loss_price,
                take_profit=thesis.take_profit_price,
                estimated_notional=est_notional,
                status=IntegratedProposalStatus.BLOCKED_BY_RISK,
                conflict_findings=rsk.findings,
                rejection_reason=blk_reasons or "blocked_by_portfolio_risk",
                signal_time=_ensure_utc(thesis.decision_timestamp),
                created_at=ts,
                updated_at=ts,
            )
            self._store.save_proposal(prop)
            self._store.record_audit_event(
                "news_proposal_blocked_by_risk",
                f"News thesis {thesis.thesis_id} ({sym}) blocked: {blk_reasons}",
                severity="warning",
                origin_type="news_trading",
                origin_id="news_trading",
                symbol=sym,
                now=ts,
            )
            return prop

        ok_res, res_rec, res_err = self._store.try_reserve_capital(
            idempotency_key=f"res:{idem_key}",
            origin_type="news_trading",
            origin_id="news_trading",
            symbol=sym,
            market=event.primary_market.value,
            side=side,
            amount_usd=est_notional,
            available_cash_usd=news_st.free_cash,
            min_reserve_floor_usd=news_st.free_cash * 0.10,
            event_id=event.event_id,
            thesis_id=thesis.thesis_id,
            expires_at=ts + timedelta(hours=24),
            now=ts,
            note=f"Reserved for news event {event.event_id} thesis {thesis.thesis_id}",
        )
        if not ok_res or res_rec is None:
            prop = IntegratedProposalRecord(
                proposal_id=_new_id("iprop"),
                idempotency_key=idem_key,
                cycle_id=cycle_id,
                origin_type="news_trading",
                origin_id="news_trading",
                event_id=event.event_id,
                thesis_id=thesis.thesis_id,
                committee_review_id=review.review_id,
                evidence_snapshot_hash=thesis.evidence_snapshot_hash,
                symbol=sym,
                market=event.primary_market.value,
                side=side,  # type: ignore[arg-type]
                intent=intent,  # type: ignore[arg-type]
                qty=qty,
                reference_price=reference_price,
                stop_loss=thesis.stop_loss_price,
                take_profit=thesis.take_profit_price,
                estimated_notional=est_notional,
                status=IntegratedProposalStatus.BLOCKED_BY_RISK,
                conflict_findings=rsk.findings,
                rejection_reason=res_err or "reservation_failed",
                signal_time=_ensure_utc(thesis.decision_timestamp),
                created_at=ts,
                updated_at=ts,
            )
            self._store.save_proposal(prop)
            return prop

        # Delegate hard thesis / context / snapshot-hash / quorum checks to NewsPaperTradingEngine
        try:
            ord_rec = self._news_paper.propose_from_thesis_and_review(
                event,
                thesis,
                review,
                qty=qty,
                reference_price=reference_price,
                max_position_pct=self._config.max_news_position_pct_of_news / 100.0,
                max_stop_distance_pct=self._config.max_news_stop_distance_pct,
                min_confidence=self._config.min_news_committee_confidence,
                max_thesis_age_hours=self._config.max_news_thesis_age_hours,
                max_context_age_seconds=self._config.max_news_context_age_seconds,
                now_utc=ts,
            )
        except (ValueError, PermissionError) as exc:
            self._store.transition_reservation(
                res_rec.reservation_id, ReservationStatus.RELEASED, now=ts, note=str(exc)
            )
            prop = IntegratedProposalRecord(
                proposal_id=_new_id("iprop"),
                idempotency_key=idem_key,
                cycle_id=cycle_id,
                origin_type="news_trading",
                origin_id="news_trading",
                event_id=event.event_id,
                thesis_id=thesis.thesis_id,
                committee_review_id=review.review_id,
                evidence_snapshot_hash=thesis.evidence_snapshot_hash,
                symbol=sym,
                market=event.primary_market.value,
                side=side,  # type: ignore[arg-type]
                intent=intent,  # type: ignore[arg-type]
                qty=qty,
                reference_price=reference_price,
                stop_loss=thesis.stop_loss_price,
                take_profit=thesis.take_profit_price,
                estimated_notional=est_notional,
                status=IntegratedProposalStatus.REJECTED,
                conflict_findings=rsk.findings,
                rejection_reason=str(exc),
                signal_time=_ensure_utc(thesis.decision_timestamp),
                created_at=ts,
                updated_at=ts,
            )
            self._store.save_proposal(prop)
            return prop

        if ord_rec.status != NewsPaperOrderStatus.PENDING_APPROVAL:
            self._store.transition_reservation(
                res_rec.reservation_id,
                ReservationStatus.RELEASED,
                now=ts,
                note=ord_rec.rejection_reason,
            )
            status = IntegratedProposalStatus.REJECTED
            res_id_keep: str | None = None
        else:
            status = IntegratedProposalStatus.PENDING_APPROVAL
            res_id_keep = res_rec.reservation_id

        prop = IntegratedProposalRecord(
            proposal_id=_new_id("iprop"),
            idempotency_key=idem_key,
            cycle_id=cycle_id,
            origin_type="news_trading",
            origin_id="news_trading",
            event_id=event.event_id,
            thesis_id=thesis.thesis_id,
            committee_review_id=review.review_id,
            evidence_snapshot_hash=thesis.evidence_snapshot_hash,
            underlying_order_id=ord_rec.order_id,
            reservation_id=res_id_keep,
            symbol=sym,
            market=event.primary_market.value,
            side=side,  # type: ignore[arg-type]
            intent=intent,  # type: ignore[arg-type]
            qty=qty,
            reference_price=reference_price,
            stop_loss=ord_rec.stop_loss,
            take_profit=ord_rec.take_profit,
            estimated_notional=est_notional,
            status=status,
            conflict_findings=rsk.findings,
            rejection_reason=ord_rec.rejection_reason,
            signal_time=_ensure_utc(thesis.decision_timestamp),
            created_at=ts,
            updated_at=ts,
        )
        self._store.save_proposal(prop)
        return prop

    # ------------------------------------------------------------------
    # Atomic manual approval, rejection & simulated paper fills
    # ------------------------------------------------------------------

    def approve_proposal(
        self,
        proposal_id: str,
        approved_by: str = "operator",
        *,
        now: datetime | None = None,
    ) -> IntegratedProposalRecord:
        """Atomically approve ONE pending proposal — safe against concurrent approvals."""
        ts = _ensure_utc(now or _utc_now())
        existing = self._store.load_proposal(proposal_id)
        if existing is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id!r}")
        if existing.intent in ("enter_long", "enter_short"):
            if self.state.kill_switch_active:
                raise PermissionError("Cannot approve entry while kill switch is active.")
            if self.state.paused:
                raise PermissionError("Cannot approve entry while portfolio is paused.")

        claimed = self._store.claim_proposal_for_approval(proposal_id, approved_by, now=ts)
        if claimed is None:
            raise ValueError(
                f"Proposal {proposal_id} could not be claimed "
                "(already approved, rejected, or cancelled)."
            )

        try:
            if claimed.origin_type == "virtual_sleeve":
                assert claimed.underlying_order_id is not None
                self._v23.approve_order(
                    claimed.underlying_order_id, approved_by=approved_by, now=ts
                )
            else:
                assert claimed.underlying_order_id is not None
                self._news_paper.approve_order(claimed.underlying_order_id, approved_by=approved_by)
        except Exception as exc:
            # Roll back proposal status & release reservation cleanly on underlying failure.
            claimed.status = IntegratedProposalStatus.REJECTED
            claimed.rejection_reason = f"Underlying approval failed: {exc}"
            claimed.updated_at = ts
            self._store.update_proposal(claimed)
            if claimed.reservation_id:
                self._store.transition_reservation(
                    claimed.reservation_id, ReservationStatus.RELEASED, now=ts, note=str(exc)
                )
            raise

        self._store.record_audit_event(
            "proposal_approved",
            f"Proposal {claimed.proposal_id} ({claimed.origin_id} {claimed.intent} "
            f"{claimed.symbol}) approved by {approved_by}.",
            origin_type=claimed.origin_type,
            origin_id=claimed.origin_id,
            symbol=claimed.symbol,
            now=ts,
        )
        return claimed

    def reject_proposal(
        self,
        proposal_id: str,
        reason: str = "Rejected by operator",
        actor: str = "operator",
        *,
        now: datetime | None = None,
    ) -> IntegratedProposalRecord:
        ts = _ensure_utc(now or _utc_now())
        prop = self._store.load_proposal(proposal_id)
        if prop is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id!r}")
        if prop.status not in (
            IntegratedProposalStatus.PENDING_APPROVAL,
            IntegratedProposalStatus.APPROVED,
        ):
            raise ValueError(f"Cannot reject proposal {proposal_id} from {prop.status.value!r}.")

        if prop.underlying_order_id:
            if prop.origin_type == "virtual_sleeve":
                self._v23.reject_order(prop.underlying_order_id, reason=reason, actor=actor, now=ts)
            else:
                self._news_paper.reject_order(prop.underlying_order_id, reason=reason)

        if prop.reservation_id:
            self._store.transition_reservation(
                prop.reservation_id, ReservationStatus.RELEASED, now=ts, note=reason
            )
        prop.status = IntegratedProposalStatus.REJECTED
        prop.rejection_reason = f"{reason} (by {actor})"
        prop.updated_at = ts
        self._store.update_proposal(prop)
        self._store.record_audit_event(
            "proposal_rejected",
            f"Proposal {prop.proposal_id} rejected by {actor}: {reason}",
            severity="warning",
            origin_type=prop.origin_type,
            origin_id=prop.origin_id,
            symbol=prop.symbol,
            now=ts,
        )
        return prop

    def execute_proposal_fill(
        self,
        proposal_id: str,
        *,
        market_price: float,
        fill_time: datetime,
        force_partial_qty: float | None = None,
    ) -> IntegratedProposalRecord:
        """Simulate filling an already manually approved proposal (partial fills supported)."""
        prop = self._store.load_proposal(proposal_id)
        if prop is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id!r}")
        if prop.status not in (
            IntegratedProposalStatus.APPROVED,
            IntegratedProposalStatus.PARTIALLY_FILLED,
        ):
            raise PermissionError(
                f"Proposal {proposal_id} is {prop.status.value!r}; manual approval required."
            )
        f_ts = _ensure_utc(fill_time)

        if prop.origin_type == "virtual_sleeve":
            assert prop.underlying_order_id is not None
            fill = self._v23.execute_order_fill(
                prop.underlying_order_id,
                market_price=market_price,
                fill_time=f_ts,
                force_partial_qty=force_partial_qty,
            )
            if fill is None:
                return prop
            new_filled = prop.filled_qty + fill.qty
            prop.avg_fill_price = (
                ((prop.avg_fill_price or 0.0) * prop.filled_qty) + (fill.fill_price * fill.qty)
            ) / new_filled
            prop.filled_qty = new_filled
            prop.total_tx_cost += fill.total_tx_cost
            prop.updated_at = f_ts
            if fill.is_partial:
                prop.status = IntegratedProposalStatus.PARTIALLY_FILLED
                if prop.reservation_id:
                    self._store.transition_reservation(
                        prop.reservation_id,
                        ReservationStatus.RESERVED,
                        allowed_from=(ReservationStatus.RESERVED,),
                        order_id=prop.underlying_order_id,
                        committed_delta_usd=fill.qty * fill.fill_price,
                        reduce_reserved_by_usd=fill.qty * prop.reference_price,
                        now=f_ts,
                        note=f"Partial fill {fill.qty:g}/{prop.qty:g}",
                    )
            else:
                prop.status = IntegratedProposalStatus.FILLED
                if prop.reservation_id:
                    self._store.transition_reservation(
                        prop.reservation_id,
                        ReservationStatus.COMMITTED,
                        allowed_from=(ReservationStatus.RESERVED,),
                        order_id=prop.underlying_order_id,
                        committed_delta_usd=fill.qty * fill.fill_price,
                        now=f_ts,
                        note="Committed on full simulated fill",
                    )
            self._store.update_proposal(prop)
            return prop

        # News Trading execution (manual approval already verified above & inside NewsPaperEngine)
        assert prop.underlying_order_id is not None
        nord = self._news_paper.fill_approved_order(
            prop.underlying_order_id, market_price=market_price, fill_time=f_ts
        )
        prop.filled_qty = nord.qty
        prop.avg_fill_price = nord.fill_price
        prop.total_tx_cost = nord.tx_cost
        prop.status = IntegratedProposalStatus.FILLED
        prop.updated_at = f_ts
        if prop.reservation_id:
            self._store.transition_reservation(
                prop.reservation_id,
                ReservationStatus.COMMITTED,
                allowed_from=(ReservationStatus.RESERVED,),
                order_id=prop.underlying_order_id,
                committed_delta_usd=nord.qty * (nord.fill_price or market_price),
                now=f_ts,
                note="Committed on News Trading simulated fill",
            )
        self._store.update_proposal(prop)
        return prop

    # ------------------------------------------------------------------
    # Coordinated autonomous discovery -> analysis -> risk -> proposal cycle
    # ------------------------------------------------------------------

    def run_cycle(
        self,
        *,
        bars_by_symbol: dict[str, list[OHLCV]] | None = None,
        symbols: list[str] | None = None,
        tbill_annual_rate: float | None = None,
        allow_news_discovery: bool = True,
        max_news_queue_items: int = 10,
        default_news_qty: float = 1.0,
        run_mtm: bool = True,
        worker_id: str = "integrated_coordinator",
        now_utc: datetime | None = None,
    ) -> IntegratedCycleRunRecord:
        """Execute ONE coordinated autonomous discovery/decision cycle.

        - Recovers stale queue items & expired reservations first.
        - Runs V2.3 closed-candle signal scan (NEVER calls AI committee on sleeves).
        - Runs News Trading orchestration when configured (committee ONLY on ENTER_NOW).
        - Routes all candidates through PortfolioRiskCoordinator + atomic reservations.
        - Leaves every proposal strictly PENDING_APPROVAL (never auto-executes!).
        """
        ts = _ensure_utc(now_utc or _utc_now())
        cycle = IntegratedCycleRunRecord(
            cycle_id=_new_id("icyc"),
            started_at=ts,
            status="in_progress",
            worker_id=worker_id,
        )
        self._store.save_cycle_run(cycle)
        try:
            cycle.reservations_expired = self._store.recover_expired_reservations(now=ts)
            cycle.queue_items_recovered = sum(
                self._news_store.recover_stale_in_progress().values()
            )

            # 1) Strategy discovery (read-only dry scan on V2.3 poller; risk-coordinated here)
            poll = self._poller.poll_once(
                bars_by_symbol=bars_by_symbol,
                symbols=symbols,
                tbill_annual_rate=tbill_annual_rate,
                submit_proposals=False,
                run_mtm=run_mtm,
                now_utc=ts,
            )
            cycle.strategy_signals_detected = poll.signals_total
            for sig in poll.candidate_signals:
                prop = self.submit_strategy_signal(sig, cycle_id=cycle.cycle_id, now=ts)
                if prop.status == IntegratedProposalStatus.PENDING_APPROVAL:
                    cycle.strategy_proposals_created += 1
                else:
                    cycle.strategy_proposals_blocked += 1
                for f in prop.conflict_findings:
                    if f.blocking:
                        cycle.conflicts_blocking += 1
                    elif f.severity == "warning":
                        cycle.conflicts_warning += 1
                    else:
                        cycle.conflicts_info += 1

            # 2) News discovery -> context -> AI thesis -> confirmation -> selective committee
            if allow_news_discovery and self._news_orch is not None:
                n_res = self._news_orch.run_cycle(
                    max_queue_items=max_news_queue_items,
                    allow_paper_proposals=False,
                    default_qty=default_news_qty,
                    worker_id=worker_id,
                    now_utc=ts,
                )
                cycle.news_events_total = int(n_res.get("unique_events", 0))
                cycle.news_queue_processed = int(n_res.get("queue", {}).get("processed", 0))
                comm_s = n_res.get("committee", {})
                cycle.news_committee_reviewed = int(comm_s.get("reviewed", 0))
                cycle.news_committee_approved = int(comm_s.get("approved_for_manual", 0))

                # Bridge committee-approved ENTER_NOW theses through unified risk + reservation
                events_map = {
                    e.event_id: e
                    for e in self._news_store.load_events(include_duplicates=False, limit=500)
                }
                theses_map = {
                    t.thesis_id: t for t in self._news_store.load_event_theses(limit=500)
                }
                for rev in self._news_store.load_committee_reviews(limit=200):
                    if rev.recommendation != "APPROVE_FOR_MANUAL_REVIEW":
                        continue
                    ev = events_map.get(rev.event_id)
                    th = theses_map.get(rev.thesis_id)
                    if ev is None or th is None or th.entry_recommendation != "ENTER_NOW":
                        continue
                    if th.market_context is None or not th.market_context.price:
                        continue
                    prop = self.submit_news_thesis_proposal(
                        ev,
                        th,
                        rev,
                        qty=default_news_qty,
                        reference_price=th.market_context.price,
                        cycle_id=cycle.cycle_id,
                        now=ts,
                    )
                    if prop.status == IntegratedProposalStatus.PENDING_APPROVAL:
                        cycle.news_proposals_created += 1
                    else:
                        cycle.news_proposals_blocked += 1
                    for f in prop.conflict_findings:
                        if f.blocking:
                            cycle.conflicts_blocking += 1
                        elif f.severity == "warning":
                            cycle.conflicts_warning += 1
                        else:
                            cycle.conflicts_info += 1

            rec = self.reconcile(now=ts)
            cycle.reconcile_all_ok = rec.all_ok
            cycle.status = "completed"
            cycle.completed_at = ts
            self._store.save_cycle_run(cycle)

            st = self.state
            st.last_cycle_at = ts
            st.updated_at = ts
            with self._store.transaction() as conn:
                self._store.save_state(conn, st)
            self._store.record_audit_event(
                "integrated_cycle_completed",
                (
                    f"Cycle {cycle.cycle_id} completed: "
                    f"sleeves={cycle.strategy_signals_detected} sigs / "
                    f"{cycle.strategy_proposals_created} proposals; "
                    f"news={cycle.news_committee_approved} approved / "
                    f"{cycle.news_proposals_created} proposals; "
                    f"conflicts(blk={cycle.conflicts_blocking}, warn={cycle.conflicts_warning})."
                ),
                idempotency_key=f"icyc:{cycle.cycle_id}",
                now=ts,
            )
            return cycle
        except Exception as exc:
            cycle.status = "failed"
            cycle.completed_at = _utc_now()
            cycle.error_message = f"{type(exc).__name__}: {exc}"
            self._store.save_cycle_run(cycle)
            self._store.record_audit_event(
                "integrated_cycle_failed",
                f"Cycle {cycle.cycle_id} failed: {cycle.error_message}",
                severity="critical",
                now=cycle.completed_at,
            )
            raise

    # ------------------------------------------------------------------
    # Unified mark-to-market, reconciliation & consolidated telemetry
    # ------------------------------------------------------------------

    def mark_to_market(
        self,
        prices: dict[str, float],
        *,
        as_of: datetime | None = None,
        tbill_annual_rate: float | None = None,
    ) -> IntegratedPortfolioSnapshot:
        ts = _ensure_utc(as_of or _utc_now())
        self._v23.mark_to_market(
            prices, as_of=ts, tbill_annual_rate=tbill_annual_rate, record_snapshot=True
        )
        # Update News Trading open positions mark prices
        news_pos = self._news_store.load_paper_positions()
        if news_pos:
            with self._news_store.transaction() as conn:
                for p in news_pos:
                    if p.symbol in prices and prices[p.symbol] > 0:
                        p.current_price = float(prices[p.symbol])
                        self._news_store.save_paper_position(conn, p)

        rec = self.reconcile(now=ts)
        v23_sum = self._v23.portfolio_summary()
        news_eq = self._news_trading_equity()
        news_st = self._news_paper.state
        comb_eq = rec.combined_trading_equity
        legs = self._current_exposure_legs()
        open_legs = [x for x in legs if not x.is_pending]
        l_tot = sum(x.notional for x in open_legs if x.side == "long")
        s_tot = sum(x.notional for x in open_legs if x.side == "short")
        gross_pct = (l_tot + s_tot) / comb_eq * 100.0 if comb_eq > 0 else 0.0
        net_pct = (l_tot - s_tot) / comb_eq * 100.0 if comb_eq > 0 else 0.0
        snaps = self._store.load_snapshots()
        peak = max(
            [self._config.capital_policy.portfolio_initial_capital, comb_eq]
            + [s.combined_trading_equity for s in snaps]
        )
        dd_pct = max((peak - comb_eq) / peak * 100.0, 0.0) if peak > 0 else 0.0
        res_tot = sum(self._store.active_reserved_by_origin().values())
        pending_cnt = len(
            self._store.load_proposals(status=IntegratedProposalStatus.PENDING_APPROVAL)
        )
        snap = IntegratedPortfolioSnapshot(
            snapshot_id=_new_id("isnap"),
            timestamp=ts,
            portfolio_initial_capital=self._config.capital_policy.portfolio_initial_capital,
            combined_trading_equity=comb_eq,
            v23_trading_equity=float(v23_sum["trading_equity"]),
            news_trading_equity=news_eq,
            combined_free_cash=float(v23_sum["total_free_cash"]) + news_st.free_cash,
            combined_reserved_usd=res_tot,
            combined_locked_collateral=float(v23_sum["total_locked_collateral"])
            + news_st.locked_collateral,
            cash_interest_separate=float(v23_sum["total_cash_interest_separate"]),
            gross_exposure_pct=round(gross_pct, 4),
            net_exposure_pct=round(net_pct, 4),
            drawdown_pct=round(dd_pct, 4),
            open_positions_v23=int(v23_sum["open_positions"]),
            open_positions_news=len(news_pos),
            pending_approvals=pending_cnt,
            reconcile_all_ok=rec.all_ok,
        )
        self._store.save_snapshot(snap)
        st = self.state
        st.last_mark_at = ts
        st.updated_at = ts
        with self._store.transaction() as conn:
            self._store.save_state(conn, st)
        return snap

    def reconcile(self, *, now: datetime | None = None) -> IntegratedReconciliationReport:
        ts = _ensure_utc(now or _utc_now())
        pol = self._config.capital_policy
        v23_rec = self._v23.reconcile(now=ts)
        news_rec = self._news_paper.reconcile_account()
        news_ok = bool(news_rec.get("ok", False))
        active_res = self._store.active_reserved_by_origin()

        allocated_sum = (
            pol.effective_v23_sleeve_capital * len(pol.sleeve_ids)
            + pol.effective_news_capital
            + pol.rounding_reserve_cash
        )
        cap_ok = allocated_sum <= pol.portfolio_initial_capital + 1e-4

        # Check reservations do not exceed origin free cash (no overspending)
        warnings: list[str] = []
        res_ok = True
        sl_cash = {s["sleeve_id"]: float(s["free_cash"]) for s in self._v23.sleeve_summaries()}
        sl_cash["news_trading"] = self._news_paper.state.free_cash
        for oid, r_amt in active_res.items():
            avail = sl_cash.get(oid, 0.0)
            if r_amt > avail + 1e-4:
                res_ok = False
                warnings.append(
                    f"Reservation overflow on {oid}: reserved=${r_amt:,.2f} > free=${avail:,.2f}"
                )

        comb_eq = self._combined_trading_equity()
        st = self.state
        checks = {
            "v23_reconcile_ok": v23_rec.all_ok,
            "news_reconcile_ok": news_ok,
            "capital_allocation_within_cap": cap_ok,
            "reservations_within_free_cash": res_ok,
            "paper_only_enforced": (
                self._config.paper_only
                and st.paper_only
                and v23_rec.checks.get("paper_only_enforced", False)
                and bool(news_rec.get("paper_only", False))
            ),
            "manual_approval_enforced": (
                self._config.manual_approval_required
                and st.manual_approval_required
                and v23_rec.checks.get("manual_approval_enforced", False)
                and bool(news_rec.get("manual_approval_required", False))
            ),
            "live_execution_disabled": (
                not self._config.live_execution_enabled
                and not st.live_execution_enabled
                and v23_rec.checks.get("live_execution_disabled", False)
                and not bool(news_rec.get("live_execution_enabled", True))
            ),
            "no_duplicate_suppression": not self._config.cross_strategy_duplicate_suppression,
            "no_cross_sleeve_borrowing": not self._config.allow_cross_sleeve_borrowing,
            "no_routine_strategy_committee": not self._config.allow_routine_strategy_committee,
        }
        return IntegratedReconciliationReport(
            checked_at=ts,
            all_ok=all(checks.values()),
            portfolio_initial_capital=pol.portfolio_initial_capital,
            allocated_v23_capital=pol.effective_v23_capital,
            allocated_news_capital=pol.effective_news_capital,
            rounding_reserve_cash=pol.rounding_reserve_cash,
            combined_trading_equity=comb_eq,
            v23_reconcile_ok=v23_rec.all_ok,
            news_reconcile_ok=news_ok,
            capital_cap_ok=cap_ok,
            reservations_consistent=res_ok,
            active_reserved_by_origin=active_res,
            checks=checks,
            warnings=warnings,
        )

    def consolidated_summary(self) -> dict[str, Any]:
        """Single telemetry dict for dashboard, CLI, and evaluation reports."""
        rec = self.reconcile()
        v23_sum = self._v23.portfolio_summary()
        news_st = self._news_paper.state
        news_eq = self._news_trading_equity()
        pol = self._config.capital_policy
        comb_init = pol.portfolio_initial_capital
        comb_pnl = rec.combined_trading_equity - comb_init
        props = self._store.load_proposals(limit=500)
        return {
            "portfolio_id": self.state.portfolio_id,
            "allocation_mode": pol.mode.value,
            "portfolio_initial_capital": comb_init,
            "allocated_v23_capital": pol.effective_v23_capital,
            "allocated_news_capital": pol.effective_news_capital,
            "news_allocation_pct": round(pol.news_allocation_pct(), 2),
            "rounding_reserve_cash": pol.rounding_reserve_cash,
            "combined_trading_equity": round(rec.combined_trading_equity, 2),
            "combined_trading_pnl": round(comb_pnl, 2),
            "combined_return_pct": round(comb_pnl / comb_init * 100.0, 2) if comb_init > 0 else 0.0,
            "v23_trading_equity": round(float(v23_sum["trading_equity"]), 2),
            "news_trading_equity": round(news_eq, 2),
            "cash_interest_separate": round(float(v23_sum["total_cash_interest_separate"]), 2),
            "combined_free_cash": round(
                float(v23_sum["total_free_cash"]) + news_st.free_cash, 2
            ),
            "active_reserved_total": round(sum(rec.active_reserved_by_origin.values()), 2),
            "open_positions_v23": int(v23_sum["open_positions"]),
            "open_positions_news": len(self._news_store.load_paper_positions()),
            "pending_approvals": sum(
                1 for p in props if p.status == IntegratedProposalStatus.PENDING_APPROVAL
            ),
            "blocked_by_risk": sum(
                1 for p in props if p.status == IntegratedProposalStatus.BLOCKED_BY_RISK
            ),
            "paused": self.state.paused,
            "kill_switch_active": self.state.kill_switch_active,
            "reconcile_all_ok": rec.all_ok,
            "paper_only": self.state.paper_only,
            "manual_approval_required": self.state.manual_approval_required,
            "live_execution_enabled": self.state.live_execution_enabled,
        }
