"""Unified Strategy-to-Approval Intelligence Pipeline for NexusTrade 2.0.

Chains the existing Phase 4–12 subsystems without duplicating any business logic:
    StrategyRegistry / YAMLStrategy
    -> OpportunityScanner
    -> MarketContextAnalyzer
    -> AICommittee (advisory only)
    -> TradeSetupValidator
    -> PortfolioRiskManager (final deterministic veto)
    -> RealisticPaperTradingEngine (PENDING_APPROVAL only; never auto-executes)
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from nexustrade.committee import (
    AICommittee,
    CommitteeConfig,
    CommitteeDecision,
    build_evidence_packet,
)
from nexustrade.context import MarketContextAnalyzer
from nexustrade.core.models import OHLCV
from nexustrade.paper_trading import (
    PaperOrderStatus,
    RealisticPaperTradingEngine,
)
from nexustrade.risk.portfolio_risk import RiskVerdict
from nexustrade.scanner import OpportunityScanner, ScannerConfig, WatchlistItem
from nexustrade.strategy import StrategyRegistry
from nexustrade.trade_validation import (
    SetupValidationConfig,
    SetupValidationStatus,
    TradeSetupValidator,
)

logger = logging.getLogger(__name__)


class PipelineCandidateOutcome(BaseModel):
    """Traceable per-candidate outcome through the full intelligence pipeline."""

    symbol: str
    market: str
    direction: str
    timeframe: str
    strategy_name: str
    scanner_score: float | None = None
    market_regime: str | None = None
    committee_verdict: str | None = None
    committee_advisory_only: bool = True
    committee_failed_agents: int = 0
    validation_status: str | None = None
    plan_id: str | None = None
    risk_verdict: str | None = None
    risk_decision_id: str | None = None
    order_id: str | None = None
    order_status: str | None = None
    outcome: str
    reason: str = ""


class PipelineRunResult(BaseModel):
    """Complete audit summary of one pipeline pass."""

    as_of: datetime
    symbols_scanned: int
    candidates_found: int
    rejected_by_scanner: int
    validated_plans: int
    staged_pending_orders: int
    blocked_or_rejected: int
    outcomes: list[PipelineCandidateOutcome] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    paper_only: bool = True
    manual_approval_required: bool = True


class IntelligencePipeline:
    """Orchestrates Phases 4–12 strictly ending in PENDING_APPROVAL paper orders."""

    def __init__(
        self,
        *,
        paper_engine: RealisticPaperTradingEngine,
        strategy_registry: StrategyRegistry | None = None,
        scanner: OpportunityScanner | None = None,
        context_analyzer: MarketContextAnalyzer | None = None,
        llm_router: Any | None = None,
        committee_config: CommitteeConfig | None = None,
        validation_config: SetupValidationConfig | None = None,
    ) -> None:
        self._paper_engine = paper_engine
        self._registry = strategy_registry or StrategyRegistry.default()
        self._context = context_analyzer or MarketContextAnalyzer()
        self._scanner = scanner or OpportunityScanner(strategy_registry=self._registry)
        self._llm_router = llm_router
        self._committee_config = committee_config or CommitteeConfig()
        self._validator = TradeSetupValidator(
            config=validation_config or SetupValidationConfig(),
            context_analyzer=self._context,
            store=paper_engine._validation_store,
        )

    async def run_on_bars(
        self,
        bars_by_key: Mapping[tuple[str, str], Sequence[OHLCV]],
        *,
        watchlist: Sequence[WatchlistItem],
        scanner_config: ScannerConfig | None = None,
        run_committee: bool = True,
        cost_profile: Mapping[str, float] | None = None,
        as_of: datetime | None = None,
        max_stage: int = 5,
    ) -> PipelineRunResult:
        """Run the complete pipeline deterministically on supplied closed OHLCV bars.

        Never approves or executes orders. Stages only VALID, risk-approved setups
        with deterministic ``client_order_id`` keys to prevent duplicate pending orders.
        """
        now_utc = as_of.astimezone(UTC) if as_of is not None else datetime.now(UTC)
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        scan_res = self._scanner.scan_bars(
            bars_by_key,
            watchlist=list(watchlist),
            as_of=now_utc,
            config=scanner_config,
        )

        outcomes: list[PipelineCandidateOutcome] = []
        warnings: list[str] = list(scan_res.warnings)
        validated_count = 0
        staged_count = 0
        blocked_count = 0
        portfolio = self._paper_engine.get_portfolio_state()

        for cand in scan_res.candidates[: max(1, int(max_stage))]:
            sym = cand.symbol.strip().upper()
            mkt = cand.market or "us_equity"
            tf = cand.timeframe
            direction = "LONG" if str(cand.direction).upper() in {"LONG", "BUY"} else "SHORT"
            bars = list(bars_by_key.get((sym, tf)) or bars_by_key.get((cand.symbol, tf)) or [])

            if not bars:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        symbol=sym,
                        market=mkt,
                        direction=direction,
                        timeframe=tf,
                        strategy_name=cand.strategy_name,
                        scanner_score=cand.score,
                        outcome="blocked_missing_data",
                        reason=f"No closed OHLCV bars available for {sym} ({tf}).",
                    )
                )
                continue

            # Phase 6: Market Context
            sym_ctx, ctx_rejs = self._context.analyze_symbol(
                {tf: bars}, symbol=sym, market=mkt, as_of=now_utc
            )
            regime_label = None
            if sym_ctx is not None and tf in sym_ctx.timeframe_contexts:
                tf_ctx = sym_ctx.timeframe_contexts[tf]
                regime_label = f"{tf_ctx.direction.value}_{tf_ctx.regime.value}"
            if sym_ctx is None:
                warnings.append(
                    f"Market context unavailable for {sym} ({tf}): {len(ctx_rejs)} rejection(s)"
                )

            # Phase 7: Advisory AI Committee (never fabricates success on failure!)
            comm_decision: CommitteeDecision | None = None
            if run_committee and self._llm_router is not None:
                evidence = build_evidence_packet(
                    case_id=f"pipe_{sym}_{tf}_{cand.strategy_name}",
                    symbol=sym,
                    market=mkt,
                    bars_by_timeframe={tf: bars},
                    market_context=sym_ctx,
                    as_of=now_utc,
                )
                try:
                    comm_decision = await AICommittee(
                        self._llm_router, config=self._committee_config
                    ).evaluate(evidence)
                except Exception as exc:
                    warnings.append(f"AI committee unavailable for {sym}: {exc}")
                    comm_decision = None

            # Phase 8: Deterministic Trade Setup Validation
            cand_targets: list[float] = []
            if getattr(cand, "targets", None):
                for t in cand.targets:
                    t_px = getattr(t, "price", t)
                    if isinstance(t_px, (int, float)) and t_px > 0:
                        cand_targets.append(float(t_px))

            try:
                plan = self._validator.validate(
                    {
                        "symbol": sym,
                        "market": mkt,
                        "direction": direction,
                        "timeframe": tf,
                        "strategy_name": cand.strategy_name,
                        "entry_price": cand.entry_price,
                        "stop_loss_price": cand.stop_loss_price,
                        "targets": cand_targets,
                        "reasons": list(getattr(cand, "reasons", []) or []),
                    },
                    bars,
                    market_context=sym_ctx,
                    committee_decision=comm_decision,
                    cost_profile=dict(cost_profile) if cost_profile else None,
                    portfolio_value=portfolio.total_value,
                    risk_per_trade_pct=self._paper_engine.risk_manager.config.risk_per_trade_pct,
                    as_of=now_utc,
                )
            except Exception as exc:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        symbol=sym,
                        market=mkt,
                        direction=direction,
                        timeframe=tf,
                        strategy_name=cand.strategy_name,
                        scanner_score=cand.score,
                        market_regime=regime_label,
                        committee_verdict=comm_decision.verdict.value if comm_decision else None,
                        committee_failed_agents=comm_decision.failed_agent_count if comm_decision else 0,
                        outcome="blocked_validation_error",
                        reason=str(exc),
                    )
                )
                continue

            if plan.status != SetupValidationStatus.VALID:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        symbol=sym,
                        market=mkt,
                        direction=direction,
                        timeframe=tf,
                        strategy_name=cand.strategy_name,
                        scanner_score=cand.score,
                        market_regime=regime_label,
                        committee_verdict=comm_decision.verdict.value if comm_decision else None,
                        committee_failed_agents=comm_decision.failed_agent_count if comm_decision else 0,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        outcome="blocked_invalid_setup",
                        reason="; ".join(plan.rejection_reasons or plan.warnings or ["Setup not VALID"]),
                    )
                )
                continue

            validated_count += 1

            # Phase 9 + Phase 12: Deterministic risk veto -> PENDING_APPROVAL (NEVER executes!)
            side = "buy" if direction == "LONG" else "sell"
            last_bar_ts = bars[-1].timestamp.strftime("%Y%m%dT%H%M")
            idem_cid = f"pipe:{sym}:{tf}:{cand.strategy_name}:{direction}:{last_bar_ts}"

            try:
                order = self._paper_engine.submit_order_for_approval(
                    symbol=sym,
                    side=side,
                    order_type="market",
                    market=mkt,
                    reference_price=plan.entry_price,
                    stop_loss=plan.stop_loss.stop_loss_price if plan.stop_loss else None,
                    plan_id=plan.plan_id if self._paper_engine._validation_store is not None else None,
                    timeframe=tf,
                    client_order_id=idem_cid,
                )
            except ValueError as exc:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        symbol=sym,
                        market=mkt,
                        direction=direction,
                        timeframe=tf,
                        strategy_name=cand.strategy_name,
                        scanner_score=cand.score,
                        market_regime=regime_label,
                        committee_verdict=comm_decision.verdict.value if comm_decision else None,
                        committee_failed_agents=comm_decision.failed_agent_count if comm_decision else 0,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        outcome="blocked_risk_error",
                        reason=str(exc),
                    )
                )
                continue

            if order.status == PaperOrderStatus.PENDING_APPROVAL:
                staged_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        symbol=sym,
                        market=mkt,
                        direction=direction,
                        timeframe=tf,
                        strategy_name=cand.strategy_name,
                        scanner_score=cand.score,
                        market_regime=regime_label,
                        committee_verdict=comm_decision.verdict.value if comm_decision else None,
                        committee_failed_agents=comm_decision.failed_agent_count if comm_decision else 0,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        risk_verdict=str(order.metadata.get("risk_verdict", RiskVerdict.APPROVED.value)),
                        risk_decision_id=order.risk_decision_id,
                        order_id=order.order_id,
                        order_status=order.status.value,
                        outcome="staged_pending_approval",
                        reason="Awaiting explicit manual approval before paper execution.",
                    )
                )
            else:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        symbol=sym,
                        market=mkt,
                        direction=direction,
                        timeframe=tf,
                        strategy_name=cand.strategy_name,
                        scanner_score=cand.score,
                        market_regime=regime_label,
                        committee_verdict=comm_decision.verdict.value if comm_decision else None,
                        committee_failed_agents=comm_decision.failed_agent_count if comm_decision else 0,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        risk_verdict=RiskVerdict.REJECTED.value,
                        risk_decision_id=order.risk_decision_id,
                        order_id=order.order_id,
                        order_status=order.status.value,
                        outcome="rejected_by_risk",
                        reason=order.rejection_reason or "Rejected by deterministic risk controls.",
                    )
                )

        return PipelineRunResult(
            as_of=now_utc,
            symbols_scanned=scan_res.instruments_scanned,
            candidates_found=len(scan_res.candidates),
            rejected_by_scanner=len(scan_res.rejected),
            validated_plans=validated_count,
            staged_pending_orders=staged_count,
            blocked_or_rejected=blocked_count,
            outcomes=outcomes,
            warnings=warnings,
        )
