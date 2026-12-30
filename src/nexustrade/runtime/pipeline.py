"""Unified Strategy-to-Approval Intelligence Pipeline for NexusTrade 2.0.

Chains the existing Phase 4–12 subsystems without duplicating any business logic:
    StrategyRegistry / Saved Strategy Lab Configs
    -> OpportunityScanner
    -> MarketContextAnalyzer
    -> AICommittee (explicit policy: require_committee vs explicit strategy_only)
    -> TradeSetupValidator
    -> PortfolioRiskManager (final deterministic veto)
    -> RealisticPaperTradingEngine (PENDING_APPROVAL only; never auto-executes)
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from nexustrade.committee import (
    AgentCallStatus,
    AICommittee,
    CommitteeConfig,
    CommitteeDecision,
    CommitteeVerdict,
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
from nexustrade.strategy import (
    StrategyConfigStore,
    StrategyRegistry,
    load_saved_strategies,
)
from nexustrade.trade_validation import (
    SetupValidationConfig,
    SetupValidationStatus,
    TradeSetupValidator,
)

logger = logging.getLogger(__name__)

CommitteePolicy = Literal["require_committee", "strategy_only"]


class PipelineCandidateOutcome(BaseModel):
    """Traceable per-candidate outcome through the full intelligence pipeline."""

    symbol: str
    market: str
    direction: str
    timeframe: str
    strategy_name: str
    strategy_config_id: str | None = None
    strategy_config_version: str | None = None
    strategy_params_snapshot: dict[str, Any] = Field(default_factory=dict)
    scanner_score: float | None = None
    market_regime: str | None = None
    execution_mode: str = "committee_confirmed"
    committee_status: str | None = None
    committee_verdict: str | None = None
    committee_advisory_only: bool = True
    committee_failed_agents: int = 0
    committee_failed_agent_names: list[str] = Field(default_factory=list)
    committee_malformed_agents: list[str] = Field(default_factory=list)
    committee_disagreement_detected: bool = False
    committee_disagreement_summary: str | None = None
    committee_error: str | None = None
    committee_agent_details: list[dict[str, Any]] = Field(default_factory=list)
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
    execution_mode: str = "committee_confirmed"
    committee_policy: CommitteePolicy = "require_committee"
    strategy_source: str = "default_registry"
    active_strategy_config_ids: list[str] = Field(default_factory=list)
    disabled_strategy_config_ids: list[str] = Field(default_factory=list)
    invalid_strategy_configs: list[dict[str, str]] = Field(default_factory=list)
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


def _resolve_committee_policy(
    *,
    committee_policy: CommitteePolicy | None,
    run_committee: bool | None,
) -> CommitteePolicy:
    """Resolve and validate explicit committee policy without silent fallback."""
    if committee_policy is not None:
        if committee_policy not in ("require_committee", "strategy_only"):
            raise ValueError(f"Unsupported committee_policy: {committee_policy!r}")
        if run_committee is not None:
            if committee_policy == "require_committee" and not run_committee:
                raise ValueError(
                    "Contradictory options: committee_policy='require_committee' cannot be "
                    "combined with run_committee=False"
                )
            if committee_policy == "strategy_only" and run_committee:
                raise ValueError(
                    "Contradictory options: committee_policy='strategy_only' cannot be combined "
                    "with run_committee=True"
                )
        return committee_policy
    if run_committee is False:
        return "strategy_only"
    return "require_committee"


def _summarize_agent_opinions(decision: CommitteeDecision) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for op in decision.opinions:
        details.append(
            {
                "agent_name": op.agent_name,
                "role": op.role.value,
                "provider": op.provider,
                "model": op.model,
                "status": op.status.value,
                "verdict": op.verdict.value if op.verdict is not None else None,
                "confidence": op.confidence,
                "fallback_used": op.fallback_used,
                "fallback_from_provider": op.fallback_from_provider,
                "error_detail": op.error_detail,
            }
        )
    return details


def _classify_committee_outcome(
    decision: CommitteeDecision,
    direction: str,
) -> tuple[str, list[str], bool, str]:
    """Classify a CommitteeDecision strictly following existing Phase 7/8 policy.

    Returns ``(committee_status, malformed_agent_names, blocks_staging, detail)``.
    """
    malformed = [
        op.agent_name
        for op in decision.opinions
        if op.status == AgentCallStatus.MALFORMED_OUTPUT
    ]
    opposes = (direction == "LONG" and decision.verdict == CommitteeVerdict.SELL) or (
        direction == "SHORT" and decision.verdict == CommitteeVerdict.BUY
    )

    if malformed:
        return (
            "committee_malformed_output",
            malformed,
            True,
            f"Committee agent(s) returned malformed/invalid output: {malformed}",
        )
    if decision.verdict == CommitteeVerdict.INSUFFICIENT_DATA:
        return (
            "committee_insufficient_data",
            [],
            True,
            (
                f"Committee returned INSUFFICIENT_DATA "
                f"(valid={decision.valid_agent_count}, failed={decision.failed_agents}, "
                f"evidence={decision.evidence_quality})"
            ),
        )
    if decision.failed_agent_count > 0:
        return (
            "committee_partial_failure",
            [],
            True,
            (
                f"Incomplete committee evaluation: {decision.failed_agent_count} agent(s) failed "
                f"({decision.failed_agents})"
            ),
        )
    if opposes:
        return (
            "committee_opposed",
            [],
            True,
            f"Committee verdict {decision.verdict.value} opposes {direction} setup.",
        )
    if decision.disagreement_detected or decision.verdict == CommitteeVerdict.HOLD:
        return (
            "committee_disagreed",
            [],
            True,
            (
                f"Committee did not confirm {direction}: verdict={decision.verdict.value}, "
                f"disagreement={decision.disagreement_summary}"
            ),
        )
    return (
        "committee_confirmed",
        [],
        False,
        f"Committee confirmed {direction} ({decision.valid_agent_count} valid votes).",
    )


class IntelligencePipeline:
    """Orchestrates Phases 4–12 strictly ending in PENDING_APPROVAL paper orders."""

    def __init__(
        self,
        *,
        paper_engine: RealisticPaperTradingEngine,
        strategy_registry: StrategyRegistry | None = None,
        strategy_config_store: StrategyConfigStore | None = None,
        scanner: OpportunityScanner | None = None,
        context_analyzer: MarketContextAnalyzer | None = None,
        llm_router: Any | None = None,
        committee_config: CommitteeConfig | None = None,
        validation_config: SetupValidationConfig | None = None,
    ) -> None:
        self._paper_engine = paper_engine
        self._registry = strategy_registry or StrategyRegistry.default()
        self._strategy_config_store = strategy_config_store
        self._context = context_analyzer or MarketContextAnalyzer()
        self._scanner = scanner
        self._llm_router = llm_router
        self._committee_config = committee_config or CommitteeConfig()
        self._base_validation_config = validation_config or SetupValidationConfig()

    def _build_validator(self, *, require_committee: bool) -> TradeSetupValidator:
        val_cfg = self._base_validation_config.model_copy(
            update={"require_committee": bool(require_committee)}
        )
        return TradeSetupValidator(
            config=val_cfg,
            context_analyzer=self._context,
            store=self._paper_engine._validation_store,
        )

    def _resolve_scanner(
        self,
        *,
        scanner_config: ScannerConfig | None,
        strategy_config_ids: Sequence[str] | None,
    ) -> tuple[
        OpportunityScanner | None, str, list[str], list[str], list[dict[str, str]], list[str]
    ]:
        """Resolve scanner honoring saved Strategy Lab configs when present."""
        if (
            self._scanner is not None
            and self._strategy_config_store is None
            and not strategy_config_ids
        ):
            return self._scanner, "supplied_scanner", [], [], [], []

        if self._strategy_config_store is None:
            scanner = self._scanner or OpportunityScanner(
                registry=self._registry, context_analyzer=self._context
            )
            return scanner, "default_registry", [], [], [], []

        loaded = load_saved_strategies(
            self._strategy_config_store,
            registry=self._registry,
            config_ids=strategy_config_ids,
            strategy_types=(
                scanner_config.strategies if scanner_config and scanner_config.strategies else None
            ),
        )
        warnings = list(loaded.warnings)
        active_ids = [s.strategy_id for s in loaded.strategies]

        if loaded.total_saved == 0 and not strategy_config_ids:
            scanner = self._scanner or OpportunityScanner(
                registry=self._registry, context_analyzer=self._context
            )
            return scanner, "default_registry", [], [], [], warnings

        if not loaded.strategies:
            warnings.append(
                "Saved Strategy Lab configurations exist (or were explicitly selected), "
                "but zero enabled valid configurations matched; refusing to fall back to default "
                "strategies."
            )
            return (
                None,
                "saved_configs",
                [],
                loaded.disabled_configs,
                loaded.invalid_configs,
                warnings,
            )

        scanner = OpportunityScanner(
            config=scanner_config,
            registry=self._registry,
            custom_strategies=loaded.strategies,
            context_analyzer=self._context,
        )
        return (
            scanner,
            "saved_configs",
            active_ids,
            loaded.disabled_configs,
            loaded.invalid_configs,
            warnings,
        )

    async def run_on_bars(
        self,
        bars_by_key: Mapping[tuple[str, str], Sequence[OHLCV]],
        *,
        watchlist: Sequence[WatchlistItem],
        scanner_config: ScannerConfig | None = None,
        run_committee: bool | None = None,
        committee_policy: CommitteePolicy | None = None,
        strategy_config_ids: Sequence[str] | None = None,
        cost_profile: Mapping[str, float] | None = None,
        as_of: datetime | None = None,
        max_stage: int = 5,
    ) -> PipelineRunResult:
        """Run the complete pipeline deterministically on supplied closed OHLCV bars.

        Never approves or executes orders. When ``committee_policy`` is
        ``"require_committee"`` (the default), unavailable, malformed, incomplete,
        insufficient, opposing, or disagreeing committee evaluations never create
        pending paper orders. Strategy-only mode must be explicitly requested and
        is recorded in both results and audit history.
        """
        eff_policy = _resolve_committee_policy(
            committee_policy=committee_policy, run_committee=run_committee
        )
        execution_mode = (
            "committee_confirmed"
        ) if eff_policy == "require_committee" else "strategy_only"

        now_utc = as_of.astimezone(UTC) if as_of is not None else datetime.now(UTC)
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        scanner, strat_source, active_cfg_ids, disabled_cfg_ids, invalid_cfgs, warnings = (
            self._resolve_scanner(
                scanner_config=scanner_config,
                strategy_config_ids=strategy_config_ids,
            )
        )
        if eff_policy == "strategy_only":
            warnings.append(
                "EXPLICIT strategy_only execution mode active: AI committee confirmation bypassed "
                "by caller configuration."
            )

        if scanner is None:
            result = PipelineRunResult(
                as_of=now_utc,
                execution_mode=execution_mode,
                committee_policy=eff_policy,
                strategy_source=strat_source,
                active_strategy_config_ids=active_cfg_ids,
                disabled_strategy_config_ids=disabled_cfg_ids,
                invalid_strategy_configs=invalid_cfgs,
                symbols_scanned=0,
                candidates_found=0,
                rejected_by_scanner=0,
                validated_plans=0,
                staged_pending_orders=0,
                blocked_or_rejected=0,
                outcomes=[],
                warnings=warnings,
            )
            self._audit_pipeline_run(result)
            return result

        scan_res = scanner.scan_bars(
            bars_by_key,
            watchlist=list(watchlist),
            as_of=now_utc,
            config=scanner_config,
        )
        warnings.extend(scan_res.warnings)

        validator = self._build_validator(require_committee=(eff_policy == "require_committee"))
        outcomes: list[PipelineCandidateOutcome] = []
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

            base_kwargs: dict[str, Any] = {
                "symbol": sym,
                "market": mkt,
                "direction": direction,
                "timeframe": tf,
                "strategy_name": cand.strategy_name,
                "strategy_config_id": cand.strategy_config_id,
                "strategy_config_version": cand.strategy_config_version,
                "strategy_params_snapshot": dict(cand.strategy_params_snapshot),
                "scanner_score": cand.score,
                "execution_mode": execution_mode,
            }

            if not bars:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        **base_kwargs,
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
            base_kwargs["market_regime"] = regime_label

            # Phase 7: Explicit AI Committee policy (never falls back silently!)
            comm_decision: CommitteeDecision | None = None
            comm_status: str = "strategy_only_explicit"
            comm_blocks: bool = False
            comm_detail: str = "Explicitly skipped under committee_policy='strategy_only'."
            comm_error: str | None = None
            malformed_agents: list[str] = []
            agent_details: list[dict[str, Any]] = []

            if eff_policy == "require_committee":
                if self._llm_router is None:
                    comm_status = "committee_unavailable"
                    comm_error = "No LLM router configured for required four-agent committee."
                    warnings.append(f"AI committee unavailable for {sym}: {comm_error}")
                    blocked_count += 1
                    outcomes.append(
                        PipelineCandidateOutcome(
                            **base_kwargs,
                            committee_status=comm_status,
                            committee_error=comm_error,
                            outcome="blocked_committee_unavailable",
                            reason=comm_error,
                        )
                    )
                    continue

                evidence = build_evidence_packet(
                    case_id=f"pipe_{sym}_{tf}_{cand.strategy_config_id or cand.strategy_name}",
                    symbol=sym,
                    market=mkt,
                    bars_by_timeframe={tf: bars},
                    market_context=sym_ctx,
                    as_of=now_utc,
                )
                try:
                    raw_decision = await AICommittee(
                        self._llm_router, config=self._committee_config
                    ).evaluate(evidence)
                except Exception as exc:
                    comm_status = "committee_unavailable"
                    comm_error = str(exc) or type(exc).__name__
                    warnings.append(f"AI committee unavailable for {sym}: {comm_error}")
                    blocked_count += 1
                    outcomes.append(
                        PipelineCandidateOutcome(
                            **base_kwargs,
                            committee_status=comm_status,
                            committee_error=comm_error,
                            outcome="blocked_committee_unavailable",
                            reason=(
                                f"Required AI committee failed ({comm_error}); "
                                "refusing silent fallback to strategy-only mode."
                            ),
                        )
                    )
                    continue

                if not isinstance(raw_decision, CommitteeDecision):
                    comm_status = "committee_malformed_output"
                    comm_error = f"Expected CommitteeDecision, got {type(raw_decision).__name__}"
                    warnings.append(f"AI committee returned invalid object for {sym}: {comm_error}")
                    blocked_count += 1
                    outcomes.append(
                        PipelineCandidateOutcome(
                            **base_kwargs,
                            committee_status=comm_status,
                            committee_error=comm_error,
                            outcome="blocked_committee_malformed_output",
                            reason=comm_error,
                        )
                    )
                    continue

                comm_decision = raw_decision
                agent_details = _summarize_agent_opinions(comm_decision)
                comm_status, malformed_agents, comm_blocks, comm_detail = (
                    _classify_committee_outcome(comm_decision, direction)
                )
                base_kwargs.update(
                    {
                        "committee_verdict": comm_decision.verdict.value,
                        "committee_failed_agents": comm_decision.failed_agent_count,
                        "committee_failed_agent_names": list(comm_decision.failed_agents),
                        "committee_malformed_agents": malformed_agents,
                        "committee_disagreement_detected": comm_decision.disagreement_detected,
                        "committee_disagreement_summary": comm_decision.disagreement_summary,
                        "committee_agent_details": agent_details,
                    }
                )
            base_kwargs["committee_status"] = comm_status

            # Phase 8: Deterministic Trade Setup Validation (always runs to preserve plan audit)
            cand_targets: list[float] = []
            if getattr(cand, "targets", None):
                for t in cand.targets:
                    t_px = getattr(t, "price", t)
                    if isinstance(t_px, (int, float)) and t_px > 0:
                        cand_targets.append(float(t_px))

            try:
                plan = validator.validate(
                    {
                        "symbol": sym,
                        "market": mkt,
                        "direction": direction,
                        "timeframe": tf,
                        "strategy_name": cand.strategy_name,
                        "strategy_config_id": cand.strategy_config_id,
                        "strategy_config_version": cand.strategy_config_version,
                        "strategy_params_snapshot": dict(cand.strategy_params_snapshot),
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
                        **base_kwargs,
                        outcome="blocked_validation_error",
                        reason=str(exc),
                    )
                )
                continue

            # Explicit gate: under require_committee, any committee failure/non-confirmation blocks
            # staging.
            if eff_policy == "require_committee" and comm_blocks:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        **base_kwargs,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        outcome=f"blocked_{comm_status}",
                        reason=comm_detail,
                    )
                )
                continue

            if plan.status != SetupValidationStatus.VALID:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        **base_kwargs,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        outcome="blocked_invalid_setup",
                        reason="; ".join(
                            plan.rejection_reasons or plan.warnings or ["Setup not VALID"]
                        ),
                    )
                )
                continue

            validated_count += 1

            # Phase 9 + Phase 12: Deterministic risk veto -> PENDING_APPROVAL (NEVER executes!)
            side: Literal["buy", "sell"] = "buy" if direction == "LONG" else "sell"
            last_bar_ts = bars[-1].timestamp.strftime("%Y%m%dT%H%M")
            cfg_key = cand.strategy_config_id or cand.strategy_name
            idem_cid = f"pipe:{sym}:{tf}:{cfg_key}:{direction}:{last_bar_ts}"

            order_meta: dict[str, Any] = {
                "execution_mode": execution_mode,
                "committee_policy": eff_policy,
                "committee_status": comm_status,
                "strategy_only_explicit": (eff_policy == "strategy_only"),
                "strategy_name": cand.strategy_name,
                "strategy_config_id": cand.strategy_config_id,
                "strategy_config_version": cand.strategy_config_version,
                "strategy_params_snapshot": dict(cand.strategy_params_snapshot),
            }
            if comm_decision is not None:
                order_meta["committee_decision_id"] = comm_decision.decision_id
                order_meta["committee_verdict"] = comm_decision.verdict.value
                order_meta["committee_failed_agents"] = list(comm_decision.failed_agents)

            try:
                order = self._paper_engine.submit_order_for_approval(
                    symbol=sym,
                    side=side,
                    order_type="market",
                    market=mkt,
                    reference_price=plan.entry_price,
                    stop_loss=plan.stop_loss.stop_loss_price if plan.stop_loss else None,
                    plan_id=plan.plan_id
                    if self._paper_engine._validation_store is not None
                    else None,
                    timeframe=tf,
                    client_order_id=idem_cid,
                    metadata=order_meta,
                )
            except ValueError as exc:
                blocked_count += 1
                outcomes.append(
                    PipelineCandidateOutcome(
                        **base_kwargs,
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
                        **base_kwargs,
                        validation_status=plan.status.value,
                        plan_id=plan.plan_id,
                        risk_verdict=str(
                            order.metadata.get("risk_verdict", RiskVerdict.APPROVED.value)
                        ),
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
                        **base_kwargs,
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

        result = PipelineRunResult(
            as_of=now_utc,
            execution_mode=execution_mode,
            committee_policy=eff_policy,
            strategy_source=strat_source,
            active_strategy_config_ids=active_cfg_ids,
            disabled_strategy_config_ids=disabled_cfg_ids,
            invalid_strategy_configs=invalid_cfgs,
            symbols_scanned=scan_res.instruments_scanned,
            candidates_found=len(scan_res.candidates),
            rejected_by_scanner=len(scan_res.rejected),
            validated_plans=validated_count,
            staged_pending_orders=staged_count,
            blocked_or_rejected=blocked_count,
            outcomes=outcomes,
            warnings=warnings,
        )
        self._audit_pipeline_run(result)
        return result

    def _audit_pipeline_run(self, result: PipelineRunResult) -> None:
        audit_fn = getattr(self._paper_engine, "_audit_event", None)
        if not callable(audit_fn):
            return
        audit_fn(
            "pipeline_run",
            (
                f"Pipeline completed mode={result.execution_mode} "
                f"source={result.strategy_source} scanned={result.symbols_scanned} "
                f"candidates={result.candidates_found} staged={result.staged_pending_orders} "
                f"blocked={result.blocked_or_rejected}"
            ),
            level="warn"
            if (result.execution_mode == "strategy_only" or result.invalid_strategy_configs)
            else "info",
            metadata={
                "execution_mode": result.execution_mode,
                "committee_policy": result.committee_policy,
                "strategy_source": result.strategy_source,
                "active_strategy_config_ids": result.active_strategy_config_ids,
                "disabled_strategy_config_ids": result.disabled_strategy_config_ids,
                "invalid_strategy_configs": result.invalid_strategy_configs,
                "warnings": result.warnings[:10],
            },
        )
