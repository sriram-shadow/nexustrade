"""Four-AI committee adapter reusing NexusTrade's existing AICommittee."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from nexustrade.committee.engine import AICommittee
from nexustrade.committee.models import (
    CommitteeConfig,
    CommitteeDecision,
    CommitteeEvidencePacket,
    CommitteeVerdict,
)
from nexustrade.news_trading.market_context import BLOCKING_CONFIRMATION_STATES
from nexustrade.news_trading.models import (
    CommitteeRecommendation,
    CommitteeReviewRecord,
    EventTradeThesis,
    NewsEventRecord,
)
from nexustrade.news_trading.store import NewsTradingStore


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def build_news_committee_packet(
    event: NewsEventRecord,
    thesis: EventTradeThesis,
) -> CommitteeEvidencePacket:
    """Package point-in-time event, analogue evidence, market context & thesis."""
    missing: list[str] = list(thesis.unknowns)
    if thesis.market_context:
        missing.extend(thesis.market_context.missing_fields)
    missing = sorted(set(missing))

    ev_quality: str = "complete"
    if thesis.analogue_evidence is None or thesis.analogue_evidence.count_with_outcomes < 3:
        ev_quality = "partial"
    if thesis.market_context is None or thesis.market_context.pre_event_close is None:
        ev_quality = "partial" if ev_quality == "complete" else "insufficient"

    mc_dict = thesis.market_context.model_dump(mode="json") if thesis.market_context else None
    analogue_summary = (
        {
            "count": thesis.analogue_evidence.count,
            "count_with_outcomes": thesis.analogue_evidence.count_with_outcomes,
            "continuation_rate_pct": thesis.analogue_evidence.continuation_rate_pct,
            "reversal_rate_pct": thesis.analogue_evidence.reversal_rate_pct,
            "already_priced_in_rate_pct": thesis.analogue_evidence.already_priced_in_rate_pct,
            "horizon_stats": {
                k: v.model_dump() for k, v in thesis.analogue_evidence.horizon_stats.items()
            },
            "uncertainty_note": thesis.analogue_evidence.uncertainty_note,
        }
        if thesis.analogue_evidence
        else {}
    )
    return CommitteeEvidencePacket(
        case_id=f"news_{event.event_id}_{thesis.thesis_id}",
        symbol=thesis.symbol or event.primary_symbol or "UNKNOWN",
        market=event.primary_market.value,
        as_of=thesis.decision_timestamp,
        current_price=thesis.market_context.price if thesis.market_context else None,
        fundamentals={
            "event_title": event.title,
            "event_summary": event.summary,
            "category": event.category.value,
            "eps_estimate": event.eps_estimate,
            "eps_reported": event.eps_reported,
            "numeric_surprise_pct": event.numeric_surprise_pct,
            "eps_surprise_quality": event.eps_surprise_quality,
            "eps_surprise_reliable": event.eps_surprise_reliable,
            "timestamp_precision": event.timestamp_precision,
            "materiality_score": event.materiality_score,
            "event_facts": thesis.event_facts,
            "assumptions": thesis.assumptions,
            "unknowns": thesis.unknowns,
            "analogue_evidence": analogue_summary,
        },
        market_context=mc_dict,
        candidate={
            "proposed_direction": thesis.direction_decision,
            "entry_recommendation": thesis.entry_recommendation,
            "thesis_confidence": thesis.confidence,
            "thesis_uncertainty": thesis.uncertainty,
            "expected_duration_days": thesis.expected_duration_days,
            "stop_loss_price": thesis.stop_loss_price,
            "take_profit_price": thesis.take_profit_price,
            "already_priced_in_prob": thesis.already_priced_in_prob,
            "causal_explanation": thesis.causal_explanation,
            "entry_conditions": thesis.entry_conditions,
            "invalidation_conditions": thesis.invalidation_conditions,
            "supporting_evidence": thesis.supporting_evidence,
            "contradicting_evidence": thesis.contradicting_evidence,
            "warnings": (
                ["High already-priced-in probability"]
                if (thesis.already_priced_in_prob or 0.0) >= 0.6
                else []
            ),
        },
        missing_fields=missing[:15],
        evidence_quality=ev_quality,  # type: ignore[arg-type]
    )


def map_committee_recommendation(
    thesis: EventTradeThesis,
    decision: CommitteeDecision,
) -> CommitteeRecommendation:
    """Critically gate the primary AI's thesis — NEVER blindly rubber-stamp."""
    if thesis.entry_recommendation == "ABSTAIN" or thesis.direction_decision == "abstain":
        return "ABSTAIN"
    if decision.deferred_models and decision.valid_agent_count == 0:
        return "DEFERRED"
    if decision.verdict == CommitteeVerdict.INSUFFICIENT_DATA:
        return "ABSTAIN"
    if decision.verdict == CommitteeVerdict.HOLD:
        return "REJECT" if decision.disagreement_detected else "ABSTAIN"

    expected = (
        CommitteeVerdict.BUY if thesis.direction_decision == "long" else CommitteeVerdict.SELL
    )
    if decision.verdict != expected:
        return "REJECT"
    if decision.disagreement_detected and decision.consensus_ratio < 0.66:
        return "REJECT"
    if decision.confidence < 0.50:
        return "ABSTAIN"
    return "APPROVE_FOR_MANUAL_REVIEW"


class NewsCommitteeReviewer:
    """Runs NexusTrade's staged 4-AI AICommittee selectively on candidate theses."""

    def __init__(
        self,
        llm_router: Any,
        *,
        store: NewsTradingStore | None = None,
        config: CommitteeConfig | None = None,
        committee: AICommittee | None = None,
    ) -> None:
        self._store = store
        self._committee = committee or AICommittee(llm_router, config=config)

    @property
    def committee(self) -> AICommittee:
        return self._committee

    def should_review(self, thesis: EventTradeThesis) -> bool:
        """Review ONLY actionable ENTER_NOW theses (never WAIT_FOR_CONFIRMATION or ABSTAIN)."""
        if thesis.entry_recommendation != "ENTER_NOW":
            return False
        if thesis.direction_decision not in ("long", "short") or not thesis.symbol:
            return False
        if not thesis.valid_for_evaluation:
            return False
        if (
            thesis.market_context is not None
            and thesis.market_context.confirmation_state in BLOCKING_CONFIRMATION_STATES
        ):
            return False
        return True

    async def areview_thesis(
        self,
        event: NewsEventRecord,
        thesis: EventTradeThesis,
        *,
        force: bool = False,
    ) -> CommitteeReviewRecord:
        """Review ONLY eligible ENTER_NOW theses. ``force=True`` never bypasses eligibility."""
        del force  # Entry-state and confirmation-state gates are unconditionally enforced.
        now = datetime.now(UTC)
        # Hard block on adverse/blocking confirmation states.
        if (
            thesis.market_context is not None
            and thesis.market_context.confirmation_state in BLOCKING_CONFIRMATION_STATES
        ):
            rec_blk = CommitteeReviewRecord(
                review_id=_new_id("crev"),
                event_id=event.event_id,
                thesis_id=thesis.thesis_id,
                evidence_snapshot_hash=thesis.evidence_snapshot_hash,
                symbol=thesis.symbol or event.primary_symbol or "UNKNOWN",
                verdict="HOLD",
                recommendation="REJECT",
                confidence=0.0,
                consensus_ratio=0.0,
                summary=(
                    "Blocked by market confirmation state: "
                    f"{thesis.market_context.confirmation_state!r}."
                ),
                reviewed_at=now,
            )
            if self._store is not None:
                self._store.save_committee_review(rec_blk)
            return rec_blk

        # Hard block on non-ENTER_NOW, non-directional, missing symbol, or invalidated theses.
        if not self.should_review(thesis):
            rec = CommitteeReviewRecord(
                review_id=_new_id("crev"),
                event_id=event.event_id,
                thesis_id=thesis.thesis_id,
                evidence_snapshot_hash=thesis.evidence_snapshot_hash,
                symbol=thesis.symbol or event.primary_symbol or "UNKNOWN",
                verdict="ABSTAIN",
                recommendation="ABSTAIN",
                confidence=0.0,
                consensus_ratio=0.0,
                summary=(
                    f"Blocked 4-AI committee: entry_rec={thesis.entry_recommendation!r}, "
                    f"direction={thesis.direction_decision!r}, "
                    f"valid={thesis.valid_for_evaluation} "
                    "(only valid directional ENTER_NOW theses may be reviewed)."
                ),
                reviewed_at=now,
            )
            if self._store is not None:
                self._store.save_committee_review(rec)
            return rec

        packet = build_news_committee_packet(event, thesis)
        t0 = time.perf_counter()
        decision = await self._committee.evaluate(packet)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec_action = map_committee_recommendation(thesis, decision)

        disagreements: list[str] = []
        if decision.disagreement_detected:
            disagreements.append(decision.disagreement_summary)
        key_risks: list[str] = []
        for op in decision.opinions:
            key_risks.extend(op.risks[:3])
            key_risks.extend(op.counter_evidence[:2])
        # Deduplicate while preserving order
        seen_r: set[str] = set()
        dedup_risks: list[str] = []
        for r in key_risks:
            if r not in seen_r:
                seen_r.add(r)
                dedup_risks.append(r)

        record = CommitteeReviewRecord(
            review_id=_new_id("crev"),
            event_id=event.event_id,
            thesis_id=thesis.thesis_id,
            evidence_snapshot_hash=thesis.evidence_snapshot_hash,
            symbol=packet.symbol,
            verdict=decision.verdict.value,
            recommendation=rec_action,
            confidence=decision.confidence,
            consensus_ratio=decision.consensus_ratio,
            valid_agents=decision.valid_agent_count,
            failed_agents=decision.failed_agent_count,
            disagreements=disagreements,
            key_risks=dedup_risks[:12],
            opinions_json=[op.model_dump(mode="json") for op in decision.opinions],
            summary=decision.summary_reasoning,
            latency_ms=round(elapsed_ms, 2),
            reviewed_at=now,
        )
        if self._store is not None:
            self._store.save_committee_review(record)
        return record

    def review_thesis(
        self,
        event: NewsEventRecord,
        thesis: EventTradeThesis,
        *,
        force: bool = False,
    ) -> CommitteeReviewRecord:
        return _run_coro_sync(self.areview_thesis(event, thesis, force=force))
