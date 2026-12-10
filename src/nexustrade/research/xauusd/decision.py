"""Strict AI handoff contract; validates suggestions without creating orders."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from .models import MarketState, Opportunity, RiskReview


@dataclass(frozen=True)
class AgentDecision:
    action: Literal["long", "short", "no_trade"]
    confidence: float
    rationale: str
    candidate_key: str | None = None


@dataclass(frozen=True)
class DecisionValidation:
    accepted: bool
    action: Literal["long", "short", "no_trade"]
    reasons: tuple[str, ...]
    opportunity: Opportunity | None = None
    risk_review: RiskReview | None = None


def candidate_key(opportunity: Opportunity) -> str:
    return f"{opportunity.setup}:{opportunity.side}:{opportunity.timestamp.isoformat()}"


def build_agent_context(
    state: MarketState,
    opportunities: Sequence[Opportunity],
    risk_reviews: Sequence[RiskReview],
) -> dict[str, Any]:
    """Build the bounded, JSON-ready evidence packet supplied to AI agents."""
    if len(opportunities) != len(risk_reviews):
        raise ValueError("Every opportunity must have exactly one risk review")
    return {
        "market_state": state.to_agent_payload(),
        "candidates": [
            {
                "candidate_key": candidate_key(opportunity),
                "opportunity": opportunity.to_agent_payload(),
                "risk_review": {
                    "approved_for_consideration": review.approved_for_consideration,
                    "reasons": list(review.reasons),
                    "risk_distance": review.risk_distance,
                    "reward_risk": review.reward_risk,
                    "risk_cash": review.risk_cash,
                    "abstract_quantity": review.quantity,
                },
            }
            for opportunity, review in zip(opportunities, risk_reviews, strict=True)
        ],
        "decision_contract": {
            "allowed_actions": ["long", "short", "no_trade"],
            "must_select_existing_candidate": True,
            "may_modify_entry_stop_target_or_quantity": False,
            "must_choose_no_trade_if_no_candidate_is_suitable": True,
            "confluence_score_is_win_probability": False,
            "this_packet_authorizes_order_creation": False,
        },
    }


def validate_agent_decision(
    decision: AgentDecision,
    opportunities: Sequence[Opportunity],
    risk_reviews: Sequence[RiskReview],
) -> DecisionValidation:
    """Reject invented or risk-rejected ideas; this function never creates orders."""
    if len(opportunities) != len(risk_reviews):
        raise ValueError("Every opportunity must have exactly one risk review")
    if not math.isfinite(decision.confidence) or not 0 <= decision.confidence <= 1:
        return DecisionValidation(False, decision.action, ("Confidence must be between 0 and 1",))
    if not decision.rationale.strip():
        return DecisionValidation(False, decision.action, ("A non-empty rationale is required",))
    if decision.action == "no_trade":
        if decision.candidate_key is not None:
            return DecisionValidation(
                False, "no_trade", ("No-trade decisions must not select a candidate",)
            )
        return DecisionValidation(True, "no_trade", ())
    if decision.action not in {"long", "short"}:
        return DecisionValidation(False, "no_trade", ("Unsupported decision action",))
    if not decision.candidate_key:
        return DecisionValidation(False, "no_trade", ("A detector candidate must be selected",))
    for opportunity, review in zip(opportunities, risk_reviews, strict=True):
        if candidate_key(opportunity) != decision.candidate_key:
            continue
        if opportunity.side != decision.action:
            return DecisionValidation(
                False, "no_trade", ("Decision side does not match candidate",)
            )
        if not review.approved_for_consideration:
            return DecisionValidation(
                False, "no_trade", ("Selected candidate failed deterministic risk review",),
                opportunity, review,
            )
        return DecisionValidation(True, decision.action, (), opportunity, review)
    return DecisionValidation(
        False, "no_trade", ("AI selected a candidate that was not supplied by the detectors",)
    )
