"""Post-event forecast evaluation, Brier calibration & learning feedback store."""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from statistics import mean
from typing import Any

from nexustrade.news_trading.models import (
    EventReactionRecord,
    EventTradeThesis,
    ForecastEvaluationRecord,
    NewsEventRecord,
    OutcomeBucket,
)
from nexustrade.news_trading.store import NewsTradingStore


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def evaluate_thesis_against_outcome(
    event: NewsEventRecord,
    thesis: EventTradeThesis,
    reaction: EventReactionRecord | None,
    *,
    missed_move_threshold_pct: float = 3.0,
) -> ForecastEvaluationRecord:
    """Compare a frozen decision-time thesis with realized post-event behaviour.

    Never leaks realized outcomes back into decision-time records.
    """
    now = datetime.now(UTC)
    p50 = thesis.expected_return_dist.p50_pct if thesis.expected_return_dist else None
    p10 = thesis.expected_return_dist.p10_pct if thesis.expected_return_dist else None
    p90 = thesis.expected_return_dist.p90_pct if thesis.expected_return_dist else None

    if reaction is None or reaction.ret_5d_pct is None:
        return ForecastEvaluationRecord(
            eval_id=_new_id("fev"),
            event_id=event.event_id,
            thesis_id=thesis.thesis_id,
            symbol=thesis.symbol or event.primary_symbol or "UNKNOWN",
            category=event.category,
            market=event.primary_market,
            decision_timestamp=thesis.decision_timestamp,
            predicted_direction=thesis.direction_decision,
            predicted_entry_rec=thesis.entry_recommendation,
            predicted_confidence=thesis.confidence,
            predicted_p50_pct=p50,
            predicted_p10_pct=p10,
            predicted_p90_pct=p90,
            expected_duration_days=thesis.expected_duration_days,
            predicted_priced_in_prob=thesis.already_priced_in_prob,
            realized_ret_1d_pct=reaction.ret_1d_pct if reaction else None,
            realized_reaction_type=reaction.reaction_type if reaction else "insufficient_data",
            outcome_bucket="pending_outcome",
            learning_notes=["Awaiting complete 5-session post-event outcome bars."],
            evaluated_at=now,
        )

    realized = (
        reaction.abnormal_ret_5d_pct
        if reaction.abnormal_ret_5d_pct is not None
        else reaction.ret_5d_pct
    )
    raw_5d = reaction.ret_5d_pct
    notes: list[str] = []

    dir_correct: bool | None = None
    brier: float | None = None
    bucket: OutcomeBucket

    if thesis.direction_decision == "abstain":
        if abs(raw_5d) >= missed_move_threshold_pct:
            bucket = "missed_opportunity"
            notes.append(
                f"Abstained before {raw_5d:+.2f}% 5d move "
                f"(threshold {missed_move_threshold_pct:.1f}%)."
            )
        else:
            bucket = "true_negative_abstain"
            notes.append("Appropriately abstained on muted/small move.")
    else:
        expected_sign = 1.0 if thesis.direction_decision == "long" else -1.0
        dir_correct = (expected_sign * realized) > 0.0
        outcome_prob = 1.0 if dir_correct else 0.0
        brier = round((thesis.confidence - outcome_prob) ** 2, 4)
        bucket = "true_positive" if dir_correct else "false_positive"
        basis = "abnormal" if reaction.abnormal_ret_5d_pct is not None else "raw"
        notes.append(
            f"Predicted {thesis.direction_decision} ({thesis.confidence:.2f}); "
            f"realized {basis} 5d={realized:+.2f}%."
        )

    mag_err = round(abs(realized - p50), 3) if p50 is not None else None
    covered = (p10 <= realized <= p90) if (p10 is not None and p90 is not None) else None
    if covered is False:
        notes.append(f"Realized {realized:+.2f}% fell outside P10/P90 [{p10:+.2f}%, {p90:+.2f}%].")

    cont_matched: bool | None = None
    if thesis.continuation_risk and reaction.reaction_type in ("continuation", "reversal"):
        cont_matched = reaction.reaction_type == "continuation"

    priced_matched: bool | None = None
    if thesis.already_priced_in_prob is not None:
        pred_pi = thesis.already_priced_in_prob >= 0.5
        real_pi = reaction.reaction_type == "already_priced_in"
        priced_matched = pred_pi == real_pi

    return ForecastEvaluationRecord(
        eval_id=_new_id("fev"),
        event_id=event.event_id,
        thesis_id=thesis.thesis_id,
        symbol=thesis.symbol or event.primary_symbol or "UNKNOWN",
        category=event.category,
        market=event.primary_market,
        decision_timestamp=thesis.decision_timestamp,
        predicted_direction=thesis.direction_decision,
        predicted_entry_rec=thesis.entry_recommendation,
        predicted_confidence=thesis.confidence,
        predicted_p50_pct=p50,
        predicted_p10_pct=p10,
        predicted_p90_pct=p90,
        expected_duration_days=thesis.expected_duration_days,
        predicted_priced_in_prob=thesis.already_priced_in_prob,
        realized_ret_1d_pct=reaction.ret_1d_pct,
        realized_ret_5d_pct=reaction.ret_5d_pct,
        realized_ret_10d_pct=reaction.ret_10d_pct,
        realized_ret_20d_pct=reaction.ret_20d_pct,
        realized_abnormal_5d_pct=reaction.abnormal_ret_5d_pct,
        realized_reaction_type=reaction.reaction_type,
        direction_correct=dir_correct,
        magnitude_error_pct=mag_err,
        interval_covered=covered,
        continuation_matched=cont_matched,
        priced_in_matched=priced_matched,
        brier_score=brier,
        outcome_bucket=bucket,
        learning_notes=notes,
        evaluated_at=now,
    )


def summarize_forecast_evaluations(evals: list[ForecastEvaluationRecord]) -> dict[str, Any]:
    """Compute calibration (Brier + reliability bins), error & bucket summaries."""
    completed = [e for e in evals if e.outcome_bucket != "pending_outcome"]
    directional = [e for e in completed if e.direction_correct is not None]
    briers = [e.brier_score for e in directional if e.brier_score is not None]
    mag_errs = [e.magnitude_error_pct for e in completed if e.magnitude_error_pct is not None]
    covs = [e.interval_covered for e in completed if e.interval_covered is not None]
    pi_checks = [e.priced_in_matched for e in completed if e.priced_in_matched is not None]

    # Calibration bins
    bins: dict[str, list[ForecastEvaluationRecord]] = defaultdict(list)
    for e in directional:
        if e.predicted_confidence < 0.4:
            bins["0.0-0.4"].append(e)
        elif e.predicted_confidence < 0.6:
            bins["0.4-0.6"].append(e)
        elif e.predicted_confidence < 0.8:
            bins["0.6-0.8"].append(e)
        else:
            bins["0.8-1.0"].append(e)
    reliability = {
        label: {
            "count": len(items),
            "avg_confidence": round(mean(x.predicted_confidence for x in items), 3),
            "empirical_accuracy": round(
                sum(1 for x in items if x.direction_correct) / len(items), 3
            ),
        }
        for label, items in sorted(bins.items())
    }

    by_cat: dict[str, list[ForecastEvaluationRecord]] = defaultdict(list)
    for e in completed:
        by_cat[e.category.value].append(e)
    cat_summary = {
        c: {
            "count": len(items),
            "directional": sum(1 for x in items if x.direction_correct is not None),
            "accuracy_pct": (
                round(
                    sum(1 for x in items if x.direction_correct is True)
                    / sum(1 for x in items if x.direction_correct is not None)
                    * 100.0,
                    1,
                )
                if any(x.direction_correct is not None for x in items)
                else None
            ),
        }
        for c, items in sorted(by_cat.items())
    }

    return {
        "total_records": len(evals),
        "completed": len(completed),
        "pending_outcome": len(evals) - len(completed),
        "directional_calls": len(directional),
        "direction_accuracy_pct": (
            round(sum(1 for x in directional if x.direction_correct) / len(directional) * 100.0, 2)
            if directional
            else None
        ),
        "mean_brier_score": round(mean(briers), 4) if briers else None,
        "mean_abs_magnitude_error_pct": round(mean(mag_errs), 3) if mag_errs else None,
        "p10_p90_coverage_pct": (
            round(sum(1 for c in covs if c) / len(covs) * 100.0, 1) if covs else None
        ),
        "priced_in_accuracy_pct": (
            round(sum(1 for p in pi_checks if p) / len(pi_checks) * 100.0, 1) if pi_checks else None
        ),
        "buckets": dict(Counter(e.outcome_bucket for e in evals)),
        "calibration_bins": reliability,
        "by_category": cat_summary,
    }


def reconcile_store_forecasts(store: NewsTradingStore) -> dict[str, Any]:
    """Evaluate all stored theses against realized reactions in SQLite."""
    events_by_id = {e.event_id: e for e in store.load_events()}
    rxns_by_event = {r.event_id: r for r in store.load_reactions()}
    theses = store.load_event_theses(limit=1000)
    records: list[ForecastEvaluationRecord] = []
    for th in theses:
        ev = events_by_id.get(th.event_id)
        if ev is None or not th.valid_for_evaluation:
            continue
        rec = evaluate_thesis_against_outcome(ev, th, rxns_by_event.get(th.event_id))
        store.save_forecast_eval(rec)
        records.append(rec)
    return summarize_forecast_evaluations(records)
