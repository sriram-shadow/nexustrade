"""Intelligent event-analysis engine producing structured EventTradeThesis records.

Uses NexusTrade's shared ``LLMRouter`` via ``NewsLLMBridge`` (no parallel HTTP client).
Zero keyword-based directional decisions in the intelligence path:
  - Tier 0 (``triage_event``): materiality, timestamp quality, missing context only.
  - Tier 1/2 (``analyze_event_to_thesis``): LLM reasoning over facts, outcome-aware
    historical analogue distributions, and point-in-time market context.
  - On LLM unavailability / 429 / cooldown: event remains ``pending_analysis`` or
    ``deferred_cooldown`` (never coerces to keyword long/short).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from nexustrade.llm.router import DEEP, FAST
from nexustrade.news_trading.analyzer import (
    find_historical_analogues,
    retrieve_analogue_evidence,
)
from nexustrade.news_trading.llm_bridge import NewsLLMBridge
from nexustrade.news_trading.models import (
    AIEventAssessment,
    AIInferenceAuditRecord,
    AITier,
    AnalogueEvidenceSummary,
    DirectionalAssessment,
    EntryRecommendation,
    EventCategory,
    EventReactionRecord,
    EventTradeThesis,
    MarketContextSnapshot,
    NewsEventRecord,
    ReturnDistribution,
)
from nexustrade.news_trading.store import NewsTradingStore

LLMCaller = Callable[[str, str, dict[str, Any]], tuple[str, float]]

_FORBIDDEN_CONTEXT_TOKENS = ("post", "future", "ret_5d", "cross_market_moves_5d")

_CATEGORY_GUIDANCE: dict[EventCategory, str] = {
    EventCategory.EARNINGS: (
        "Analyze revenue/EPS surprise quality, guidance changes, margins, cash flow, "
        "one-offs, business-specific drivers, and analyst expectations."
    ),
    EventCategory.CENTRAL_BANK: (
        "Analyze actual vs expected policy action, forward guidance, interest-rate path, "
        "inflation/growth trade-off, FX/bond-yield spillover, and equity/gold impact."
    ),
    EventCategory.MACRO_INFLATION: (
        "Analyze actual vs consensus data, sticky vs transient components, rate-path "
        "repricing, currency moves, and sector sensitivity."
    ),
    EventCategory.GEOPOLITICS: (
        "Analyze exactly what changed, directly exposed companies/commodities, supply-chain "
        "disruption, expected duration, and escalation vs de-escalation paths."
    ),
}

_BULLISH_WORDS = (
    "beat",
    "beats",
    "surge",
    "rises",
    "record",
    "growth",
    "upgrade",
    "rate cut",
    "stimulus",
    "raises guidance",
    "profit jumps",
    "approval",
    "deal win",
)
_BEARISH_WORDS = (
    "miss",
    "misses",
    "plunge",
    "falls",
    "cut forecast",
    "downgrade",
    "rate hike",
    "penalty",
    "fine",
    "sanction",
    "investigation",
    "war",
    "tariff",
    "loss widens",
    "slump",
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _reject_future_context_keys(ctx: dict[str, Any]) -> None:
    for key in ctx:
        low_k = str(key).lower()
        if any(tok in low_k for tok in _FORBIDDEN_CONTEXT_TOKENS):
            raise ValueError(f"Forbidden future-derived key in AI cross_market_context: {key!r}")


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Empty LLM response")
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned[:4].lower() == "json":
            cleaned = cleaned[4:].strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("No valid JSON object found in LLM response")


def _clean_str_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(x).strip() for x in val if str(x).strip()]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    raw = json.dumps(snapshot, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_thesis_prompt(
    event: NewsEventRecord,
    analogues: AnalogueEvidenceSummary,
    market_ctx: MarketContextSnapshot | None,
) -> str:
    """Build a strictly point-in-time reasoning prompt with outcome-aware analogues."""
    cat_note = _CATEGORY_GUIDANCE.get(
        event.category,
        "Analyze what changed vs expectations, direct/second-order implications, "
        "missing facts, competing explanations, and priced-in risk.",
    )
    h_lines: list[str] = []
    for h_key in ("15m", "1h", "1d", "3d", "5d", "10d", "20d", "abnormal_5d"):
        hs = analogues.horizon_stats.get(h_key)
        if hs is not None:
            h_lines.append(
                f"  - {h_key}: n={hs.count}, p10={hs.p10_pct:+.2f}%, p50={hs.p50_pct:+.2f}%, "
                f"p90={hs.p90_pct:+.2f}%, pos={hs.positive_rate_pct:.1f}%"
            )
    ana_examples = [
        f"  - {a.published_at} {a.symbol or ''}: {a.title[:90]} "
        f"(surp={a.surprise_pct}, 1d={a.ret_1d_pct}, 5d={a.ret_5d_pct}, "
        f"abn5d={a.abnormal_ret_5d_pct}, type={a.reaction_type})"
        for a in analogues.analogues[:5]
    ]
    ctx_block = (
        market_ctx.model_dump(mode="json") if market_ctx is not None else {"status": "unavailable"}
    )
    return (
        "Analyze this market event strictly using the point-in-time evidence below.\n"
        f"Analytical focus: {cat_note}\n\n"
        "EVENT:\n"
        f"- Title: {event.title}\n"
        f"- Summary: {event.summary}\n"
        f"- Category: {event.category.value} | Source: {event.source_name} "
        f"(tier={event.source_tier}, reliability={event.source_reliability})\n"
        f"- Published UTC: {event.published_at.isoformat()} "
        f"(precision={event.timestamp_precision}, quality={event.timestamp_quality})\n"
        f"- Symbol: {event.primary_symbol} | Affected: {event.affected_symbols}\n"
        f"- Materiality score (non-directional): {event.materiality_score}\n"
        f"- EPS est={event.eps_estimate}, rep={event.eps_reported}, "
        f"surprise_pct={event.numeric_surprise_pct} "
        f"(quality={event.eps_surprise_quality}, reliable={event.eps_surprise_reliable})\n\n"
        "HISTORICAL ANALOGUE DISTRIBUTIONS (STRICTLY PRIOR, REALIZED OUTCOMES):\n"
        f"- Coverage: {analogues.data_coverage_note}\n"
        f"- Continuation={analogues.continuation_rate_pct}% | "
        f"Reversal={analogues.reversal_rate_pct}% | "
        f"Priced-in={analogues.already_priced_in_rate_pct}%\n"
        f"- Horizon stats:\n{chr(10).join(h_lines) or '  (no outcome bars available)'}\n"
        f"- Top prior examples:\n{chr(10).join(ana_examples) or '  (none)'}\n\n"
        "POINT-IN-TIME MARKET CONTEXT:\n"
        f"{json.dumps(ctx_block, default=str)}\n\n"
        "Return STRICT JSON (abstain freely when evidence is insufficient):\n"
        "{\n"
        '  "event_facts": ["..."],\n'
        '  "assumptions": ["..."],\n'
        '  "unknowns": ["..."],\n'
        '  "causal_explanation": "...",\n'
        '  "direct_implications": ["..."],\n'
        '  "second_order_implications": ["..."],\n'
        '  "competing_explanations": ["..."],\n'
        '  "directional_assessment": "bullish|bearish|mixed|neutral|uncertain",\n'
        '  "direction_decision": "long|short|abstain",\n'
        '  "confidence": 0.0,\n'
        '  "uncertainty": 1.0,\n'
        '  "expected_return_p10_pct": null,\n'
        '  "expected_return_p50_pct": null,\n'
        '  "expected_return_p90_pct": null,\n'
        '  "expected_duration_days": null,\n'
        '  "entry_recommendation": "ENTER_NOW|WAIT_FOR_CONFIRMATION|ABSTAIN",\n'
        '  "entry_conditions": ["..."],\n'
        '  "invalidation_conditions": ["..."],\n'
        '  "exit_considerations": ["..."],\n'
        '  "stop_loss_price": null,\n'
        '  "take_profit_price": null,\n'
        '  "continuation_risk": "...",\n'
        '  "reversal_risk": "...",\n'
        '  "already_priced_in_assessment": "...",\n'
        '  "already_priced_in_prob": null,\n'
        '  "supporting_evidence": ["..."],\n'
        '  "contradicting_evidence": ["..."],\n'
        '  "abstain_reason": null\n'
        "}"
    )


def parse_thesis_json(raw_text: str) -> dict[str, Any]:
    """Strictly validate LLM JSON output for EventTradeThesis."""
    data = _extract_json_dict(raw_text)
    causal = str(data.get("causal_explanation") or "").strip()
    if not causal:
        raise ValueError("Missing non-empty causal_explanation")
    dir_dec = str(data.get("direction_decision") or "").strip().lower()
    if dir_dec not in ("long", "short", "abstain"):
        raise ValueError(f"Invalid direction_decision: {dir_dec!r}")
    entry_rec = str(data.get("entry_recommendation") or "ABSTAIN").strip().upper()
    if entry_rec not in ("ENTER_NOW", "WAIT_FOR_CONFIRMATION", "ABSTAIN"):
        raise ValueError(f"Invalid entry_recommendation: {entry_rec!r}")
    dir_assess = str(data.get("directional_assessment") or "uncertain").strip().lower()
    if dir_assess not in ("bullish", "bearish", "mixed", "neutral", "uncertain"):
        dir_assess = "uncertain"
    conf = _safe_float(data.get("confidence"))
    if conf is None or not (0.0 <= conf <= 1.0):
        raise ValueError("confidence must be a finite number in [0, 1]")
    unc = _safe_float(data.get("uncertainty"))
    if unc is None:
        unc = round(1.0 - conf, 3)
    unc = max(0.0, min(1.0, unc))
    # Consistency rule: ABSTAIN entry cannot carry long/short directional call
    if entry_rec == "ABSTAIN":
        dir_dec = "abstain"
    elif dir_dec == "abstain":
        entry_rec = "ABSTAIN"

    # Require supporting evidence & invalidation on actionable theses
    supp = _clean_str_list(data.get("supporting_evidence"))
    inv = _clean_str_list(data.get("invalidation_conditions"))
    if entry_rec in ("ENTER_NOW", "WAIT_FOR_CONFIRMATION"):
        if not supp:
            raise ValueError("Actionable thesis requires supporting_evidence")
        if not inv:
            raise ValueError("Actionable thesis requires invalidation_conditions")

    data["_normalized"] = {
        "causal_explanation": causal,
        "direction_decision": dir_dec,
        "entry_recommendation": entry_rec,
        "directional_assessment": dir_assess,
        "confidence": conf,
        "uncertainty": unc,
        "supporting_evidence": supp,
        "invalidation_conditions": inv,
    }
    return data


class AINewsIntelligenceEngine:
    """Intelligence-led event analyst wired to shared NexusTrade LLMRouter."""

    def __init__(
        self,
        store: NewsTradingStore | None = None,
        *,
        llm_bridge: NewsLLMBridge | None = None,
        fast_llm_model: str = "openai/gpt-oss-20b",
        deep_llm_model: str = "openai/gpt-oss-120b",
        enable_llm: bool = False,
        llm_caller: LLMCaller | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        self._store = store
        self._bridge = llm_bridge
        self._fast_model = fast_llm_model
        self._deep_model = deep_llm_model
        self._enable_llm = enable_llm
        self._llm_caller = llm_caller
        self._timeout_s = timeout_s

    def _has_llm(self) -> bool:
        return bool(
            self._llm_caller is not None
            or (self._bridge is not None and self._bridge.available)
            or self._enable_llm
        )

    def select_tier(self, event: NewsEventRecord) -> AITier:
        """Route routine events to Tier-0 triage; escalate material events to LLM."""
        if not self._has_llm():
            return "tier0_triage"
        high_impact = {
            EventCategory.CENTRAL_BANK,
            EventCategory.MACRO_INFLATION,
            EventCategory.GEOPOLITICS,
            EventCategory.M_AND_A,
            EventCategory.REGULATORY,
        }
        if event.category in high_impact or event.materiality_score >= 0.72:
            return "deep_llm"
        if (
            event.numeric_surprise_pct is not None
            and event.eps_surprise_reliable
            and abs(event.numeric_surprise_pct) >= 5.0
        ):
            return "deep_llm"
        if event.materiality_score >= 0.50 or (
            event.numeric_surprise_pct is not None
            and event.eps_surprise_reliable
            and abs(event.numeric_surprise_pct) >= 2.0
        ):
            return "fast_llm"
        return "tier0_triage"

    def triage_event(
        self,
        event: NewsEventRecord,
        *,
        analogues: AnalogueEvidenceSummary | None = None,
        market_ctx: MarketContextSnapshot | None = None,
        reason: str = "Tier-0 deterministic triage only — no directional AI decision.",
    ) -> EventTradeThesis:
        """Non-directional Tier-0 triage. NEVER emits long/short trade decisions."""
        now = datetime.now(UTC)
        facts = [
            f"Source: {event.source_name} "
            f"(tier={event.source_tier}, reliability={event.source_reliability})",
            f"Category: {event.category.value} | materiality={event.materiality_score:.2f}",
            f"Timestamp precision: {event.timestamp_precision} ({event.timestamp_quality})",
        ]
        if event.numeric_surprise_pct is not None:
            facts.append(
                f"EPS est={event.eps_estimate}, rep={event.eps_reported}, "
                f"surprise={event.numeric_surprise_pct:+.2f}% "
                f"(quality={event.eps_surprise_quality}, reliable={event.eps_surprise_reliable})"
            )
        unknowns = ["No LLM causal analysis completed."]
        if event.timestamp_precision == "date_only":
            unknowns.append("Event has date-only timestamp; intraday timing unavailable.")
        if market_ctx is None or market_ctx.data_granularity == "daily_only":
            unknowns.append("No intraday confirmation bars available.")

        snap = {
            "event_id": event.event_id,
            "published_at": event.published_at.isoformat(),
            "materiality_score": event.materiality_score,
            "timestamp_precision": event.timestamp_precision,
            "market_ctx_as_of": market_ctx.as_of.isoformat() if market_ctx else None,
        }
        thesis = EventTradeThesis(
            thesis_id=_new_id("th"),
            event_id=event.event_id,
            symbol=event.primary_symbol,
            affected_instruments=list(event.affected_symbols),
            category=event.category,
            event_facts=facts,
            unknowns=unknowns,
            causal_explanation=reason,
            analogue_evidence=analogues,
            market_context=market_ctx,
            directional_assessment="uncertain",
            direction_decision="abstain",
            confidence=0.0,
            uncertainty=1.0,
            entry_recommendation="ABSTAIN",
            abstain_reason=reason,
            decision_timestamp=now,
            evidence_snapshot_hash=_snapshot_hash(snap),
            tier_used="tier0_triage",
            model_used="tier0_metadata_only",
            provider_used="local",
        )
        if self._store is not None:
            self._store.save_event_thesis(thesis, evidence_snapshot=snap)
        return thesis

    def analyze_event_to_thesis(
        self,
        event: NewsEventRecord,
        all_events: list[NewsEventRecord],
        reactions_by_event: dict[str, EventReactionRecord] | None = None,
        *,
        market_ctx: MarketContextSnapshot | None = None,
        force_tier: AITier | None = None,
    ) -> tuple[EventTradeThesis, str]:
        """Produce a structured EventTradeThesis. Returns ``(thesis, status)``.

        ``status`` is one of: ``completed | abstained | deferred_cooldown | failed``.
        Never falls back to keyword directional decisions.
        """
        rxn_map = reactions_by_event or {}
        if market_ctx is not None:
            _reject_future_context_keys(market_ctx.cross_asset_pre_moves_5d)
        analogues = retrieve_analogue_evidence(
            event,
            all_events,
            rxn_map,
            target_pre_drift_5d=market_ctx.pre_event_drift_5d_pct if market_ctx else None,
        )
        tier = force_tier or self.select_tier(event)
        if tier in ("tier0_triage", "fast_rule") or not self._has_llm():
            th = self.triage_event(
                event,
                analogues=analogues,
                market_ctx=market_ctx,
                reason=(
                    "Event below LLM materiality threshold; triaged only."
                    if self._has_llm()
                    else "LLMRouter unavailable; event triaged without directional decision."
                ),
            )
            return th, ("abstained" if self._has_llm() else "deferred_cooldown")

        channel = DEEP if tier == "deep_llm" else FAST
        model_hint = self._deep_model if tier == "deep_llm" else self._fast_model
        prompt = build_thesis_prompt(event, analogues, market_ctx)
        snap = {
            "event_id": event.event_id,
            "published_at": event.published_at.isoformat(),
            "symbol": event.primary_symbol,
            "category": event.category.value,
            "timestamp_precision": event.timestamp_precision,
            "analogue_ids": [a.event_id for a in analogues.analogues],
            "analogue_outcomes_count": analogues.count_with_outcomes,
            "market_ctx": market_ctx.model_dump(mode="json") if market_ctx else None,
        }
        now = datetime.now(UTC)
        raw_out = ""
        latency_ms = 0.0
        provider_used = "router"
        model_used = model_hint
        err_msg: str | None = None
        deferred = False
        parsed_ok = False

        if self._llm_caller is not None:
            try:
                raw_out, latency_ms = self._llm_caller(model_hint, prompt, snap)
                provider_used = "injected_caller"
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                low_err = err_msg.lower()
                if "429" in low_err or "rate limit" in low_err or "cooldown" in low_err:
                    deferred = True
        elif self._bridge is not None and self._bridge.available:
            outcome = self._bridge.complete_json(
                system_prompt=(
                    "You are an institutional event-driven market analyst. "
                    "Separate facts from assumptions and uncertainty. "
                    "Respond ONLY with valid JSON. Abstain whenever evidence is insufficient."
                ),
                user_prompt=prompt,
                channel=channel,
                model_override=None,  # Respect configured config/demo.yaml channel model!
            )
            raw_out = outcome.content
            latency_ms = outcome.latency_ms
            provider_used = outcome.provider
            model_used = outcome.model
            if not outcome.ok:
                err_msg = outcome.error or outcome.status
                deferred = outcome.status in ("deferred_cooldown", "rate_limited", "timeout")
        else:
            err_msg = "LLMRouter not configured; refusing raw HTTP or keyword fallback."
            deferred = True

        thesis: EventTradeThesis
        ret_status = "failed"
        if err_msg is None:
            try:
                parsed = parse_thesis_json(raw_out)
                norm = parsed["_normalized"]
                p10 = _safe_float(parsed.get("expected_return_p10_pct"))
                p50 = _safe_float(parsed.get("expected_return_p50_pct"))
                p90 = _safe_float(parsed.get("expected_return_p90_pct"))
                dist = (
                    ReturnDistribution(
                        horizon_label="5d",
                        p10_pct=p10,
                        p50_pct=p50,
                        p90_pct=p90,
                        basis_note="LLM estimate informed by strictly prior analogue distribution.",
                    )
                    if (
                        p10 is not None
                        and p50 is not None
                        and p90 is not None
                        and p10 <= p50 <= p90
                    )
                    else None
                )
                dur_raw = _safe_float(parsed.get("expected_duration_days"))
                dur = int(dur_raw) if (dur_raw is not None and dur_raw >= 1) else None
                pi_prob = _safe_float(parsed.get("already_priced_in_prob"))
                if pi_prob is not None:
                    pi_prob = max(0.0, min(1.0, pi_prob))
                parsed_ok = True
                entry_rec: EntryRecommendation = norm["entry_recommendation"]
                thesis = EventTradeThesis(
                    thesis_id=_new_id("th"),
                    event_id=event.event_id,
                    symbol=event.primary_symbol,
                    affected_instruments=list(event.affected_symbols),
                    category=event.category,
                    event_facts=_clean_str_list(parsed.get("event_facts")),
                    assumptions=_clean_str_list(parsed.get("assumptions")),
                    unknowns=_clean_str_list(parsed.get("unknowns")),
                    causal_explanation=norm["causal_explanation"],
                    direct_implications=_clean_str_list(parsed.get("direct_implications")),
                    second_order_implications=_clean_str_list(
                        parsed.get("second_order_implications")
                    ),
                    competing_explanations=_clean_str_list(parsed.get("competing_explanations")),
                    analogue_evidence=analogues,
                    market_context=market_ctx,
                    directional_assessment=norm["directional_assessment"],
                    direction_decision=norm["direction_decision"],
                    confidence=norm["confidence"],
                    uncertainty=norm["uncertainty"],
                    expected_return_dist=dist,
                    expected_duration_days=dur,
                    entry_recommendation=entry_rec,
                    entry_conditions=_clean_str_list(parsed.get("entry_conditions")),
                    invalidation_conditions=norm["invalidation_conditions"],
                    exit_considerations=_clean_str_list(parsed.get("exit_considerations")),
                    stop_loss_price=_safe_float(parsed.get("stop_loss_price")),
                    take_profit_price=_safe_float(parsed.get("take_profit_price")),
                    continuation_risk=str(parsed.get("continuation_risk") or ""),
                    reversal_risk=str(parsed.get("reversal_risk") or ""),
                    already_priced_in_assessment=str(
                        parsed.get("already_priced_in_assessment") or ""
                    ),
                    already_priced_in_prob=pi_prob,
                    supporting_evidence=norm["supporting_evidence"],
                    contradicting_evidence=_clean_str_list(parsed.get("contradicting_evidence")),
                    abstain_reason=(
                        str(parsed.get("abstain_reason"))
                        if parsed.get("abstain_reason")
                        else ("Model abstained." if entry_rec == "ABSTAIN" else None)
                    ),
                    decision_timestamp=now,
                    evidence_snapshot_hash=_snapshot_hash(snap),
                    tier_used="abstained" if entry_rec == "ABSTAIN" else tier,
                    model_used=model_used,
                    provider_used=provider_used,
                    latency_ms=round(latency_ms, 2),
                )
                ret_status = "abstained" if entry_rec == "ABSTAIN" else "completed"
            except Exception as exc:
                err_msg = f"Invalid thesis JSON: {type(exc).__name__}: {exc}"

        if err_msg is not None:
            ret_status = "deferred_cooldown" if deferred else "failed"
            thesis = EventTradeThesis(
                thesis_id=_new_id("th"),
                event_id=event.event_id,
                symbol=event.primary_symbol,
                affected_instruments=list(event.affected_symbols),
                category=event.category,
                event_facts=[event.title],
                unknowns=[f"LLM analysis unavailable/invalid: {err_msg}"],
                causal_explanation=(
                    f"Deferred/abstained without keyword directional fallback ({err_msg})."
                ),
                analogue_evidence=analogues,
                market_context=market_ctx,
                directional_assessment="uncertain",
                direction_decision="abstain",
                confidence=0.0,
                uncertainty=1.0,
                entry_recommendation="ABSTAIN",
                abstain_reason=err_msg,
                decision_timestamp=now,
                evidence_snapshot_hash=_snapshot_hash(snap),
                tier_used="abstained",
                model_used=model_used,
                provider_used=provider_used,
                latency_ms=round(latency_ms, 2),
                error=err_msg,
            )

        if self._store is not None:
            self._store.save_ai_audit(
                AIInferenceAuditRecord(
                    audit_id=_new_id("aia"),
                    event_id=event.event_id,
                    tier=tier,
                    provider=provider_used,
                    model=model_used,
                    prompt_text=prompt,
                    input_snapshot=snap,
                    raw_output=raw_out[:6000],
                    parsed_ok=parsed_ok,
                    latency_ms=round(latency_ms, 2),
                    error=err_msg,
                    timestamp=now,
                )
            )
            self._store.save_event_thesis(thesis, evidence_snapshot=snap)
        return thesis, ret_status

    def process_pending_queue(
        self,
        *,
        all_events: list[NewsEventRecord],
        reactions_by_event: dict[str, EventReactionRecord] | None = None,
        context_fn: Callable[[NewsEventRecord], MarketContextSnapshot | None] | None = None,
        max_items: int = 10,
        cooldown_backoff_seconds: float = 120.0,
        worker_id: str | None = None,
        stale_after_seconds: float = 300.0,
    ) -> dict[str, int]:
        """Atomically claim & drain due queue items with crash recovery."""
        if self._store is None:
            return {
                "processed": 0,
                "completed": 0,
                "abstained": 0,
                "deferred": 0,
                "failed": 0,
                "recovered_to_deferred": 0,
                "marked_completed": 0,
                "marked_failed": 0,
            }
        wid = worker_id or f"worker_{uuid.uuid4().hex[:8]}"
        rec_stats = self._store.recover_stale_in_progress(stale_after_seconds=stale_after_seconds)
        events_by_id = {e.event_id: e for e in all_events}
        stats = {
            "processed": 0,
            "completed": 0,
            "abstained": 0,
            "deferred": 0,
            "failed": 0,
            **rec_stats,
        }
        for _ in range(max(0, max_items)):
            item = self._store.claim_next_due_item(wid, stale_after_seconds=None)
            if item is None:
                break
            ev = events_by_id.get(item.event_id) or self._store.load_event_by_id(item.event_id)
            if ev is None:
                self._store.update_queue_item(
                    item.model_copy(
                        update={
                            "status": "failed",
                            "worker_id": None,
                            "claimed_at": None,
                            "last_error": "event_not_found",
                            "updated_at": datetime.now(UTC),
                        }
                    )
                )
                stats["failed"] += 1
                continue
            ctx = context_fn(ev) if context_fn is not None else None
            thesis, st = self.analyze_event_to_thesis(
                ev, all_events, reactions_by_event=reactions_by_event, market_ctx=ctx
            )
            stats["processed"] += 1
            upd: dict[str, Any] = {
                "updated_at": datetime.now(UTC),
                "worker_id": None,
                "claimed_at": None,
                "last_provider": thesis.provider_used,
                "last_model": thesis.model_used,
                "last_error": thesis.error,
            }
            if st == "completed":
                upd["status"] = "completed"
                upd["next_retry_at"] = None
                stats["completed"] += 1
            elif st == "abstained":
                upd["status"] = "abstained"
                upd["next_retry_at"] = None
                stats["abstained"] += 1
            elif st == "deferred_cooldown" and item.attempts < item.max_attempts:
                upd["status"] = "deferred_cooldown"
                upd["next_retry_at"] = datetime.now(UTC) + timedelta(
                    seconds=cooldown_backoff_seconds * item.attempts
                )
                stats["deferred"] += 1
            else:
                upd["status"] = "failed"
                upd["next_retry_at"] = None
                stats["failed"] += 1
            self._store.update_queue_item(item.model_copy(update=upd))
        return stats

    def assess_event(
        self,
        event: NewsEventRecord,
        all_events: list[NewsEventRecord],
        *,
        cross_market_context: dict[str, float] | None = None,
        pre_event_drift_5d: float | None = None,
        force_tier: AITier | None = None,
        allow_legacy_rule_baseline: bool = False,
    ) -> AIEventAssessment:
        """Backward-compatible wrapper returning AIEventAssessment.

        Rejects any future-derived keys. In production (``allow_legacy_rule_baseline=False``),
        never emits keyword-based directional decisions when no LLM is available.
        """
        safe_ctx = dict(cross_market_context or {})
        _reject_future_context_keys(safe_ctx)
        analogues = find_historical_analogues(event, all_events, max_analogues=5)
        analogue_ids = [a.event_id for a in analogues]
        tier = force_tier or self.select_tier(event)

        if tier in ("fast_llm", "deep_llm") and self._has_llm():
            th, _ = self.analyze_event_to_thesis(event, all_events, force_tier=tier)
            impact: DirectionalAssessment = th.directional_assessment
            norm_imp = impact if impact in ("bullish", "bearish", "neutral", "mixed") else "neutral"
            return AIEventAssessment(
                assessment_id=_new_id("ai"),
                event_id=event.event_id,
                symbol=th.symbol,
                category=th.category,
                affected_assets=list(th.affected_instruments),
                novelty_score=round(max(0.0, min(1.0, 1.0 - (len(analogue_ids) * 0.12))), 2),
                surprise_score=max(-1.0, min(1.0, (event.numeric_surprise_pct or 0.0) / 20.0)),
                likely_impact=norm_imp,  # type: ignore[arg-type]
                impact_magnitude="high" if event.materiality_score >= 0.75 else "medium",
                direction_decision=th.direction_decision,
                confidence=th.confidence,
                cross_market_confirmation=str(safe_ctx),
                historical_analogue_ids=analogue_ids,
                explanation=th.causal_explanation,
                evidence_links=[event.source_url] if event.source_url else [],
                tier_used=th.tier_used,
                model_used=th.model_used,
                latency_ms=th.latency_ms,
                abstain_reason=th.abstain_reason,
                error=th.error,
                created_at=th.decision_timestamp,
            )

        if allow_legacy_rule_baseline:
            return self._assess_with_legacy_rules(event, analogue_ids, safe_ctx, pre_event_drift_5d)

        # Safe default: non-directional abstention when no LLM call was made.
        now = datetime.now(UTC)
        assessment = AIEventAssessment(
            assessment_id=_new_id("ai"),
            event_id=event.event_id,
            symbol=event.primary_symbol,
            category=event.category,
            affected_assets=list(event.affected_symbols),
            novelty_score=(
                0.8 if not analogue_ids else round(max(0.2, 0.8 - 0.1 * len(analogue_ids)), 2)
            ),
            surprise_score=max(-1.0, min(1.0, (event.numeric_surprise_pct or 0.0) / 20.0)),
            likely_impact="neutral",
            impact_magnitude="low",
            direction_decision="abstain",
            confidence=0.0,
            cross_market_confirmation=str(safe_ctx),
            historical_analogue_ids=analogue_ids,
            explanation=(
                "[tier0_triage] No directional decision generated without AI analysis & "
                "committee review."
            ),
            evidence_links=[event.source_url] if event.source_url else [],
            tier_used="abstained",
            model_used="tier0_metadata_only",
            abstain_reason="No LLM analysis executed; keyword trading rules disabled.",
            created_at=now,
        )
        if self._store is not None:
            self._store.save_ai_assessment(assessment)
        return assessment

    def _assess_with_legacy_rules(
        self,
        event: NewsEventRecord,
        analogue_ids: list[str],
        cross_ctx: dict[str, float],
        pre_drift_5d: float | None,
    ) -> AIEventAssessment:
        """Explicitly opt-in legacy comparison baseline ONLY (never default)."""
        now = datetime.now(UTC)
        t0 = time.perf_counter()
        low = f"{event.title} {event.summary}".lower()
        if event.numeric_surprise_pct is not None:
            surp_score = max(-1.0, min(1.0, event.numeric_surprise_pct / 20.0))
            magnitude = (
                "high"
                if abs(event.numeric_surprise_pct) >= 10.0
                else ("medium" if abs(event.numeric_surprise_pct) >= 3.0 else "low")
            )
            if event.numeric_surprise_pct >= 2.0:
                impact, direction, conf, abstain_reason = (
                    "bullish",
                    "long",
                    min(0.85, 0.55 + abs(surp_score) * 0.3),
                    None,
                )
            elif event.numeric_surprise_pct <= -2.0:
                impact, direction, conf, abstain_reason = (
                    "bearish",
                    "short",
                    min(0.85, 0.55 + abs(surp_score) * 0.3),
                    None,
                )
            else:
                impact, direction, conf, abstain_reason = (
                    "neutral",
                    "abstain",
                    0.35,
                    "Earnings surprise magnitude < 2%.",
                )
        else:
            bull_hits = sum(1 for w in _BULLISH_WORDS if w in low)
            bear_hits = sum(1 for w in _BEARISH_WORDS if w in low)
            if bull_hits > 0 and bear_hits == 0:
                surp_score, impact, direction, conf, magnitude, abstain_reason = (
                    min(1.0, 0.25 * bull_hits),
                    "bullish",
                    "long",
                    0.52,
                    "medium",
                    None,
                )
            elif bear_hits > 0 and bull_hits == 0:
                surp_score, impact, direction, conf, magnitude, abstain_reason = (
                    -min(1.0, 0.25 * bear_hits),
                    "bearish",
                    "short",
                    0.52,
                    "medium",
                    None,
                )
            else:
                surp_score, impact, direction, conf, magnitude, abstain_reason = (
                    0.0,
                    "neutral",
                    "abstain",
                    0.20,
                    "low",
                    "Insufficient evidence.",
                )
        if (
            direction != "abstain"
            and pre_drift_5d is not None
            and (
                (direction == "long" and pre_drift_5d >= 6.0)
                or (direction == "short" and pre_drift_5d <= -6.0)
            )
        ):
            direction, conf = "abstain", min(conf, 0.38)
            abstain_reason = f"Likely already priced in (pre-event 5d drift {pre_drift_5d:+.2f}%)."

        assessment = AIEventAssessment(
            assessment_id=_new_id("ai"),
            event_id=event.event_id,
            symbol=event.primary_symbol,
            category=event.category,
            affected_assets=list(event.affected_symbols),
            novelty_score=(
                0.8 if not analogue_ids else round(max(0.2, 0.8 - 0.1 * len(analogue_ids)), 2)
            ),
            surprise_score=round(surp_score, 3),
            likely_impact=impact,  # type: ignore[arg-type]
            impact_magnitude=magnitude,  # type: ignore[arg-type]
            direction_decision=direction,  # type: ignore[arg-type]
            confidence=round(conf, 3),
            cross_market_confirmation=str(cross_ctx),
            historical_analogue_ids=analogue_ids,
            explanation=f"[legacy_rule_baseline] {event.category.value} bias={impact}.",
            evidence_links=[event.source_url] if event.source_url else [],
            tier_used="abstained" if direction == "abstain" else "fast_rule",
            model_used="legacy_rule_baseline_opt_in",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            abstain_reason=abstain_reason,
            created_at=now,
        )
        if self._store is not None:
            self._store.save_ai_assessment(assessment)
        return assessment
