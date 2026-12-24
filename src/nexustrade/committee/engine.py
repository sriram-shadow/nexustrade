"""Four-Agent AI Committee orchestration, structured parsing, and transparent aggregation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from nexustrade.agents.prompt_loader import PromptLoader
from nexustrade.committee.models import (
    AgentCallStatus,
    AgentMemberConfig,
    AgentOpinion,
    CommitteeConfig,
    CommitteeDecision,
    CommitteeEvidencePacket,
    CommitteeRole,
    CommitteeVerdict,
    ProviderHealthSnapshot,
    TokenUsage,
)
from nexustrade.committee.tracker import (
    ProviderReliabilityTracker,
    classify_call_exception,
    is_retryable_status,
)
from nexustrade.context import MarketContextAnalyzer
from nexustrade.context.models import SymbolMarketContext
from nexustrade.context.validation import validate_and_filter_closed_bars
from nexustrade.core.models import OHLCV
from nexustrade.llm.router import LLMCompletionResult

_ROLE_INSTRUCTIONS: dict[CommitteeRole, str] = {
    CommitteeRole.FUNDAMENTAL_VALUE: (
        "Focus on supplied valuation/fundamental metrics when provided, macro regime alignment, "
        "and asset-appropriate value; never invent missing earnings or fundamentals."
    ),
    CommitteeRole.TECHNICAL_ANALYSIS: (
        "Focus strictly on closed OHLCV price action, indicator readings, support/resistance, "
        "and concrete structural invalidation levels."
    ),
    CommitteeRole.MOMENTUM_TREND: (
        "Focus on directional trend persistence, ADX/ROC/MACD momentum, volatility expansion, "
        "and multi-timeframe alignment or conflicts."
    ),
    CommitteeRole.RISK_CHALLENGE: (
        "Act as an independent skeptic/risk challenger: actively test bear/bull counter-arguments, "
        "volatility traps, conflicting timeframes, and missing-data hazards."
    ),
}


def _extract_json_object(raw_text: str) -> dict[str, Any]:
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
    raise ValueError("No valid JSON object found in agent response")


def _clean_str_list(val: Any, field_name: str) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"'{field_name}' must be a list of strings")
    return [x.strip() for x in val if x.strip()]


def parse_structured_opinion(
    raw_text: str,
) -> tuple[CommitteeVerdict, float, list[str], list[str], list[str], str]:
    """Validate strict committee agent JSON output.

    Raises ValueError for malformed, missing-field, or non-finite responses so
    failed agents are never silently coerced into HOLD votes.
    """
    data = _extract_json_object(raw_text)

    verdict_raw = data.get("verdict", data.get("direction", ""))
    verdict_norm = str(verdict_raw).strip().upper()
    verdict_aliases = {
        "BUY": CommitteeVerdict.BUY,
        "STRONG_BUY": CommitteeVerdict.BUY,
        "SELL": CommitteeVerdict.SELL,
        "STRONG_SELL": CommitteeVerdict.SELL,
        "HOLD": CommitteeVerdict.HOLD,
        "INSUFFICIENT_DATA": CommitteeVerdict.INSUFFICIENT_DATA,
    }
    if verdict_norm not in verdict_aliases:
        raise ValueError(
            "verdict must be one of BUY, SELL, HOLD, INSUFFICIENT_DATA"
        )
    verdict = verdict_aliases[verdict_norm]

    conf = data.get("confidence")
    if (
        isinstance(conf, bool)
        or not isinstance(conf, (int, float))
        or not math.isfinite(float(conf))
        or not (0.0 <= float(conf) <= 1.0)
    ):
        raise ValueError("confidence must be a finite number in [0.0, 1.0]")

    for required in ("supporting_evidence", "risks", "invalidation_conditions"):
        if required not in data:
            raise ValueError(f"Missing required field '{required}'")

    supporting = _clean_str_list(data["supporting_evidence"], "supporting_evidence")
    risks = _clean_str_list(data["risks"], "risks")
    invalidations = _clean_str_list(data["invalidation_conditions"], "invalidation_conditions")

    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("reasoning must be a non-empty string")

    if verdict in {CommitteeVerdict.BUY, CommitteeVerdict.SELL}:
        if not supporting:
            raise ValueError(f"{verdict.value} opinion requires non-empty supporting_evidence")
        if not invalidations:
            raise ValueError(f"{verdict.value} opinion requires non-empty invalidation_conditions")

    return (
        verdict,
        float(conf),
        supporting,
        risks,
        invalidations,
        reasoning.strip(),
    )


def build_evidence_packet(
    *,
    case_id: str,
    symbol: str,
    market: str,
    bars_by_timeframe: Mapping[str, Sequence[OHLCV]],
    fundamentals: Mapping[str, Any] | None = None,
    market_context: SymbolMarketContext | dict[str, Any] | None = None,
    candidate: Mapping[str, Any] | None = None,
    as_of: datetime | None = None,
    min_candles: int = 20,
    context_analyzer: MarketContextAnalyzer | None = None,
) -> CommitteeEvidencePacket:
    """Build identical, lookahead-free structured evidence shared by all four agents."""
    as_of_utc = as_of.astimezone(UTC) if as_of is not None else datetime.now(UTC)
    if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
        raise ValueError("as_of must be timezone-aware")

    analyzer = context_analyzer or MarketContextAnalyzer()
    closed_by_tf: dict[str, list[OHLCV]] = {}
    candle_payload: dict[str, list[dict[str, Any]]] = {}
    missing_fields: list[str] = []

    for tf, raw_bars in sorted(bars_by_timeframe.items()):
        closed, rej = validate_and_filter_closed_bars(
            raw_bars,
            symbol=symbol,
            market=market,
            timeframe=tf,
            as_of_utc=as_of_utc,
            min_candles=min_candles,
            max_stale_age_seconds=analyzer.config.max_stale_age_seconds,
        )
        if rej is not None or closed is None:
            missing_fields.append(f"timeframe:{tf}:{rej.reason_code.value if rej else 'unavailable'}")
            continue
        closed_by_tf[tf] = closed
        candle_payload[tf] = [
            {
                "timestamp": b.timestamp.isoformat(),
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
            for b in closed[-10:]
        ]

    clean_fund = dict(fundamentals or {})
    if not clean_fund:
        missing_fields.append("fundamentals_not_supplied")

    ctx_payload: dict[str, Any] | None = None
    if market_context is not None:
        ctx_payload = (
            market_context.model_dump(mode="json")
            if isinstance(market_context, SymbolMarketContext)
            else dict(market_context)
        )
    elif closed_by_tf:
        sym_ctx, _ = analyzer.analyze_symbol(
            closed_by_tf,
            symbol=symbol,
            market=market,
            as_of=as_of_utc,
            already_validated_closed=True,
        )
        if sym_ctx is not None:
            ctx_payload = sym_ctx.model_dump(mode="json")

    current_price: float | None = None
    if closed_by_tf:
        latest_tf = max(closed_by_tf, key=lambda t: closed_by_tf[t][-1].timestamp)
        current_price = float(closed_by_tf[latest_tf][-1].close)
    else:
        missing_fields.append("no_valid_price_history")

    if not closed_by_tf or current_price is None:
        eq = "insufficient"
    elif missing_fields:
        eq = "partial"
    else:
        eq = "complete"

    return CommitteeEvidencePacket(
        case_id=case_id,
        symbol=symbol,
        market=market,
        as_of=as_of_utc,
        current_price=current_price,
        timeframe_candles=candle_payload,
        fundamentals=clean_fund,
        market_context=ctx_payload,
        candidate=dict(candidate) if candidate else None,
        missing_fields=sorted(set(missing_fields)),
        evidence_quality=eq,  # type: ignore[arg-type]
    )


def render_committee_prompt(
    member: AgentMemberConfig,
    evidence: CommitteeEvidencePacket,
    prompt_loader: PromptLoader | None = None,
) -> str:
    """Render an evidence-locked role prompt ensuring identical evidence across all 4 agents."""
    persona_preamble = ""
    if prompt_loader is not None:
        try:
            ctx = evidence.market_context or {}
            tf_ctxs = ctx.get("timeframe_contexts") if isinstance(ctx, dict) else {}
            first_tech = {}
            if isinstance(tf_ctxs, dict) and tf_ctxs:
                first_tf = next(iter(tf_ctxs))
                first_tech = dict((tf_ctxs[first_tf] or {}).get("metrics") or {})
                first_tech["timeframe"] = first_tf
            persona_preamble = prompt_loader.render_agent_prompt(
                member.agent_name,
                symbol=evidence.symbol,
                market=evidence.market,
                current_price=evidence.current_price if evidence.current_price is not None else "N/A",
                technicals=first_tech,
                fundamentals=evidence.fundamentals,
                news=[],
                ohlcv={},
            )
        except Exception:
            persona_preamble = ""

    evidence_json = json.dumps(
        evidence.model_dump(mode="json"), separators=(",", ":"), sort_keys=True
    )
    role_focus = _ROLE_INSTRUCTIONS[member.role]
    header = (
        f"Persona context ({member.agent_name}):\n{persona_preamble}\n\n"
        if persona_preamble
        else ""
    )
    return (
        f"{header}"
        f"Committee Role: {member.role.value} (Agent: {member.agent_name})\n"
        f"Role Directive: {role_focus}\n"
        "STRICT RULES:\n"
        "1. Rely ONLY on the JSON evidence below. Do not fabricate fundamentals, news, or price history.\n"
        "2. If price history is missing/insufficient or critical data is absent, return verdict 'INSUFFICIENT_DATA'.\n"
        "3. This analysis is strictly advisory; deterministic risk controls have final veto.\n"
        f"Evidence JSON: {evidence_json}\n"
        "Return ONLY valid JSON with exact keys:\n"
        '{"verdict":"BUY|SELL|HOLD|INSUFFICIENT_DATA","confidence":0.0,'
        '"supporting_evidence":["..."],"risks":["..."],'
        '"invalidation_conditions":["..."],"reasoning":"..."}'
    )


def aggregate_opinions(
    opinions: Sequence[AgentOpinion],
    *,
    evidence: CommitteeEvidencePacket,
    config: CommitteeConfig,
    provider_health: Mapping[str, ProviderHealthSnapshot],
) -> CommitteeDecision:
    """Aggregate agent verdicts transparently without forcing consensus or hiding failures."""
    buy_votes: list[str] = []
    sell_votes: list[str] = []
    hold_votes: list[str] = []
    insuff_votes: list[str] = []
    failed_agents: list[str] = []

    weight_map = {a.agent_name: a.weight for a in config.agents}

    valid_opinions: list[AgentOpinion] = []
    for op in opinions:
        if op.status != AgentCallStatus.SUCCEEDED or op.verdict is None or op.confidence is None:
            failed_agents.append(op.agent_name)
            continue
        valid_opinions.append(op)
        if op.verdict == CommitteeVerdict.BUY:
            buy_votes.append(op.agent_name)
        elif op.verdict == CommitteeVerdict.SELL:
            sell_votes.append(op.agent_name)
        elif op.verdict == CommitteeVerdict.HOLD:
            hold_votes.append(op.agent_name)
        elif op.verdict == CommitteeVerdict.INSUFFICIENT_DATA:
            insuff_votes.append(op.agent_name)

    valid_count = len(valid_opinions)
    failed_count = len(failed_agents)
    insuff_count = len(insuff_votes)

    unique_verdicts = {op.verdict for op in valid_opinions if op.verdict is not None}
    disagreement_detected = len(unique_verdicts) > 1

    disagree_parts: list[str] = []
    if buy_votes and sell_votes:
        disagree_parts.append(
            f"Direct directional conflict: BUY={buy_votes} vs SELL={sell_votes}"
        )
    elif len(unique_verdicts) > 1:
        disagree_parts.append(
            f"Split verdicts: BUY={buy_votes}, SELL={sell_votes}, HOLD={hold_votes}, INSUFFICIENT={insuff_votes}"
        )
    if failed_agents:
        disagree_parts.append(f"Non-responding/failed agents excluded: {failed_agents}")

    risk_opinion = next(
        (op for op in valid_opinions if op.role == CommitteeRole.RISK_CHALLENGE), None
    )

    # Insufficient evidence or unmet quorum NEVER manufactures HOLD/BUY/SELL consensus
    if (
        evidence.evidence_quality == "insufficient"
        or valid_count < config.min_valid_agents
        or insuff_count >= max(1, (valid_count + 1) // 2)
    ):
        final_verdict = CommitteeVerdict.INSUFFICIENT_DATA
        avg_conf = (
            sum(op.confidence or 0.0 for op in valid_opinions if op.verdict == CommitteeVerdict.INSUFFICIENT_DATA)
            / max(insuff_count, 1)
            if insuff_count
            else 0.0
        )
        consensus_ratio = insuff_count / max(len(opinions), 1)
        summary = (
            f"Insufficient data/quorum: valid={valid_count}/{len(opinions)} "
            f"(min_quorum={config.min_valid_agents}), insufficient_votes={insuff_count}, "
            f"evidence_quality={evidence.evidence_quality}."
        )
    elif buy_votes and sell_votes:
        # True opposing directional split -> Hold conservatively, highlight conflict
        final_verdict = CommitteeVerdict.HOLD
        avg_conf = 0.0
        consensus_ratio = 0.0
        summary = f"No directional consensus due to BUY ({buy_votes}) vs SELL ({sell_votes}) opposition."
    else:
        non_insuff = [
            op for op in valid_opinions if op.verdict != CommitteeVerdict.INSUFFICIENT_DATA
        ]
        buy_w = sum(weight_map.get(op.agent_name, 1.0) * (op.confidence or 0.0) for op in non_insuff if op.verdict == CommitteeVerdict.BUY)
        sell_w = sum(weight_map.get(op.agent_name, 1.0) * (op.confidence or 0.0) for op in non_insuff if op.verdict == CommitteeVerdict.SELL)
        hold_w = sum(weight_map.get(op.agent_name, 1.0) * (op.confidence or 0.0) for op in non_insuff if op.verdict == CommitteeVerdict.HOLD)
        total_w = sum(weight_map.get(op.agent_name, 1.0) for op in valid_opinions)

        if len(buy_votes) > len(hold_votes) + insuff_count and buy_w > hold_w:
            cand_verdict = CommitteeVerdict.BUY
            raw_conf = buy_w / max(sum(weight_map.get(n, 1.0) for n in buy_votes), 1e-9)
            agree_count = len(buy_votes)
        elif len(sell_votes) > len(hold_votes) + insuff_count and sell_w > hold_w:
            cand_verdict = CommitteeVerdict.SELL
            raw_conf = sell_w / max(sum(weight_map.get(n, 1.0) for n in sell_votes), 1e-9)
            agree_count = len(sell_votes)
        else:
            cand_verdict = CommitteeVerdict.HOLD
            raw_conf = (
                hold_w / max(sum(weight_map.get(n, 1.0) for n in hold_votes), 1e-9)
                if hold_votes
                else 0.0
            )
            agree_count = len(hold_votes)

        # Penalize confidence gently for abstentions/risk challenge HOLD or failed members
        participation_factor = valid_count / max(len(opinions), 1)
        agreement_factor = agree_count / max(valid_count, 1)
        risk_penalty = (
            0.85
            if (
                risk_opinion is not None
                and cand_verdict in {CommitteeVerdict.BUY, CommitteeVerdict.SELL}
                and risk_opinion.verdict == CommitteeVerdict.HOLD
            )
            else 1.0
        )
        adj_conf = round(min(1.0, max(0.0, raw_conf * participation_factor * agreement_factor * risk_penalty)), 4)

        if cand_verdict in {CommitteeVerdict.BUY, CommitteeVerdict.SELL} and adj_conf < config.min_confidence:
            final_verdict = CommitteeVerdict.HOLD
            avg_conf = adj_conf
            consensus_ratio = agreement_factor
            disagree_parts.append(
                f"Weighted adjusted confidence {adj_conf:.2f} < min_confidence {config.min_confidence:.2f}"
            )
            summary = f"Directional lean ({cand_verdict.value}) downgraded to HOLD due to low confidence/consensus."
        else:
            final_verdict = cand_verdict
            avg_conf = adj_conf
            consensus_ratio = round(agree_count / max(len(opinions), 1), 4)
            summary = (
                f"Committee verdict {final_verdict.value} ({agree_count}/{valid_count} valid votes agree, "
                f"failed={failed_count}, evidence={evidence.evidence_quality})."
            )

    decision_payload = json.dumps(
        {
            "case_id": evidence.case_id,
            "symbol": evidence.symbol,
            "verdict": final_verdict.value,
            "opinions": [(o.agent_name, o.status.value, o.verdict.value if o.verdict else None) for o in opinions],
        },
        sort_keys=True,
    )
    decision_id = hashlib.sha256(decision_payload.encode()).hexdigest()[:16]

    return CommitteeDecision(
        decision_id=decision_id,
        case_id=evidence.case_id,
        symbol=evidence.symbol,
        market=evidence.market,
        as_of=evidence.as_of,
        verdict=final_verdict,
        confidence=round(float(avg_conf), 4),
        consensus_ratio=round(float(consensus_ratio), 4),
        valid_agent_count=valid_count,
        failed_agent_count=failed_count,
        insufficient_data_count=insuff_count,
        buy_votes=buy_votes,
        sell_votes=sell_votes,
        hold_votes=hold_votes,
        insufficient_votes=insuff_votes,
        failed_agents=failed_agents,
        disagreement_detected=disagreement_detected,
        disagreement_summary=" | ".join(disagree_parts) if disagree_parts else "Full valid agreement",
        evidence_quality=evidence.evidence_quality,
        opinions=list(opinions),
        summary_reasoning=summary,
        provider_health=dict(provider_health),
        advisory_only=True,
        risk_engine_final_veto=True,
        paper_only=True,
        manual_approval_required=True,
        orders_created=0,
    )


class AICommittee:
    """Four-Agent AI Committee with bounded retries, cooldowns, and usage telemetry."""

    def __init__(
        self,
        llm_router: Any,
        *,
        config: CommitteeConfig | None = None,
        prompt_loader: PromptLoader | None = None,
        tracker: ProviderReliabilityTracker | None = None,
    ) -> None:
        self._llm_router = llm_router
        self._config = config or CommitteeConfig()
        self._prompt_loader = prompt_loader
        self._tracker = tracker or ProviderReliabilityTracker(
            cooldown_threshold=self._config.cooldown_threshold,
            cooldown_seconds=self._config.cooldown_seconds,
        )

    @property
    def config(self) -> CommitteeConfig:
        return self._config

    @property
    def tracker(self) -> ProviderReliabilityTracker:
        return self._tracker

    def _resolve_provider_model(self, member: AgentMemberConfig) -> tuple[str, str]:
        resolve_cfg = getattr(self._llm_router, "resolve_provider_config", None)
        if callable(resolve_cfg) and member.provider:
            try:
                resolved = resolve_cfg(
                    channel=member.channel,
                    provider=member.provider,
                    model=member.model or None,
                )
                return resolved.provider, member.model or resolved.model
            except Exception:
                return member.provider, member.model or "unknown"
        get_ch = getattr(self._llm_router, "get_channel_config", None)
        ch_cfg = get_ch(member.channel) if callable(get_ch) else None
        provider = (
            member.provider
            or str(member.llm_overrides.get("provider", ""))
            or str(getattr(ch_cfg, "provider", "") or "configured_router")
        )
        model = (
            member.model
            or str(member.llm_overrides.get("model", ""))
            or str(getattr(ch_cfg, "model", "") or "default")
        )
        return provider, model

    async def _call_single_member(
        self,
        member: AgentMemberConfig,
        evidence: CommitteeEvidencePacket,
    ) -> AgentOpinion:
        provider, model = self._resolve_provider_model(member)
        in_cooldown, cooldown_until = self._tracker.is_in_cooldown(provider, model)
        if in_cooldown:
            self._tracker.record_failure(
                provider, model, status=AgentCallStatus.COOLDOWN_SKIPPED
            )
            return AgentOpinion(
                agent_name=member.agent_name,
                role=member.role,
                provider=provider,
                model=model,
                status=AgentCallStatus.COOLDOWN_SKIPPED,
                verdict=None,
                confidence=None,
                latency_ms=0.0,
                attempts=0,
                error_detail=(
                    f"Provider/model {provider}/{model} in cooldown until "
                    f"{cooldown_until.isoformat() if cooldown_until else 'unknown'}"
                ),
            )

        prompt = render_committee_prompt(member, evidence, prompt_loader=self._prompt_loader)
        messages = [{"role": "user", "content": prompt}]
        overrides = dict(member.llm_overrides)
        if member.model and "model" not in overrides:
            overrides["model"] = member.model

        attempts = 0
        max_attempts = 1 + self._config.max_retries
        last_status = AgentCallStatus.PROVIDER_ERROR
        last_error = ""
        total_latency_ms = 0.0

        for attempt in range(max_attempts):
            attempts = attempt + 1
            t0 = time.perf_counter()
            try:
                complete_meta = getattr(self._llm_router, "complete_with_metadata", None)
                call_kwargs: dict[str, Any] = {
                    "messages": messages,
                    "channel": member.channel,
                    "agent_overrides": overrides or None,
                    "allow_fallback": self._config.allow_fallback,
                    "response_format": {"type": "json_object"},
                }
                if member.provider:
                    call_kwargs["provider"] = member.provider

                if callable(complete_meta):
                    try:
                        coro = complete_meta(**call_kwargs)
                    except TypeError:
                        call_kwargs.pop("provider", None)
                        coro = complete_meta(**call_kwargs)
                else:
                    try:
                        coro = self._llm_router.complete(**call_kwargs)
                    except TypeError:
                        call_kwargs.pop("provider", None)
                        coro = self._llm_router.complete(**call_kwargs)

                raw_resp = await asyncio.wait_for(
                    coro, timeout=self._config.timeout_seconds
                )
                call_ms = (time.perf_counter() - t0) * 1000.0
                total_latency_ms += call_ms

                used_fallback = False
                fallback_from: str | None = None
                if isinstance(raw_resp, LLMCompletionResult):
                    content = raw_resp.content
                    resp_provider = raw_resp.provider or provider
                    resp_model = raw_resp.model or model
                    used_fallback = raw_resp.used_fallback
                    if used_fallback and resp_provider != provider:
                        fallback_from = provider
                    usage = TokenUsage(
                        input_tokens=raw_resp.input_tokens,
                        output_tokens=raw_resp.output_tokens,
                        total_tokens=raw_resp.total_tokens,
                        usage_available=raw_resp.usage_available,
                    )
                    call_ms = raw_resp.latency_ms or call_ms
                elif isinstance(raw_resp, dict) and "content" in raw_resp:
                    content = str(raw_resp["content"])
                    resp_provider = str(raw_resp.get("provider") or provider)
                    resp_model = str(raw_resp.get("model") or model)
                    used_fallback = bool(raw_resp.get("used_fallback", False))
                    if used_fallback and resp_provider != provider:
                        fallback_from = provider
                    raw_u = raw_resp.get("usage")
                    if isinstance(raw_u, dict):
                        inp = raw_u.get("input_tokens", raw_u.get("prompt_tokens"))
                        out_t = raw_u.get("output_tokens", raw_u.get("completion_tokens"))
                        tot = raw_u.get("total_tokens")
                        if tot is None and isinstance(inp, int) and isinstance(out_t, int):
                            tot = inp + out_t
                        usage = TokenUsage(
                            input_tokens=inp if isinstance(inp, int) and not isinstance(inp, bool) else None,
                            output_tokens=out_t if isinstance(out_t, int) and not isinstance(out_t, bool) else None,
                            total_tokens=tot if isinstance(tot, int) and not isinstance(tot, bool) else None,
                            usage_available=any(isinstance(x, int) and not isinstance(x, bool) for x in (inp, out_t, tot)),
                        )
                    else:
                        usage = TokenUsage(usage_available=False)
                else:
                    content = str(raw_resp)
                    resp_provider = provider
                    resp_model = model
                    usage = TokenUsage(usage_available=False)

                try:
                    verdict, conf, evidence_list, risks, invalidations, reasoning = (
                        parse_structured_opinion(content)
                    )
                except Exception as parse_exc:
                    last_status = AgentCallStatus.MALFORMED_OUTPUT
                    last_error = f"Structured response invalid: {parse_exc}"
                    self._tracker.record_failure(
                        resp_provider,
                        resp_model,
                        status=AgentCallStatus.MALFORMED_OUTPUT,
                        latency_ms=call_ms,
                    )
                    break

                recovered = self._tracker.record_success(
                    resp_provider,
                    resp_model,
                    latency_ms=call_ms,
                    usage=usage,
                )
                return AgentOpinion(
                    agent_name=member.agent_name,
                    role=member.role,
                    provider=resp_provider,
                    model=resp_model,
                    fallback_used=used_fallback,
                    fallback_from_provider=fallback_from,
                    status=AgentCallStatus.SUCCEEDED,
                    verdict=verdict,
                    confidence=conf,
                    supporting_evidence=evidence_list,
                    risks=risks,
                    invalidation_conditions=invalidations,
                    reasoning=reasoning,
                    latency_ms=round(total_latency_ms, 2),
                    attempts=attempts,
                    recovered_from_cooldown=recovered,
                    token_usage=usage,
                )

            except Exception as exc:
                call_ms = (time.perf_counter() - t0) * 1000.0
                total_latency_ms += call_ms
                last_status = classify_call_exception(exc)
                last_error = str(exc)[:400] or type(exc).__name__
                self._tracker.record_failure(
                    provider,
                    model,
                    status=last_status,
                    latency_ms=call_ms,
                )
                if (
                    attempt < max_attempts - 1
                    and is_retryable_status(last_status)
                ):
                    if self._config.retry_backoff_seconds > 0.0:
                        await asyncio.sleep(
                            self._config.retry_backoff_seconds * (2**attempt)
                        )
                    continue
                break

        return AgentOpinion(
            agent_name=member.agent_name,
            role=member.role,
            provider=provider,
            model=model,
            status=last_status,
            verdict=None,
            confidence=None,
            latency_ms=round(total_latency_ms, 2),
            attempts=attempts,
            error_detail=last_error,
        )

    async def evaluate(self, evidence: CommitteeEvidencePacket) -> CommitteeDecision:
        """Run all four committee agents concurrently on identical evidence."""
        opinions = await asyncio.gather(
            *(
                self._call_single_member(member, evidence)
                for member in self._config.agents
            )
        )
        return aggregate_opinions(
            opinions,
            evidence=evidence,
            config=self._config,
            provider_health=self._tracker.snapshots(),
        )
