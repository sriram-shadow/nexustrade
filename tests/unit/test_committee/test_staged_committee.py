"""Focused tests for 4-role staged AI Committee, fallbacks, independence, and safety."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest

from nexustrade.committee.engine import (
    AICommittee,
    parse_structured_opinion_extended,
)
from nexustrade.committee.models import (
    AgentCallStatus,
    AgentMemberConfig,
    CommitteeConfig,
    CommitteeEvidencePacket,
    CommitteeRole,
    CommitteeVerdict,
)
from nexustrade.committee.tracker import ProviderReliabilityTracker, extract_retry_after_seconds
from nexustrade.core.config import load_config
from nexustrade.llm.router import LLMCompletionResult


def _evidence(quality: str = "complete", candidate: dict[str, Any] | None = None) -> CommitteeEvidencePacket:
    return CommitteeEvidencePacket(
        case_id="case_staged_1",
        symbol="AAPL",
        market="us_equity",
        as_of=datetime(2026, 12, 29, 10, 0, tzinfo=UTC),
        current_price=190.0,
        evidence_quality=quality,  # type: ignore[arg-type]
        candidate=candidate,
        missing_fields=[] if quality == "complete" else ["fundamentals_not_supplied"],
    )


def _opinion_json(
    verdict: str = "BUY",
    confidence: float = 0.82,
    *,
    counter: list[str] | None = None,
    missing: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "confidence": confidence,
            "supporting_evidence": ["Closed above EMA20", "Volume confirmed"],
            "counter_evidence": counter if counter is not None else ["Minor resistance near 192"],
            "risks": ["Market beta"],
            "invalidation_conditions": ["Close below 185"],
            "missing_information": missing if missing is not None else [],
            "reasoning": "Structured evidence-based assessment.",
        }
    )


def _four_role_config(**overrides: Any) -> CommitteeConfig:
    agents = [
        AgentMemberConfig(
            agent_name="market_analyst",
            role=CommitteeRole.MARKET_ANALYST,
            stage=1,
            provider="openai",
            model="openai/gpt-oss-120b",
            upstream_provider="groq",
            fallback_provider="openai",
            fallback_model="openai/gemini-3.5-flash-lite",
            fallback_upstream_provider="google",
        ),
        AgentMemberConfig(
            agent_name="independent_critic",
            role=CommitteeRole.INDEPENDENT_CRITIC,
            stage=1,
            provider="openai",
            model="openai/gemini-3.5-flash-lite",
            upstream_provider="google",
            fallback_provider="openai",
            fallback_model="openai/gpt-oss-20b",
            fallback_upstream_provider="groq",
        ),
        AgentMemberConfig(
            agent_name="risk_reviewer",
            role=CommitteeRole.RISK_REVIEWER,
            stage=2,
            provider="openai",
            model="openai/gpt-oss-20b",
            upstream_provider="groq",
            fallback_provider="openai",
            fallback_model="openai/gpt-oss-120b",
            fallback_upstream_provider="groq",
        ),
        AgentMemberConfig(
            agent_name="decision_reviewer",
            role=CommitteeRole.DECISION_REVIEWER,
            stage=2,
            provider="openai",
            model="openai/nemotron-3-nano-30b-reasoning",
            upstream_provider="nvidia",
            fallback_provider="openai",
            fallback_model="openai/gemini-3.5-flash-lite",
            fallback_upstream_provider="google",
        ),
    ]
    params: dict[str, Any] = {
        "agents": agents,
        "staged_review_enabled": True,
        "min_valid_agents": 2,
        "min_confidence": 0.55,
        "escalation_min_confidence": 0.65,
        "timeout_seconds": 2.0,
        "max_retries": 0,
        "cooldown_threshold": 1,
        "cooldown_seconds": 60.0,
        "max_concurrency": 2,
    }
    params.update(overrides)
    return CommitteeConfig(**params)


class _FakeRouter:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict[str, Any]] = []
        self.active = 0
        self.max_active = 0

    async def complete_with_metadata(
        self,
        messages,
        channel="fast",
        agent_overrides=None,
        allow_fallback=False,
        provider=None,
        **kwargs,
    ):
        model = str((agent_overrides or {}).get("model") or "")
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls.append({"provider": provider, "model": model, "messages": messages})
        try:
            res = self.handler(provider, model, messages)
            if asyncio.iscoroutine(res):
                return await res
            return res
        finally:
            self.active -= 1


class _RateLimitError(RuntimeError):
    def __init__(self, msg: str, retry_after: str | None = None):
        super().__init__(msg)
        if retry_after is not None:
            class _Resp:
                headers = {"Retry-After": retry_after}
            self.response = _Resp()


# ----------------------------------------------------------------------
# 1. YAML configuration & four-role validation
# ----------------------------------------------------------------------


@pytest.mark.unit
def test_demo_yaml_loads_four_role_staged_committee_config() -> None:
    cfg = load_config("config/demo.yaml")
    assert cfg.committee is not None
    c_cfg = CommitteeConfig(**cfg.committee)
    assert c_cfg.staged_review_enabled is True
    assert len(c_cfg.agents) == 4
    roles = {a.role for a in c_cfg.agents}
    assert roles == {
        CommitteeRole.MARKET_ANALYST,
        CommitteeRole.INDEPENDENT_CRITIC,
        CommitteeRole.RISK_REVIEWER,
        CommitteeRole.DECISION_REVIEWER,
    }
    assert [a.agent_name for a in c_cfg.agents if a.stage == 1] == [
        "market_analyst",
        "independent_critic",
    ]
    assert [a.agent_name for a in c_cfg.agents if a.stage == 2] == [
        "risk_reviewer",
        "decision_reviewer",
    ]


@pytest.mark.unit
def test_extended_parser_captures_counter_evidence_and_missing_info() -> None:
    raw = _opinion_json("HOLD", 0.6, counter=["Weak volume"], missing=["PE ratio"])
    verdict, conf, ev, counter, risks, inval, missing, reasoning = parse_structured_opinion_extended(raw)
    assert verdict == CommitteeVerdict.HOLD
    assert conf == pytest.approx(0.6)
    assert counter == ["Weak volume"]
    assert missing == ["PE ratio"]
    assert ev and risks and inval and reasoning


# ----------------------------------------------------------------------
# 2. Normal 2-reviewer path vs Escalation to Stage 2
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_staged_normal_path_skips_stage2_when_stage1_agrees_with_high_conf() -> None:
    router = _FakeRouter(
        lambda p, m, msgs: LLMCompletionResult(
            content=_opinion_json("BUY", 0.85),
            provider=p or "openai",
            model=m,
            channel="fast",
            latency_ms=10.0,
        )
    )
    comm = AICommittee(router, config=_four_role_config())
    dec = await comm.evaluate(_evidence(quality="complete"))

    assert dec.review_mode == "staged_stage1"
    assert dec.escalated is False
    assert dec.invoked_agents == ["market_analyst", "independent_critic"]
    assert dec.skipped_agents == ["risk_reviewer", "decision_reviewer"]
    assert dec.verdict == CommitteeVerdict.BUY
    assert dec.independent_provider_count == 2
    assert set(dec.distinct_upstream_providers) == {"google", "groq"}
    assert dec.correlated_provider_warning == ""
    assert dec.advisory_only is True
    assert dec.risk_engine_final_veto is True
    assert dec.paper_only is True
    assert dec.manual_approval_required is True
    assert dec.orders_created == 0
    assert len(router.calls) == 2


@pytest.mark.asyncio
async def test_staged_escalates_on_disagreement_and_passes_stage1_to_stage2() -> None:
    def _handle(p, m, msgs):
        prompt_text = msgs[0]["content"]
        if "market_analyst" in prompt_text:
            return LLMCompletionResult(content=_opinion_json("BUY", 0.8), provider=p, model=m, channel="fast", latency_ms=10.0)
        if "independent_critic" in prompt_text:
            return LLMCompletionResult(content=_opinion_json("SELL", 0.78), provider=p, model=m, channel="fast", latency_ms=10.0)
        # Stage 2 MUST receive Stage 1 conclusions to challenge them!
        assert "Stage 1 Reviewer Conclusions" in prompt_text
        return LLMCompletionResult(content=_opinion_json("HOLD", 0.7), provider=p, model=m, channel="fast", latency_ms=12.0)

    router = _FakeRouter(_handle)
    comm = AICommittee(router, config=_four_role_config())
    dec = await comm.evaluate(_evidence(quality="complete"))

    assert dec.review_mode == "staged_escalated"
    assert dec.escalated is True
    assert any("disagreement" in r for r in dec.escalation_reasons)
    assert dec.disagreement_detected is True
    assert len(dec.opinions) == 4
    assert dec.verdict == CommitteeVerdict.HOLD


@pytest.mark.asyncio
async def test_staged_escalates_on_low_confidence_and_partial_evidence() -> None:
    router = _FakeRouter(
        lambda p, m, msgs: LLMCompletionResult(
            content=_opinion_json("BUY", 0.50),
            provider=p,
            model=m,
            channel="fast",
            latency_ms=8.0,
        )
    )
    comm = AICommittee(router, config=_four_role_config())
    dec = await comm.evaluate(_evidence(quality="partial"))

    assert dec.escalated is True
    assert any("low_confidence" in r for r in dec.escalation_reasons)
    assert any("evidence_quality:partial" in r for r in dec.escalation_reasons)
    assert len(router.calls) == 4


# ----------------------------------------------------------------------
# 3. Fallback replacement, both unavailable, cooldown & HTTP 429
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_primary_failure_replaces_role_with_fallback_not_extra_vote() -> None:
    def _handle(p, m, msgs):
        if m == "openai/gpt-oss-120b":
            raise RuntimeError("upstream 502 error")
        return LLMCompletionResult(
            content=_opinion_json("BUY", 0.85),
            provider=p,
            model=m,
            channel="fast",
            latency_ms=15.0,
        )

    router = _FakeRouter(_handle)
    comm = AICommittee(router, config=_four_role_config())
    dec = await comm.evaluate(_evidence(quality="complete"))

    ma_op = next(o for o in dec.opinions if o.agent_name == "market_analyst")
    assert ma_op.status == AgentCallStatus.SUCCEEDED
    assert ma_op.fallback_used is True
    assert ma_op.fallback_from_model == "openai/gpt-oss-120b"
    assert ma_op.model == "openai/gemini-3.5-flash-lite"
    assert ma_op.upstream_provider == "google"
    # Fallback replaced the failed vote; Stage 1 still has exactly 2 opinions!
    stage1_ops = [o for o in dec.opinions if o.stage == 1]
    assert len(stage1_ops) == 2
    assert {o.upstream_provider for o in stage1_ops} == {"google"}
    # Because both Stage 1 valid votes landed on Google (correlated upstream),
    # Stage 2 automatically escalated to gain independent provider confirmation!
    assert dec.escalated is True
    assert "correlated_upstream_providers" in dec.escalation_reasons
    assert set(dec.distinct_upstream_providers) == {"google", "groq", "nvidia"}


@pytest.mark.asyncio
async def test_both_primary_and_fallback_unavailable_never_becomes_hold() -> None:
    def _handle(p, m, msgs):
        raise RuntimeError("503 service unavailable")

    router = _FakeRouter(_handle)
    comm = AICommittee(router, config=_four_role_config())
    dec = await comm.evaluate(_evidence(quality="complete"))

    assert dec.verdict == CommitteeVerdict.INSUFFICIENT_DATA
    assert dec.valid_agent_count == 0
    assert dec.failed_agent_count == 4


@pytest.mark.asyncio
async def test_http_429_retry_after_triggers_cooldown_without_sleeping() -> None:
    def _handle(p, m, msgs):
        raise _RateLimitError("HTTP 429 rate limit exceeded, reset ~180s", retry_after="180")

    exc = _RateLimitError("HTTP 429 rate limit exceeded", retry_after="180")
    assert extract_retry_after_seconds(exc) == 180.0

    router = _FakeRouter(_handle)
    comm = AICommittee(
        router,
        config=_four_role_config(max_retries=2, max_short_retry_after_seconds=5.0),
    )
    t0 = asyncio.get_event_loop().time()
    dec = await comm.evaluate(_evidence(quality="complete"))
    elapsed = asyncio.get_event_loop().time() - t0

    assert elapsed < 2.0  # Did NOT sleep 180s!
    assert dec.deferred_models
    assert dec.verdict == CommitteeVerdict.INSUFFICIENT_DATA
    in_cd, _ = comm.tracker.is_in_cooldown("openai", "openai/gpt-oss-120b")
    assert in_cd is True


# ----------------------------------------------------------------------
# 4. Malformed JSON, timeout, concurrency bound & correlated providers
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_malformed_json_never_silently_becomes_hold() -> None:
    def _handle(p, m, msgs):
        if m == "openai/gpt-oss-120b":
            return LLMCompletionResult(content="I think BUY maybe!", provider=p, model=m, channel="fast", latency_ms=5.0)
        if m == "openai/gemini-3.5-flash-lite":
            return LLMCompletionResult(content='{"verdict": "BUY", "confidence": 1.8}', provider=p, model=m, channel="fast", latency_ms=5.0)
        return LLMCompletionResult(content="not json", provider=p, model=m, channel="fast", latency_ms=5.0)

    router = _FakeRouter(_handle)
    comm = AICommittee(router, config=_four_role_config())
    dec = await comm.evaluate(_evidence(quality="complete"))
    assert dec.verdict == CommitteeVerdict.INSUFFICIENT_DATA
    assert dec.valid_agent_count == 0


@pytest.mark.asyncio
async def test_timeout_and_max_concurrency_respected() -> None:
    async def _slow(p, m, msgs):
        await asyncio.sleep(0.05)
        if m == "openai/gpt-oss-120b":
            await asyncio.sleep(5.0)
        return LLMCompletionResult(content=_opinion_json("BUY", 0.8), provider=p, model=m, channel="fast", latency_ms=50.0)

    router = _FakeRouter(_slow)
    comm = AICommittee(
        router,
        config=_four_role_config(timeout_seconds=0.15, max_concurrency=1),
    )
    dec = await comm.evaluate(_evidence(quality="complete"))
    assert router.max_active == 1
    assert dec.escalated is True  # fallback/timeout check executed safely


@pytest.mark.unit
def test_correlated_groq_providers_do_not_count_as_independent() -> None:
    from nexustrade.committee.engine import aggregate_opinions
    from nexustrade.committee.models import AgentOpinion

    cfg = _four_role_config()
    opinions = [
        AgentOpinion(
            agent_name="market_analyst",
            role=CommitteeRole.MARKET_ANALYST,
            provider="openai",
            model="openai/gpt-oss-120b",
            upstream_provider="groq",
            status=AgentCallStatus.SUCCEEDED,
            verdict=CommitteeVerdict.BUY,
            confidence=0.85,
            supporting_evidence=["ok"],
            invalidation_conditions=["below 185"],
            reasoning="bullish",
        ),
        AgentOpinion(
            agent_name="risk_reviewer",
            role=CommitteeRole.RISK_REVIEWER,
            provider="openai",
            model="openai/gpt-oss-20b",
            upstream_provider="groq",
            status=AgentCallStatus.SUCCEEDED,
            verdict=CommitteeVerdict.BUY,
            confidence=0.80,
            supporting_evidence=["ok"],
            invalidation_conditions=["below 185"],
            reasoning="bullish",
        ),
    ]
    dec = aggregate_opinions(
        opinions,
        evidence=_evidence(),
        config=cfg,
        provider_health={},
        review_mode="staged_stage1",
    )
    assert dec.distinct_upstream_providers == ["groq"]
    assert dec.independent_provider_count == 1
    assert "groq" in dec.correlated_provider_warning


@pytest.mark.unit
def test_benchmark_skip_and_continue_helpers() -> None:
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import benchmark_freellmapi_models as bm

    assert bm.classify_http_failure(429, "rate limit") == bm.CAT_RATE_LIMITED
    assert bm.classify_http_failure(401, "invalid key") == bm.CAT_AUTH_FAILURE
    assert bm.classify_http_failure(404, "model not found") == bm.CAT_INVALID_MODEL
    assert bm.classify_http_failure(503, "no candidate model") == bm.CAT_PROVIDER_UNAVAILABLE
    assert bm.parse_retry_after_seconds({"Retry-After": "120"}, "") == 120.0
    assert bm.parse_retry_after_seconds({}, "Soonest cooldown reset ~62s") == 62.0
