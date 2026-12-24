"""Unit and integration tests for Phase 7 Four-Agent AI Committee."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nexustrade.committee import (
    AgentCallStatus,
    AgentMemberConfig,
    AICommittee,
    CommitteeConfig,
    CommitteeEvaluator,
    CommitteeRole,
    CommitteeVerdict,
    EvaluationStore,
    HistoricalDataUnavailableError,
    ProviderReliabilityTracker,
    build_evidence_packet,
    build_historical_cases_from_store,
    build_synthetic_benchmark_cases,
    default_four_agent_members,
    parse_structured_opinion,
)
from nexustrade.core.config import LLMConfig, LLMProviderConfig
from nexustrade.core.models import OHLCV, CompositeSignal, PortfolioState, SignalDirection
from nexustrade.data.historical import HistoricalBarStore
from nexustrade.llm.router import FAST, LLMCompletionResult, LLMRouter
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.engine import RiskEngine


def _make_bars(
    closes: list[float],
    *,
    symbol: str = "AAPL",
    timeframe: str = "1d",
    start: datetime | None = None,
    spread: float = 0.5,
) -> list[OHLCV]:
    if start is None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
    step = timedelta(hours=1) if timeframe == "1h" else timedelta(days=1)
    bars: list[OHLCV] = []
    for idx, cl in enumerate(closes):
        prev = closes[idx - 1] if idx > 0 else cl
        bars.append(
            OHLCV(
                symbol=symbol,
                timestamp=start + idx * step,
                open=prev,
                high=max(prev, cl) + spread,
                low=max(0.01, min(prev, cl) - spread),
                close=cl,
                volume=10_000.0,
                timeframe=timeframe,
                source="synthetic",
            )
        )
    return bars


def _json_opinion(
    verdict: str = "BUY",
    confidence: float = 0.8,
    reasoning: str = "Closed-candle trend and momentum align.",
    supporting: list[str] | None = None,
    risks: list[str] | None = None,
    invalidations: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "confidence": confidence,
            "supporting_evidence": supporting if supporting is not None else ["EMA9 > EMA21", "ADX=28"],
            "risks": risks if risks is not None else ["Macro event gap risk"],
            "invalidation_conditions": invalidations if invalidations is not None else ["Close below EMA21"],
            "reasoning": reasoning,
        }
    )


class _ScriptedRouter:
    """Deterministic async mock router supporting token usage, errors, delays & rate limits."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def get_channel_config(self, channel: str):
        return LLMProviderConfig(provider="freellmapi", model="mock-default")

    async def complete_with_metadata(
        self,
        *,
        messages: list[dict[str, str]],
        channel: str = FAST,
        agent_overrides: dict | None = None,
        allow_fallback: bool = False,
        provider: str | None = None,
        **kwargs,
    ) -> LLMCompletionResult:
        model = (agent_overrides or {}).get("model", "mock-default")
        resolved_provider = provider or (agent_overrides or {}).get("provider") or "freellmapi"
        record = {
            "model": model,
            "provider": resolved_provider,
            "channel": channel,
            "prompt": messages[-1]["content"],
        }
        self.calls.append(record)
        return await self._handler(
            model=model,
            provider=resolved_provider,
            prompt=messages[-1]["content"],
            call_num=len(self.calls),
        )


# ---------------------------------------------------------------------------
# 1. Structured Opinion Validation & Evidence Packet
# ---------------------------------------------------------------------------


def test_parse_structured_opinion_valid_and_rejects_malformed():
    v, c, sup, rsk, inv, rsn = parse_structured_opinion(f"```json\n{_json_opinion('BUY', 0.85)}\n```")
    assert v == CommitteeVerdict.BUY
    assert c == 0.85
    assert sup and rsk and inv and rsn

    malformed_cases = [
        "",
        "Not JSON at all",
        '{"verdict":"BUY","confidence":0.8}',  # missing required lists & reasoning
        '{"verdict":"MOON","confidence":0.8,"supporting_evidence":["x"],"risks":[],"invalidation_conditions":["y"],"reasoning":"ok"}',
        '{"verdict":"BUY","confidence":true,"supporting_evidence":["x"],"risks":[],"invalidation_conditions":["y"],"reasoning":"ok"}',
        '{"verdict":"BUY","confidence":1.5,"supporting_evidence":["x"],"risks":[],"invalidation_conditions":["y"],"reasoning":"ok"}',
        '{"verdict":"BUY","confidence":0.8,"supporting_evidence":[],"risks":["r"],"invalidation_conditions":["y"],"reasoning":"ok"}',
        '{"verdict":"SELL","confidence":0.8,"supporting_evidence":["x"],"risks":["r"],"invalidation_conditions":[],"reasoning":"ok"}',
        '{"verdict":"HOLD","confidence":0.5,"supporting_evidence":[],"risks":[],"invalidation_conditions":[],"reasoning":"   "}',
    ]
    for raw in malformed_cases:
        with pytest.raises(ValueError):
            parse_structured_opinion(raw)


def test_build_evidence_packet_uses_closed_candles_only_and_flags_missing_data():
    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    as_of = start + timedelta(hours=25)
    closed = _make_bars([100.0 + i * 0.5 for i in range(25)], symbol="AAPL", timeframe="1h", start=start)
    with_unclosed = _make_bars([100.0 + i * 0.5 for i in range(25)] + [999.0], symbol="AAPL", timeframe="1h", start=start)

    pkt_clean = build_evidence_packet(
        case_id="c1", symbol="AAPL", market="us_equity", bars_by_timeframe={"1h": closed}, as_of=as_of
    )
    pkt_unclosed = build_evidence_packet(
        case_id="c1", symbol="AAPL", market="us_equity", bars_by_timeframe={"1h": with_unclosed}, as_of=as_of
    )
    assert pkt_clean.current_price == pkt_unclosed.current_price == 112.0
    assert pkt_clean.fundamentals == {}
    assert "fundamentals_not_supplied" in pkt_clean.missing_fields
    assert pkt_clean.evidence_quality == "partial"

    insuff = build_evidence_packet(
        case_id="c_empty", symbol="XAUUSD", market="precious_metals", bars_by_timeframe={"1d": []}, as_of=as_of
    )
    assert insuff.evidence_quality == "insufficient"
    assert "no_valid_price_history" in insuff.missing_fields


# ---------------------------------------------------------------------------
# 2. Committee Agreement, Disagreement, Insufficient Evidence & No Silent HOLD
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_committee_unanimous_buy_and_identical_evidence_delivered():
    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    as_of = start + timedelta(days=40)
    bars = _make_bars([100.0 + i * 1.1 for i in range(35)], symbol="AAPL", timeframe="1d", start=start)
    evidence = build_evidence_packet(
        case_id="bull_1", symbol="AAPL", market="us_equity", bars_by_timeframe={"1d": bars}, fundamentals={"pe": 22.0}, as_of=as_of
    )

    members = [
        AgentMemberConfig(agent_name="warren_buffett", role=CommitteeRole.FUNDAMENTAL_VALUE, provider="freellmapi", model="m-fund"),
        AgentMemberConfig(agent_name="technical_analyst", role=CommitteeRole.TECHNICAL_ANALYSIS, provider="freellmapi", model="m-tech"),
        AgentMemberConfig(agent_name="stanley_druckenmiller", role=CommitteeRole.MOMENTUM_TREND, provider="freellmapi", model="m-mom"),
        AgentMemberConfig(agent_name="trade_quality_analyst", role=CommitteeRole.RISK_CHALLENGE, provider="freellmapi", model="m-risk"),
    ]

    async def handler(*, model, provider, prompt, call_num):
        return LLMCompletionResult(
            content=_json_opinion("BUY", 0.85),
            provider=provider,
            model=model,
            channel="fast",
            latency_ms=12.5,
            input_tokens=150,
            output_tokens=60,
            total_tokens=210,
            usage_available=True,
        )

    router = _ScriptedRouter(handler)
    committee = AICommittee(router, config=CommitteeConfig(agents=members))
    decision = await committee.evaluate(evidence)

    assert decision.verdict == CommitteeVerdict.BUY
    assert decision.valid_agent_count == 4
    assert decision.failed_agent_count == 0
    assert decision.disagreement_detected is False
    assert decision.advisory_only is True
    assert decision.risk_engine_final_veto is True
    assert decision.orders_created == 0
    # Verify exact same evidence JSON string reached all 4 agents
    evidence_str = json.dumps(evidence.model_dump(mode="json"), separators=(",", ":"), sort_keys=True)
    assert len(router.calls) == 4
    assert all(evidence_str in c["prompt"] for c in router.calls)


@pytest.mark.asyncio
async def test_disagreement_split_and_failed_agents_never_become_hold():
    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    as_of = start + timedelta(days=40)
    bars = _make_bars([100.0 + i for i in range(35)], symbol="MSFT", timeframe="1d", start=start)
    evidence = build_evidence_packet(
        case_id="split_1", symbol="MSFT", market="us_equity", bars_by_timeframe={"1d": bars}, fundamentals={"pe": 30.0}, as_of=as_of
    )
    members = [
        AgentMemberConfig(agent_name="warren_buffett", role=CommitteeRole.FUNDAMENTAL_VALUE, provider="p", model="m1"),
        AgentMemberConfig(agent_name="technical_analyst", role=CommitteeRole.TECHNICAL_ANALYSIS, provider="p", model="m2"),
        AgentMemberConfig(agent_name="stanley_druckenmiller", role=CommitteeRole.MOMENTUM_TREND, provider="p", model="m3"),
        AgentMemberConfig(agent_name="trade_quality_analyst", role=CommitteeRole.RISK_CHALLENGE, provider="p", model="m4"),
    ]

    # Case A: 2 BUY vs 2 SELL -> conservative HOLD with disagreement_detected=True
    async def split_handler(*, model, provider, prompt, call_num):
        verdict = "BUY" if model in {"m1", "m2"} else "SELL"
        return LLMCompletionResult(
            content=_json_opinion(verdict, 0.8),
            provider=provider,
            model=model,
            channel="fast",
            latency_ms=10.0,
        )

    dec_split = await AICommittee(_ScriptedRouter(split_handler), config=CommitteeConfig(agents=members)).evaluate(evidence)
    assert dec_split.verdict == CommitteeVerdict.HOLD
    assert dec_split.disagreement_detected is True
    assert set(dec_split.buy_votes) == {"warren_buffett", "technical_analyst"}
    assert set(dec_split.sell_votes) == {"stanley_druckenmiller", "trade_quality_analyst"}

    # Case B: 2 agents fail (rate-limit & malformed) -> failed_agents recorded with verdict=None,
    # NEVER silently turned into HOLD; unmet quorum (2 < 3) returns INSUFFICIENT_DATA.
    async def fail_handler(*, model, provider, prompt, call_num):
        if model == "m1":
            raise RuntimeError("429 Too Many Requests")
        if model == "m2":
            return LLMCompletionResult(content="BROKEN{json", provider=provider, model=model, channel="fast", latency_ms=5.0)
        return LLMCompletionResult(
            content=_json_opinion("BUY", 0.9), provider=provider, model=model, channel="fast", latency_ms=10.0
        )

    cfg = CommitteeConfig(agents=members, max_retries=0, retry_backoff_seconds=0.0, min_valid_agents=3)
    dec_fail = await AICommittee(_ScriptedRouter(fail_handler), config=cfg).evaluate(evidence)
    assert dec_fail.verdict == CommitteeVerdict.INSUFFICIENT_DATA
    assert dec_fail.failed_agent_count == 2
    assert dec_fail.hold_votes == []  # Critical: failures NEVER become HOLD votes!
    op_m1 = next(o for o in dec_fail.opinions if o.model == "m1")
    op_m2 = next(o for o in dec_fail.opinions if o.model == "m2")
    assert op_m1.status == AgentCallStatus.RATE_LIMITED and op_m1.verdict is None
    assert op_m2.status == AgentCallStatus.MALFORMED_OUTPUT and op_m2.verdict is None


# ---------------------------------------------------------------------------
# 3. Timeouts, Retries, Rate Limits, Cooldown & Recovery + Real Token Usage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeouts_do_not_stall_siblings_and_cooldown_recovers():
    now_ref = [datetime(2025, 4, 1, 12, 0, tzinfo=UTC)]
    tracker = ProviderReliabilityTracker(cooldown_threshold=2, cooldown_seconds=30.0, clock=lambda: now_ref[0])

    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    bars = _make_bars([100.0 + i for i in range(35)], symbol="AAPL", timeframe="1d", start=start)
    evidence = build_evidence_packet(
        case_id="rt_1", symbol="AAPL", market="us_equity", bars_by_timeframe={"1d": bars}, as_of=start + timedelta(days=40)
    )
    members = [
        AgentMemberConfig(agent_name="warren_buffett", role=CommitteeRole.FUNDAMENTAL_VALUE, provider="p", model="flaky"),
        AgentMemberConfig(agent_name="technical_analyst", role=CommitteeRole.TECHNICAL_ANALYSIS, provider="p", model="fast-ok"),
        AgentMemberConfig(agent_name="stanley_druckenmiller", role=CommitteeRole.MOMENTUM_TREND, provider="p", model="fast-ok2"),
        AgentMemberConfig(agent_name="trade_quality_analyst", role=CommitteeRole.RISK_CHALLENGE, provider="p", model="slow"),
    ]

    flaky_should_fail = [True]

    async def handler(*, model, provider, prompt, call_num):
        if model == "slow":
            await asyncio.sleep(0.5)  # Exceeds 0.05s timeout
        if model == "flaky" and flaky_should_fail[0]:
            raise RuntimeError("RateLimitError: 429")
        return LLMCompletionResult(
            content=_json_opinion("BUY", 0.8),
            provider=provider,
            model=model,
            channel="fast",
            latency_ms=8.0,
            input_tokens=100,
            output_tokens=40,
            total_tokens=140,
            usage_available=True,
        )

    cfg = CommitteeConfig(
        agents=members,
        timeout_seconds=0.05,
        max_retries=1,
        retry_backoff_seconds=0.0,
        cooldown_threshold=2,
        cooldown_seconds=30.0,
        min_valid_agents=2,
    )
    committee = AICommittee(_ScriptedRouter(handler), config=cfg, tracker=tracker)

    # First run: 'slow' times out cleanly without hanging siblings; 'flaky' fails twice (1+1 retry) -> enters cooldown
    dec1 = await committee.evaluate(evidence)
    slow_op = next(o for o in dec1.opinions if o.model == "slow")
    flaky_op1 = next(o for o in dec1.opinions if o.model == "flaky")
    assert slow_op.status == AgentCallStatus.TIMEOUT
    assert flaky_op1.status == AgentCallStatus.RATE_LIMITED and flaky_op1.attempts == 2
    assert dec1.provider_health["p/flaky"].cooldown_active is True
    assert dec1.provider_health["p/flaky"].cooldown_triggers == 1

    # Second run while cooldown active: 'flaky' skipped fast (COOLDOWN_SKIPPED, attempts=0)
    dec2 = await committee.evaluate(evidence)
    flaky_op2 = next(o for o in dec2.opinions if o.model == "flaky")
    assert flaky_op2.status == AgentCallStatus.COOLDOWN_SKIPPED
    assert flaky_op2.attempts == 0

    # Advance clock past cooldown and allow 'flaky' to recover
    now_ref[0] += timedelta(seconds=35)
    flaky_should_fail[0] = False
    dec3 = await committee.evaluate(evidence)
    flaky_op3 = next(o for o in dec3.opinions if o.model == "flaky")
    assert flaky_op3.status == AgentCallStatus.SUCCEEDED
    assert flaky_op3.recovered_from_cooldown is True
    assert dec3.provider_health["p/flaky"].recoveries == 1
    assert dec3.provider_health["p/flaky"].cooldown_active is False


@pytest.mark.asyncio
async def test_llm_router_usage_tracking_does_not_estimate_missing_usage():
    llm_cfg = LLMConfig(
        mode="cloud",
        fast=LLMProviderConfig(provider="openai", model="qwen3.8-27b"),
        deep=LLMProviderConfig(provider="anthropic", model="claude-haiku-4-5"),
    )
    router = LLMRouter(llm_cfg)

    # 1. Mock unavailable usage -> usage_available=False, tokens=None (no fake estimates!)
    router._litellm_available = False
    mock_res = await router.complete_with_metadata([{"role": "user", "content": "hi"}], channel=FAST)
    assert mock_res.usage_available is False
    assert mock_res.input_tokens is None and mock_res.output_tokens is None and mock_res.total_tokens is None

    # 2. Simulate real provider response object with actual usage attributes
    router._litellm_available = True

    class FakeResp:
        choices = [SimpleNamespace(message=SimpleNamespace(content='{"verdict":"HOLD"}'))]
        usage = SimpleNamespace(prompt_tokens=312, completion_tokens=88, total_tokens=400)

    async def fake_raw(params, messages):
        return FakeResp()

    router._call_llm_raw = fake_raw  # type: ignore[method-assign]
    real_res = await router.complete_with_metadata([{"role": "user", "content": "hi"}], channel=FAST)
    assert real_res.usage_available is True
    assert real_res.input_tokens == 312
    assert real_res.output_tokens == 88
    assert real_res.total_tokens == 400


@pytest.mark.asyncio
async def test_multi_provider_routing_uses_configured_endpoints_and_preserves_identity():
    """Two+ agents pointing to distinct providers route to their own keys/endpoints."""
    llm_cfg = LLMConfig(
        mode="cloud",
        fast=LLMProviderConfig(
            provider="openai",
            model="qwen3.8-27b",
            api_key="key-openai-gateway",
            base_url="http://gateway.local/v1",
        ),
        deep=LLMProviderConfig(
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            api_key="key-anthropic-direct",
        ),
        fallbacks=[
            LLMProviderConfig(
                provider="groq",
                model="llama-3.3-70b-versatile",
                api_key="key-groq-fallback",
            )
        ],
    )
    router = LLMRouter(
        llm_cfg,
        named_providers={
            "deepseek": LLMProviderConfig(
                provider="deepseek",
                model="deepseek-chat",
                api_key="key-deepseek",
            )
        },
    )
    router._litellm_available = True
    captured_calls: list[dict] = []

    async def fake_raw(params, messages):
        captured_calls.append(dict(params))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=_json_opinion("BUY", 0.8)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    router._call_llm_raw = fake_raw  # type: ignore[method-assign]

    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    bars = _make_bars([100.0 + i for i in range(35)], symbol="AAPL", timeframe="1d", start=start)
    evidence = build_evidence_packet(
        case_id="multi_prov",
        symbol="AAPL",
        market="us_equity",
        bars_by_timeframe={"1d": bars},
        as_of=start + timedelta(days=40),
    )
    members = [
        AgentMemberConfig(agent_name="warren_buffett", role=CommitteeRole.FUNDAMENTAL_VALUE, provider="openai", model="qwen3.8-27b"),
        AgentMemberConfig(agent_name="technical_analyst", role=CommitteeRole.TECHNICAL_ANALYSIS, provider="anthropic", model="claude-sonnet-4-20250514"),
        AgentMemberConfig(agent_name="stanley_druckenmiller", role=CommitteeRole.MOMENTUM_TREND, provider="deepseek", model="deepseek-chat"),
        AgentMemberConfig(agent_name="trade_quality_analyst", role=CommitteeRole.RISK_CHALLENGE, provider="openai", model="gpt-override"),
    ]

    decision = await AICommittee(router, config=CommitteeConfig(agents=members)).evaluate(evidence)
    assert decision.valid_agent_count == 4

    by_model = {c["model"]: c for c in captured_calls}
    assert by_model["qwen3.8-27b"]["api_key"] == "key-openai-gateway"
    assert by_model["qwen3.8-27b"]["api_base"] == "http://gateway.local/v1"
    assert by_model["claude-sonnet-4-20250514"]["api_key"] == "key-anthropic-direct"
    assert "api_base" not in by_model["claude-sonnet-4-20250514"]
    assert by_model["deepseek/deepseek-chat"]["api_key"] == "key-deepseek"
    assert by_model["gpt-override"]["api_key"] == "key-openai-gateway"

    # Unconfigured provider must fail cleanly, never silently route to another provider
    with pytest.raises(ValueError, match="not configured"):
        await router.complete_with_metadata([{"role": "user", "content": "hi"}], provider="unconfigured_xyz")

    # Fallback must preserve actual fallback handler identity, never primary label
    async def fail_anthropic_use_groq(params, messages):
        if params.get("api_key") == "key-anthropic-direct":
            raise RuntimeError("Anthropic unavailable")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=_json_opinion("HOLD", 0.6)))],
            usage=None,
        )

    router._call_llm_raw = fail_anthropic_use_groq  # type: ignore[method-assign]
    fb_res = await router.complete_with_metadata(
        [{"role": "user", "content": "hi"}],
        provider="anthropic",
        allow_fallback=True,
    )
    assert fb_res.used_fallback is True
    assert fb_res.provider == "groq"

    # And AICommittee records fallback_used + actual fallback provider identity
    fb_members = [
        AgentMemberConfig(agent_name="warren_buffett", role=CommitteeRole.FUNDAMENTAL_VALUE, provider="anthropic", model="claude-sonnet-4-20250514"),
        AgentMemberConfig(agent_name="technical_analyst", role=CommitteeRole.TECHNICAL_ANALYSIS, provider="groq", model="llama-3.3-70b-versatile"),
        AgentMemberConfig(agent_name="stanley_druckenmiller", role=CommitteeRole.MOMENTUM_TREND, provider="groq", model="llama-3.3-70b-versatile"),
        AgentMemberConfig(agent_name="trade_quality_analyst", role=CommitteeRole.RISK_CHALLENGE, provider="groq", model="llama-3.3-70b-versatile"),
    ]
    fb_dec = await AICommittee(
        router, config=CommitteeConfig(agents=fb_members, allow_fallback=True)
    ).evaluate(evidence)
    wb_op = next(o for o in fb_dec.opinions if o.agent_name == "warren_buffett")
    assert wb_op.fallback_used is True
    assert wb_op.fallback_from_provider == "anthropic"
    assert wb_op.provider == "groq"


# ---------------------------------------------------------------------------
# 4. Synthetic vs Real Historical Evaluation, Persistence, Comparison & API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_synthetic_archetype_evaluation_persistence_and_labeling(tmp_path: Path):
    cases = build_synthetic_benchmark_cases()
    assert all(c.data_origin == "synthetic_archetype" for c in cases)
    assert [c.label for c in cases] == [
        "bullish",
        "bearish",
        "sideways",
        "conflicting_timeframes",
        "insufficient_data",
    ]
    assert cases[-1].evidence.evidence_quality == "insufficient"

    async def profile_a_handler(*, model, provider, prompt, call_num):
        pkt = json.loads(prompt.split("Evidence JSON: ", 1)[1].split("\nReturn ONLY", 1)[0])
        if pkt["evidence_quality"] == "insufficient":
            txt = _json_opinion("INSUFFICIENT_DATA", 0.9, supporting=[], risks=["No candles"], invalidations=[])
        elif pkt["case_id"] == "synth_bullish":
            txt = _json_opinion("BUY", 0.8)
        elif pkt["case_id"] == "synth_bearish":
            txt = _json_opinion("SELL", 0.8)
        else:
            txt = _json_opinion("HOLD", 0.7)
        return LLMCompletionResult(
            content=txt, provider=provider, model=model, channel="fast", latency_ms=15.0,
            input_tokens=200, output_tokens=50, total_tokens=250, usage_available=True,
        )

    async def profile_b_handler(*, model, provider, prompt, call_num):
        # Profile B does NOT report token usage -> must stay None / usage_reported_calls=0!
        return LLMCompletionResult(
            content=_json_opinion("HOLD", 0.6), provider=provider, model=model, channel="fast", latency_ms=25.0
        )

    store = EvaluationStore(tmp_path / "evals.sqlite3")
    evaluator = CommitteeEvaluator(store=store)

    members_a = [
        AgentMemberConfig(agent_name=m.agent_name, role=m.role, provider="pA", model="qwen3.8-27b")
        for m in default_four_agent_members()
    ]
    members_b = [
        AgentMemberConfig(agent_name=m.agent_name, role=m.role, provider="pB", model="llama-3.3-70b")
        for m in default_four_agent_members()
    ]

    rep_a = await evaluator.evaluate_profile(
        profile_name="qwen_profile",
        llm_router=_ScriptedRouter(profile_a_handler),
        cases=cases,
        config=CommitteeConfig(agents=members_a),
        repeats_per_case=2,
    )
    rep_b = await evaluator.evaluate_profile(
        profile_name="llama_profile",
        llm_router=_ScriptedRouter(profile_b_handler),
        cases=cases,
        config=CommitteeConfig(agents=members_b),
        repeats_per_case=1,
    )

    assert rep_a.data_origin == "synthetic_archetype"
    assert "self-assessed" in rep_a.confidence_note.lower()
    assert "not claimed" in rep_a.evaluation_scope_note.lower()
    assert rep_a.consistent_case_rate == 1.0
    assert rep_a.verdict_distribution.get("BUY") == 1
    assert rep_a.verdict_distribution.get("SELL") == 1
    assert rep_a.verdict_distribution.get("INSUFFICIENT_DATA") == 1
    assert rep_a.model_summaries["pA/qwen3.8-27b"].total_input_tokens == 200 * 4 * 5 * 2
    assert rep_b.model_summaries["pB/llama-3.3-70b"].total_input_tokens is None
    assert rep_b.model_summaries["pB/llama-3.3-70b"].usage_reported_calls == 0

    reloaded = store.load(rep_a.evaluation_id)
    assert reloaded is not None and reloaded.evaluation_id == rep_a.evaluation_id
    assert len(store.list_reports(data_origin="synthetic_archetype")) == 2
    assert store.list_reports(data_origin="real_historical") == []

    exported = CommitteeEvaluator.export_report_json(rep_a, tmp_path / "export.json")
    assert exported.exists()


@pytest.mark.asyncio
async def test_real_historical_store_evaluation_and_profile_comparison(tmp_path: Path):
    hist_store = HistoricalBarStore(tmp_path / "hist.sqlite3")

    # Empty store must fail clearly — NEVER substitute synthetic data
    with pytest.raises(HistoricalDataUnavailableError):
        build_historical_cases_from_store(hist_store)

    # Save genuine historical bars into Phase 2 SQLite store across multiple markets & timeframes
    start = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    aapl_1d = [
        dataclasses_bar := OHLCV(
            symbol="AAPL",
            timestamp=start + timedelta(days=i),
            open=180.0 + i * 0.5,
            high=181.5 + i * 0.5,
            low=179.0 + i * 0.5,
            close=180.8 + i * 0.5,
            volume=1_000_000.0,
            timeframe="1d",
            source="yahoo",
        )
        for i in range(40)
    ]
    aapl_1h = [
        OHLCV(
            symbol="AAPL",
            timestamp=start + timedelta(days=35) + timedelta(hours=i),
            open=197.0 + i * 0.2,
            high=198.0 + i * 0.2,
            low=196.5 + i * 0.2,
            close=197.5 + i * 0.2,
            volume=200_000.0,
            timeframe="1h",
            source="yahoo",
        )
        for i in range(30)
    ]
    infy_1d = [
        OHLCV(
            symbol="INFY.NS",
            timestamp=start + timedelta(days=i),
            open=1500.0 - i * 3.0,
            high=1505.0 - i * 3.0,
            low=1495.0 - i * 3.0,
            close=1498.0 - i * 3.0,
            volume=500_000.0,
            timeframe="1d",
            source="openalgo",
        )
        for i in range(40)
    ]
    hist_store.save(aapl_1d + aapl_1h + infy_1d)

    cases = build_historical_cases_from_store(hist_store, min_candles=20)
    assert len(cases) == 2
    assert all(c.data_origin == "real_historical" for c in cases)
    # Fundamentals were not supplied -> NEVER fabricated!
    assert all("fundamentals_not_supplied" in c.evidence.missing_fields for c in cases)
    aapl_case = next(c for c in cases if c.symbol == "AAPL")
    assert set(aapl_case.timeframes) == {"1h", "1d"}
    assert aapl_case.sources == ["yahoo"]

    eval_store = EvaluationStore(tmp_path / "evals.sqlite3")
    evaluator = CommitteeEvaluator(store=eval_store)

    async def h_fast(*, model, provider, prompt, call_num):
        return LLMCompletionResult(
            content=_json_opinion("HOLD", 0.65), provider=provider, model=model, channel="fast", latency_ms=10.0,
            input_tokens=100, output_tokens=30, total_tokens=130, usage_available=True,
        )

    async def h_alt(*, model, provider, prompt, call_num):
        return LLMCompletionResult(
            content=_json_opinion("HOLD", 0.70), provider=provider, model=model, channel="fast", latency_ms=12.0,
            input_tokens=110, output_tokens=35, total_tokens=145, usage_available=True,
        )

    comp = await evaluator.compare_profiles(
        profiles={
            "model_set_1": (
                _ScriptedRouter(h_fast),
                CommitteeConfig(
                    agents=[
                        AgentMemberConfig(agent_name=m.agent_name, role=m.role, provider="p1", model="m1")
                        for m in default_four_agent_members()
                    ]
                ),
            ),
            "model_set_2": (
                _ScriptedRouter(h_alt),
                CommitteeConfig(
                    agents=[
                        AgentMemberConfig(agent_name=m.agent_name, role=m.role, provider="p2", model="m2")
                        for m in default_four_agent_members()
                    ]
                ),
            ),
        },
        cases=cases,
        repeats_per_case=2,
    )
    assert comp.data_origin == "real_historical"
    assert comp.available_symbols == ["AAPL", "INFY.NS"]
    assert set(comp.available_timeframes) == {"1h", "1d"}
    assert comp.profiles["model_set_1"].evidence_fingerprint == comp.profiles["model_set_2"].evidence_fingerprint
    assert comp.unanimous_profile_agreement_rate == 1.0
    assert len(eval_store.list_reports(data_origin="real_historical")) == 2


def test_committee_api_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.web.api import agents as agents_api
    from nexustrade.web.app import app

    eval_store = EvaluationStore(tmp_path / "api_evals.sqlite3")
    hist_store = HistoricalBarStore(tmp_path / "api_hist.sqlite3")
    monkeypatch.setattr(agents_api, "_evaluation_store", lambda: eval_store)
    monkeypatch.setattr(agents_api, "_historical_store", lambda: hist_store)

    async def ok_handler(*, model, provider, prompt, call_num):
        return LLMCompletionResult(
            content=_json_opinion("HOLD", 0.7), provider=provider, model=model, channel="fast", latency_ms=5.0
        )

    fake_loop = SimpleNamespace(llm_router=_ScriptedRouter(ok_handler))
    monkeypatch.setattr(paper_loop_mod, "get_running_loop", lambda: fake_loop)

    client = TestClient(app)
    # 1. Default real historical mode fails clearly with 404 when no historical bars exist
    empty_resp = client.post(
        "/agents/committee/benchmark",
        json={"profile_name": "api_hist_missing", "data_source": "historical_store"},
    )
    assert empty_resp.status_code == 404

    # 2. Explicit synthetic archetype mode runs and labels data_origin cleanly
    synth_resp = client.post(
        "/agents/committee/benchmark",
        json={
            "profile_name": "api_synth",
            "data_source": "synthetic_archetype",
            "repeats_per_case": 1,
        },
    )
    assert synth_resp.status_code == 200
    synth_body = synth_resp.json()
    assert synth_body["data_origin"] == "synthetic_archetype"
    assert synth_body["advisory_only"] is True
    assert synth_body["risk_engine_final_veto"] is True
    assert synth_body["case_count"] == 5

    # 3. Populate historical store and verify real_historical benchmark executes
    start = datetime(2025, 2, 1, tzinfo=UTC)
    hist_store.save([
        OHLCV(
            symbol="AAPL",
            timestamp=start + timedelta(days=i),
            open=190.0 + i * 0.4,
            high=191.0 + i * 0.4,
            low=189.0 + i * 0.4,
            close=190.5 + i * 0.4,
            volume=500_000.0,
            timeframe="1d",
            source="yahoo",
        )
        for i in range(30)
    ])
    hist_resp = client.post(
        "/agents/committee/benchmark",
        json={"profile_name": "api_real_hist", "data_source": "historical_store"},
    )
    assert hist_resp.status_code == 200
    assert hist_resp.json()["data_origin"] == "real_historical"

    real_only = client.get("/agents/committee/evaluations", params={"data_origin": "real_historical"})
    assert real_only.status_code == 200
    assert len(real_only.json()) == 1
    assert real_only.json()[0]["profile_name"] == "api_real_hist"


# ---------------------------------------------------------------------------
# 5. Deterministic Risk Engine Final Veto Independence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_risk_engine_retains_final_veto_over_unanimous_committee_buy():
    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    bars = _make_bars([100.0 + i for i in range(35)], symbol="AAPL", timeframe="1d", start=start)
    evidence = build_evidence_packet(
        case_id="veto_1", symbol="AAPL", market="us_equity", bars_by_timeframe={"1d": bars}, as_of=start + timedelta(days=40)
    )

    async def unanimous_buy(*, model, provider, prompt, call_num):
        return LLMCompletionResult(
            content=_json_opinion("BUY", 0.95), provider=provider, model=model, channel="fast", latency_ms=5.0
        )

    decision = await AICommittee(_ScriptedRouter(unanimous_buy)).evaluate(evidence)
    assert decision.verdict == CommitteeVerdict.BUY
    assert decision.advisory_only is True
    assert decision.orders_created == 0

    # Even with a unanimous 4/4 BUY advisory decision, RiskEngine circuit breaker vetoes execution
    advisory_signal = CompositeSignal(
        symbol=decision.symbol,
        direction=SignalDirection.BUY,
        confidence=decision.confidence,
        contributing_signals=[],
        aggregation_mode="four_agent_committee",
        reasoning=decision.summary_reasoning,
        timestamp=datetime.now(UTC),
    )
    risk_engine = RiskEngine(circuit_breaker=CircuitBreaker({"max_daily_loss_pct": 0.03}), config={})
    breached_portfolio = PortfolioState(
        cash=96_000.0,
        positions=[],
        total_value=100_000.0,
        daily_pnl=-4_000.0,
        total_pnl=-4_000.0,
        open_orders=[],
    )
    assessment = await risk_engine.assess(advisory_signal, breached_portfolio, {"current_price": 134.0})
    assert assessment.approved is False
