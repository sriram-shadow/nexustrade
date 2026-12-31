"""End-to-end integration tests for the standalone AI News Trading backtest.

Verifies the complete real pipeline end-to-end (with deterministic stubbed LLM
caller so CI runs offline with zero API calls, exercising the REAL
AINewsIntelligenceEngine, EventReactionAnalyzer, MarketContextBuilder,
evaluate_confirmation_transition, AICommittee 4-agent aggregation,
NewsCommitteeReviewer, ReplayDecisionCache, and NewsPortfolioSimulator).
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from nexustrade.committee.models import CommitteeConfig
from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_backtest import (
    BacktestConfig,
    ReplayDecisionCache,
    build_deterministic_eps_decisions,
    evaluate_with_splits,
    run_causal_ai_replay_batch,
)
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.analyzer import EventReactionAnalyzer
from nexustrade.news_trading.committee_adapter import NewsCommitteeReviewer
from nexustrade.news_trading.models import EventCategory, MarketType, NewsEventRecord

pytestmark = pytest.mark.integration


class _FakeFourAgentRouter:
    """Test double returning real structured JSON for all 4 committee roles."""

    def __init__(self, verdict: str = "BUY", confidence: float = 0.78) -> None:
        self._verdict = verdict
        self._confidence = confidence
        self.calls: list[str] = []

    def resolve_provider_config(self, *, channel: str = "fast") -> Any:
        class _Cfg:
            provider = "stub"
            model = f"stub_{channel}"

        return _Cfg()

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(str(kwargs.get("role", args[0] if args else "")))

        verdict_val = self._verdict
        conf_val = self._confidence

        class _Resp:
            provider = "stub"
            model = "stub-model"
            content = json.dumps(
                {
                    "verdict": verdict_val,
                    "confidence": conf_val,
                    "reasoning": "Consistent with causal analogue distribution.",
                    "risks": ["Gap reversal risk"],
                    "counter_evidence": [],
                }
            )
            prompt_tokens = 100
            completion_tokens = 50
            total_tokens = 150

        return _Resp()


def _make_bars(sym: str, start: date, n: int) -> list[OHLCV]:
    bars: list[OHLCV] = []
    px = 100.0
    cur = start
    while len(bars) < n:
        if cur.weekday() < 5:
            bars.append(
                OHLCV(
                    symbol=sym,
                    timestamp=datetime(cur.year, cur.month, cur.day, 21, 0, tzinfo=UTC),
                    open=px,
                    high=px * 1.03,
                    low=px * 0.99,
                    close=px * 1.02,
                    volume=2_000_000.0,
                    timeframe="1d",
                    source="fixture",
                )
            )
            px *= 1.015
        cur += timedelta(days=1)
    return bars


def test_end_to_end_ai_replay_committee_on_vs_off_vs_deterministic(tmp_path: Path) -> None:
    bars = {"AAPL": _make_bars("AAPL", date(2025, 1, 2), 60)}
    ev_early = NewsEventRecord(
        event_id="evt_early",
        content_hash="ch_early",
        dedup_group_id="dg_early",
        source_name="sec_edgar",
        source_tier="sec_filing",
        license_note="public",
        timestamp_quality="exact_exchange_release",
        title="AAPL beats Q1 EPS estimates",
        summary="Strong margins and iPhone services growth.",
        published_at=datetime(2025, 1, 20, 12, 0, tzinfo=UTC),
        ingested_at=datetime(2025, 1, 20, 12, 2, tzinfo=UTC),
        category=EventCategory.EARNINGS,
        primary_market=MarketType.US_EQUITY,
        primary_symbol="AAPL",
        materiality_score=0.65,
        eps_estimate=1.50,
        eps_reported=1.75,
        numeric_surprise_pct=16.7,
        eps_surprise_quality="valid",
        eps_surprise_reliable=True,
    )
    ev_target = ev_early.model_copy(
        update={
            "event_id": "evt_target",
            "content_hash": "ch_target",
            "dedup_group_id": "dg_target",
            "title": "AAPL beats Q2 EPS estimates",
            "published_at": datetime(2025, 2, 18, 12, 0, tzinfo=UTC),
            "ingested_at": datetime(2025, 2, 18, 12, 2, tzinfo=UTC),
        }
    )

    rxn_analyzer = EventReactionAnalyzer(bars)
    rxns = {}
    for ev in (ev_early, ev_target):
        r = rxn_analyzer.analyze_event(ev)
        if r is not None:
            rxns[ev.event_id] = r

    def _fake_thesis_llm(model: str, prompt: str, snap: dict[str, Any]) -> tuple[str, float]:
        del model, prompt, snap
        payload = {
            "event_facts": ["Verified EPS beat"],
            "assumptions": ["No competing macro shock"],
            "unknowns": ["No intraday ticks"],
            "causal_explanation": "Earnings beat with positive analogue drift.",
            "directional_assessment": "bullish",
            "direction_decision": "long",
            "entry_recommendation": "ENTER_NOW",
            "confidence": 0.72,
            "uncertainty": 0.28,
            "already_priced_in_prob": 0.25,
            "expected_duration_days": 5,
            "entry_conditions": ["Open fill after publication"],
            "invalidation_conditions": ["Close below stop"],
            "supporting_evidence": ["Positive EPS surprise"],
            "contradicting_evidence": [],
        }
        return json.dumps(payload), 150.0

    intel = AINewsIntelligenceEngine(store=None, llm_caller=_fake_thesis_llm)
    fake_router = _FakeFourAgentRouter(verdict="BUY", confidence=0.78)
    reviewer = NewsCommitteeReviewer(fake_router, store=None, config=CommitteeConfig())
    cfg = BacktestConfig(initial_capital=50_000.0, cooldown_trading_days=2)
    cache = ReplayDecisionCache(tmp_path / "e2e_cache.jsonl")

    decs = run_causal_ai_replay_batch(
        events=[ev_early, ev_target],
        reactions_by_event=rxns,
        bars_by_symbol=bars,
        intelligence_engine=intel,
        committee_reviewer=reviewer,
        config=cfg,
        cache=cache,
    )
    assert len(decs) == 2
    assert all(d.entry_recommendation == "ENTER_NOW" for d in decs)
    assert all(d.retrospective_causal_ai_replay is True for d in decs)

    # Second run hits cache identically (reproducibility proof!)
    decs_cached = run_causal_ai_replay_batch(
        events=[ev_early, ev_target],
        reactions_by_event=rxns,
        bars_by_symbol=bars,
        intelligence_engine=intel,
        committee_reviewer=reviewer,
        config=cfg,
        cache=cache,
    )
    assert [d.event_id for d in decs_cached] == [d.event_id for d in decs]
    assert [d.committee_recommendation for d in decs_cached] == [
        d.committee_recommendation for d in decs
    ]

    # Compare AI committee ON, AI committee OFF, and deterministic baseline
    on_res = evaluate_with_splits(
        decs,
        bars,
        cfg,
        mode="ai_committee_on",
        train_end=date(2025, 1, 31),
        val_end=date(2025, 2, 10),
    )
    off_res = evaluate_with_splits(
        decs,
        bars,
        cfg,
        mode="ai_committee_off",
        train_end=date(2025, 1, 31),
        val_end=date(2025, 2, 10),
    )
    det_res = evaluate_with_splits(
        build_deterministic_eps_decisions([ev_early, ev_target], cfg),
        bars,
        cfg,
        mode="deterministic_eps_baseline",
        train_end=date(2025, 1, 31),
        val_end=date(2025, 2, 10),
    )
    assert on_res["reconcile"]["ok"] is True
    assert off_res["reconcile"]["ok"] is True
    assert det_res["reconcile"]["ok"] is True
    assert off_res["full"]["total_trades"] >= 1
    assert det_res["full"]["total_trades"] >= 1
    # Verify v2 audit fields populated on every decision
    for d in decs:
        assert d.exchange_local_event_date != ""
        assert d.config_hash != ""
        assert d.ai_response_status == "ok"


class _ConfigurableFourAgentRouter:
    """Offline test double returning real LLMCompletionResult per committee role."""

    def __init__(self, behavior: dict[str, str | tuple[str, float]]) -> None:
        self._behavior = behavior
        self.called_roles: list[str] = []

    def resolve_provider_config(self, *, channel: str = "fast") -> Any:
        class _Cfg:
            provider = "stub"
            model = f"stub_{channel}"

        return _Cfg()

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        from nexustrade.llm.router import LLMCompletionResult

        msgs = kwargs.get("messages", [])
        sys_txt = str(msgs[0].get("content", "")).lower() if msgs else ""
        role_hint = ""
        for rname in (
            "fundamental_value",
            "technical_analysis",
            "momentum_trend",
            "risk_challenge",
            "market_analyst",
            "independent_critic",
            "risk_reviewer",
            "decision_reviewer",
        ):
            if rname in sys_txt:
                role_hint = rname
                break
        if not role_hint:
            order = (
                "fundamental_value",
                "technical_analysis",
                "momentum_trend",
                "risk_challenge",
            )
            role_hint = order[min(len(self.called_roles), 3)]
        self.called_roles.append(role_hint)
        spec = self._behavior.get(role_hint, ("BUY", 0.75))
        if spec == "timeout":
            raise TimeoutError(f"Simulated timeout on {role_hint}")
        if spec == "malformed":
            return LLMCompletionResult(
                content="NOT VALID JSON AT ALL",
                provider="stub",
                model=f"stub_{role_hint}",
                channel="fast",
                latency_ms=10.0,
            )

        verdict_val, conf_val = spec
        return LLMCompletionResult(
            content=json.dumps(
                {
                    "verdict": verdict_val,
                    "confidence": conf_val,
                    "reasoning": f"{role_hint} assessment",
                    "supporting_evidence": ["Positive catalyst"],
                    "risks": ["volatility"],
                    "invalidation_conditions": ["Close below stop"],
                    "counter_evidence": [],
                }
            ),
            provider="stub",
            model=f"stub_{role_hint}",
            channel="fast",
            latency_ms=25.0,
        )


def test_four_agent_committee_scenarios_and_multicategory_replay(tmp_path: Path) -> None:
    bars = {
        "AAPL": _make_bars("AAPL", date(2025, 1, 2), 50),
        "TCS.NS": _make_bars("TCS.NS", date(2025, 1, 2), 50),
    }

    def _thesis_llm(model: str, prompt: str, snap: dict[str, Any]) -> tuple[str, float]:
        del model, prompt, snap
        return (
            json.dumps(
                {
                    "event_facts": ["Material corporate update"],
                    "assumptions": ["Normal liquidity"],
                    "unknowns": ["No intraday ticks"],
                    "causal_explanation": "Material catalyst supports long thesis.",
                    "directional_assessment": "bullish",
                    "direction_decision": "long",
                    "entry_recommendation": "ENTER_NOW",
                    "confidence": 0.74,
                    "uncertainty": 0.26,
                    "already_priced_in_prob": 0.20,
                    "expected_duration_days": 5,
                    "entry_conditions": ["Next session open"],
                    "invalidation_conditions": ["Stop hit"],
                    "supporting_evidence": ["Positive catalyst"],
                    "contradicting_evidence": [],
                }
            ),
            120.0,
        )

    ev_us = NewsEventRecord(
        event_id="evt_mc_1",
        content_hash="ch_mc_1",
        dedup_group_id="dg_mc_1",
        source_name="sec_edgar",
        source_tier="sec_filing",
        license_note="public",
        timestamp_quality="exact_exchange_release",
        title="AAPL raises FY guidance",
        summary="Management raised revenue outlook.",
        published_at=datetime(2025, 2, 10, 12, 0, tzinfo=UTC),
        ingested_at=datetime(2025, 2, 10, 12, 2, tzinfo=UTC),
        category=EventCategory.GUIDANCE,
        primary_market=MarketType.US_EQUITY,
        primary_symbol="AAPL",
        materiality_score=0.68,
    )
    ev_nse = ev_us.model_copy(
        update={
            "event_id": "evt_mc_2",
            "content_hash": "ch_mc_2",
            "dedup_group_id": "dg_mc_2",
            "category": EventCategory.CORPORATE_ACTION,
            "primary_market": MarketType.INDIA_EQUITY,
            "primary_symbol": "TCS.NS",
            "published_at": datetime(2025, 2, 11, 2, 30, tzinfo=UTC),  # 08:00 IST pre-market
            "ingested_at": datetime(2025, 2, 11, 2, 31, tzinfo=UTC),
            "title": "TCS announces share buyback",
        }
    )

    cfg = BacktestConfig(initial_capital=50_000.0, committee_latency_seconds=180.0)
    intel = AINewsIntelligenceEngine(store=None, llm_caller=_thesis_llm)

    # 1) All 4 agents succeed -> APPROVE_FOR_MANUAL_REVIEW + committee latency added!
    r_ok = _ConfigurableFourAgentRouter(
        {
            "fundamental_value": ("BUY", 0.80),
            "technical_analysis": ("BUY", 0.72),
            "momentum_trend": ("BUY", 0.76),
            "risk_challenge": ("BUY", 0.82),
        }
    )
    decs_ok = run_causal_ai_replay_batch(
        events=[ev_us, ev_nse],
        reactions_by_event={},
        bars_by_symbol=bars,
        intelligence_engine=intel,
        committee_reviewer=NewsCommitteeReviewer(r_ok, store=None, config=CommitteeConfig()),
        config=cfg,
        model_id="stub_all_ok",
        cache=ReplayDecisionCache(tmp_path / "c1.jsonl"),
    )
    assert len(r_ok.called_roles) == 8  # 4 agents x 2 non-EPS events!
    assert all(d.committee_agents_valid == 4 for d in decs_ok)
    assert all(len(d.committee_agent_statuses) == 4 for d in decs_ok)
    assert all(d.committee_recommendation == "APPROVE_FOR_MANUAL_REVIEW" for d in decs_ok)
    assert all(d.earliest_eligible_entry_at is not None for d in decs_ok)
    for d in decs_ok:
        assert datetime.fromisoformat(d.earliest_eligible_entry_at or "") >= (
            datetime.fromisoformat(d.decision_ready_at)
        )

    # 2) One agent times out -> 3 valid agents still reach decision cleanly
    r_tmo = _ConfigurableFourAgentRouter(
        {
            "fundamental_value": ("BUY", 0.80),
            "technical_analysis": "timeout",
            "momentum_trend": ("BUY", 0.75),
            "risk_challenge": ("BUY", 0.78),
        }
    )
    decs_tmo = run_causal_ai_replay_batch(
        events=[ev_us],
        reactions_by_event={},
        bars_by_symbol=bars,
        intelligence_engine=intel,
        committee_reviewer=NewsCommitteeReviewer(r_tmo, store=None, config=CommitteeConfig()),
        config=cfg,
        model_id="stub_one_tmo",
    )
    assert decs_tmo[0].committee_agents_valid == 3
    assert decs_tmo[0].committee_agents_failed == 1

    # 3) Multiple agents fail / malformed -> MUST fail closed (NOT approve!)
    r_fail = _ConfigurableFourAgentRouter(
        {
            "fundamental_value": "malformed",
            "technical_analysis": "timeout",
            "momentum_trend": "timeout",
            "risk_challenge": "malformed",
        }
    )
    decs_fail = run_causal_ai_replay_batch(
        events=[ev_us],
        reactions_by_event={},
        bars_by_symbol=bars,
        intelligence_engine=intel,
        committee_reviewer=NewsCommitteeReviewer(r_fail, store=None, config=CommitteeConfig()),
        config=cfg,
        model_id="stub_multi_fail",
    )
    assert decs_fail[0].committee_recommendation != "APPROVE_FOR_MANUAL_REVIEW"

    # 4) Conflicting verdicts -> committee rejects!
    r_conf = _ConfigurableFourAgentRouter(
        {
            "fundamental_value": ("SELL", 0.80),
            "technical_analysis": ("SELL", 0.75),
            "momentum_trend": ("SELL", 0.70),
            "risk_challenge": ("HOLD", 0.65),
        }
    )
    decs_conf = run_causal_ai_replay_batch(
        events=[ev_us],
        reactions_by_event={},
        bars_by_symbol=bars,
        intelligence_engine=intel,
        committee_reviewer=NewsCommitteeReviewer(r_conf, store=None, config=CommitteeConfig()),
        config=cfg,
        model_id="stub_conflict",
    )
    assert decs_conf[0].committee_recommendation in ("REJECT", "ABSTAIN")
