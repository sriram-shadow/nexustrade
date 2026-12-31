"""Regression tests for strict WAIT_FOR_CONFIRMATION / ENTER_NOW / ABSTAIN lifecycle."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.committee.models import AgentMemberConfig, CommitteeConfig, CommitteeRole
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.news_trading.committee_adapter import NewsCommitteeReviewer
from nexustrade.news_trading.ingestion import FixtureNewsAdapter
from nexustrade.news_trading.llm_bridge import NewsLLMBridge
from nexustrade.news_trading.market_context import evaluate_confirmation_transition
from nexustrade.news_trading.models import (
    CommitteeReviewRecord,
    EventCategory,
    EventTradeThesis,
    IntradayBarRecord,
    MarketContextSnapshot,
    MarketType,
    NewsEventRecord,
    NewsPaperOrderStatus,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.pipeline import NewsIntelligenceOrchestrator
from nexustrade.news_trading.store import NewsTradingStore

pytestmark = pytest.mark.unit


def _make_event(
    ev_id: str = "evt_sm_1", sym: str = "AAPL", precision: str = "minute_exact"
) -> NewsEventRecord:
    t0 = datetime(2026, 5, 1, 14, 0, tzinfo=UTC)
    return NewsEventRecord(
        event_id=ev_id,
        content_hash=f"ch_{ev_id}",
        dedup_group_id=f"dg_{ev_id}",
        title=f"{sym} quarterly earnings beat",
        source_name="exchange_earnings",
        source_tier="exchange_earnings",
        license_note="test",
        published_at=t0,
        ingested_at=t0,
        timestamp_quality="exact_exchange_release",
        timestamp_precision=precision,  # type: ignore[arg-type]
        category=EventCategory.EARNINGS,
        primary_market=MarketType.US_EQUITY,
        primary_symbol=sym,
        affected_symbols=[sym],
        materiality_score=0.85,
        numeric_surprise_pct=8.5,
    )


def _make_thesis(
    ev: NewsEventRecord,
    *,
    thesis_id: str = "th_sm_1",
    entry_rec: str = "WAIT_FOR_CONFIRMATION",
    direction: str = "long",
    ctx: MarketContextSnapshot | None = None,
    snap_hash: str = "snap_orig",
    decision_ts: datetime | None = None,
) -> EventTradeThesis:
    return EventTradeThesis(
        thesis_id=thesis_id,
        event_id=ev.event_id,
        symbol=ev.primary_symbol,
        affected_instruments=[ev.primary_symbol or "AAPL"],
        category=ev.category,
        event_facts=["Reported EPS above consensus"],
        causal_explanation="Core operating leverage improved.",
        directional_assessment="bullish"
        if direction == "long"
        else ("bearish" if direction == "short" else "neutral"),
        direction_decision=direction,  # type: ignore[arg-type]
        confidence=0.78 if direction != "abstain" else 0.0,
        uncertainty=0.22 if direction != "abstain" else 1.0,
        entry_recommendation=entry_rec,  # type: ignore[arg-type]
        entry_conditions=["Require confirmed move with RVOL >= 1.25x"],
        invalidation_conditions=["Close below 95.0"],
        stop_loss_price=95.0 if direction != "abstain" else None,
        take_profit_price=112.0 if direction != "abstain" else None,
        supporting_evidence=["Historical analogues positive"] if direction != "abstain" else [],
        market_context=ctx,
        decision_timestamp=decision_ts or datetime.now(UTC),
        evidence_snapshot_hash=snap_hash,
        tier_used="abstained" if entry_rec == "ABSTAIN" else "deep_llm",
        model_used="openai/gpt-oss-120b",
        provider_used="openai",
    )


def _make_ctx(
    as_of: datetime,
    *,
    state: str = "strong_confirmed_move",
    gap: float = 2.0,
    intra: float = 1.5,
    price: float = 103.5,
    gran: str = "intraday_15m",
    atr_pct: float = 2.5,
) -> MarketContextSnapshot:
    return MarketContextSnapshot(
        as_of=as_of,
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        benchmark_symbol="SPY",
        data_granularity=gran,  # type: ignore[arg-type]
        price=price,
        pre_event_close=100.0,
        gap_pct=gap,
        intraday_change_pct=intra,
        relative_volume_20d=1.8,
        vwap=102.0 if gran != "daily_only" else None,
        vwap_delta_pct=1.47 if gran != "daily_only" else None,
        atr_14_pct=atr_pct,
        confirmation_state=state,  # type: ignore[arg-type]
        confirmation_notes=[f"state={state}"],
    )


def _make_review(
    ev: NewsEventRecord,
    th: EventTradeThesis,
    *,
    rec: str = "APPROVE_FOR_MANUAL_REVIEW",
    snap_hash: str | None = None,
    valid_agents: int = 3,
) -> CommitteeReviewRecord:
    return CommitteeReviewRecord(
        review_id=f"crev_{th.thesis_id}",
        event_id=ev.event_id,
        thesis_id=th.thesis_id,
        evidence_snapshot_hash=th.evidence_snapshot_hash if snap_hash is None else snap_hash,
        symbol=ev.primary_symbol or "AAPL",
        verdict="BUY",
        recommendation=rec,  # type: ignore[arg-type]
        confidence=0.80,
        consensus_ratio=0.75,
        valid_agents=valid_agents,
        reviewed_at=datetime.now(UTC),
    )


class _AlwaysBuyRouter:
    def __init__(self, thesis_rec: str = "WAIT_FOR_CONFIRMATION") -> None:
        self._thesis_rec = thesis_rec
        self.committee_calls = 0

    def resolve_provider_config(
        self, *, channel: str = "fast", provider: str | None = None, model: str | None = None
    ) -> object:
        class _C:
            pass

        c = _C()
        c.provider = "openai"  # type: ignore[attr-defined]
        c.model = model or "openai/gpt-oss-120b"  # type: ignore[attr-defined]
        return c

    async def complete_with_metadata(
        self, messages: list[dict[str, str]], channel: str = "fast", **kwargs: object
    ) -> LLMCompletionResult:
        prompt = messages[-1]["content"]
        if "verdict" in prompt.lower():
            self.committee_calls += 1
            body = json.dumps(
                {
                    "verdict": "BUY",
                    "confidence": 0.85,
                    "supporting_evidence": ["OK"],
                    "counter_evidence": [],
                    "risks": ["gap"],
                    "invalidation_conditions": ["below 95"],
                    "reasoning": "Approved.",
                }
            )
        else:
            body = json.dumps(
                {
                    "event_facts": ["EPS beat"],
                    "causal_explanation": "Demand beat.",
                    "directional_assessment": "bullish"
                    if self._thesis_rec != "ABSTAIN"
                    else "neutral",
                    "direction_decision": "long" if self._thesis_rec != "ABSTAIN" else "abstain",
                    "confidence": 0.78 if self._thesis_rec != "ABSTAIN" else 0.0,
                    "entry_recommendation": self._thesis_rec,
                    "invalidation_conditions": ["below 95"]
                    if self._thesis_rec != "ABSTAIN"
                    else [],
                    "stop_loss_price": 95.0 if self._thesis_rec != "ABSTAIN" else None,
                    "take_profit_price": 112.0 if self._thesis_rec != "ABSTAIN" else None,
                    "supporting_evidence": ["analogue"] if self._thesis_rec != "ABSTAIN" else [],
                }
            )
        return LLMCompletionResult(
            content=body,
            provider="openai",
            model="openai/gpt-oss-120b",
            channel=channel,
            latency_ms=5.0,
        )


def _committee_cfg() -> CommitteeConfig:
    members = [
        AgentMemberConfig(agent_name="a1", role=CommitteeRole.MARKET_ANALYST, stage=1, model="m1"),
        AgentMemberConfig(
            agent_name="a2", role=CommitteeRole.INDEPENDENT_CRITIC, stage=1, model="m2"
        ),
        AgentMemberConfig(agent_name="a3", role=CommitteeRole.RISK_REVIEWER, stage=2, model="m3"),
        AgentMemberConfig(
            agent_name="a4", role=CommitteeRole.DECISION_REVIEWER, stage=2, model="m4"
        ),
    ]
    return CommitteeConfig(agents=members, staged_review_enabled=True, min_valid_agents=2)


def test_1_and_10_wait_and_abstain_never_create_orders_via_orchestrator(tmp_path: Path) -> None:
    for rec in ("WAIT_FOR_CONFIRMATION", "ABSTAIN"):
        store = NewsTradingStore(tmp_path / f"{rec}.sqlite3")
        paper = NewsPaperTradingEngine(store)
        paper.resume(confirm=True)
        router = _AlwaysBuyRouter(thesis_rec=rec)
        reviewer = NewsCommitteeReviewer(router, store=store, config=_committee_cfg())
        fix = FixtureNewsAdapter(
            [
                {
                    "title": "AAPL EPS beat",
                    "published_at": "2026-05-01T14:00:00Z",
                    "symbol": "AAPL",
                    "is_earnings_release": True,
                    "numeric_surprise_pct": 8.0,
                    "source_tier": "exchange_earnings",
                }
            ]
        )
        orch = NewsIntelligenceOrchestrator(
            store,
            adapters=[fix],
            bars_by_symbol={},  # No fresh bars -> cannot confirm WAIT_FOR_CONFIRMATION
            llm_bridge=NewsLLMBridge(router),  # type: ignore[arg-type]
            committee_reviewer=reviewer,
            paper_engine=paper,
        )
        summary = orch.run_cycle(allow_paper_proposals=True)
        assert summary["committee"]["reviewed"] == 0
        assert summary["proposals_created"] == 0
        assert router.committee_calls == 0
        assert store.load_paper_orders() == []


def test_2_direct_paper_engine_rejects_wait_and_abstain(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "direct.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    for rec, direction in [("WAIT_FOR_CONFIRMATION", "long"), ("ABSTAIN", "abstain")]:
        th = _make_thesis(ev, thesis_id=f"th_{rec}", entry_rec=rec, direction=direction)
        rev = _make_review(ev, th)
        with pytest.raises(ValueError, match="only ENTER_NOW is eligible"):
            paper.propose_from_thesis_and_review(ev, th, rev, qty=5, reference_price=100.0)


def test_3_and_4_insufficient_and_stale_data_cannot_confirm() -> None:
    ev = _make_event()
    parent = _make_thesis(ev)
    now = datetime(2026, 5, 1, 16, 0, tzinfo=UTC)

    # Insufficient data (missing context / daily-only when intraday required)
    assert (
        evaluate_confirmation_transition(ev, parent, None, now_utc=now).outcome
        == "insufficient_data"
    )
    daily_ctx = _make_ctx(now, gran="daily_only")
    assert (
        evaluate_confirmation_transition(
            ev, parent, daily_ctx, now_utc=now, require_intraday=True
        ).outcome
        == "insufficient_data"
    )
    # Date-only timestamp cannot claim intraday confirmation
    ev_do = _make_event(precision="date_only")
    assert (
        evaluate_confirmation_transition(
            ev_do, parent, _make_ctx(now), now_utc=now, require_intraday=True
        ).outcome
        == "insufficient_data"
    )

    # Stale market context (3h old > 1h max)
    stale_ctx = _make_ctx(now - timedelta(hours=3))
    assert (
        evaluate_confirmation_transition(ev, parent, stale_ctx, now_utc=now).outcome == "stale_data"
    )


def test_5_failed_gap_blocks_both_committee_and_paper_engine(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "fg.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    now = datetime.now(UTC)
    fg_ctx = _make_ctx(now, state="failed_gap", gap=3.0, intra=-2.5)
    th = _make_thesis(ev, entry_rec="ENTER_NOW", ctx=fg_ctx, decision_ts=now)

    # Committee refuses even with force=True!
    router = _AlwaysBuyRouter("ENTER_NOW")
    rev_forced = NewsCommitteeReviewer(router, store=store, config=_committee_cfg()).review_thesis(
        ev, th, force=True
    )
    assert rev_forced.recommendation == "REJECT"
    assert router.committee_calls == 0

    # Paper engine ALSO rejects even if a synthetic APPROVE review is passed!
    fake_approve = _make_review(ev, th, rec="APPROVE_FOR_MANUAL_REVIEW")
    with pytest.raises(PermissionError, match="failed_gap"):
        paper.propose_from_thesis_and_review(ev, th, fake_approve, qty=2, reference_price=100.0)


def test_6_7_8_confirmation_spawns_new_immutable_thesis_requiring_fresh_committee(
    tmp_path: Path,
) -> None:
    store = NewsTradingStore(tmp_path / "trans.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    now = datetime.now(UTC)
    store.insert_event_if_new(ev)
    parent = _make_thesis(
        ev, thesis_id="th_parent", entry_rec="WAIT_FOR_CONFIRMATION", decision_ts=now
    )
    orig_snap = {"initial": "waiting_snapshot"}
    store.save_event_thesis(parent, evidence_snapshot=orig_snap)

    fresh_ctx = _make_ctx(now, state="strong_confirmed_move", gap=2.0, intra=1.5, price=103.5)
    res = evaluate_confirmation_transition(ev, parent, fresh_ctx, now_utc=now)
    assert res.outcome == "confirmed_enter_now"
    child = res.new_thesis
    assert child is not None
    assert child.thesis_id != parent.thesis_id
    assert child.parent_thesis_id == parent.thesis_id
    assert child.thesis_version == 2
    assert child.entry_recommendation == "ENTER_NOW"
    assert child.evidence_snapshot_hash != parent.evidence_snapshot_hash
    store.save_event_thesis(child, evidence_snapshot={"confirmed": True})

    # Original parent thesis and snapshot remain completely untouched!
    reloaded = {t.thesis_id: t for t in store.load_event_theses()}
    assert reloaded["th_parent"].entry_recommendation == "WAIT_FOR_CONFIRMATION"
    assert store.load_thesis_snapshot("th_parent") == orig_snap

    # Reusing parent review or mismatched snapshot hash MUST fail!
    parent_rev = _make_review(ev, parent, rec="APPROVE_FOR_MANUAL_REVIEW")
    with pytest.raises(ValueError, match="does not match thesis.thesis_id"):
        paper.propose_from_thesis_and_review(ev, child, parent_rev, qty=2, reference_price=103.5)
    stale_hash_rev = _make_review(ev, child, snap_hash=parent.evidence_snapshot_hash)
    with pytest.raises(ValueError, match="evidence_snapshot_hash"):
        paper.propose_from_thesis_and_review(
            ev, child, stale_hash_rev, qty=2, reference_price=103.5
        )

    # Fresh committee review clears child -> manual-approval proposal works!
    router = _AlwaysBuyRouter("ENTER_NOW")
    child_rev = NewsCommitteeReviewer(router, store=store, config=_committee_cfg()).review_thesis(
        ev, child
    )
    assert child_rev.recommendation == "APPROVE_FOR_MANUAL_REVIEW"
    assert child_rev.evidence_snapshot_hash == child.evidence_snapshot_hash
    ord_rec = paper.propose_from_thesis_and_review(
        ev, child, child_rev, qty=2, reference_price=103.5
    )
    assert ord_rec.status == NewsPaperOrderStatus.PENDING_APPROVAL

    # Duplicate proposal for same event (even via another child thesis) is blocked idempotently!
    child2 = child.model_copy(update={"thesis_id": "th_child2", "thesis_version": 3})
    child2_rev = _make_review(ev, child2, rec="APPROVE_FOR_MANUAL_REVIEW")
    ord_dup = paper.propose_from_thesis_and_review(
        ev, child2, child2_rev, qty=2, reference_price=103.5
    )
    assert ord_dup.order_id == ord_rec.order_id


def test_9_enter_now_and_stale_thesis_gate(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "en.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    now = datetime.now(UTC)

    # Stale ENTER_NOW thesis (>24h old) rejected!
    stale_th = _make_thesis(
        ev, thesis_id="th_stale", entry_rec="ENTER_NOW", decision_ts=now - timedelta(hours=30)
    )
    stale_rev = _make_review(ev, stale_th)
    with pytest.raises(ValueError, match="stale"):
        paper.propose_from_thesis_and_review(
            ev, stale_th, stale_rev, qty=2, reference_price=100.0, now_utc=now
        )

    # Fresh ENTER_NOW thesis with valid committee review works through manual approval!
    fresh_th = _make_thesis(
        ev, thesis_id="th_fresh", entry_rec="ENTER_NOW", ctx=_make_ctx(now), decision_ts=now
    )
    fresh_rev = _make_review(ev, fresh_th)
    ord_ok = paper.propose_from_thesis_and_review(
        ev, fresh_th, fresh_rev, qty=2, reference_price=100.0, now_utc=now
    )
    assert ord_ok.status == NewsPaperOrderStatus.PENDING_APPROVAL


def test_gap1_force_true_cannot_review_wait_or_abstain(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "g1.sqlite3")
    ev = _make_event()
    router = _AlwaysBuyRouter("ENTER_NOW")
    reviewer = NewsCommitteeReviewer(router, store=store, config=_committee_cfg())
    for rec, direction in [("WAIT_FOR_CONFIRMATION", "long"), ("ABSTAIN", "abstain")]:
        th = _make_thesis(ev, thesis_id=f"th_force_{rec}", entry_rec=rec, direction=direction)
        rev = reviewer.review_thesis(ev, th, force=True)
        assert rev.recommendation == "ABSTAIN"
        assert rev.evidence_snapshot_hash == th.evidence_snapshot_hash
    assert router.committee_calls == 0


def test_gap2_mandatory_snapshot_hash_binding(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "g2.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    now = datetime.now(UTC)
    th = _make_thesis(
        ev,
        thesis_id="th_hash",
        entry_rec="ENTER_NOW",
        ctx=_make_ctx(now),
        decision_ts=now,
        snap_hash="valid_snap_hash",
    )
    for bad_hash in (None, "", "   ", "different_snap_hash"):
        rev = _make_review(ev, th, rec="APPROVE_FOR_MANUAL_REVIEW")
        rev = rev.model_copy(update={"evidence_snapshot_hash": bad_hash})
        with pytest.raises(ValueError, match="evidence_snapshot_hash"):
            paper.propose_from_thesis_and_review(
                ev, th, rev, qty=2, reference_price=100.0, now_utc=now
            )


def test_gap3_independent_market_context_and_timestamp_gate(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "g3.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    now = datetime.now(UTC)

    # 1. Missing market_context
    th_no_ctx = _make_thesis(
        ev, thesis_id="th_noctx", entry_rec="ENTER_NOW", ctx=None, decision_ts=now
    )
    with pytest.raises(ValueError, match="market_context is required"):
        paper.propose_from_thesis_and_review(
            ev, th_no_ctx, _make_review(ev, th_no_ctx), qty=2, reference_price=100.0, now_utc=now
        )

    # 2. Recent decision_timestamp paired with STALE market_context (3h old!)
    stale_ctx = _make_ctx(now - timedelta(hours=3))
    th_stale_ctx = _make_thesis(
        ev, thesis_id="th_sctx", entry_rec="ENTER_NOW", ctx=stale_ctx, decision_ts=now
    )
    with pytest.raises(ValueError, match="Market context is stale"):
        paper.propose_from_thesis_and_review(
            ev,
            th_stale_ctx,
            _make_review(ev, th_stale_ctx),
            qty=2,
            reference_price=100.0,
            now_utc=now,
        )

    # 3. Future market_context timestamp
    fut_ctx = _make_ctx(now + timedelta(minutes=10))
    th_fut_ctx = _make_thesis(
        ev, thesis_id="th_fctx", entry_rec="ENTER_NOW", ctx=fut_ctx, decision_ts=now
    )
    with pytest.raises(ValueError, match="in the future"):
        paper.propose_from_thesis_and_review(
            ev, th_fut_ctx, _make_review(ev, th_fut_ctx), qty=2, reference_price=100.0, now_utc=now
        )

    # 4. Future decision_timestamp
    th_fut_dec = _make_thesis(
        ev,
        thesis_id="th_fdec",
        entry_rec="ENTER_NOW",
        ctx=_make_ctx(now),
        decision_ts=now + timedelta(minutes=10),
    )
    with pytest.raises(ValueError, match="decision_timestamp is in the future"):
        paper.propose_from_thesis_and_review(
            ev, th_fut_dec, _make_review(ev, th_fut_dec), qty=2, reference_price=100.0, now_utc=now
        )

    # 5. Naive market_context timestamp
    naive_ctx = _make_ctx(now).model_copy(update={"as_of": now.replace(tzinfo=None)})
    th_naive_ctx = _make_thesis(
        ev, thesis_id="th_nctx", entry_rec="ENTER_NOW", ctx=naive_ctx, decision_ts=now
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        paper.propose_from_thesis_and_review(
            ev,
            th_naive_ctx,
            _make_review(ev, th_naive_ctx),
            qty=2,
            reference_price=100.0,
            now_utc=now,
        )

    # 6. insufficient_evidence confirmation state blocked
    ins_ctx = _make_ctx(now, state="insufficient_evidence")
    th_ins = _make_thesis(
        ev, thesis_id="th_ins", entry_rec="ENTER_NOW", ctx=ins_ctx, decision_ts=now
    )
    with pytest.raises(PermissionError, match="insufficient_evidence"):
        paper.propose_from_thesis_and_review(
            ev, th_ins, _make_review(ev, th_ins), qty=2, reference_price=100.0, now_utc=now
        )

    # 7. Invalid direction_decision rejected
    th_bad_dir = _make_thesis(
        ev,
        thesis_id="th_bdir",
        entry_rec="ENTER_NOW",
        direction="abstain",
        ctx=_make_ctx(now),
        decision_ts=now,
    )
    with pytest.raises(ValueError, match="Invalid direction_decision"):
        paper.propose_from_thesis_and_review(
            ev, th_bad_dir, _make_review(ev, th_bad_dir), qty=2, reference_price=100.0, now_utc=now
        )


def test_gap4_intraday_only_activates_confirmation_lifecycle(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "g4.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = _make_event()
    store.insert_event_if_new(ev)
    waiting = _make_thesis(
        ev, thesis_id="th_wait_id", entry_rec="WAIT_FOR_CONFIRMATION", decision_ts=ev.published_at
    )
    store.save_event_thesis(waiting, evidence_snapshot={"wait": True})

    # Populate ONLY intraday bars (bars_by_symbol={}) -> lifecycle MUST still run!
    ibars = [
        IntradayBarRecord(
            symbol="AAPL",
            timeframe="15m",
            ts_utc=ev.published_at + timedelta(minutes=15 * i),
            open=100.0 + i * 0.4,
            high=100.8 + i * 0.4,
            low=99.8 + i * 0.4,
            close=100.6 + i * 0.4,
            volume=100_000.0,
        )
        for i in range(4)
    ]
    router = _AlwaysBuyRouter("WAIT_FOR_CONFIRMATION")
    reviewer = NewsCommitteeReviewer(router, store=store, config=_committee_cfg())
    orch = NewsIntelligenceOrchestrator(
        store,
        adapters=[],
        bars_by_symbol={},
        intraday_by_symbol={"AAPL": ibars},
        llm_bridge=NewsLLMBridge(router),  # type: ignore[arg-type]
        committee_reviewer=reviewer,
        paper_engine=paper,
    )
    summary = orch.run_cycle(
        allow_paper_proposals=True,
        now_utc=ev.published_at + timedelta(minutes=60),
    )
    # Must actually evaluate the waiting thesis even with bars_by_symbol={}
    assert summary["confirmation"]["checked"] == 1
    # Without pre_event_close (no daily bar), MUST NOT fabricate confirmation -> stays waiting!
    assert summary["confirmation"]["still_waiting_or_insufficient"] == 1
    assert summary["confirmation"]["confirmed_enter_now"] == 0
    assert summary["proposals_created"] == 0
    assert router.committee_calls == 0
