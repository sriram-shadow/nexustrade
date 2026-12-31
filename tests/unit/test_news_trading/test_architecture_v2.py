"""Comprehensive tests for the Intelligence-Led News Trading Architecture (v2)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.committee.models import (
    AgentMemberConfig,
    CommitteeConfig,
    CommitteeRole,
)
from nexustrade.core.models import OHLCV
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.analyzer import (
    EventReactionAnalyzer,
    classify_market_session,
    retrieve_analogue_evidence,
)
from nexustrade.news_trading.backtester import (
    NewsEventBacktester,
    _first_tradable_bar_index,
    earnings_surprise_baseline,
)
from nexustrade.news_trading.committee_adapter import NewsCommitteeReviewer
from nexustrade.news_trading.entities import (
    estimate_event_materiality,
    extract_entities_and_symbols,
    second_order_symbols_for,
)
from nexustrade.news_trading.forecast_eval import (
    evaluate_thesis_against_outcome,
    reconcile_store_forecasts,
    summarize_forecast_evaluations,
)
from nexustrade.news_trading.ingestion import (
    FixtureNewsAdapter,
    IngestionPipeline,
    NewsMonitor,
    classify_google_rss_timestamp,
)
from nexustrade.news_trading.llm_bridge import NewsLLMBridge, load_news_llm_runtime
from nexustrade.news_trading.market_context import (
    MarketContextBuilder,
    classify_market_confirmation,
)
from nexustrade.news_trading.models import (
    DataHealthReport,
    EventCategory,
    IntradayBarRecord,
    MarketType,
    NewsBacktestConfig,
    NewsEventRecord,
    NewsPaperOrderStatus,
    PendingAnalysisItem,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.store import LATEST_SCHEMA_VERSION, NewsTradingStore

pytestmark = pytest.mark.unit


def _make_daily_bars(
    symbol: str,
    start: datetime,
    n: int = 40,
    base_px: float = 100.0,
    step: float = 0.5,
) -> list[OHLCV]:
    bars: list[OHLCV] = []
    cur = start
    px = base_px
    while len(bars) < n:
        if cur.weekday() < 5:
            bars.append(
                OHLCV(
                    symbol=symbol,
                    timestamp=cur,
                    open=px,
                    high=px * 1.015,
                    low=px * 0.99,
                    close=px + step,
                    volume=1_000_000.0,
                    timeframe="1d",
                    source="test",
                )
            )
            px += step
        cur += timedelta(days=1)
    return bars


def _valid_thesis_json(**overrides: object) -> str:
    payload: dict[str, object] = {
        "event_facts": ["EPS reported above consensus", "Revenue grew YoY"],
        "assumptions": ["Margin expansion persists next quarter"],
        "unknowns": ["Guidance commentary transcript unavailable"],
        "causal_explanation": "Sustained earnings beat supported by core operating leverage.",
        "direct_implications": ["Re-rating potential on forward EPS"],
        "second_order_implications": ["Peer sector read-through"],
        "competing_explanations": ["One-off tax benefit possible"],
        "directional_assessment": "bullish",
        "direction_decision": "long",
        "confidence": 0.72,
        "uncertainty": 0.28,
        "expected_return_p10_pct": -1.5,
        "expected_return_p50_pct": 2.4,
        "expected_return_p90_pct": 6.1,
        "expected_duration_days": 5,
        "entry_recommendation": "WAIT_FOR_CONFIRMATION",
        "entry_conditions": ["Hold above opening gap midpoint with RVOL >= 1.2x"],
        "invalidation_conditions": ["Close back below pre-event close 95.0"],
        "exit_considerations": ["Scale out near P50/P90 or if thesis stalls after 5 sessions"],
        "stop_loss_price": 95.0,
        "take_profit_price": 108.0,
        "continuation_risk": "Moderate continuation if institutional flow follows.",
        "reversal_risk": "Gap fade if broader market sells off.",
        "already_priced_in_assessment": "Moderate pre-event drift only.",
        "already_priced_in_prob": 0.25,
        "supporting_evidence": ["Prior analogues show +2.1% median 5d move"],
        "contradicting_evidence": ["Daily bars only; no intraday confirmation"],
        "abstain_reason": None,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _opinion_json(verdict: str = "BUY", conf: float = 0.75) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "confidence": conf,
            "supporting_evidence": ["Fact A confirmed in point-in-time snapshot"],
            "counter_evidence": ["Valuation somewhat elevated"],
            "risks": ["Overnight gap risk"],
            "invalidation_conditions": ["Break below 95.0"],
            "missing_information": ["Intraday orderbook depth"],
            "reasoning": f"Committee independent review verdict={verdict}.",
        }
    )


class _FakeRouter:
    def __init__(
        self, responses: dict[str, str] | str, *, fail_exc: Exception | None = None
    ) -> None:
        self._responses = responses
        self._fail_exc = fail_exc
        self.calls: list[tuple[str, str]] = []

    def resolve_provider_config(
        self, *, channel: str = "fast", provider: str | None = None, model: str | None = None
    ) -> object:
        class _Cfg:
            pass

        c = _Cfg()
        c.provider = provider or "openai"  # type: ignore[attr-defined]
        c.model = model or ("openai/gpt-oss-120b" if channel == "deep" else "openai/gpt-oss-20b")  # type: ignore[attr-defined]
        return c

    async def complete_with_metadata(
        self,
        messages: list[dict[str, str]],
        channel: str = "fast",
        agent_overrides: dict[str, object] | None = None,
        allow_fallback: bool = True,
        **kwargs: object,
    ) -> LLMCompletionResult:
        model = str((agent_overrides or {}).get("model") or f"{channel}-model")
        self.calls.append((channel, model))
        if self._fail_exc is not None:
            raise self._fail_exc
        if isinstance(self._responses, dict):
            content = self._responses.get(model, next(iter(self._responses.values())))
        else:
            content = self._responses
        return LLMCompletionResult(
            content=content,
            provider="openai",
            model=model,
            channel=channel,
            latency_ms=12.5,
            input_tokens=100,
            output_tokens=80,
            total_tokens=180,
            usage_available=True,
        )


def test_google_rss_midnight_timestamp_precision() -> None:
    q_summer, p_summer = classify_google_rss_timestamp(datetime(2025, 7, 10, 7, 0, 0, tzinfo=UTC))
    q_winter, p_winter = classify_google_rss_timestamp(datetime(2025, 1, 10, 8, 0, 0, tzinfo=UTC))
    q_exact, p_exact = classify_google_rss_timestamp(datetime(2025, 1, 10, 14, 32, 0, tzinfo=UTC))
    assert (q_summer, p_summer) == ("date_only_ambiguous", "date_only")
    assert (q_winter, p_winter) == ("date_only_ambiguous", "date_only")
    assert (q_exact, p_exact) == ("rss_pubdate_utc", "minute_exact")


def test_schema_v2_migration_preserves_rows_and_backfills_rss(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE nt_events (
            event_id TEXT PRIMARY KEY,
            content_hash TEXT UNIQUE NOT NULL,
            dedup_group_id TEXT NOT NULL,
            published_at TEXT NOT NULL,
            category TEXT NOT NULL,
            primary_market TEXT NOT NULL,
            primary_symbol TEXT,
            source_name TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    legacy_payload = {
        "event_id": "evt_legacy1",
        "content_hash": "hash1",
        "dedup_group_id": "grp1",
        "title": "RBI holds repo rate steady",
        "summary": "Publisher: Reuters",
        "source_name": "google_news_rss",
        "source_tier": "rss_news",
        "license_note": "rss",
        "published_at": "2025-01-10T08:00:00+00:00",
        "ingested_at": "2025-01-10T09:00:00+00:00",
        "timestamp_quality": "rss_pubdate_utc",
        "category": "central_bank",
        "primary_market": "india_equity",
        "primary_symbol": "^NSEI",
    }
    conn.execute(
        "INSERT INTO nt_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "evt_legacy1",
            "hash1",
            "grp1",
            "2025-01-10T08:00:00+00:00",
            "central_bank",
            "india_equity",
            "^NSEI",
            "google_news_rss",
            json.dumps(legacy_payload),
        ),
    )
    conn.commit()
    conn.close()

    store = NewsTradingStore(db)
    assert store.schema_version() == LATEST_SCHEMA_VERSION
    ev = store.load_event_by_id("evt_legacy1")
    assert ev is not None
    assert ev.published_at == datetime(2025, 1, 10, 8, 0, 0, tzinfo=UTC)
    assert ev.raw_published_at == "2025-01-10T08:00:00+00:00"
    assert ev.timestamp_precision == "date_only"
    assert ev.timestamp_quality == "date_only_ambiguous"


def test_expanded_entities_materiality_and_second_order() -> None:
    ents, syms, mkt = extract_entities_and_symbols(
        "Bajaj Finance and Kotak Bank report strong quarter"
    )
    assert mkt == MarketType.INDIA_EQUITY
    assert "BAJFINANCE.NS" in syms and "KOTAKBANK.NS" in syms
    assert "bajaj finance" in ents
    links = second_order_symbols_for(EventCategory.CENTRAL_BANK, "^NSEI", ["^NSEI"])
    assert "USDINR=X" in links and "GC=F" in links
    mat = estimate_event_materiality(
        category=EventCategory.CENTRAL_BANK,
        source_tier="central_bank_official",
        affected_symbols=links,
    )
    assert mat >= 0.75


def test_provider_failure_isolation_revisions_and_reliability(tmp_path: Path) -> None:
    class _BrokenAdapter:
        source_name = "broken_source"

        def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
            raise ConnectionError("network unreachable")

    store = NewsTradingStore(tmp_path / "news.sqlite3")
    pipe = IngestionPipeline(store, enqueue_min_materiality=0.50)
    good = FixtureNewsAdapter(
        [
            {
                "title": "Infosys quarterly EPS beat expectations",
                "summary": "Core IT margins expanded.",
                "source_name": "exchange_test",
                "source_tier": "exchange_earnings",
                "published_at": "2025-04-15T10:00:00Z",
                "symbol": "INFY.NS",
                "is_earnings_release": True,
                "numeric_surprise_pct": 8.5,
            },
            {
                "title": "Correction: Infosys quarterly EPS beat expectations",
                "summary": "Updated diluted EPS footnote.",
                "source_name": "exchange_test_2",
                "source_tier": "exchange_earnings",
                "published_at": "2025-04-15T11:00:00Z",
                "symbol": "INFY.NS",
                "is_earnings_release": True,
                "numeric_surprise_pct": 8.1,
            },
        ]
    )
    reports = NewsMonitor(pipe, [_BrokenAdapter(), good]).run_once()
    assert reports[0].status == "unavailable"
    assert reports[1].status == "ok"
    assert reports[1].items_inserted == 2
    assert len(store.load_event_revisions()) == 1
    assert len(store.load_due_queue_items()) == 2
    rel = {r.source_name: r for r in store.load_source_reliability()}
    assert rel["broken_source"].reliability_score == 0.0
    assert rel["offline_test_fixture"].reliability_score == 1.0


def test_backtester_exchange_aware_dst_ist_alignment() -> None:
    bars = _make_daily_bars("RELIANCE.NS", datetime(2025, 1, 1, tzinfo=UTC), n=35, base_px=100.0)
    # 2025-01-15 19:00 UTC is 2025-01-16 00:30 IST (next NSE date!)
    dt_ist_next = datetime(2025, 1, 15, 19, 0, tzinfo=UTC)
    phase, local_d, _ = classify_market_session(dt_ist_next, MarketType.INDIA_EQUITY)
    assert phase == "pre_market" and str(local_d) == "2025-01-16"
    idx = _first_tradable_bar_index(bars, dt_ist_next, MarketType.INDIA_EQUITY)
    assert idx is not None
    assert bars[idx].timestamp.date().isoformat() > "2025-01-16"

    # Skip date_only timestamps when configured
    ev_date_only = FixtureNewsAdapter(
        [
            {
                "title": "RELIANCE.NS results headline",
                "published_at": "2025-02-03T08:00:00Z",
                "symbol": "RELIANCE.NS",
                "is_earnings_release": True,
                "numeric_surprise_pct": 10.0,
                "timestamp_precision": "date_only",
            }
        ]
    ).fetch()[0][0]
    bt = NewsEventBacktester({"RELIANCE.NS": bars})
    res = bt.run(
        [ev_date_only],
        earnings_surprise_baseline,
        NewsBacktestConfig(label="skip_do", skip_date_only_timestamps=True),
    )
    assert res.stale_rejected == 1 and res.trades == 0


def test_outcome_aware_analogues_no_future_leakage() -> None:
    bars = _make_daily_bars(
        "AAPL", datetime(2024, 1, 2, tzinfo=UTC), n=120, base_px=150.0, step=0.4
    )
    spy = _make_daily_bars("SPY", datetime(2024, 1, 2, tzinfo=UTC), n=120, base_px=450.0, step=0.5)
    raw = FixtureNewsAdapter(
        [
            {
                "title": "AAPL Q1 EPS beat",
                "published_at": "2024-02-01T21:00:00Z",
                "symbol": "AAPL",
                "is_earnings_release": True,
                "numeric_surprise_pct": 6.0,
            },
            {
                "title": "AAPL Q2 EPS beat",
                "published_at": "2024-05-02T20:00:00Z",
                "symbol": "AAPL",
                "is_earnings_release": True,
                "numeric_surprise_pct": 7.0,
            },
            {
                "title": "AAPL Q3 FUTURE EPS beat",
                "published_at": "2024-08-01T20:00:00Z",
                "symbol": "AAPL",
                "is_earnings_release": True,
                "numeric_surprise_pct": 6.5,
            },
        ]
    ).fetch()[0]
    analyzer = EventReactionAnalyzer({"AAPL": bars, "SPY": spy})
    rxns = {e.event_id: r for e in raw if (r := analyzer.analyze_event(e)) is not None}
    evidence = retrieve_analogue_evidence(raw[1], raw, rxns)
    ids = {a.event_id for a in evidence.analogues}
    assert raw[0].event_id in ids
    assert raw[2].event_id not in ids  # strictly no future event leakage
    assert evidence.count_with_outcomes == 1
    assert "5d" in evidence.horizon_stats
    assert "15m" not in evidence.horizon_stats  # daily-only bars never invent intraday


def test_market_confirmation_and_intraday_vwap() -> None:
    state_fg, _ = classify_market_confirmation(
        gap_pct=3.0,
        intraday_change_pct=-2.5,
        pre_event_drift_5d_pct=1.0,
        relative_volume_20d=2.0,
        vwap_delta_pct=None,
        has_competing_events=False,
        has_intraday_bars=False,
        timestamp_precision="minute_exact",
    )
    assert state_fg == "failed_gap"

    bars = _make_daily_bars("MSFT", datetime(2025, 1, 1, tzinfo=UTC), n=30, base_px=400.0)
    ev = FixtureNewsAdapter(
        [
            {
                "title": "MSFT earnings release",
                "published_at": "2025-02-04T14:30:00Z",
                "symbol": "MSFT",
                "timestamp_precision": "minute_exact",
            }
        ]
    ).fetch()[0][0]
    ibars = [
        IntradayBarRecord(
            symbol="MSFT",
            timeframe="15m",
            ts_utc=datetime(2025, 2, 4, 14, 30, tzinfo=UTC) + timedelta(minutes=15 * i),
            open=410.0 + i,
            high=412.0 + i,
            low=409.5 + i,
            close=411.5 + i,
            volume=50_000.0,
        )
        for i in range(4)
    ]
    ctx = MarketContextBuilder({"MSFT": bars}, {"MSFT": ibars}).build_context(
        ev,
        as_of=datetime(2025, 2, 4, 15, 45, tzinfo=UTC),
        include_reaction_bar=True,
    )
    assert ctx.data_granularity == "intraday_15m"
    assert ctx.vwap is not None and ctx.vwap_delta_pct is not None


def test_llm_router_bridge_cooldown_and_no_keyword_fallback(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "news.sqlite3")
    ev = FixtureNewsAdapter(
        [
            {
                "title": "AAPL massive earnings beat surges record profit",
                "published_at": "2025-05-01T20:00:00Z",
                "symbol": "AAPL",
                "is_earnings_release": True,
                "numeric_surprise_pct": 12.0,
            }
        ]
    ).fetch()[0][0]
    store.insert_event_if_new(ev)
    store.enqueue_analysis(
        PendingAnalysisItem(
            queue_id="q_1",
            event_id=ev.event_id,
            status="pending_analysis",
            priority=0.9,
            enqueued_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
    )

    # 1. HTTP 429 rate-limit defers cleanly with ZERO keyword directional decision
    rl_router = _FakeRouter("", fail_exc=RuntimeError("HTTP 429 Too Many Requests reset 30s"))
    bridge_rl = NewsLLMBridge(rl_router, default_cooldown_seconds=60.0)
    eng_rl = AINewsIntelligenceEngine(store=store, llm_bridge=bridge_rl)
    stats = eng_rl.process_pending_queue(all_events=[ev])
    assert stats["deferred"] == 1
    q_item = store.load_queue_items()[0]
    assert q_item.status == "deferred_cooldown"
    assert q_item.next_retry_at is not None
    th_def = store.load_event_theses()[0]
    assert th_def.direction_decision == "abstain"
    assert th_def.entry_recommendation == "ABSTAIN"

    # 2. Legacy assess_event default NEVER falls back to keyword long/short
    eng_nollm = AINewsIntelligenceEngine(store=store)
    ass = eng_nollm.assess_event(ev, [ev])
    assert ass.direction_decision == "abstain"

    # 3. Successful routed completion produces validated EventTradeThesis
    ok_router = _FakeRouter(_valid_thesis_json())
    eng_ok = AINewsIntelligenceEngine(store=store, llm_bridge=NewsLLMBridge(ok_router))
    th_ok, status = eng_ok.analyze_event_to_thesis(ev, [ev])
    assert status == "completed"
    assert th_ok.entry_recommendation == "WAIT_FOR_CONFIRMATION"
    assert th_ok.expected_return_dist is not None
    assert th_ok.expected_return_dist.p10_pct == -1.5
    assert store.load_thesis_snapshot(th_ok.thesis_id) is not None


def test_committee_review_disagreement_and_thesis_paper_gate(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "news.sqlite3")
    bars = _make_daily_bars("NVDA", datetime(2024, 1, 2, tzinfo=UTC), n=320, base_px=80.0, step=0.1)
    spy = _make_daily_bars("SPY", datetime(2024, 1, 2, tzinfo=UTC), n=320, base_px=450.0, step=0.2)
    evs = FixtureNewsAdapter(
        [
            {
                "title": f"NVDA Q{i} EPS beat",
                "published_at": f"2024-{m:02d}-15T21:00:00Z",
                "symbol": "NVDA",
                "is_earnings_release": True,
                "numeric_surprise_pct": 8.0,
            }
            for i, m in [(1, 2), (2, 5), (3, 8)]
        ]
        + [
            {
                "title": "NVDA Q4 EPS beat",
                "published_at": "2025-02-26T21:00:00Z",
                "symbol": "NVDA",
                "is_earnings_release": True,
                "numeric_surprise_pct": 9.0,
            }
        ]
    ).fetch()[0]
    ev = evs[-1]
    analyzer = EventReactionAnalyzer({"NVDA": bars, "SPY": spy})
    rxns = {e.event_id: r for e in evs[:-1] if (r := analyzer.analyze_event(e)) is not None}
    ctx = MarketContextBuilder({"NVDA": bars, "SPY": spy}).build_context(
        ev, as_of=datetime(2025, 2, 26, 22, 0, tzinfo=UTC), all_events=evs
    )
    eng = AINewsIntelligenceEngine(
        store=store,
        llm_bridge=NewsLLMBridge(_FakeRouter(_valid_thesis_json(entry_recommendation="ENTER_NOW"))),
    )
    thesis, st = eng.analyze_event_to_thesis(ev, evs, rxns, market_ctx=ctx)
    assert st == "completed"
    # Attach confirmed, fresh point-in-time market context matching thesis decision_timestamp
    # so the independent paper-engine freshness & confirmation gates pass legitimately.
    confirmed_ctx = ctx.model_copy(
        update={
            "as_of": thesis.decision_timestamp,
            "confirmation_state": "strong_confirmed_move",
        }
    )
    thesis = thesis.model_copy(update={"market_context": confirmed_ctx})
    eval_now = thesis.decision_timestamp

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
    c_cfg = CommitteeConfig(agents=members, staged_review_enabled=True, min_valid_agents=2)

    # Disagreement blocks proposal!
    disagree_router = _FakeRouter(
        {
            "m1": _opinion_json("BUY", 0.8),
            "m2": _opinion_json("SELL", 0.8),
            "m3": _opinion_json("HOLD", 0.7),
            "m4": _opinion_json("HOLD", 0.7),
        }
    )
    rev_bad = NewsCommitteeReviewer(disagree_router, store=store, config=c_cfg).review_thesis(
        ev, thesis
    )
    assert rev_bad.recommendation in ("REJECT", "ABSTAIN")

    paper = NewsPaperTradingEngine(store, initial_capital=100_000.0)
    with pytest.raises(PermissionError):
        paper.propose_from_thesis_and_review(
            ev, thesis, rev_bad, qty=50, reference_price=100.0, now_utc=eval_now
        )

    # Unanimous BUY passes committee -> manual-approval queue + idempotency + kill switch
    agree_router = _FakeRouter(_opinion_json("BUY", 0.85))
    rev_ok = NewsCommitteeReviewer(agree_router, store=store, config=c_cfg).review_thesis(
        ev, thesis
    )
    assert rev_ok.recommendation == "APPROVE_FOR_MANUAL_REVIEW"

    # Paused by default -> rejects
    ord_paused = paper.propose_from_thesis_and_review(
        ev, thesis, rev_ok, qty=50, reference_price=100.0, now_utc=eval_now
    )
    assert ord_paused.status == NewsPaperOrderStatus.REJECTED

    paper.resume(confirm=True)
    ord1 = paper.propose_from_thesis_and_review(
        ev, thesis, rev_ok, qty=50, reference_price=100.0, now_utc=eval_now
    )
    ord2 = paper.propose_from_thesis_and_review(
        ev, thesis, rev_ok, qty=50, reference_price=100.0, now_utc=eval_now
    )
    assert ord1.status == NewsPaperOrderStatus.PENDING_APPROVAL
    assert ord1.stop_loss == 95.0 and ord1.take_profit == 108.0  # Uses thesis levels!
    assert ord1.order_id == ord2.order_id  # Idempotent!

    paper.approve_order(ord1.order_id, approved_by="tester")
    filled = paper.fill_approved_order(
        ord1.order_id, market_price=100.0, fill_time=datetime(2025, 2, 27, 15, 0, tzinfo=UTC)
    )
    assert filled.status == NewsPaperOrderStatus.FILLED
    rec = paper.reconcile_account()
    assert rec["ok"] is True

    # Kill switch blocks further proposals
    paper.activate_kill_switch("test safety")
    assert paper.state.kill_switch_active is True
    assert paper.state.paused is True


def test_forecast_evaluation_and_brier_calibration(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "news.sqlite3")
    bars = _make_daily_bars("AAPL", datetime(2024, 1, 2, tzinfo=UTC), n=60, base_px=100.0, step=1.0)
    spy = _make_daily_bars("SPY", datetime(2024, 1, 2, tzinfo=UTC), n=60, base_px=400.0, step=0.2)
    ev = FixtureNewsAdapter(
        [
            {
                "title": "AAPL EPS beat",
                "published_at": "2024-02-01T21:00:00Z",
                "symbol": "AAPL",
                "is_earnings_release": True,
                "numeric_surprise_pct": 8.0,
            }
        ]
    ).fetch()[0][0]
    store.insert_event_if_new(ev)
    rxn = EventReactionAnalyzer({"AAPL": bars, "SPY": spy}).analyze_event(ev)
    assert rxn is not None
    store.save_reaction(rxn)

    eng = AINewsIntelligenceEngine(
        store=store, llm_bridge=NewsLLMBridge(_FakeRouter(_valid_thesis_json()))
    )
    thesis, _ = eng.analyze_event_to_thesis(ev, [ev], {ev.event_id: rxn})
    fev = evaluate_thesis_against_outcome(ev, thesis, rxn)
    assert fev.outcome_bucket == "true_positive"
    assert fev.direction_correct is True
    assert fev.brier_score == round((0.72 - 1.0) ** 2, 4)

    summary = reconcile_store_forecasts(store)
    assert summary["completed"] == 1
    assert summary["direction_accuracy_pct"] == 100.0
    assert summary["mean_brier_score"] == fev.brier_score
    assert summarize_forecast_evaluations([fev])["buckets"]["true_positive"] == 1


def test_load_demo_yaml_llm_runtime_models() -> None:
    cfg_path = Path("config/demo.yaml")
    if not cfg_path.exists():
        pytest.skip("config/demo.yaml not found")
    cfg, router, comm_cfg = load_news_llm_runtime(cfg_path)
    assert cfg is not None and router is not None
    assert cfg.llm.fast.model.startswith("openai/")
    assert len(comm_cfg.agents) == 4
