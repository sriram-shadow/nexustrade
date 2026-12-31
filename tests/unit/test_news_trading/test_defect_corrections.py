"""Regression tests covering every independent-review defect correction."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from nexustrade.committee.models import (
    AgentMemberConfig,
    CommitteeConfig,
    CommitteeRole,
)
from nexustrade.core.models import OHLCV
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.news_trading.analyzer import classify_market_session
from nexustrade.news_trading.committee_adapter import NewsCommitteeReviewer
from nexustrade.news_trading.ingestion import (
    BSEAnnouncementsAdapter,
    FixtureNewsAdapter,
    NSEAnnouncementsAdapter,
    SECEdgarAdapter,
    _parse_exchange_local_to_utc,
    classify_google_rss_timestamp,
)
from nexustrade.news_trading.llm_bridge import NewsLLMBridge
from nexustrade.news_trading.market_context import MarketContextBuilder
from nexustrade.news_trading.models import (
    CommitteeReviewRecord,
    DataHealthReport,
    EventCategory,
    EventTradeThesis,
    MarketContextSnapshot,
    MarketType,
    NewsEventRecord,
    PendingAnalysisItem,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.pipeline import NewsIntelligenceOrchestrator
from nexustrade.news_trading.store import LATEST_SCHEMA_VERSION, NewsTradingStore

pytestmark = pytest.mark.unit


def _make_daily_bars(symbol: str, start: datetime, n: int = 45, px: float = 100.0) -> list[OHLCV]:
    bars: list[OHLCV] = []
    cur = start
    while len(bars) < n:
        if cur.weekday() < 5:
            bars.append(
                OHLCV(
                    symbol=symbol,
                    timestamp=cur,
                    open=px,
                    high=px * 1.04,
                    low=px * 0.98,
                    close=px + 2.0,
                    volume=500_000.0,
                    timeframe="1d",
                    source="test",
                )
            )
            px += 0.5
        cur += timedelta(days=1)
    return bars


def test_exchange_local_ist_and_aware_timestamps() -> None:
    ist = ZoneInfo("Asia/Kolkata")
    # Naive 15:45 IST -> 10:15 UTC (after NSE close 15:30 IST!)
    utc_dt = _parse_exchange_local_to_utc(datetime(2025, 5, 1, 15, 45, 0), ist)
    assert utc_dt == datetime(2025, 5, 1, 10, 15, 0, tzinfo=UTC)
    phase, local_d, after_close = classify_market_session(utc_dt, MarketType.INDIA_EQUITY)
    assert phase == "after_market" and after_close is True and str(local_d) == "2025-05-01"

    # Already-aware UTC timestamp must NOT be re-interpreted as IST!
    aware_utc = datetime(2025, 5, 1, 14, 0, 0, tzinfo=UTC)
    assert _parse_exchange_local_to_utc(aware_utc, ist) == aware_utc


def test_nse_bse_and_sec_adapters_timezone_conversion() -> None:
    # 1. NSE: naive IST "01-May-2025 15:45:00" -> 10:15:00 UTC
    mock_nse_client = MagicMock()
    mock_nse_resp = MagicMock()
    mock_nse_resp.json.return_value = [
        {
            "symbol": "TCS",
            "desc": "Board Meeting Outcome",
            "attchmntText": "Dividend declared.",
            "an_dt": "01-May-2025 15:45:00",
            "attchmntFile": "https://example.com/tcs.pdf",
        }
    ]
    mock_nse_resp.raise_for_status.return_value = None
    mock_nse_client.__enter__.return_value = mock_nse_client
    mock_nse_client.get.side_effect = [MagicMock(), mock_nse_resp]
    with patch("nexustrade.news_trading.ingestion.httpx.Client", return_value=mock_nse_client):
        evs, _ = NSEAnnouncementsAdapter().fetch()
    assert len(evs) == 1
    assert evs[0].published_at == datetime(2025, 5, 1, 10, 15, 0, tzinfo=UTC)
    assert evs[0].raw_published_at == "01-May-2025 15:45:00"

    # 2. BSE: naive IST "2025-05-01T14:00:00" -> 08:30:00 UTC; aware kept exact
    mock_bse_resp = MagicMock()
    mock_bse_resp.json.return_value = {
        "Table": [
            {
                "HEADLINE": "Infosys filing naive IST",
                "CATEGORYNAME": "Results",
                "NEWS_DT": "2025-05-01T14:00:00",
            },
            {
                "HEADLINE": "Infosys filing aware UTC",
                "CATEGORYNAME": "Results",
                "NEWS_DT": "2025-05-01T14:00:00Z",
            },
        ]
    }
    mock_bse_resp.raise_for_status.return_value = None
    with patch("nexustrade.news_trading.ingestion.httpx.get", return_value=mock_bse_resp):
        bse_evs, _ = BSEAnnouncementsAdapter().fetch()
    assert bse_evs[0].published_at == datetime(2025, 5, 1, 8, 30, 0, tzinfo=UTC)
    assert bse_evs[1].published_at == datetime(2025, 5, 1, 14, 0, 0, tzinfo=UTC)

    # 3. SEC EDGAR: naive summer timestamp interpreted in America/New_York (EDT=UTC-4)
    mock_sec_client = MagicMock()
    mock_sec_resp = MagicMock()
    mock_sec_resp.json.return_value = {
        "filings": {
            "recent": {
                "form": ["8-K"],
                "filingDate": ["2025-07-15"],
                "acceptanceDateTime": ["2025-07-15T16:30:00"],
                "accessionNumber": ["0000320193-25-000001"],
                "primaryDocDescription": ["8-K"],
                "items": [["2.02"]],
            }
        }
    }
    mock_sec_resp.raise_for_status.return_value = None
    mock_sec_client.__enter__.return_value = mock_sec_client
    mock_sec_client.get.return_value = mock_sec_resp
    with patch("nexustrade.news_trading.ingestion.httpx.Client", return_value=mock_sec_client):
        sec_evs, _ = SECEdgarAdapter(symbol_ciks={"AAPL": "0000320193"}).fetch()
    assert len(sec_evs) == 1
    assert sec_evs[0].published_at == datetime(2025, 7, 15, 20, 30, 0, tzinfo=UTC)


def test_google_rss_dst_aware_classification_and_v3_migration(tmp_path: Path) -> None:
    # PDT midnight (July 07:00 UTC) & PST midnight (Jan 08:00 UTC) -> date_only
    assert classify_google_rss_timestamp(datetime(2025, 7, 10, 7, 0, 0, tzinfo=UTC)) == (
        "date_only_ambiguous",
        "date_only",
    )
    assert classify_google_rss_timestamp(datetime(2025, 1, 10, 8, 0, 0, tzinfo=UTC)) == (
        "date_only_ambiguous",
        "date_only",
    )
    # Winter 07:00 UTC (23:00 PST prev day) & summer 08:00 UTC (01:00 PDT) -> NOT date_only!
    assert classify_google_rss_timestamp(datetime(2025, 1, 10, 7, 0, 0, tzinfo=UTC)) == (
        "rss_pubdate_utc",
        "minute_exact",
    )
    assert classify_google_rss_timestamp(datetime(2025, 7, 10, 8, 0, 0, tzinfo=UTC)) == (
        "rss_pubdate_utc",
        "minute_exact",
    )

    # Verify v3 migration repairs a mistakenly flagged winter 07:00 UTC row while preserving raw
    db = tmp_path / "rss_v3.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE nt_schema_migrations "
        "(version INTEGER PRIMARY KEY, applied_at TEXT, description TEXT)"
    )
    conn.execute(
        "CREATE TABLE nt_events ("
        "event_id TEXT PRIMARY KEY, content_hash TEXT UNIQUE, dedup_group_id TEXT, "
        "published_at TEXT, category TEXT, primary_market TEXT, primary_symbol TEXT, "
        "source_name TEXT, payload_json TEXT)"
    )
    bad_row = {
        "event_id": "evt_w07",
        "content_hash": "ch_w07",
        "dedup_group_id": "dg_w07",
        "title": "Winter 07:00 UTC real release",
        "source_name": "google_news_rss",
        "source_tier": "rss_news",
        "license_note": "rss",
        "published_at": "2025-01-10T07:00:00+00:00",
        "raw_published_at": "Fri, 10 Jan 2025 07:00:00 GMT",
        "ingested_at": "2025-01-10T09:00:00+00:00",
        "timestamp_quality": "date_only_ambiguous",
        "timestamp_precision": "date_only",
        "category": "central_bank",
        "primary_market": "india_equity",
    }
    conn.execute("INSERT INTO nt_schema_migrations VALUES (2, '2026-01-01T00:00:00Z', 'v2')")
    conn.execute(
        "INSERT INTO nt_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "evt_w07",
            "ch_w07",
            "dg_w07",
            "2025-01-10T07:00:00+00:00",
            "central_bank",
            "india_equity",
            None,
            "google_news_rss",
            json.dumps(bad_row),
        ),
    )
    conn.commit()
    conn.close()

    store = NewsTradingStore(db)
    assert store.schema_version() == LATEST_SCHEMA_VERSION
    ev = store.load_event_by_id("evt_w07")
    assert ev is not None
    assert ev.timestamp_precision == "minute_exact"
    assert ev.timestamp_quality == "rss_pubdate_utc"
    assert ev.raw_published_at == "Fri, 10 Jan 2025 07:00:00 GMT"


def test_queue_crash_recovery_and_concurrent_atomic_claim(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "queue.sqlite3")
    old_ts = datetime.now(UTC) - timedelta(minutes=20)
    # 1. Stale in_progress with no thesis -> recovered to deferred_cooldown
    store.enqueue_analysis(
        PendingAnalysisItem(
            queue_id="q_requeue",
            event_id="evt_1",
            status="in_progress",
            attempts=1,
            max_attempts=3,
            worker_id="dead_worker",
            claimed_at=old_ts,
            enqueued_at=old_ts,
            updated_at=old_ts,
        )
    )
    # 2. Stale in_progress with completed thesis -> marked completed (no duplicate work!)
    store.enqueue_analysis(
        PendingAnalysisItem(
            queue_id="q_done",
            event_id="evt_2",
            status="in_progress",
            attempts=1,
            max_attempts=3,
            worker_id="dead_worker",
            claimed_at=old_ts,
            enqueued_at=old_ts,
            updated_at=old_ts,
        )
    )
    store.save_event_thesis(
        EventTradeThesis(
            thesis_id="th_done",
            event_id="evt_2",
            category=EventCategory.EARNINGS,
            causal_explanation="Already completed before crash.",
            decision_timestamp=old_ts,
            evidence_snapshot_hash="abc",
            tier_used="deep_llm",
        )
    )
    # 3. Stale in_progress at max_attempts -> failed
    store.enqueue_analysis(
        PendingAnalysisItem(
            queue_id="q_fail",
            event_id="evt_3",
            status="in_progress",
            attempts=3,
            max_attempts=3,
            worker_id="dead_worker",
            claimed_at=old_ts,
            enqueued_at=old_ts,
            updated_at=old_ts,
        )
    )
    rec = store.recover_stale_in_progress(stale_after_seconds=300.0)
    assert rec == {"recovered_to_deferred": 1, "marked_completed": 1, "marked_failed": 1}
    by_q = {q.queue_id: q for q in store.load_queue_items()}
    assert by_q["q_requeue"].status == "deferred_cooldown" and by_q["q_requeue"].attempts == 1
    assert by_q["q_done"].status == "completed"
    assert by_q["q_fail"].status == "failed"

    # 4. Concurrent workers claiming the single remaining deferred item: EXACTLY ONE wins!
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(store.claim_next_due_item, "worker_A")
        f2 = pool.submit(store.claim_next_due_item, "worker_B")
        results = [f1.result(), f2.result()]
    claimed = [r for r in results if r is not None]
    assert len(claimed) == 1
    assert claimed[0].attempts == 2


def test_market_context_honours_as_of_without_eod_leakage() -> None:
    bars = _make_daily_bars("AAPL", datetime(2025, 1, 2, tzinfo=UTC), n=35, px=150.0)
    target_bar = bars[25]
    ev = FixtureNewsAdapter(
        [
            {
                "title": "AAPL morning release",
                "published_at": target_bar.timestamp.replace(hour=13, minute=0),
                "symbol": "AAPL",
                "timestamp_precision": "minute_exact",
            }
        ]
    ).fetch()[0][0]
    # Mid-session cutoff (15:00 UTC = 10:00 EST) -> must NOT expose target_bar EOD close!
    ctx_mid = MarketContextBuilder({"AAPL": bars}).build_context(
        ev,
        as_of=target_bar.timestamp.replace(hour=15, minute=0),
        include_reaction_bar=True,
    )
    assert ctx_mid.price == target_bar.open
    assert ctx_mid.intraday_change_pct is None
    assert "incomplete_daily_bar_eod_withheld" in ctx_mid.missing_fields


def test_paper_engine_blocks_invalidated_and_low_quorum_reviews(tmp_path: Path) -> None:
    store = NewsTradingStore(tmp_path / "gate.sqlite3")
    paper = NewsPaperTradingEngine(store)
    paper.resume(confirm=True)
    ev = FixtureNewsAdapter(
        [{"title": "AAPL beat", "published_at": "2025-05-01T20:00:00Z", "symbol": "AAPL"}]
    ).fetch()[0][0]
    now = datetime.now(UTC)
    th = EventTradeThesis(
        thesis_id="th1",
        event_id=ev.event_id,
        symbol="AAPL",
        category=EventCategory.EARNINGS,
        causal_explanation="Test",
        directional_assessment="bullish",
        direction_decision="long",
        confidence=0.8,
        uncertainty=0.2,
        entry_recommendation="ENTER_NOW",
        invalidation_conditions=["below 95"],
        stop_loss_price=95.0,
        take_profit_price=110.0,
        supporting_evidence=["ok"],
        market_context=MarketContextSnapshot(
            as_of=now,
            symbol="AAPL",
            market=MarketType.US_EQUITY,
            benchmark_symbol="SPY",
            data_granularity="intraday_15m",
            price=100.0,
            pre_event_close=98.0,
            confirmation_state="strong_confirmed_move",
        ),
        decision_timestamp=now,
        evidence_snapshot_hash="h1",
        valid_for_evaluation=True,
    )
    low_q = CommitteeReviewRecord(
        review_id="r1",
        event_id=ev.event_id,
        thesis_id=th.thesis_id,
        evidence_snapshot_hash="h1",
        symbol="AAPL",
        verdict="BUY",
        recommendation="APPROVE_FOR_MANUAL_REVIEW",
        confidence=0.8,
        consensus_ratio=1.0,
        valid_agents=1,
        reviewed_at=now,
    )
    with pytest.raises(PermissionError, match="quorum insufficient"):
        paper.propose_from_thesis_and_review(ev, th, low_q, qty=1, reference_price=100.0)


def test_full_end_to_end_orchestrator_cycle(tmp_path: Path) -> None:
    class _StubRouter:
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
            self,
            messages: list[dict[str, str]],
            channel: str = "fast",
            agent_overrides: dict[str, object] | None = None,
            **kwargs: object,
        ) -> LLMCompletionResult:
            prompt = messages[-1]["content"]
            if (
                "verdict" in prompt.lower()
                or "MARKET_ANALYST" in prompt
                or "INDEPENDENT_CRITIC" in prompt
                or "supporting_evidence" in prompt
                and "reasoning" in prompt
            ):
                body = json.dumps(
                    {
                        "verdict": "BUY",
                        "confidence": 0.85,
                        "supporting_evidence": ["Prior analogues positive"],
                        "counter_evidence": ["Short window"],
                        "risks": ["Gap risk"],
                        "invalidation_conditions": ["Break below 95"],
                        "missing_information": ["Orderbook"],
                        "reasoning": "Independent committee approval for manual review.",
                    }
                )
            else:
                body = json.dumps(
                    {
                        "event_facts": ["EPS beat"],
                        "causal_explanation": "Core demand beat.",
                        "directional_assessment": "bullish",
                        "direction_decision": "long",
                        "confidence": 0.78,
                        "uncertainty": 0.22,
                        "expected_return_p10_pct": -1.0,
                        "expected_return_p50_pct": 2.5,
                        "expected_return_p90_pct": 6.0,
                        "expected_duration_days": 5,
                        "entry_recommendation": "ENTER_NOW",
                        "invalidation_conditions": ["Below 95"],
                        "stop_loss_price": 95.0,
                        "take_profit_price": 110.0,
                        "supporting_evidence": ["Analogue median +2.5%"],
                    }
                )
            return LLMCompletionResult(
                content=body,
                provider="openai",
                model="openai/gpt-oss-120b",
                channel=channel,
                latency_ms=5.0,
            )

    class _FailAdapter:
        source_name = "failing_feed"

        def fetch(self) -> tuple[list[NewsEventRecord], DataHealthReport]:
            raise TimeoutError("down")

    store = NewsTradingStore(tmp_path / "e2e.sqlite3")
    bars = _make_daily_bars("AAPL", datetime(2024, 1, 2, tzinfo=UTC), n=340, px=100.0)
    spy = _make_daily_bars("SPY", datetime(2024, 1, 2, tzinfo=UTC), n=340, px=450.0)
    fix = FixtureNewsAdapter(
        [
            {
                "title": f"AAPL Q{i} EPS beat",
                "published_at": f"2024-{m:02d}-15T21:00:00Z",
                "symbol": "AAPL",
                "is_earnings_release": True,
                "numeric_surprise_pct": 8.0,
                "source_tier": "exchange_earnings",
            }
            for i, m in [(1, 2), (2, 5), (3, 8), (4, 11)]
        ]
    )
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
    router = _StubRouter()
    reviewer = NewsCommitteeReviewer(
        router,
        store=store,
        config=CommitteeConfig(agents=members, staged_review_enabled=True, min_valid_agents=2),
    )
    orch = NewsIntelligenceOrchestrator(
        store,
        adapters=[_FailAdapter(), fix],
        bars_by_symbol={"AAPL": bars, "SPY": spy},
        llm_bridge=NewsLLMBridge(router),  # type: ignore[arg-type]
        committee_reviewer=reviewer,
    )
    summary = orch.run_cycle(
        max_queue_items=4,
        allow_paper_proposals=True,
        now_utc=datetime(2025, 3, 1, tzinfo=UTC),
    )
    assert summary["sources"][0]["status"] == "unavailable"
    assert summary["sources"][1]["status"] == "ok"
    assert summary["reactions_updated"] == 4
    assert summary["queue"]["completed"] == 4
    # Two synthetic events had non-blocking confirmation state and were reviewed;
    # the remaining two were safely skipped by the confirmation gate.
    assert summary["committee"]["reviewed"] == 2
    # Account stays paused by default -> proposals blocked safely!
    assert summary["proposals_created"] == 0
    assert summary["forecast_eval"]["completed"] == 4
    assert summary["paper_reconcile"]["ok"] is True
