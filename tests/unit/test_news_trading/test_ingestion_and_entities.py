"""Tests for entity mapping, event classification, deduplication, and adapters."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from nexustrade.news_trading.entities import (
    classify_event_category,
    extract_entities_and_symbols,
    title_similarity,
)
from nexustrade.news_trading.ingestion import (
    FixtureNewsAdapter,
    GDELTAdapter,
    IngestionPipeline,
)
from nexustrade.news_trading.models import EventCategory, MarketType
from nexustrade.news_trading.store import NewsTradingStore

pytestmark = pytest.mark.unit


def test_entity_mapping_prioritizes_nse_then_us_gold_fx() -> None:
    ents, syms, mkt = extract_entities_and_symbols("Reliance Industries reports strong Q3 profit")
    assert "RELIANCE.NS" in syms
    assert mkt == MarketType.INDIA_EQUITY
    assert ents

    _, rbi_syms, rbi_mkt = extract_entities_and_symbols(
        "RBI keeps repo rate unchanged ahead of MPC"
    )
    assert "^NSEI" in rbi_syms and "HDFCBANK.NS" in rbi_syms
    assert rbi_mkt == MarketType.INDIA_EQUITY

    _, us_syms, us_mkt = extract_entities_and_symbols("Apple iPhone demand lifts AAPL guidance")
    assert "AAPL" in us_syms and us_mkt == MarketType.US_EQUITY

    _, gold_syms, gold_mkt = extract_entities_and_symbols("Gold XAUUSD surges on weak dollar")
    assert "GC=F" in gold_syms and gold_mkt == MarketType.PRECIOUS_METALS

    _, fx_syms, fx_mkt = extract_entities_and_symbols("ECB commentary moves EURUSD higher")
    assert "EURUSD=X" in fx_syms and fx_mkt == MarketType.FOREX


def test_classification_and_near_duplicate_dedup(tmp_path: Path) -> None:
    assert classify_event_category("RBI cuts repo rate by 25 bps") == EventCategory.CENTRAL_BANK
    assert classify_event_category("TCS quarterly results beat estimates") == EventCategory.EARNINGS
    assert (
        title_similarity(
            "Reliance Industries Q3 net profit jumps 12% - Reuters",
            "Reliance Industries Q3 net profit jumps 12% - ET",
        )
        > 0.72
    )

    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    store = NewsTradingStore(tmp_path / "news.sqlite3")
    pipe = IngestionPipeline(store, near_dup_threshold=0.72)
    fixture = FixtureNewsAdapter(
        [
            {
                "title": "Reliance Industries Q3 net profit jumps 12% - Reuters",
                "published_at": t0,
                "symbol": "RELIANCE.NS",
            },
            # Exact duplicate (same source & title & day)
            {
                "title": "Reliance Industries Q3 net profit jumps 12% - Reuters",
                "published_at": t0,
                "symbol": "RELIANCE.NS",
            },
            # Near-duplicate syndicate reprint within 48h
            {
                "title": "Reliance Industries Q3 net profit jumps 12% - Economic Times",
                "published_at": t0 + timedelta(hours=3),
                "source_name": "et",
                "symbol": "RELIANCE.NS",
            },
            # Missing timestamp -> counted & skipped cleanly
            {"title": "No timestamp story", "published_at": None},
        ]
    )
    health = pipe.run_adapter(fixture)
    assert health.items_fetched == 3
    assert health.missing_timestamps == 1
    assert health.items_inserted == 1
    assert health.duplicates_skipped == 2
    assert len(store.load_events(include_duplicates=False)) == 1


def test_gdelt_timeout_degrades_gracefully(tmp_path: Path) -> None:
    import httpx

    store = NewsTradingStore(tmp_path / "gdelt.sqlite3")
    pipe = IngestionPipeline(store)
    with patch(
        "nexustrade.news_trading.ingestion.httpx.get", side_effect=httpx.ConnectTimeout("timeout")
    ):
        h = pipe.run_adapter(GDELTAdapter(timeout=1.0))
    assert h.status == "unavailable"
    assert h.items_fetched == 0
    assert "ConnectTimeout" in (h.error or "")
