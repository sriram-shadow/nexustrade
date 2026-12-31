"""Backtester anti-leakage, latency, stale-news, cost sensitivity, and walk-forward tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.backtester import (
    NewsEventBacktester,
    always_abstain_baseline,
    earnings_surprise_baseline,
)
from nexustrade.news_trading.models import (
    EventCategory,
    MarketType,
    NewsBacktestConfig,
    NewsEventRecord,
)

pytestmark = pytest.mark.unit


def _series(sym: str, days: int = 80, boost_after: int | None = None) -> list[OHLCV]:
    base = datetime(2025, 1, 1, 21, 0, tzinfo=UTC)
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(days):
        mult = 1.015 if (boost_after is not None and i > boost_after) else 1.001
        o = px
        c = px * mult
        px = c
        bars.append(
            OHLCV(
                symbol=sym,
                timestamp=base + timedelta(days=i),
                open=o,
                high=max(o, c) * 1.005,
                low=min(o, c) * 0.995,
                close=c,
                volume=5000.0,
                timeframe="1d",
                source="synthetic",
            )
        )
    return bars


def _event(eid: str, sym: str, dt: datetime, surp: float) -> NewsEventRecord:
    return NewsEventRecord(
        event_id=eid,
        content_hash=f"ch_{eid}",
        dedup_group_id=f"dg_{eid}",
        title=f"{sym} earnings {surp:+.1f}%",
        source_name="test",
        source_tier="fixture",
        license_note="test",
        published_at=dt,
        ingested_at=dt,
        timestamp_quality="exact_exchange_release",
        category=EventCategory.EARNINGS,
        primary_market=MarketType.US_EQUITY,
        primary_symbol=sym,
        affected_symbols=[sym],
        numeric_surprise_pct=surp,
    )


def test_anti_leakage_entry_delay_and_future_mutation_invariance() -> None:
    bars_a = _series("AAPL", 80)
    ev1 = _event("e1", "AAPL", bars_a[30].timestamp, 10.0)
    ev2 = _event("e2", "AAPL", bars_a[60].timestamp, -10.0)
    cfg = NewsBacktestConfig(label="leak_check", ai_latency_seconds=60.0, entry_delay_seconds=120.0)

    seen_counts: list[int] = []

    def spy_decision(
        ev: NewsEventRecord, prior_bars: list[OHLCV], prior_events: list[NewsEventRecord]
    ):
        seen_counts.append(len(prior_events))
        # Decision MUST only see bars <= published_at date!
        assert all(b.timestamp.date() <= ev.published_at.date() for b in prior_bars)
        return earnings_surprise_baseline(ev, prior_bars, prior_events)

    res1 = NewsEventBacktester({"AAPL": bars_a}).run([ev1, ev2], spy_decision, cfg)
    assert seen_counts == [0, 1]
    assert len(res1.trades_detail) == 2
    # Entry MUST occur strictly after event publication date (never at signal close!).
    assert res1.trades_detail[0].entry_date > str(ev1.published_at.date())

    # Mutating future bars AFTER ev1's exit must not alter ev1's trade decision/fill/pnl!
    bars_b = _series("AAPL", 80, boost_after=55)
    res2 = NewsEventBacktester({"AAPL": bars_b}).run([ev1, ev2], earnings_surprise_baseline, cfg)
    assert res1.trades_detail[0].entry_fill_price == res2.trades_detail[0].entry_fill_price
    assert res1.trades_detail[0].net_pnl == res2.trades_detail[0].net_pnl


def test_stale_news_abstention_cost_sensitivity_and_overlapping_events() -> None:
    bars = _series("AAPL", 80)
    bars_m = _series("MSFT", 80)
    ev_old = _event("old", "AAPL", bars[25].timestamp, 8.0)
    ev_m = _event("msft", "MSFT", bars_m[25].timestamp, 8.0)
    cfg_stale = NewsBacktestConfig(label="stale", max_event_age_hours=24.0)
    res_stale = NewsEventBacktester({"AAPL": bars, "MSFT": bars_m}).run(
        [ev_old, ev_m],
        earnings_surprise_baseline,
        cfg_stale,
        evaluation_now=bars[35].timestamp,
    )
    assert res_stale.stale_rejected == 2
    assert res_stale.trades == 0

    cfg_abst = NewsBacktestConfig(label="abst")
    res_abst = NewsEventBacktester({"AAPL": bars}).run([ev_old], always_abstain_baseline, cfg_abst)
    assert res_abst.trades == 0 and res_abst.abstained == 1
    assert res_abst.profit_factor is None

    # Higher cost multiplier strictly increases total costs and lowers net P&L.
    r1 = NewsEventBacktester({"AAPL": bars}).run(
        [ev_old], earnings_surprise_baseline, NewsBacktestConfig(label="c1", cost_multiplier=1.0)
    )
    r4 = NewsEventBacktester({"AAPL": bars}).run(
        [ev_old], earnings_surprise_baseline, NewsBacktestConfig(label="c4", cost_multiplier=4.0)
    )
    assert r4.total_costs > r1.total_costs
    assert r4.net_pnl < r1.net_pnl

    # Walk-forward returns ordered OOS folds.
    folds = NewsEventBacktester({"AAPL": bars}).run_walk_forward(
        [ev_old],
        earnings_surprise_baseline,
        NewsBacktestConfig(label="wf"),
        [
            (bars[0].timestamp, bars[20].timestamp, bars[20].timestamp, bars[40].timestamp),
            (bars[0].timestamp, bars[40].timestamp, bars[40].timestamp, bars[75].timestamp),
        ],
    )
    assert len(folds) == 2
    assert folds[0].test_events == 1
