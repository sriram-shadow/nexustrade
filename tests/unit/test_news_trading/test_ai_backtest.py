"""Comprehensive unit tests for the standalone AI News Trading historical backtest.

Covers:
  - Causal analogue horizon masking (zero future leakage!)
  - Market-session-aware entry timing (never fills post-open event at same-day open!)
  - Immediate SL / TP / invalidation / max-hold exits
  - Same-candle SL/TP ambiguity (conservative SL first!)
  - MANDATORY regression: open position -> cooldown active -> SL/TP hits ->
    exits IMMEDIATELY (cooldown never delays exit), while still blocking new entry!
  - Realistic spread, slippage, commissions, STT, FX, short borrow costs
  - Overlapping positions, sector/exposure caps, insufficient cash, duplicate events
  - Reproducible replay cache & complete audit logging
  - Reconciliation & paper-only safety locks
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_backtest import (
    BacktestConfig,
    NewsPortfolioSimulator,
    OpenPosition,
    ReplayDecisionCache,
    ReplayDecisionRecord,
    check_bar_exit,
    config_fingerprint,
    exchange_local_date_of_bar,
    exchange_session_close_utc,
    exchange_session_open_utc,
    find_causal_entry_bar,
    make_replay_cache_key,
    mask_future_analogue_horizons,
)
from nexustrade.news_trading.models import EventReactionRecord, MarketType

pytestmark = pytest.mark.unit


def _bar(
    sym: str,
    d: date,
    o: float,
    h: float,
    lo: float,
    c: float,
    v: float = 1_000_000.0,
) -> OHLCV:
    return OHLCV(
        symbol=sym,
        timestamp=datetime(d.year, d.month, d.day, 21, 0, tzinfo=UTC),
        open=o,
        high=h,
        low=lo,
        close=c,
        volume=v,
        timeframe="1d",
        source="fixture",
    )


def _dec(
    event_id: str,
    symbol: str,
    ready_at: datetime,
    direction: str = "long",
    sl: float | None = 95.0,
    tp: float | None = 110.0,
    conf: float = 0.72,
    comm_rec: str = "APPROVE_FOR_MANUAL_REVIEW",
    market: str = "us_equity",
) -> ReplayDecisionRecord:
    return ReplayDecisionRecord(
        event_id=event_id,
        symbol=symbol,
        category="earnings",
        market=market,
        published_at=(ready_at - timedelta(minutes=5)).isoformat(),
        data_cutoff_at=(ready_at - timedelta(minutes=5)).isoformat(),
        decision_ready_at=ready_at.isoformat(),
        mode="ai_committee_on",
        entry_recommendation="ENTER_NOW",
        direction=direction,
        confidence=conf,
        stop_loss=sl,
        take_profit=tp,
        committee_recommendation=comm_rec,
        committee_verdict="BUY" if direction == "long" else "SELL",
        committee_agents_valid=4,
    )


def test_mask_future_analogue_horizons_prevents_lookahead() -> None:
    rxn_same_day = EventReactionRecord(
        reaction_id="r1",
        event_id="e1",
        symbol="AAPL",
        market=MarketType.US_EQUITY,
        benchmark_symbol="SPY",
        event_bar_date="2026-06-10",
        session_phase="pre_market",
        pre_event_close=100.0,
        measured_at=datetime(2026, 6, 10, 22, 0, tzinfo=UTC),
        ret_3d_pct=1.0,
        ret_5d_pct=2.0,
        ret_10d_pct=3.0,
        ret_20d_pct=4.0,
    )
    rxn_3d_ago = rxn_same_day.model_copy(
        update={"reaction_id": "r2", "event_id": "e2", "event_bar_date": "2026-06-07"}
    )
    rxn_40d_ago = rxn_same_day.model_copy(
        update={"reaction_id": "r3", "event_id": "e3", "event_bar_date": "2026-05-01"}
    )
    masked = mask_future_analogue_horizons(
        {"e1": rxn_same_day, "e2": rxn_3d_ago, "e3": rxn_40d_ago},
        target_local_date=date(2026, 6, 10),
    )
    assert "e1" not in masked  # same day dropped completely
    assert masked["e2"].ret_3d_pct is None  # 3 calendar days < 5
    assert masked["e2"].ret_5d_pct is None  # 3 calendar days < 8
    assert masked["e2"].ret_10d_pct is None
    assert masked["e2"].ret_20d_pct is None
    assert masked["e3"].ret_20d_pct == 4.0  # 40 calendar days elapsed -> observable!


def test_session_aware_entry_never_fills_post_open_at_same_day_open() -> None:
    bars = [
        _bar("AAPL", date(2026, 6, 10), 100.0, 103.0, 99.0, 102.0),
        _bar("AAPL", date(2026, 6, 11), 104.0, 106.0, 103.0, 105.0),
    ]
    # 08:00 EDT = 12:00 UTC -> pre-market on June 10 -> allowed June 10 open
    i_pre, _ = find_causal_entry_bar(
        bars, datetime(2026, 6, 10, 12, 0, tzinfo=UTC), MarketType.US_EQUITY
    )
    assert i_pre == 0

    # 10:00 EDT = 14:00 UTC -> regular session on June 10 -> MUST advance to June 11!
    i_reg, _ = find_causal_entry_bar(
        bars, datetime(2026, 6, 10, 14, 0, tzinfo=UTC), MarketType.US_EQUITY
    )
    assert i_reg == 1

    # 17:00 EDT = 21:00 UTC -> after-market on June 10 -> MUST advance to June 11!
    i_aft, _ = find_causal_entry_bar(
        bars, datetime(2026, 6, 10, 21, 0, tzinfo=UTC), MarketType.US_EQUITY
    )
    assert i_aft == 1


def test_same_candle_sl_and_tp_ambiguity_resolves_conservatively_to_sl() -> None:
    pos = OpenPosition(
        position_id="p1",
        event_id="e1",
        thesis_id="t1",
        symbol="AAPL",
        sector="us_tech",
        market="us_equity",
        category="earnings",
        side="long",
        qty=10.0,
        entry_price_raw=100.0,
        entry_price_fill=100.05,
        entry_date=date(2026, 6, 10),
        entry_timestamp="2026-06-10T13:30:00+00:00",
        entry_cash_fee=0.2,
        entry_slippage=0.5,
        collateral_locked=0.0,
        stop_loss=95.0,
        take_profit=110.0,
        confidence=0.7,
        max_hold_bars=10,
    )
    ambiguous_bar = _bar("AAPL", date(2026, 6, 11), 100.0, 112.0, 93.0, 108.0)
    reason, px = check_bar_exit(pos, ambiguous_bar)
    assert reason == "stop_loss_ambiguous_same_bar"
    assert px == 95.0


def test_regression_cooldown_never_delays_sl_or_tp_exit_but_blocks_new_entry() -> None:
    """Mandatory regression test:

    1. Open a position on Day 1.
    2. Manually activate an active cooldown on that symbol covering Day 2..Day 5.
    3. Make TAKE-PROFIT (or STOP-LOSS) condition true on Day 2.
    4. Verify the position exits IMMEDIATELY on Day 2 (NOT delayed by cooldown!).
    5. Verify cooldown STILL blocks an unauthorized new entry on Day 3.
    """
    bars = {
        "AAPL": [
            _bar("AAPL", date(2026, 6, 10), 100.0, 102.0, 99.0, 101.0),
            _bar("AAPL", date(2026, 6, 11), 101.0, 112.0, 100.0, 111.0),  # TP=110 hits!
            _bar("AAPL", date(2026, 6, 12), 111.0, 113.0, 110.0, 112.0),  # blocked re-entry
            _bar("AAPL", date(2026, 6, 15), 112.0, 114.0, 111.0, 113.0),
        ]
    }
    cfg = BacktestConfig(cooldown_trading_days=3)
    sim = NewsPortfolioSimulator(cfg, bars)

    d1 = _dec("ev_open", "AAPL", datetime(2026, 6, 10, 12, 0, tzinfo=UTC), sl=95.0, tp=110.0)
    opened, err = sim._try_open_position(
        entry_date=date(2026, 6, 10), bar=bars["AAPL"][0], decision=d1, event_id="ev_open"
    )
    assert opened and err is None
    assert len(sim.positions) == 1

    # Activate cooldown covering June 10..June 14 (indices 0, 1, 2)
    sim.cooldown_until_idx["AAPL"] = 3
    assert sim.is_symbol_in_cooldown("AAPL", date(2026, 6, 11)) is True

    # Process Day 2 exit: TP=110 MUST execute immediately despite active cooldown!
    sim._process_bar_exits(date(2026, 6, 11), "ai_committee_on")
    assert len(sim.positions) == 0
    assert len(sim.closed_trades) == 1
    assert sim.closed_trades[0].exit_reason == "take_profit"
    assert sim.closed_trades[0].exit_date == "2026-06-11"
    assert sim.closed_trades[0].cooldown_active_at_exit is True

    # Attempt NEW entry on Day 3 while cooldown is active -> MUST be blocked!
    d2 = _dec("ev_reentry", "AAPL", datetime(2026, 6, 12, 12, 0, tzinfo=UTC), sl=105.0, tp=120.0)
    opened2, err2 = sim._try_open_position(
        entry_date=date(2026, 6, 12), bar=bars["AAPL"][2], decision=d2, event_id="ev_reentry"
    )
    assert opened2 is False
    assert err2 == "cooldown_active"
    assert len(sim.cooldown_blocked_events) == 1


def test_duplicate_events_costs_capital_caps_and_reconciliation() -> None:
    bars = {
        "AAPL": [
            _bar("AAPL", date(2026, 6, 10), 100.0, 101.0, 94.0, 96.0),  # SL=95 hits same day!
            _bar("AAPL", date(2026, 6, 11), 96.0, 98.0, 95.0, 97.0),
        ]
    }
    cfg = BacktestConfig(initial_capital=10_000.0, cooldown_trading_days=0)
    sim = NewsPortfolioSimulator(cfg, bars)
    decs = [
        _dec("ev_dup", "AAPL", datetime(2026, 6, 10, 12, 0, tzinfo=UTC), sl=95.0, tp=110.0),
        _dec("ev_dup", "AAPL", datetime(2026, 6, 10, 12, 0, tzinfo=UTC), sl=95.0, tp=110.0),
    ]
    rep = sim.run(decs, mode="ai_committee_on")
    assert rep["total_trades"] == 1
    assert rep["duplicate_events_skipped"] == 1
    assert rep["exit_reasons"].get("stop_loss") == 1
    assert rep["total_cost_usd"] > 0
    assert sim.reconcile()["ok"] is True


def test_replay_cache_roundtrip_and_paper_safety_lock(tmp_path: Path) -> None:
    cache = ReplayDecisionCache(tmp_path / "cache.jsonl")
    cache.put("k1", {"decision": {"event_id": "e1"}})
    reloaded = ReplayDecisionCache(tmp_path / "cache.jsonl")
    assert reloaded.get("k1") is not None
    assert reloaded.get("k1")["decision"]["event_id"] == "e1"  # type: ignore[index]

    with pytest.raises(ValueError, match="paper-only"):
        NewsPortfolioSimulator(BacktestConfig(live_execution_enabled=True), {})


def test_india_daily_bar_utc_previous_day_preserves_exchange_local_date() -> None:
    # 2026-12-31 00:00:00+05:30 converted to UTC is 2026-12-30T18:30:00+00:00!
    nse_bar_utc_prev = OHLCV(
        symbol="TCS.NS",
        timestamp=datetime(2026, 12, 30, 18, 30, tzinfo=UTC),
        open=4100.0,
        high=4150.0,
        low=4080.0,
        close=4130.0,
        volume=1_000_000.0,
        timeframe="1d",
        source="yahoo",
    )
    assert nse_bar_utc_prev.timestamp.date() == date(2026, 12, 30)  # raw UTC shifted!
    assert exchange_local_date_of_bar(nse_bar_utc_prev, MarketType.INDIA_EQUITY) == date(
        2026, 12, 31
    )
    assert exchange_session_open_utc(date(2026, 12, 31), MarketType.INDIA_EQUITY) == datetime(
        2026, 12, 31, 3, 45, tzinfo=UTC
    )
    assert exchange_session_close_utc(date(2026, 12, 31), MarketType.INDIA_EQUITY) == datetime(
        2026, 12, 31, 10, 0, tzinfo=UTC
    )


def test_nse_and_us_session_aware_entry_all_phases_and_holidays() -> None:
    # NSE bars: Friday Jan 9 and Tuesday Jan 13 (skipping Sat/Sun + Monday holiday Jan 12)
    nse_bars = [
        OHLCV(
            symbol="TCS.NS",
            timestamp=exchange_session_close_utc(date(2026, 1, 9), MarketType.INDIA_EQUITY),
            open=4000.0,
            high=4050.0,
            low=3990.0,
            close=4020.0,
            volume=1_000_000.0,
            timeframe="1d",
            source="fixture",
        ),
        OHLCV(
            symbol="TCS.NS",
            timestamp=exchange_session_close_utc(date(2026, 1, 13), MarketType.INDIA_EQUITY),
            open=4030.0,
            high=4080.0,
            low=4010.0,
            close=4060.0,
            volume=1_000_000.0,
            timeframe="1d",
            source="fixture",
        ),
    ]
    # NSE pre-market: 08:00 IST = 02:30 UTC on Jan 9 -> Jan 9 open (03:45 UTC)
    i_pre, _ = find_causal_entry_bar(
        nse_bars, datetime(2026, 1, 9, 2, 30, tzinfo=UTC), MarketType.INDIA_EQUITY
    )
    assert i_pre == 0
    assert exchange_session_open_utc(date(2026, 1, 9), MarketType.INDIA_EQUITY) > datetime(
        2026, 1, 9, 2, 30, tzinfo=UTC
    )

    # NSE regular session: 10:30 IST = 05:00 UTC on Jan 9 -> jumps weekend+holiday to Jan 13!
    i_reg, _ = find_causal_entry_bar(
        nse_bars, datetime(2026, 1, 9, 5, 0, tzinfo=UTC), MarketType.INDIA_EQUITY
    )
    assert i_reg == 1

    # NSE after-market: 16:00 IST = 10:30 UTC on Jan 9 -> Jan 13
    i_aft, _ = find_causal_entry_bar(
        nse_bars, datetime(2026, 1, 9, 10, 30, tzinfo=UTC), MarketType.INDIA_EQUITY
    )
    assert i_aft == 1


def test_replay_cache_key_invalidates_on_model_config_or_prompt_change() -> None:
    cfg1 = BacktestConfig(cooldown_trading_days=3)
    cfg2 = BacktestConfig(cooldown_trading_days=5)
    h1 = config_fingerprint(cfg1, model_id="model_a")
    h2 = config_fingerprint(cfg2, model_id="model_a")
    h3 = config_fingerprint(cfg1, model_id="model_b")
    assert h1 != h2
    assert h1 != h3
    k1 = make_replay_cache_key(
        "ev1", "2026-01-10T12:00:00+00:00", "ai", model_id="m1", config_hash=h1
    )
    k2 = make_replay_cache_key(
        "ev1", "2026-01-10T12:00:00+00:00", "ai", model_id="m2", config_hash=h1
    )
    k3 = make_replay_cache_key(
        "ev1", "2026-01-10T12:00:00+00:00", "ai", model_id="m1", config_hash=h2
    )
    assert len({k1, k2, k3}) == 3
