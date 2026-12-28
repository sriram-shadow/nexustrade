"""Unit and integration tests for Phase 5 Opportunity Scanner."""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV
from nexustrade.scanner import (
    MarketTrend,
    OpportunityScanner,
    RejectionReason,
    ScannerConfig,
    WatchlistItem,
    classify_market_trend,
    watchlist_from_config,
)
from nexustrade.strategy import BaseStrategy, EMACrossoverStrategy, StrategyAction, StrategyConfig
from nexustrade.strategy.registry import StrategyRegistry


def _make_bars(
    closes: list[float],
    *,
    symbol: str = "AAPL",
    timeframe: str = "1d",
    start: datetime | None = None,
    step: timedelta | None = None,
    spread: float = 0.5,
    volumes: list[float] | None = None,
) -> list[OHLCV]:
    if start is None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
    if step is None:
        step = {
            "15m": timedelta(minutes=15),
            "1h": timedelta(hours=1),
            "4h": timedelta(hours=4),
            "1d": timedelta(days=1),
        }.get(timeframe, timedelta(days=1))

    bars: list[OHLCV] = []
    for idx, close in enumerate(closes):
        prev = closes[idx - 1] if idx > 0 else close
        op = prev
        hi = max(op, close) + spread
        lo = max(0.01, min(op, close) - spread)
        vol = volumes[idx] if volumes is not None else 10_000.0
        bars.append(
            OHLCV(
                symbol=symbol,
                timestamp=start + idx * step,
                open=op,
                high=hi,
                low=lo,
                close=close,
                volume=vol,
                timeframe=timeframe,
                source="synthetic",
            )
        )
    return bars


class _StubProvider(DataProviderInterface):
    def __init__(
        self,
        data: dict[tuple[str, str], list[OHLCV]],
        failing: set[tuple[str, str]] | None = None,
    ) -> None:
        self._data = {(s.upper(), tf): bars for (s, tf), bars in data.items()}
        self._failing = {(s.upper(), tf) for s, tf in (failing or set())}

    @property
    def name(self) -> str:
        return "stub"

    async def get_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> list[OHLCV]:
        key = (symbol.upper(), timeframe)
        if key in self._failing:
            raise RuntimeError("Upstream feed timeout")
        return list(self._data.get(key, []))

    async def get_latest_price(self, symbol: str) -> float:
        return 100.0

    async def get_quote(self, symbol: str) -> dict:
        return {"symbol": symbol, "price": 100.0}

    def supported_markets(self) -> list[str]:
        return ["us_equity", "india_equity", "forex", "precious_metals"]

    async def get_fundamentals(self, symbol: str) -> dict:
        return {}


# ---------------------------------------------------------------------------
# 1. Config & Empty Watchlist Handling
# ---------------------------------------------------------------------------


def test_scanner_config_validation_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="at least one timeframe"):
        ScannerConfig(timeframes=[])
    with pytest.raises(ValueError, match="unique"):
        ScannerConfig(timeframes=["1h", "1h"])
    with pytest.raises(ValueError, match="Unsupported scanner timeframe"):
        ScannerConfig(timeframes=["3m"])
    with pytest.raises(ValueError, match="min_candles"):
        ScannerConfig(min_candles=1)
    with pytest.raises(ValueError, match="min_quality_score"):
        ScannerConfig(min_quality_score=105.0)
    with pytest.raises(ValueError, match="max_candidates"):
        ScannerConfig(max_candidates=0)
    with pytest.raises(ValueError, match="min_reward_risk"):
        ScannerConfig(min_reward_risk=-1.0)
    with pytest.raises(ValueError, match="max_stale_age_seconds"):
        ScannerConfig(max_stale_age_seconds={"1h": -5})
    with pytest.raises(KeyError):
        OpportunityScanner(config=ScannerConfig(strategies=["unknown_strat_xyz"]))
    with pytest.raises(ValueError, match="empty"):
        WatchlistItem(symbol="   ", market="us_equity")


def test_empty_watchlist_handled_gracefully():
    scanner = OpportunityScanner()
    result = scanner.scan_bars({}, watchlist=[])
    assert result.watchlist_size == 0
    assert result.instruments_scanned == 0
    assert result.candidates == []
    assert result.orders_created == 0
    assert result.paper_only is True
    assert result.manual_approval_required is True
    assert result.warnings


def test_watchlist_from_nexus_config():
    cfg = SimpleNamespace(
        markets={
            "india_equity": SimpleNamespace(symbols=["RELIANCE.NS", "TCS.NS"]),
            "us_equity": SimpleNamespace(symbols=["AAPL", "AAPL"]),  # duplicate
            "precious_metals": SimpleNamespace(symbols=["XAUUSD"]),
        }
    )
    items = watchlist_from_config(cfg)
    assert [(i.symbol, i.market) for i in items] == [
        ("RELIANCE.NS", "india_equity"),
        ("TCS.NS", "india_equity"),
        ("AAPL", "us_equity"),
        ("XAUUSD", "precious_metals"),
    ]


# ---------------------------------------------------------------------------
# 2. Trend Classification (Bullish, Bearish, Sideways)
# ---------------------------------------------------------------------------


def test_trend_classification_identifies_bullish_bearish_and_sideways():
    bull_bars = _make_bars([100.0 + i * 1.4 for i in range(60)], symbol="AAPL")
    bear_bars = _make_bars([200.0 - i * 1.4 for i in range(60)], symbol="MSFT")
    cycle = [100.0, 100.8, 101.2, 100.8, 100.0, 99.2, 98.8, 99.2]
    sideways_closes = [cycle[i % len(cycle)] for i in range(60)]
    sideways_bars = _make_bars(sideways_closes, symbol="EURUSD=X", spread=0.4)

    bull = classify_market_trend(bull_bars, market="us_equity")
    bear = classify_market_trend(bear_bars, market="us_equity")
    sideways = classify_market_trend(sideways_bars, market="forex")

    assert bull.trend == MarketTrend.BULLISH
    assert bear.trend == MarketTrend.BEARISH
    assert sideways.trend == MarketTrend.SIDEWAYS
    assert bull.reasons and bear.reasons and sideways.reasons


# ---------------------------------------------------------------------------
# 3. Closed-Candle No-Lookahead & Data Quality Checks
# ---------------------------------------------------------------------------


def test_closed_candles_only_prevents_future_forming_candle_leakage():
    start = datetime(2025, 2, 1, 0, 0, tzinfo=UTC)
    # 25 1h bars: bars 0..23 close on or before start + 24h; bar 24 opens at +24h and closes at +25h
    base_closes = [100.0 + i * 0.5 for i in range(24)]
    forming_spike = 500.0  # Extreme unclosed future bar that would trigger breakout if leaked

    bars_clean = _make_bars(base_closes, symbol="AAPL", timeframe="1h", start=start)
    bars_with_forming = _make_bars(
        base_closes + [forming_spike],
        symbol="AAPL",
        timeframe="1h",
        start=start,
    )
    as_of = start + timedelta(hours=24)  # bar 23 closes at 24:00; bar 24 closes at 25:00 (unclosed!)

    cfg = ScannerConfig(
        timeframes=["1h"],
        strategies=["breakout", "trend_following"],
        min_candles=20,
        min_quality_score=0.0,
    )
    res_clean = OpportunityScanner(config=cfg).scan_bars(
        {("AAPL", "1h"): bars_clean},
        watchlist=[("AAPL", "us_equity")],
        as_of=as_of,
    )
    res_with_forming = OpportunityScanner(config=cfg).scan_bars(
        {("AAPL", "1h"): bars_with_forming},
        watchlist=[("AAPL", "us_equity")],
        as_of=as_of,
    )

    assert res_clean.trends["AAPL"][0].close == res_with_forming.trends["AAPL"][0].close == base_closes[-1]
    assert [
        (c.strategy_name, c.direction, c.entry_price, c.score)
        for c in res_clean.candidates
    ] == [
        (c.strategy_name, c.direction, c.entry_price, c.score)
        for c in res_with_forming.candidates
    ]


def test_data_quality_failures_preserve_audit_rejections():
    as_of = datetime(2025, 3, 10, 12, 0, tzinfo=UTC)
    stale_start = as_of - timedelta(days=40)
    stale_bars = _make_bars([100.0] * 25, symbol="OLD", timeframe="1d", start=stale_start)

    short_bars = _make_bars(
        [100.0] * 5, symbol="SHORT", timeframe="1d", start=as_of - timedelta(days=6)
    )

    valid_recent = _make_bars(
        [100.0 + i for i in range(25)],
        symbol="BAD",
        timeframe="1d",
        start=as_of - timedelta(days=26),
    )
    # Inject inconsistent OHLC (high < close)
    bad_bar = dataclasses.replace(valid_recent[-1], high=50.0)
    invalid_bars = valid_recent[:-1] + [bad_bar]

    unclosed_only = _make_bars(
        [100.0, 101.0], symbol="FUTURE", timeframe="1h", start=as_of - timedelta(minutes=15)
    )

    cfg = ScannerConfig(timeframes=["1d", "1h"], min_candles=20)
    res = OpportunityScanner(config=cfg).scan_bars(
        {
            ("OLD", "1d"): stale_bars,
            ("SHORT", "1d"): short_bars,
            ("BAD", "1d"): invalid_bars,
            ("EMPTY", "1d"): [],
            ("FUTURE", "1h"): unclosed_only,
        },
        watchlist=[
            WatchlistItem(symbol="OLD", market="us_equity", timeframes=["1d"]),
            WatchlistItem(symbol="SHORT", market="us_equity", timeframes=["1d"]),
            WatchlistItem(symbol="BAD", market="us_equity", timeframes=["1d"]),
            WatchlistItem(symbol="EMPTY", market="us_equity", timeframes=["1d"]),
            WatchlistItem(symbol="FUTURE", market="us_equity", timeframes=["1h"]),
            WatchlistItem(symbol="MISSING", market="us_equity", timeframes=["1d"]),
        ],
        as_of=as_of,
    )

    reasons_by_symbol = {r.symbol: r.reason_code for r in res.rejected}
    assert reasons_by_symbol["OLD"] == RejectionReason.STALE_DATA
    assert reasons_by_symbol["SHORT"] == RejectionReason.INSUFFICIENT_CANDLES
    assert reasons_by_symbol["BAD"] == RejectionReason.INVALID_OHLCV
    assert reasons_by_symbol["EMPTY"] == RejectionReason.EMPTY_DATA
    assert reasons_by_symbol["FUTURE"] == RejectionReason.NO_CLOSED_CANDLES
    assert reasons_by_symbol["MISSING"] == RejectionReason.EMPTY_DATA
    assert res.candidates == []


# ---------------------------------------------------------------------------
# 4. Candidate Generation, Ranking, Filtering, No Forced 2R, & Deduplication
# ---------------------------------------------------------------------------


def _crossover_bars(symbol: str, timeframe: str = "1d") -> tuple[list[OHLCV], int, datetime]:
    closes = [120.0 - i * 0.8 for i in range(15)] + [108.0 + i * 2.5 for i in range(1, 20)]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    bars = _make_bars(closes, symbol=symbol, timeframe=timeframe, start=start)
    probe = EMACrossoverStrategy(
        StrategyConfig(
            name="ema_probe",
            primary_timeframe=timeframe,
            params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
        )
    )
    sigs = probe.generate_signals(bars)
    entry_idx = next(
        i for i, s in enumerate(sigs) if s.action == StrategyAction.ENTRY_LONG
    )
    decision_bars = bars[: entry_idx + 1]
    as_of = decision_bars[-1].timestamp + timedelta(days=1)
    return decision_bars, entry_idx, as_of


def test_scanner_generates_ranked_candidates_without_cross_symbol_leakage():
    aapl_bars, _, as_of = _crossover_bars("AAPL")
    infy_bars, _, _ = _crossover_bars("INFY.NS")

    custom_ema = EMACrossoverStrategy(
        StrategyConfig(
            name="ema_crossover_fast",
            primary_timeframe="1d",
            params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
        )
    )
    # Also test a custom strategy with NO target emitted -> targets must stay () and NOT force 2R
    class _NoTargetStrategy(BaseStrategy):
        strategy_type = "no_target_test"

        def required_indicators(self):
            return {}

        def _evaluate_latest(self, bars, primary_result, higher_result, state):
            bar = bars[-1]
            if state.active_direction == "long":
                return self._hold_signal(bar, "Already active")
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=bar.close - 2.0,
                take_profit_price=None,
                reasons=("Test signal without structural target",),
                evidence={"close": bar.close},
                setup_key=f"notarget:{bar.timestamp.isoformat()}",
            )

    scanner = OpportunityScanner(
        config=ScannerConfig(timeframes=["1d"], min_candles=10, min_quality_score=10.0),
        custom_strategies=[
            custom_ema,
            _NoTargetStrategy(StrategyConfig(name="no_target_strat", primary_timeframe="1d")),
        ],
    )
    res = scanner.scan_bars(
        {("AAPL", "1d"): aapl_bars, ("INFY.NS", "1d"): infy_bars},
        watchlist=[("AAPL", "us_equity"), ("INFY.NS", "india_equity")],
        as_of=as_of,
    )

    symbols_found = {c.symbol for c in res.candidates if c.strategy_name == "ema_crossover_fast"}
    assert symbols_found == {"AAPL", "INFY.NS"}

    no_target_cand = next(
        c for c in res.candidates if c.strategy_name == "no_target_strat"
    )
    assert no_target_cand.targets == ()
    assert no_target_cand.reward_risk_ratio is None  # No fabricated 2R target!
    assert no_target_cand.stop_loss_price is not None

    # Sorted descending by explainable score
    scores = [c.score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)
    for cand in res.candidates:
        assert math.isfinite(cand.score) and 0.0 <= cand.score <= 100.0
        assert cand.entry_zone[0] <= cand.entry_price <= cand.entry_zone[1]
        assert cand.paper_only is True and cand.manual_approval_required is True

    # Re-scanning the identical bars suppresses duplicate setups with explicit audit reason
    res_dup = scanner.scan_bars(
        {("AAPL", "1d"): aapl_bars, ("INFY.NS", "1d"): infy_bars},
        watchlist=[("AAPL", "us_equity"), ("INFY.NS", "india_equity")],
        as_of=as_of,
    )
    assert res_dup.candidates == []
    assert any(r.reason_code == RejectionReason.DUPLICATE_SETUP for r in res_dup.rejected)


def test_quality_filter_and_max_candidates_cap_record_rejections():
    aapl_bars, _, as_of = _crossover_bars("AAPL")
    infy_bars, _, _ = _crossover_bars("INFY.NS")

    # Test strict quality threshold rejecting weak candidates cleanly
    strict_cfg = ScannerConfig(
        timeframes=["1d"],
        strategies=["ema_crossover"],
        min_candles=10,
        min_quality_score=99.0,
    )
    res_strict = OpportunityScanner(
        config=ScannerConfig(timeframes=["1d"], min_candles=10, min_quality_score=99.0),
        custom_strategies=[
            EMACrossoverStrategy(
                StrategyConfig(
                    name="ema_strict",
                    primary_timeframe="1d",
                    params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
                )
            )
        ],
    ).scan_bars(
        {("AAPL", "1d"): aapl_bars},
        watchlist=[("AAPL", "us_equity")],
        as_of=as_of,
    )
    assert res_strict.candidates == []
    assert any(r.reason_code == RejectionReason.LOW_QUALITY_SCORE for r in res_strict.rejected)

    # Test max_candidates cap preserves excluded items in rejected
    cap_scanner = OpportunityScanner(
        config=ScannerConfig(
            timeframes=["1d"], min_candles=10, min_quality_score=0.0, max_candidates=1
        ),
        custom_strategies=[
            EMACrossoverStrategy(
                StrategyConfig(
                    name="ema_cap",
                    primary_timeframe="1d",
                    params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
                )
            )
        ],
    )
    res_cap = cap_scanner.scan_bars(
        {("AAPL", "1d"): aapl_bars, ("INFY.NS", "1d"): infy_bars},
        watchlist=[("AAPL", "us_equity"), ("INFY.NS", "india_equity")],
        as_of=as_of,
    )
    assert len(res_cap.candidates) == 1
    assert any(
        r.reason_code == RejectionReason.FILTER_EXCLUDED and "max_candidates" in r.reason_detail
        for r in res_cap.rejected
    )


def test_deterministic_output_and_quiet_bars_do_not_manufacture_signals():
    # Symmetrical oscillating range with no breakout/crossover on final bar -> 0 fake candidates!
    as_of = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    cycle = [100.0, 100.4, 100.6, 100.4, 100.0, 99.6, 99.4, 99.6]
    flat_bars = _make_bars(
        [cycle[i % len(cycle)] for i in range(64)],
        symbol="XAUUSD",
        timeframe="1d",
        start=as_of - timedelta(days=65),
    )
    cfg = ScannerConfig(
        timeframes=["1d"],
        strategies=["ema_crossover", "breakout", "supertrend"],
        min_candles=50,
    )
    r1 = OpportunityScanner(config=cfg).scan_bars(
        {("XAUUSD", "1d"): flat_bars},
        watchlist=[("XAUUSD", "precious_metals")],
        as_of=as_of,
    )
    r2 = OpportunityScanner(config=cfg).scan_bars(
        {("XAUUSD", "1d"): flat_bars},
        watchlist=[("XAUUSD", "precious_metals")],
        as_of=as_of,
    )
    assert r1.candidates == []
    assert r2.candidates == []
    assert r1.trends["XAUUSD"] == r2.trends["XAUUSD"]
    assert any(r.reason_code == RejectionReason.NO_STRATEGY_SIGNAL for r in r1.rejected)


# ---------------------------------------------------------------------------
# 5. Provider Async Scan & Web API Integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scan_provider_handles_partial_provider_failures():
    aapl_bars, _, as_of = _crossover_bars("AAPL")
    provider = _StubProvider(
        data={("AAPL", "1d"): aapl_bars},
        failing={("FAIL.NS", "1d")},
    )
    scanner = OpportunityScanner(
        config=ScannerConfig(
            timeframes=["1d"],
            min_candles=10,
            min_quality_score=0.0,
            max_stale_age_seconds={"1d": 10_000_000},
        ),
        custom_strategies=[
            EMACrossoverStrategy(
                StrategyConfig(
                    name="ema_prov",
                    primary_timeframe="1d",
                    params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
                )
            )
        ],
    )
    res = await scanner.scan_provider(
        provider,
        watchlist=[("AAPL", "us_equity"), ("FAIL.NS", "india_equity")],
        as_of=as_of,
    )
    assert res.instruments_scanned == 1
    assert any(c.symbol == "AAPL" for c in res.candidates)
    assert any(
        r.symbol == "FAIL.NS" and r.reason_code == RejectionReason.DATA_UNAVAILABLE
        for r in res.rejected
    )


def test_api_scan_strategies_endpoint(monkeypatch: pytest.MonkeyPatch):
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.web.app import app

    now = datetime.now(UTC)
    start = now - timedelta(days=65)
    aapl_bars = _make_bars([100.0 + i * 0.5 for i in range(60)], symbol="AAPL", timeframe="1d", start=start)
    provider = _StubProvider(data={("AAPL", "1d"): aapl_bars})
    fake_loop = SimpleNamespace(
        config=SimpleNamespace(
            markets={"us_equity": SimpleNamespace(symbols=["AAPL"])}
        ),
        data_provider=provider,
    )
    monkeypatch.setattr(paper_loop_mod, "get_running_loop", lambda: fake_loop)

    client = TestClient(app)
    resp = client.post(
        "/opportunities/scan-strategies",
        json={"symbols": ["AAPL"], "timeframes": ["1d"], "strategies": ["ema_crossover"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["paper_only"] is True
    assert body["manual_approval_required"] is True
    assert body["orders_created"] == 0
    assert body["instruments_scanned"] == 1

    bad = client.post(
        "/opportunities/scan-strategies",
        json={"symbols": ["UNLISTED"], "timeframes": ["1d"]},
    )
    assert bad.status_code == 400
