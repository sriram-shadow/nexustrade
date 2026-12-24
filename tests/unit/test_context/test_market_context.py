"""Comprehensive tests for Phase 6 Market Context & Regime Detection."""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.context import (
    ContextConfig,
    MarketContextAnalyzer,
    MarketStructureBias,
    MomentumState,
    MTFAlignmentStatus,
    TrendDirection,
    TrendRegime,
    VolatilityRegime,
    VolumeContext,
    evaluate_strategy_suitability,
)
from nexustrade.core.models import OHLCV
from nexustrade.scanner import (
    OpportunityScanner,
    RejectionReason,
    ScannerConfig,
)
from nexustrade.strategy import EMACrossoverStrategy, MeanReversionStrategy, StrategyAction, StrategyConfig


def _make_bars(
    closes: list[float],
    *,
    symbol: str = "AAPL",
    timeframe: str = "1d",
    start: datetime | None = None,
    spread: float = 0.5,
    volumes: list[float] | None = None,
) -> list[OHLCV]:
    if start is None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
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


# ---------------------------------------------------------------------------
# 1. Config Validation
# ---------------------------------------------------------------------------


def test_context_config_validation():
    with pytest.raises(ValueError):
        ContextConfig(min_candles=3)
    with pytest.raises(ValueError):
        ContextConfig(low_atr_pct=3.0, high_atr_pct=1.0)
    with pytest.raises(ValueError):
        ContextConfig(low_vol_ratio=2.0, high_vol_ratio=1.5)
    with pytest.raises(ValueError):
        ContextConfig(low_volume_ratio=1.5, high_volume_ratio=1.0)
    with pytest.raises(ValueError):
        ContextConfig(max_stale_age_seconds={"3m": 60})


# ---------------------------------------------------------------------------
# 2. Trend, Trending-vs-Ranging, Volatility, Momentum, Volume
# ---------------------------------------------------------------------------


def test_regime_classification_bullish_bearish_and_ranging():
    as_of = datetime(2025, 4, 1, 0, 0, tzinfo=UTC)
    start = as_of - timedelta(days=70)
    analyzer = MarketContextAnalyzer(
        config=ContextConfig(max_stale_age_seconds={"1d": 2_000_000})
    )

    # Strong bullish uptrend
    bull_bars = _make_bars([100.0 + i * 1.3 for i in range(60)], symbol="AAPL", start=start)
    bull_ctx, bull_rej = analyzer.analyze_timeframe(bull_bars, symbol="AAPL", as_of=as_of)
    assert bull_rej is None and bull_ctx is not None
    assert bull_ctx.direction == TrendDirection.BULLISH
    assert bull_ctx.regime == TrendRegime.TRENDING
    assert bull_ctx.momentum == MomentumState.BULLISH
    assert 0.0 <= bull_ctx.confidence <= 1.0
    assert bull_ctx.reasons

    # Strong bearish downtrend
    bear_bars = _make_bars([200.0 - i * 1.4 for i in range(60)], symbol="MSFT", start=start)
    bear_ctx, bear_rej = analyzer.analyze_timeframe(bear_bars, symbol="MSFT", as_of=as_of)
    assert bear_rej is None and bear_ctx is not None
    assert bear_ctx.direction == TrendDirection.BEARISH
    assert bear_ctx.regime == TrendRegime.TRENDING
    assert bear_ctx.momentum == MomentumState.BEARISH

    # Symmetrical ranging cycle -> SIDEWAYS / RANGING
    cycle = [100.0, 100.8, 101.2, 100.8, 100.0, 99.2, 98.8, 99.2]
    range_bars = _make_bars(
        [cycle[i % len(cycle)] for i in range(64)],
        symbol="EURUSD=X",
        start=start,
        spread=0.4,
    )
    range_ctx, range_rej = analyzer.analyze_timeframe(
        range_bars, symbol="EURUSD=X", market="forex", as_of=as_of
    )
    assert range_rej is None and range_ctx is not None
    assert range_ctx.direction == TrendDirection.SIDEWAYS
    assert range_ctx.regime == TrendRegime.RANGING


def test_volatility_and_volume_regimes_without_fabrication():
    as_of = datetime(2025, 4, 1, 0, 0, tzinfo=UTC)
    start = as_of - timedelta(days=70)
    analyzer = MarketContextAnalyzer(
        config=ContextConfig(
            low_atr_pct=0.5,
            high_atr_pct=3.0,
            max_stale_age_seconds={"1d": 2_000_000},
        )
    )

    # Low volatility (~0.1% range at price 1000) and zero-volume feed -> VolumeContext.UNAVAILABLE
    low_bars = _make_bars(
        [1000.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(60)],
        symbol="XAUUSD",
        start=start,
        spread=0.1,
        volumes=[0.0] * 60,
    )
    low_ctx, _ = analyzer.analyze_timeframe(
        low_bars, symbol="XAUUSD", market="precious_metals", as_of=as_of
    )
    assert low_ctx is not None
    assert low_ctx.volatility == VolatilityRegime.LOW
    assert low_ctx.volume_context == VolumeContext.UNAVAILABLE

    # High volatility (>3% ATR%) + final bar volume spike (5x baseline)
    hi_vols = [1_000.0] * 59 + [5_000.0]
    high_bars = _make_bars(
        [100.0 + (3.0 if i % 2 == 0 else -3.0) for i in range(60)],
        symbol="RELIANCE.NS",
        start=start,
        spread=2.0,
        volumes=hi_vols,
    )
    hi_ctx, _ = analyzer.analyze_timeframe(
        high_bars, symbol="RELIANCE.NS", market="india_equity", as_of=as_of
    )
    assert hi_ctx is not None
    assert hi_ctx.volatility == VolatilityRegime.HIGH
    assert hi_ctx.volume_context == VolumeContext.HIGH


# ---------------------------------------------------------------------------
# 3. Market Structure, Swing Highs/Lows, & Support/Resistance
# ---------------------------------------------------------------------------


def test_market_structure_swings_and_support_resistance():
    as_of = datetime(2025, 4, 1, 0, 0, tzinfo=UTC)
    analyzer = MarketContextAnalyzer(
        config=ContextConfig(
            pivot_window=1,
            structure_lookback=45,
        )
    )

    # Clear Higher Highs & Higher Lows zig-zag uptrend ending freshly before as_of:
    zigzag_up = (
        [98.0 + i * 0.2 for i in range(20)]
        + [102.0, 105.0, 108.0, 105.0, 103.5, 106.0, 111.0, 114.0, 110.0, 108.5, 112.0, 117.0, 120.0, 116.0, 114.0, 118.0, 123.0, 121.0]
    )
    start = as_of - timedelta(days=len(zigzag_up) + 1)
    bars = _make_bars(zigzag_up, symbol="AAPL", start=start, spread=0.4)
    ctx, _ = analyzer.analyze_timeframe(bars, symbol="AAPL", as_of=as_of)
    assert ctx is not None
    assert ctx.structure.bias == MarketStructureBias.HH_HL
    assert len(ctx.structure.swing_highs) >= 2
    assert len(ctx.structure.swing_lows) >= 2
    assert ctx.structure.nearest_support is not None
    assert ctx.structure.nearest_support <= ctx.close
    assert ctx.structure.distance_to_support_pct is not None and ctx.structure.distance_to_support_pct >= 0.0


# ---------------------------------------------------------------------------
# 4. Multi-Timeframe Alignment & Conflict Detection
# ---------------------------------------------------------------------------


def test_multitimeframe_alignment_and_conflict_detection():
    as_of = datetime(2025, 4, 1, 12, 0, tzinfo=UTC)
    analyzer = MarketContextAnalyzer(
        config=ContextConfig(
            min_candles=30,
            max_stale_age_seconds={"1h": 5_000_000, "1d": 5_000_000},
        )
    )

    bull_1d = _make_bars(
        [100.0 + i * 1.2 for i in range(40)],
        symbol="AAPL",
        timeframe="1d",
        start=as_of - timedelta(days=45),
    )
    bull_1h = _make_bars(
        [135.0 + i * 0.4 for i in range(40)],
        symbol="AAPL",
        timeframe="1h",
        start=as_of - timedelta(hours=45),
    )
    aligned_ctx, _ = analyzer.analyze_symbol(
        {"1h": bull_1h, "1d": bull_1d}, symbol="AAPL", as_of=as_of
    )
    assert aligned_ctx is not None
    assert aligned_ctx.mtf_alignment == MTFAlignmentStatus.ALIGNED_BULLISH
    assert aligned_ctx.conflicting_timeframes == []
    assert aligned_ctx.alignment_score == 100.0

    # Conflicting: 1d bullish while 1h drops sharply (bearish)
    bear_1h = _make_bars(
        [160.0 - i * 0.6 for i in range(40)],
        symbol="AAPL",
        timeframe="1h",
        start=as_of - timedelta(hours=45),
    )
    conflict_ctx, _ = analyzer.analyze_symbol(
        {"1h": bear_1h, "1d": bull_1d}, symbol="AAPL", as_of=as_of
    )
    assert conflict_ctx is not None
    assert conflict_ctx.mtf_alignment == MTFAlignmentStatus.CONFLICTING
    assert any("1h:bearish" in msg and "1d:bullish" in msg for msg in conflict_ctx.conflicting_timeframes)
    assert conflict_ctx.alignment_score < aligned_ctx.alignment_score
    assert conflict_ctx.suitable_strategies["ema_crossover"].suitable is False


# ---------------------------------------------------------------------------
# 5. Strategy Suitability by Regime
# ---------------------------------------------------------------------------


def test_strategy_suitability_by_regime():
    trending_suit = evaluate_strategy_suitability(
        direction=TrendDirection.BULLISH,
        regime=TrendRegime.TRENDING,
        volatility=VolatilityRegime.NORMAL,
        volume_context=VolumeContext.NORMAL,
        mtf_alignment=MTFAlignmentStatus.ALIGNED_BULLISH,
    )
    assert trending_suit["trend_following"].suitable is True
    assert trending_suit["ema_crossover"].suitable is True
    assert trending_suit["mean_reversion"].suitable is False

    ranging_suit = evaluate_strategy_suitability(
        direction=TrendDirection.SIDEWAYS,
        regime=TrendRegime.RANGING,
        volatility=VolatilityRegime.NORMAL,
        volume_context=VolumeContext.NORMAL,
    )
    assert ranging_suit["mean_reversion"].suitable is True
    assert ranging_suit["rsi"].suitable is True
    assert ranging_suit["support_resistance"].suitable is True
    assert ranging_suit["trend_following"].suitable is False
    assert ranging_suit["ema_crossover"].suitable is False


# ---------------------------------------------------------------------------
# 6. Closed Candles, No Lookahead, Invalid/Stale Data & Symbol Isolation
# ---------------------------------------------------------------------------


def test_context_closed_candles_only_and_data_quality_failures():
    start = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    as_of = start + timedelta(hours=35)
    # 35 closed 1h bars (0..34), plus bar 35 opening at as_of (unclosed crash!)
    closed_bars = _make_bars([100.0 + i * 0.6 for i in range(35)], symbol="AAPL", timeframe="1h", start=start)
    with_unclosed = _make_bars(
        [100.0 + i * 0.6 for i in range(35)] + [10.0],
        symbol="AAPL",
        timeframe="1h",
        start=start,
    )
    analyzer = MarketContextAnalyzer(config=ContextConfig(min_candles=30))
    ctx_a, _ = analyzer.analyze_timeframe(closed_bars, symbol="AAPL", timeframe="1h", as_of=as_of)
    ctx_b, _ = analyzer.analyze_timeframe(with_unclosed, symbol="AAPL", timeframe="1h", as_of=as_of)
    assert ctx_a is not None and ctx_b is not None
    assert ctx_a.close == ctx_b.close
    assert ctx_a.direction == ctx_b.direction
    assert ctx_a.metrics == ctx_b.metrics

    # Poor/invalid/stale/insufficient data paths
    bad_bar = dataclasses.replace(closed_bars[-1], low=9999.0)
    _, rej_bad = analyzer.analyze_timeframe(closed_bars[:-1] + [bad_bar], symbol="AAPL", timeframe="1h", as_of=as_of)
    assert rej_bad is not None and rej_bad.reason_code == RejectionReason.INVALID_OHLCV

    _, rej_short = analyzer.analyze_timeframe(closed_bars[:10], symbol="AAPL", timeframe="1h", as_of=as_of)
    assert rej_short is not None and rej_short.reason_code == RejectionReason.INSUFFICIENT_CANDLES

    stale_as_of = as_of + timedelta(days=10)
    _, rej_stale = analyzer.analyze_timeframe(closed_bars, symbol="AAPL", timeframe="1h", as_of=stale_as_of)
    assert rej_stale is not None and rej_stale.reason_code == RejectionReason.STALE_DATA


def test_analyze_watchlist_symbol_isolation():
    as_of = datetime(2025, 4, 1, 0, 0, tzinfo=UTC)
    start = as_of - timedelta(days=46)
    analyzer = MarketContextAnalyzer(
        config=ContextConfig(min_candles=30)
    )
    bull = _make_bars([100.0 + i * 1.2 for i in range(45)], symbol="AAPL", timeframe="1d", start=start)
    bear = _make_bars([200.0 - i * 1.2 for i in range(45)], symbol="TSLA", timeframe="1d", start=start)

    res = analyzer.analyze_watchlist(
        {("AAPL", "1d"): bull, ("TSLA", "1d"): bear},
        instruments=[("AAPL", "us_equity"), ("TSLA", "us_equity"), ("MISSING", "us_equity")],
        timeframes=["1d"],
        as_of=as_of,
    )
    assert res.symbols["AAPL"].dominant_direction == TrendDirection.BULLISH
    assert res.symbols["TSLA"].dominant_direction == TrendDirection.BEARISH
    assert any(r.symbol == "MISSING" and r.reason_code == RejectionReason.EMPTY_DATA for r in res.rejected)


# ---------------------------------------------------------------------------
# 7. Scanner Integration (Context Enrichment & Regime Filtering)
# ---------------------------------------------------------------------------


def test_scanner_integrates_context_and_filters_unsuitable_regime():
    # Symmetrical ranging cycle -> Regime is RANGING, Trend is SIDEWAYS
    # Custom strategy emits an artificial EMACrossover signal on the ranging cycle,
    # and we test that filter_by_regime_suitability rejects it cleanly with REGIME_UNSUITABLE.
    as_of = datetime(2025, 4, 1, 0, 0, tzinfo=UTC)
    cycle = [100.0, 100.6, 101.0, 100.6, 100.0, 99.4, 99.0, 99.4]
    bars = _make_bars(
        [cycle[i % len(cycle)] for i in range(56)],
        symbol="EURUSD=X",
        timeframe="1d",
        start=as_of - timedelta(days=58),
        spread=0.4,
    )

    # Custom EMACrossover-typed signal on the last bar inside a RANGING market
    class _ForcedEMATrendInRange(EMACrossoverStrategy):
        def _evaluate_latest(self, b, p, h, s):
            return self._make_signal(
                b[-1],
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=b[-1].close - 1.0,
                take_profit_price=b[-1].close + 2.0,
                reasons=("Test EMA cross signal",),
                evidence={"ema_3": b[-1].close},
                setup_key=f"forced:{b[-1].timestamp.isoformat()}",
            )

    # First with filter_by_regime_suitability=False: candidate accepted AND annotated with Phase 6 context
    cfg_enrich = ScannerConfig(
        timeframes=["1d"],
        min_candles=30,
        min_quality_score=0.0,
        max_stale_age_seconds={"1d": 2_000_000},
        include_market_context=True,
        filter_by_regime_suitability=False,
    )
    strat = _ForcedEMATrendInRange(StrategyConfig(name="ema_in_range", primary_timeframe="1d"))
    res_enrich = OpportunityScanner(config=cfg_enrich, custom_strategies=[strat]).scan_bars(
        {("EURUSD=X", "1d"): bars},
        watchlist=[("EURUSD=X", "forex")],
        as_of=as_of,
    )
    assert "EURUSD=X" in res_enrich.contexts
    assert res_enrich.contexts["EURUSD=X"].dominant_regime == TrendRegime.RANGING
    assert len(res_enrich.candidates) == 1
    cand = res_enrich.candidates[0]
    assert cand.market_regime == "ranging"
    assert cand.regime_suitable is False

    # Now with filter_by_regime_suitability=True: rejected explicitly with REGIME_UNSUITABLE
    cfg_gate = cfg_enrich.model_copy(update={"filter_by_regime_suitability": True})
    res_gated = OpportunityScanner(config=cfg_gate, custom_strategies=[strat]).scan_bars(
        {("EURUSD=X", "1d"): bars},
        watchlist=[("EURUSD=X", "forex")],
        as_of=as_of,
    )
    assert res_gated.candidates == []
    assert any(
        r.reason_code == RejectionReason.REGIME_UNSUITABLE
        for r in res_gated.rejected
    )


def test_scanner_regime_filter_uses_symbol_level_mtf_conflicts():
    """A locally suitable strategy must still be gated by conflicting MTF context."""
    as_of = datetime(2025, 4, 1, 12, 0, tzinfo=UTC)
    start_1h = as_of - timedelta(hours=45)
    start_1d = as_of - timedelta(days=45)
    bear_1h = _make_bars(
        [160.0 - i * 0.6 for i in range(40)],
        symbol="AAPL",
        timeframe="1h",
        start=start_1h,
    )
    bull_1d = _make_bars(
        [100.0 + i * 1.2 for i in range(40)],
        symbol="AAPL",
        timeframe="1d",
        start=start_1d,
    )

    class _ForcedEMAEntry(EMACrossoverStrategy):
        def _evaluate_latest(self, b, p, h, s):
            return self._make_signal(
                b[-1],
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=b[-1].close + 1.0,
                take_profit_price=b[-1].close - 2.0,
                reasons=("Test forced short entry",),
                evidence={"ema_3": b[-1].close},
                setup_key=f"forced:{b[-1].timestamp.isoformat()}",
            )

    cfg = ScannerConfig(
        timeframes=["1h", "1d"],
        min_candles=30,
        min_quality_score=0.0,
        max_stale_age_seconds={"1h": 2_000_000, "1d": 2_000_000},
        include_market_context=True,
        filter_by_regime_suitability=True,
        min_regime_suitability_score=0.0,
    )
    strategy = _ForcedEMAEntry(
        StrategyConfig(name="forced_ema_mtf", primary_timeframe="1h")
    )
    result = OpportunityScanner(
        config=cfg, custom_strategies=[strategy]
    ).scan_bars(
        {("AAPL", "1h"): bear_1h, ("AAPL", "1d"): bull_1d},
        watchlist=[("AAPL", "us_equity")],
        as_of=as_of,
    )

    context = result.contexts["AAPL"]
    assert context.mtf_alignment == MTFAlignmentStatus.CONFLICTING
    assert context.suitable_strategies["ema_crossover"].suitable is False
    assert result.candidates == []
    assert any(
        rejection.reason_code == RejectionReason.REGIME_UNSUITABLE
        and rejection.timeframe == "1h"
        for rejection in result.rejected
    )
