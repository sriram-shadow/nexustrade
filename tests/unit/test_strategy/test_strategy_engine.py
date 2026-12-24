"""Comprehensive tests for Phase 4 Strategy Engine."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nexustrade.backtest.engine import BacktestEngine, BacktestSignal
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, MarketContext, Position
from nexustrade.runtime.backtest_runner import make_yaml_strategy_fn, run_backtest
from nexustrade.runtime.state import RuntimeState
from nexustrade.strategy import (
    BaseStrategy,
    BreakoutStrategy,
    EMACrossoverStrategy,
    MACDCrossoverStrategy,
    MeanReversionStrategy,
    OpeningRangeStrategy,
    PullbackStrategy,
    RSIStrategy,
    SMACrossoverStrategy,
    StrategyAction,
    StrategyConfig,
    StrategyEngine,
    StrategyRegistry,
    StrategyState,
    SupertrendStrategy,
    SupportResistanceStrategy,
    TrendFollowingStrategy,
    VolumeBreakoutStrategy,
    VWAPStrategy,
    YAMLStrategy,
    closed_higher_timeframe_bars,
    parse_strategy,
    parse_strategy_from_dict,
)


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
        step_map = {
            "5m": timedelta(minutes=5),
            "15m": timedelta(minutes=15),
            "1h": timedelta(hours=1),
            "4h": timedelta(hours=4),
            "1d": timedelta(days=1),
        }
        step = step_map.get(timeframe, timedelta(days=1))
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


class _MemoryDataProvider(DataProviderInterface):
    def __init__(self, data: dict[str, list[OHLCV]]) -> None:
        self._data = data

    @property
    def name(self) -> str:
        return "memory"

    async def get_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> list[OHLCV]:
        return [
            b
            for b in self._data.get(timeframe, [])
            if start <= b.timestamp <= end
        ]

    async def get_latest_price(self, symbol: str) -> float:
        for bars in self._data.values():
            if bars:
                return bars[-1].close
        return 0.0

    async def get_quote(self, symbol: str) -> dict:
        price = await self.get_latest_price(symbol)
        return {"symbol": symbol, "price": price}

    def supported_markets(self) -> list[str]:
        return ["us_equity", "india_equity", "forex", "precious_metals"]

    async def get_fundamentals(self, symbol: str) -> dict:
        return {}


# ---------------------------------------------------------------------------
# 1. Registry & Config Validation
# ---------------------------------------------------------------------------


def test_registry_contains_all_13_strategies():
    registry = StrategyRegistry.default()
    expected = {
        "ema_crossover",
        "sma_crossover",
        "vwap",
        "rsi",
        "macd_crossover",
        "supertrend",
        "breakout",
        "pullback",
        "opening_range_breakout",
        "support_resistance",
        "volume_breakout",
        "trend_following",
        "mean_reversion",
    }
    assert set(registry.list_types()) == expected
    for name in expected:
        inst = registry.create(name)
        assert isinstance(inst, BaseStrategy)
        assert inst.strategy_id


def test_invalid_configs_and_params_rejected():
    with pytest.raises(ValueError, match="empty"):
        StrategyConfig(name="   ")
    with pytest.raises(ValueError, match="Unsupported primary_timeframe"):
        StrategyConfig(name="bad_tf", primary_timeframe="3m")
    with pytest.raises(ValueError, match="larger than"):
        StrategyConfig(name="bad_mtf", primary_timeframe="1h", higher_timeframe="1h")
    with pytest.raises(ValueError, match="larger than"):
        StrategyConfig(name="bad_mtf_rev", primary_timeframe="4h", higher_timeframe="15m")

    with pytest.raises(ValueError):
        EMACrossoverStrategy(fast_period=20, slow_period=10)
    with pytest.raises(ValueError):
        SMACrossoverStrategy(fast_period=50, slow_period=20)
    with pytest.raises(ValueError):
        RSIStrategy(oversold=75.0, overbought=70.0)
    with pytest.raises(ValueError):
        MACDCrossoverStrategy(fast=26, slow=12, signal=9)
    with pytest.raises(ValueError):
        BreakoutStrategy(lookback=1)
    with pytest.raises(ValueError):
        MeanReversionStrategy(rsi_oversold=70.0, rsi_overbought=60.0)

    registry = StrategyRegistry.default()
    with pytest.raises(KeyError):
        registry.create("nonexistent_strategy")


def test_direction_permissions_and_market_filtering():
    closes = [100.0] * 15 + [100.0 + i * 2.0 for i in range(1, 20)]
    bars = _make_bars(closes, symbol="RELIANCE.NS", timeframe="1d")

    cfg_no_long = StrategyConfig(
        name="ema_short_only",
        markets=["india_equity"],
        primary_timeframe="1d",
        allow_long=False,
        allow_short=True,
        params={"fast_period": 3, "slow_period": 8},
    )
    strat = EMACrossoverStrategy(cfg_no_long)
    signals = strat.generate_signals(bars, market="india_equity")
    assert all(s.action != StrategyAction.ENTRY_LONG for s in signals)

    us_signals = strat.generate_signals(bars, market="us_equity")
    assert all(s.action == StrategyAction.HOLD for s in us_signals)


# ---------------------------------------------------------------------------
# 2. Signal Correctness Across All 13 Strategies (Long, Short, Exit, Config)
# ---------------------------------------------------------------------------


def test_ema_and_sma_crossover_long_short_and_exit():
    # Downward drift -> strong rally -> sharp decline triggers both crossovers
    closes = (
        [120.0 - i * 0.8 for i in range(15)]
        + [108.0 + i * 2.5 for i in range(1, 18)]
        + [150.0 - i * 3.0 for i in range(1, 18)]
    )
    bars = _make_bars(closes, timeframe="1d")

    for cls in (EMACrossoverStrategy, SMACrossoverStrategy):
        strat = cls(
            StrategyConfig(
                name=f"{cls.strategy_type}_test",
                primary_timeframe="1d",
                params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
            )
        )
        sigs = strat.generate_signals(bars)
        actions = [s.action for s in sigs]
        assert StrategyAction.ENTRY_LONG in actions
        assert any(
            a in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT} for a in actions
        )
        long_sig = next(s for s in sigs if s.action == StrategyAction.ENTRY_LONG)
        assert long_sig.stop_loss_price is not None and long_sig.stop_loss_price < bars[0].close + 50
        assert long_sig.take_profit_price is not None and long_sig.take_profit_price > long_sig.stop_loss_price
        assert long_sig.reasons


def test_vwap_crossover_and_trend_modes_long_and_short():
    # Single NSE intraday session starting at 09:30 IST (04:00 UTC)
    # Warm up atr_period=3 below VWAP first, cross above VWAP -> ENTRY_LONG, then dump below VWAP
    start = datetime(2025, 1, 6, 4, 0, tzinfo=UTC)
    closes = (
        [102.0, 101.0, 100.0, 99.0, 98.5]
        + [102.5, 105.0, 107.0, 108.5]
        + [101.0, 97.0, 94.0]
    )
    vols = [500.0] * 5 + [5_000.0] * 4 + [4_000.0] * 3
    bars = _make_bars(
        closes,
        symbol="TCS.NS",
        timeframe="15m",
        start=start,
        volumes=vols,
        spread=0.3,
    )

    vwap_cross = VWAPStrategy(
        StrategyConfig(
            name="vwap_cross",
            primary_timeframe="15m",
            params={"mode": "crossover", "atr_period": 3},
        )
    )
    cross_sigs = vwap_cross.generate_signals(bars)
    cross_actions = [s.action for s in cross_sigs]
    assert StrategyAction.ENTRY_LONG in cross_actions
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT, StrategyAction.INVALIDATE}
        for a in cross_actions
    )

    # Also test a fresh crossover sequence cleanly starting above VWAP then dropping below for short
    short_closes = [100.0, 100.5, 101.0, 101.5, 97.0, 94.0]
    short_bars = _make_bars(short_closes, symbol="TCS.NS", timeframe="15m", start=start, spread=0.3)
    assert any(
        s.action == StrategyAction.ENTRY_SHORT
        for s in vwap_cross.generate_signals(short_bars)
    )

    vwap_trend = VWAPStrategy(
        StrategyConfig(
            name="vwap_trend",
            primary_timeframe="15m",
            params={"mode": "trend", "ema_fast": 2, "ema_slow": 4, "atr_period": 3},
        )
    )
    trend_sigs = vwap_trend.generate_signals(bars)
    assert any(
        s.action in {StrategyAction.ENTRY_LONG, StrategyAction.ENTRY_SHORT}
        for s in trend_sigs
    )


def test_rsi_overbought_oversold_and_divergence():
    # Deep selloff then sharp rebound -> oversold long; then vertical spike -> overbought short
    closes = (
        [100.0 - i * 2.5 for i in range(12)]
        + [72.0 + i * 3.0 for i in range(1, 16)]
        + [117.0 - i * 3.5 for i in range(1, 10)]
    )
    bars = _make_bars(closes, timeframe="1d")
    strat = RSIStrategy(
        StrategyConfig(
            name="rsi_test",
            primary_timeframe="1d",
            params={
                "period": 5,
                "oversold": 30.0,
                "overbought": 70.0,
                "exit_level": 50.0,
                "enable_divergence": False,
                "atr_period": 5,
            },
        )
    )
    sigs = strat.generate_signals(bars)
    actions = [s.action for s in sigs]
    assert StrategyAction.ENTRY_LONG in actions
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT} for a in actions
    )

    # Construct explicit bullish divergence sequence:
    # Two distinct local troughs where second trough makes lower close (88 < 90)
    # after a sharper drop earlier -> higher RSI at second low
    div_closes = [
        110.0, 109.0, 108.0, 106.0, 103.0, 99.0, 95.0, 90.0,  # sharp fall to pivot 1 (90)
        94.0, 98.0, 100.0, 99.5, 97.5, 95.5, 93.0, 88.5,      # slower drift to lower pivot 2 (88.5)
        91.5, 94.0,
    ]
    div_bars = _make_bars(div_closes, timeframe="1d", spread=0.2)
    div_strat = RSIStrategy(
        StrategyConfig(
            name="rsi_div",
            primary_timeframe="1d",
            params={
                "period": 5,
                "oversold": 15.0,  # tighten OB/OS so divergence carries the entry check cleanly
                "overbought": 85.0,
                "enable_divergence": True,
                "divergence_lookback": 12,
                "atr_period": 5,
            },
        )
    )
    div_sigs = div_strat.generate_signals(div_bars)
    assert any(
        s.action == StrategyAction.ENTRY_LONG for s in div_sigs
    )


def test_macd_crossover_long_short():
    closes = (
        [100.0 - i * 0.6 for i in range(15)]
        + [91.0 + i * 2.0 for i in range(1, 20)]
        + [129.0 - i * 2.2 for i in range(1, 20)]
    )
    bars = _make_bars(closes, timeframe="1d")
    strat = MACDCrossoverStrategy(
        StrategyConfig(
            name="macd_test",
            primary_timeframe="1d",
            params={"fast": 4, "slow": 9, "signal": 3, "atr_period": 5},
        )
    )
    sigs = strat.generate_signals(bars)
    actions = [s.action for s in sigs]
    assert StrategyAction.ENTRY_LONG in actions
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT} for a in actions
    )


def test_supertrend_long_short_flip():
    # Start in a clear downtrend so Supertrend initializes bearish (-1),
    # then reverse sharply upward (+1) and finally break down (-1).
    closes = (
        [135.0 - i * 3.0 for i in range(12)]
        + [99.0 + i * 3.5 for i in range(1, 16)]
        + [151.0 - i * 4.5 for i in range(1, 16)]
    )
    bars = _make_bars(closes, timeframe="1d", spread=0.3)
    strat = SupertrendStrategy(
        StrategyConfig(
            name="supertrend_test",
            primary_timeframe="1d",
            params={"period": 5, "multiplier": 1.5},
        )
    )
    sigs = strat.generate_signals(bars)
    actions = [s.action for s in sigs]
    assert StrategyAction.ENTRY_LONG in actions
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT} for a in actions
    )


def test_breakout_and_volume_breakout():
    # Consolidation in [98..102], then upside breakout with volume surge, then crash below range
    closes = (
        [100.0, 101.0, 99.0, 100.5, 99.5, 101.2, 98.8, 100.2, 100.0, 99.8]
        + [106.0, 109.0, 111.0]
        + [99.0, 94.0, 91.0]
    )
    low_vols = [1_000.0] * 10 + [1_100.0] * 6  # no spike
    high_vols = [1_000.0] * 10 + [3_500.0, 3_500.0, 3_500.0, 3_000.0, 3_000.0, 3_000.0]

    bars_low_vol = _make_bars(closes, timeframe="1d", volumes=low_vols, spread=0.2)
    bars_high_vol = _make_bars(closes, timeframe="1d", volumes=high_vols, spread=0.2)

    bo = BreakoutStrategy(
        StrategyConfig(
            name="bo_test",
            primary_timeframe="1d",
            params={"lookback": 6, "atr_period": 5, "volume_confirm": False},
        )
    )
    bo_sigs = bo.generate_signals(bars_low_vol)
    assert any(s.action == StrategyAction.ENTRY_LONG for s in bo_sigs)
    assert any(
        s.action in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT}
        for s in bo_sigs
    )

    vbo = VolumeBreakoutStrategy(
        StrategyConfig(
            name="vbo_test",
            primary_timeframe="1d",
            params={"lookback": 6, "volume_period": 6, "min_volume_ratio": 2.0, "atr_period": 5},
        )
    )
    assert all(
        s.action not in {StrategyAction.ENTRY_LONG, StrategyAction.ENTRY_SHORT}
        for s in vbo.generate_signals(bars_low_vol)
    )
    assert any(
        s.action == StrategyAction.ENTRY_LONG
        for s in vbo.generate_signals(bars_high_vol)
    )


def test_pullback_strategy_entry_and_invalidation():
    # Establish strong uptrend -> shallow pullback near fast EMA -> bullish resume -> sharp crash
    closes = (
        [100.0 + i * 1.5 for i in range(18)]     # up to 125.5
        + [124.5, 123.0, 122.0]                  # pullback towards EMAs
        + [126.0, 128.0]                         # resume higher
        + [118.0, 110.0, 102.0]                  # trend breaks down
    )
    bars = _make_bars(closes, timeframe="1d", spread=0.3)
    strat = PullbackStrategy(
        StrategyConfig(
            name="pullback_test",
            primary_timeframe="1d",
            params={
                "ema_fast": 4,
                "ema_slow": 8,
                "trend_sma": 12,
                "pullback_tolerance_atr": 1.2,
                "atr_period": 5,
            },
        )
    )
    sigs = strat.generate_signals(bars)
    actions = [s.action for s in sigs]
    assert StrategyAction.ENTRY_LONG in actions
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.INVALIDATE, StrategyAction.ENTRY_SHORT}
        for a in actions
    )


def test_opening_range_breakout_intraday_long_short():
    start = datetime(2025, 1, 7, 9, 15, tzinfo=UTC)
    # First 2 bars form OR [98.5 .. 101.5]; bar 2 breaks above; later breaks below
    bars = [
        OHLCV(
            symbol="INFY.NS",
            timestamp=start + timedelta(minutes=15 * i),
            open=op,
            high=hi,
            low=lo,
            close=cl,
            volume=2000.0,
            timeframe="15m",
            source="synthetic",
        )
        for i, (op, hi, lo, cl) in enumerate([
            (100.0, 101.2, 99.0, 100.5),
            (100.5, 101.4, 98.8, 100.2),
            (100.4, 103.0, 100.1, 102.8),  # upside breakout of OR high 101.4
            (102.8, 103.5, 102.0, 103.1),
            (102.0, 102.1, 97.5, 98.0),    # failure below OR low 98.8
            (98.0, 98.4, 96.5, 97.0),
        ])
    ]
    strat = OpeningRangeStrategy(
        StrategyConfig(
            name="orb_test",
            primary_timeframe="15m",
            params={"opening_bars": 2, "atr_period": 3},
        )
    )
    sigs = strat.generate_signals(bars)
    actions = [s.action for s in sigs]
    assert sigs[0].action == StrategyAction.HOLD
    assert sigs[1].action == StrategyAction.HOLD
    assert actions[2] == StrategyAction.ENTRY_LONG
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.INVALIDATE, StrategyAction.ENTRY_SHORT}
        for a in actions[3:]
    )

    # Downside opening range breakdown on a fresh session -> ENTRY_SHORT
    short_orb = [
        OHLCV(
            symbol="INFY.NS",
            timestamp=start + timedelta(minutes=15 * i),
            open=op,
            high=hi,
            low=lo,
            close=cl,
            volume=2000.0,
            timeframe="15m",
            source="synthetic",
        )
        for i, (op, hi, lo, cl) in enumerate([
            (100.0, 101.2, 99.0, 100.1),
            (100.1, 101.0, 99.1, 99.5),
            (99.5, 99.6, 97.5, 98.0),
        ])
    ]
    assert any(s.action == StrategyAction.ENTRY_SHORT for s in strat.generate_signals(short_orb))


def test_support_and_resistance_bounce_and_breakout():
    # Oscillate repeatedly between support ~95 and resistance ~105 so pivot S/R clusters form,
    # then bounce from support and break out above resistance.
    closes = (
        [100.0, 96.0, 95.0, 96.5, 101.0, 104.5, 105.0, 104.0, 99.5, 95.5, 95.0, 96.0, 100.5, 104.8, 105.2, 103.5]
        + [99.0, 95.2, 97.2]   # touch near support 95 & bounce bullishly
        + [102.0, 106.8, 109.0]  # breakout above resistance 105
    )
    bars = _make_bars(closes, timeframe="1d", spread=0.3)

    bounce_strat = SupportResistanceStrategy(
        StrategyConfig(
            name="sr_bounce",
            primary_timeframe="1d",
            params={
                "mode": "bounce",
                "lookback": 20,
                "pivot_window": 1,
                "zone_atr_mult": 1.0,
                "atr_period": 5,
            },
        )
    )
    bounce_sigs = bounce_strat.generate_signals(bars)
    assert any(s.action == StrategyAction.ENTRY_LONG for s in bounce_sigs)

    breakout_strat = SupportResistanceStrategy(
        StrategyConfig(
            name="sr_breakout",
            primary_timeframe="1d",
            params={
                "mode": "breakout",
                "lookback": 20,
                "pivot_window": 1,
                "zone_atr_mult": 0.5,
                "atr_period": 5,
            },
        )
    )
    bo_sigs = breakout_strat.generate_signals(bars)
    assert any(s.action == StrategyAction.ENTRY_LONG for s in bo_sigs)


def test_trend_following_and_mean_reversion_strategies():
    # Steady persistent rally (high ADX) -> trend_following triggers long
    trend_closes = (
        [100.0] * 12
        + [100.0 + i * 2.2 for i in range(1, 22)]
        + [146.0 - i * 3.0 for i in range(1, 15)]
    )
    trend_bars = _make_bars(trend_closes, timeframe="1d", spread=0.4)
    tf = TrendFollowingStrategy(
        StrategyConfig(
            name="tf_test",
            primary_timeframe="1d",
            params={"ema_fast": 3, "ema_slow": 8, "adx_period": 5, "min_adx": 20.0, "atr_period": 5},
        )
    )
    tf_sigs = tf.generate_signals(trend_bars)
    assert any(s.action == StrategyAction.ENTRY_LONG for s in tf_sigs)

    # Choppy mean-reverting range (low ADX) with sharp dip below lower BB + oversold RSI, then bounce
    mr_closes = (
        [100.0, 101.0, 99.0, 100.5, 99.5, 100.8, 99.2, 100.4, 99.6, 100.2, 99.8, 100.0]
        + [94.5, 92.0, 96.5, 100.5, 106.5]
    )
    mr_bars = _make_bars(mr_closes, timeframe="1d", spread=0.3)
    mr = MeanReversionStrategy(
        StrategyConfig(
            name="mr_test",
            primary_timeframe="1d",
            params={
                "bb_period": 8,
                "bb_std": 1.5,
                "rsi_period": 5,
                "rsi_oversold": 35.0,
                "rsi_overbought": 65.0,
                "adx_period": 5,
                "max_adx": 45.0,
                "atr_period": 5,
            },
        )
    )
    mr_sigs = mr.generate_signals(mr_bars)
    actions = [s.action for s in mr_sigs]
    assert StrategyAction.ENTRY_LONG in actions
    assert any(
        a in {StrategyAction.EXIT_LONG, StrategyAction.ENTRY_SHORT, StrategyAction.INVALIDATE}
        for a in actions
    )


# ---------------------------------------------------------------------------
# 3. Duplicate Suppression, Warm-up Safety & Determinism
# ---------------------------------------------------------------------------


def test_duplicate_signal_suppression():
    # Sharp trend transition followed by continued up bars should NOT emit multiple ENTRY_LONGs
    closes = [100.0] * 12 + [100.0 + i * 2.0 for i in range(1, 20)]
    bars = _make_bars(closes, timeframe="1d")
    strat = TrendFollowingStrategy(
        StrategyConfig(
            name="dup_check",
            primary_timeframe="1d",
            params={"ema_fast": 3, "ema_slow": 8, "adx_period": 5, "min_adx": 15.0},
        )
    )
    sigs = strat.generate_signals(bars)
    entry_longs = [s for s in sigs if s.action == StrategyAction.ENTRY_LONG]
    assert len(entry_longs) == 1

    # Also explicit state test: same setup bar re-evaluated in active long state holds
    state = StrategyState(active_direction="long")
    held = strat.evaluate_bar(bars, state=state)
    assert held.action == StrategyAction.HOLD


def test_warmup_short_history_and_flat_bars_return_safe_hold():
    registry = StrategyRegistry.default()
    short_bars = _make_bars([100.0, 101.0], timeframe="1d")
    flat_bars = _make_bars([100.0] * 30, timeframe="1d", spread=0.0, volumes=[0.0] * 30)

    for stype in registry.list_types():
        strat = registry.create(stype)
        sig_short = strat.evaluate_bar(short_bars)
        assert sig_short.action == StrategyAction.HOLD
        assert sig_short.reasons

        sig_flat = strat.evaluate_bar(flat_bars)
        assert sig_flat.action == StrategyAction.HOLD
        for v in sig_flat.evidence.values():
            if isinstance(v, float):
                assert math.isfinite(v)


# ---------------------------------------------------------------------------
# 4. Multi-Timeframe Alignment & No-Lookahead Proof
# ---------------------------------------------------------------------------


def test_closed_higher_timeframe_bars_prevents_future_candle_leakage():
    day1 = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    day2 = datetime(2025, 1, 3, 0, 0, tzinfo=UTC)
    htf_bars = _make_bars([100.0, 120.0], timeframe="1d", start=day1)

    # Decision made at 2025-01-03 10:00 UTC -> day1 closed at 2025-01-03 00:00 UTC (visible);
    # day2 opens at 2025-01-03 00:00 UTC and does NOT close until 2025-01-04 00:00 UTC (hidden!).
    visible = closed_higher_timeframe_bars(
        htf_bars, datetime(2025, 1, 3, 10, 0, tzinfo=UTC), higher_timeframe="1d"
    )
    assert [b.timestamp for b in visible] == [day1]

    # Exact close boundary for day2 is visible
    visible_exact = closed_higher_timeframe_bars(
        htf_bars, datetime(2025, 1, 4, 0, 0, tzinfo=UTC), higher_timeframe="1d"
    )
    assert [b.timestamp for b in visible_exact] == [day1, day2]


@pytest.mark.parametrize(
    ("ltf", "htf", "ltf_step", "htf_step"),
    [
        ("1h", "1d", timedelta(hours=1), timedelta(days=1)),
        ("15m", "1h", timedelta(minutes=15), timedelta(hours=1)),
        ("5m", "15m", timedelta(minutes=5), timedelta(minutes=15)),
    ],
)
def test_multitimeframe_zero_lookahead_and_determinism(ltf, htf, ltf_step, htf_step):
    start = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    # Build enough HTF and LTF bars for warm-up and crossovers
    htf_closes = [100.0 + i * 1.2 for i in range(25)]
    htf_bars = _make_bars(htf_closes, timeframe=htf, start=start, step=htf_step)

    ltf_closes = [99.0 + i * 0.4 for i in range(60)]
    ltf_bars = _make_bars(ltf_closes, timeframe=ltf, start=start, step=ltf_step)

    strat = EMACrossoverStrategy(
        StrategyConfig(
            name=f"mtf_{ltf}_{htf}",
            primary_timeframe=ltf,
            higher_timeframe=htf,
            params={"fast_period": 3, "slow_period": 8, "atr_period": 5},
        )
    )

    run1 = strat.generate_signals(ltf_bars, higher_timeframe_bars=htf_bars)
    run2 = strat.generate_signals(ltf_bars, higher_timeframe_bars=htf_bars)
    assert run1 == run2  # Determinism

    # Causal prefix check: wildly mutate the final unclosed/future LTF and HTF bars
    mutated_ltf = list(ltf_bars[:35]) + _make_bars(
        [10.0] * 25,
        timeframe=ltf,
        start=ltf_bars[35].timestamp,
        step=ltf_step,
    )
    cutoff_htf = ltf_bars[34].timestamp + ltf_step
    closed_idx = len(closed_higher_timeframe_bars(htf_bars, cutoff_htf, higher_timeframe=htf))
    mutated_htf = list(htf_bars[:closed_idx]) + _make_bars(
        [10.0] * (len(htf_bars) - closed_idx),
        timeframe=htf,
        start=htf_bars[closed_idx].timestamp,
        step=htf_step,
    )

    prefixed = strat.generate_signals(mutated_ltf, higher_timeframe_bars=mutated_htf)
    assert prefixed[:35] == run1[:35]


# ---------------------------------------------------------------------------
# 5. YAML & StrategyEngine Integration
# ---------------------------------------------------------------------------


def test_yaml_builtin_example_and_engine_loading():
    repo_root = Path(__file__).resolve().parents[3]
    example_yaml = repo_root / "config" / "examples" / "strategy_trend_mtf.yaml"
    definition = parse_strategy(example_yaml)
    assert definition.strategy_type == "ema_crossover"
    assert definition.higher_timeframe == "1d"

    engine = StrategyEngine()
    loaded = engine.load_strategy(example_yaml)
    assert isinstance(loaded, EMACrossoverStrategy)
    assert "ema_crossover_mtf" in engine.strategy_names

    # Legacy rule-based YAML still loads and evaluates alongside built-in strategies
    legacy_def = parse_strategy_from_dict({
        "name": "legacy_rsi",
        "rules": [{
            "name": "buy",
            "entry_conditions": [{"type": "indicator", "name": "rsi", "timeframe": "1d", "op": "<", "value": 30}],
            "exit_conditions": [],
        }],
    })
    legacy_strat = engine.load_from_definition(legacy_def)
    assert isinstance(legacy_strat, YAMLStrategy)


def test_backtest_engine_integration_for_all_13_strategies():
    closes = (
        [100.0, 99.0, 98.0, 99.0, 100.0, 98.5, 97.0, 96.5, 98.0, 100.0]
        + [102.0 + i * 1.5 for i in range(25)]
        + [138.0 - i * 2.0 for i in range(15)]
    )
    bars = _make_bars(closes, timeframe="1d", spread=0.5)
    bt = BacktestEngine(
        initial_capital=100_000.0,
        commission_pct=0.001,
        slippage_pct=0.0005,
        spread_pct=0.0005,
    )
    registry = StrategyRegistry.default()
    for stype in registry.list_types():
        strat = registry.create(stype)
        res = bt.run(
            bars,
            strategy_fn=strat.to_backtest_fn(),
            strategy_name=stype,
            timeframe="1d",
        )
        assert res.strategy_name == stype
        assert len(res.equity_curve) == len(bars) + 1
        assert math.isfinite(res.metrics.total_return)


@pytest.mark.asyncio
async def test_run_backtest_with_builtin_strategy_and_mtf_yaml(tmp_path: Path):
    start = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    htf_bars = _make_bars(
        [95.0 + i * 1.2 for i in range(30)],
        symbol="AAPL",
        timeframe="1d",
        start=start,
    )
    ltf_bars = _make_bars(
        [94.0 + i * 0.6 for i in range(90)],
        symbol="AAPL",
        timeframe="1h",
        start=start,
    )
    provider = _MemoryDataProvider({"1d": htf_bars, "1h": ltf_bars})
    state = RuntimeState()

    res1 = await run_backtest(
        symbol="AAPL",
        timeframe="1h",
        start=start,
        end=ltf_bars[-1].timestamp,
        data_provider=provider,
        strategy="ema_crossover",
        strategy_params={"fast_period": 5, "slow_period": 12},
        market="us_equity",
        commission_pct=0.001,
        slippage_pct=0.001,
        state=state,
    )
    assert res1["strategy_name"] == "ema_crossover"
    assert res1["costs"]["commission_pct"] == 0.001
    assert "metrics" in res1

    yaml_file = tmp_path / "mtf_ema.yaml"
    yaml_file.write_text(
        """
name: mtf_ema_test
strategy_type: ema_crossover
timeframe: 1h
higher_timeframe: 1d
params:
  fast_period: 4
  slow_period: 10
""",
        encoding="utf-8",
    )
    res2 = await run_backtest(
        symbol="AAPL",
        timeframe="1h",
        start=start,
        end=ltf_bars[-1].timestamp,
        data_provider=provider,
        strategy_yaml=yaml_file,
        market="us_equity",
        state=state,
    )
    assert res2["strategy_name"] == "mtf_ema_test"
    assert res2["metrics"]["total_trades"] >= 0
