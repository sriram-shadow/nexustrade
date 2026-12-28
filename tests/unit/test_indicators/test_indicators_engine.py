"""Comprehensive unit and integration tests for the Technical Indicators Engine."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote, TechnicalIndicators
from nexustrade.data.sessions import NSE_REGULAR, US_EQUITY_REGULAR
from nexustrade.indicators import (
    IndicatorEngine,
    IndicatorRegistry,
    IndicatorSpec,
    adx,
    anchored_vwap,
    atr,
    bollinger_bands,
    cci,
    cmf,
    compute_pivot_levels,
    detect_support_resistance_levels,
    donchian_channels,
    ema,
    fibonacci_retracement,
    keltner_channels,
    macd,
    mfi,
    momentum,
    obv,
    parabolic_sar,
    rma,
    roc,
    rolling_fibonacci_levels,
    rolling_pivot_points,
    rsi,
    sma,
    stoch_rsi,
    stochastic,
    supertrend,
    support_resistance,
    true_range,
    volume_ratio,
    volume_sma,
    vwap,
    vwma,
    wma,
)
from nexustrade.runtime.backtest_runner import run_backtest
from nexustrade.runtime.state import RuntimeState
from nexustrade.strategy.conditions import evaluate_condition
from nexustrade.core.models import MarketContext, PortfolioState


def _make_bars(
    prices: list[tuple[float, float, float, float, float]],
    *,
    symbol: str = "AAPL",
    timeframe: str = "1d",
    start: datetime | None = None,
    step: timedelta = timedelta(days=1),
    source: str = "synthetic",
) -> list[OHLCV]:
    base = start or datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
    return [
        OHLCV(
            timestamp=base + i * step,
            open=o,
            high=h,
            low=lo,
            close=c,
            volume=v,
            symbol=symbol,
            timeframe=timeframe,
            source=source,
        )
        for i, (o, h, lo, c, v) in enumerate(prices)
    ]


def _make_wave_bars(
    count: int = 90,
    *,
    symbol: str = "RELIANCE.NS",
    timeframe: str = "1h",
    start: datetime | None = None,
    step: timedelta = timedelta(hours=1),
) -> list[OHLCV]:
    rows: list[tuple[float, float, float, float, float]] = []
    for i in range(count):
        base = 100.0 + i * 0.25 + 4.0 * math.sin(i * 0.35)
        o = base - 0.3
        c = base + (0.6 if i % 3 != 0 else -0.5)
        hi = max(o, c) + 0.8 + (0.2 if i % 5 == 0 else 0.0)
        lo = min(o, c) - 0.7 - (0.2 if i % 4 == 0 else 0.0)
        v = 1000.0 + (i % 7) * 150.0
        rows.append((o, hi, lo, c, v))
    return _make_bars(rows, symbol=symbol, timeframe=timeframe, start=start, step=step)


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Reference Tests
# ---------------------------------------------------------------------------


class TestMovingAveragesAndVolatility:
    def test_sma_ema_wma_vwma_rma_reference_values(self) -> None:
        closes = [10.0, 12.0, 14.0, 16.0, 18.0]
        vols = [100.0, 200.0, 300.0, 400.0, 500.0]

        assert sma(closes, 3) == [None, None, pytest.approx(12.0), pytest.approx(14.0), pytest.approx(16.0)]
        # EMA(3): alpha = 0.5, seed at idx 2 = 12.0, idx 3 = 0.5*16 + 0.5*12 = 14.0, idx 4 = 16.0
        assert ema(closes, 3) == [None, None, pytest.approx(12.0), pytest.approx(14.0), pytest.approx(16.0)]
        # WMA(3) at idx 2: (1*10 + 2*12 + 3*14)/6 = 76/6 = 12.6666667
        assert wma(closes, 3)[2] == pytest.approx(76.0 / 6.0)
        assert wma(closes, 3)[:2] == [None, None]
        # VWMA(3) at idx 2: (10*100 + 12*200 + 14*300) / (100+200+300) = 7600 / 600
        assert vwma(closes, vols, 3)[2] == pytest.approx(7600.0 / 600.0)
        assert vwma(closes, [0.0, 0.0, 0.0, 10.0, 10.0], 3)[2] is None
        # RMA(3) at idx 2 = 12.0, idx 3 = (12*2 + 16)/3 = 40/3
        assert rma(closes, 3)[2] == pytest.approx(12.0)
        assert rma(closes, 3)[3] == pytest.approx(40.0 / 3.0)

    def test_bollinger_donchian_keltner_and_atr(self) -> None:
        bars = _make_bars([
            (10.0, 11.0, 9.0, 10.0, 100.0),
            (10.0, 12.0, 10.0, 12.0, 100.0),
            (12.0, 15.0, 11.0, 14.0, 100.0),  # gap/range = 4.0
            (14.0, 14.0, 11.0, 12.0, 100.0),  # TR = 3.0
        ])
        tr = true_range(bars)
        assert tr == [pytest.approx(2.0), pytest.approx(2.0), pytest.approx(4.0), pytest.approx(3.0)]
        atr2 = atr(bars, period=2)
        assert atr2[:2] == [None, None]
        # Seed ATR(2) at idx 2 = mean(TR[1], TR[2]) = (2+4)/2 = 3.0; idx 3 = (3*1 + 3)/2 = 3.0
        assert atr2[2] == pytest.approx(3.0)
        assert atr2[3] == pytest.approx(3.0)

        bb = bollinger_bands([10.0, 12.0, 14.0, 12.0], period=3, std_dev=2.0)
        assert bb["bb_middle"][2] == pytest.approx(12.0)
        expected_sigma = math.sqrt(((10 - 12) ** 2 + 0 + (14 - 12) ** 2) / 3.0)
        assert bb["bb_upper"][2] == pytest.approx(12.0 + 2.0 * expected_sigma)
        assert bb["bb_lower"][2] == pytest.approx(12.0 - 2.0 * expected_sigma)
        assert bb["bb_percent_b"][2] == pytest.approx(
            (14.0 - (12.0 - 2.0 * expected_sigma)) / (4.0 * expected_sigma)
        )
        assert bb["bb_bandwidth"][2] == pytest.approx((4.0 * expected_sigma) / 12.0)
        # Flat series yields percent_b=None rather than zero-division
        flat_bb = bollinger_bands([10.0, 10.0, 10.0], period=3)
        assert flat_bb["bb_percent_b"][2] is None

        don = donchian_channels(bars, period=3)
        assert don["donchian_upper"][2] == pytest.approx(15.0)
        assert don["donchian_lower"][2] == pytest.approx(9.0)
        assert don["donchian_middle"][2] == pytest.approx(12.0)

        kel = keltner_channels(bars, ema_period=2, atr_period=2, multiplier=1.5)
        assert kel["keltner_middle"][2] is not None
        assert kel["keltner_upper"][2] == pytest.approx(kel["keltner_middle"][2] + 1.5 * 3.0)
        assert kel["keltner_lower"][2] == pytest.approx(kel["keltner_middle"][2] - 1.5 * 3.0)


class TestMomentumAndTrendIndicators:
    def test_rsi_wilder_reference_and_edge_cases(self) -> None:
        # Strictly increasing closes => RSI == 100.0
        up_rsi = rsi([10.0, 11.0, 12.0, 13.0, 14.0], period=3)
        assert up_rsi[:3] == [None, None, None]
        assert up_rsi[3] == pytest.approx(100.0)
        assert up_rsi[4] == pytest.approx(100.0)

        # Flat closes => neutral RSI == 50.0
        flat_rsi = rsi([10.0, 10.0, 10.0, 10.0], period=3)
        assert flat_rsi[3] == pytest.approx(50.0)

        # Mixed: changes [+2, -1, +2], avg_gain = 4/3, avg_loss = 1/3 => RS = 4 => RSI = 80.0
        mixed_rsi = rsi([10.0, 12.0, 11.0, 13.0], period=3)
        assert mixed_rsi[3] == pytest.approx(80.0)

    def test_macd_stochastic_cci_roc_momentum_adx_supertrend_psar(self) -> None:
        closes = [100.0 + i * 0.8 + (1.5 if i % 2 == 0 else -1.0) for i in range(45)]
        bars = _make_wave_bars(50)

        m = macd(closes, fast=3, slow=6, signal=3)
        assert m["macd"][:5] == [None] * 5
        assert m["macd"][5] is not None
        assert m["macd_signal"][:7] == [None] * 7
        assert m["macd_histogram"][7] == pytest.approx(m["macd"][7] - m["macd_signal"][7])

        st = stochastic(bars, k_period=5, smooth_k=3, d_period=3)
        assert st["stoch_k"][-1] is not None and 0.0 <= st["stoch_k"][-1] <= 100.0
        assert st["stoch_d"][-1] is not None

        srsi = stoch_rsi(closes, rsi_period=5, stoch_period=5, smooth_k=3, smooth_d=3)
        assert srsi["stoch_rsi_k"][-1] is not None and 0.0 <= srsi["stoch_rsi_k"][-1] <= 100.0
        assert srsi["stoch_rsi_d"][-1] is not None

        c = cci(bars, period=10)
        assert c[:9] == [None] * 9
        assert c[9] is not None

        assert roc([100.0, 110.0, 121.0], period=1) == [None, pytest.approx(10.0), pytest.approx(10.0)]
        assert momentum([100.0, 105.0, 103.0], period=2) == [None, None, pytest.approx(3.0)]

        adx_res = adx(bars, period=5)
        assert adx_res["plus_di"][:5] == [None] * 5
        assert adx_res["plus_di"][5] is not None
        assert adx_res["adx"][:9] == [None] * 9
        assert adx_res["adx"][9] is not None

        st_res = supertrend(bars, period=5, multiplier=2.0)
        assert st_res["supertrend"][:5] == [None] * 5
        assert st_res["supertrend_direction"][-1] in (-1.0, 1.0)

        psar_res = parabolic_sar(bars)
        assert psar_res["psar"][0] is None
        assert psar_res["psar_direction"][1] in (-1.0, 1.0)
        assert psar_res["psar"][-1] is not None


class TestVolumeVwapPivotsAndLevels:
    def test_vwap_session_reset_and_dst_awareness(self) -> None:
        # US session: 2026-01-05 (EST, 14:30 UTC) and 2026-07-06 (EDT, 13:30 UTC)
        bars = _make_bars(
            [
                (100.0, 102.0, 99.0, 101.0, 100.0),   # day 1 bar 1: TP=100.6667
                (101.0, 105.0, 101.0, 103.0, 300.0),   # day 1 bar 2: TP=103.0
                (200.0, 200.0, 200.0, 200.0, 50.0),    # day 2 resets session VWAP -> 200.0
            ],
            start=datetime(2026, 1, 5, 14, 30, tzinfo=UTC),
            step=timedelta(hours=1),
        )
        bars[2] = replace(bars[2], timestamp=datetime(2026, 7, 6, 13, 30, tzinfo=UTC))

        v = vwap(bars, session=US_EQUITY_REGULAR)
        tp0 = (100.0 + 102.0 + 99.0 + 2.0) / 3.0 if False else (102.0 + 99.0 + 101.0) / 3.0
        tp1 = (105.0 + 101.0 + 103.0) / 3.0
        assert v[0] == pytest.approx(tp0)
        assert v[1] == pytest.approx((tp0 * 100.0 + tp1 * 300.0) / 400.0)
        assert v[2] == pytest.approx(200.0)

        # Zero-volume bars must return None, never zero
        zero_vol = _make_bars([(100.0, 101.0, 99.0, 100.0, 0.0)])
        assert vwap(zero_vol, session=NSE_REGULAR) == [None]

    def test_anchored_vwap_obv_mfi_cmf_volume_ratio(self) -> None:
        anchor = datetime(2026, 1, 6, 14, 30, tzinfo=UTC)
        bars = _make_bars([
            (100.0, 101.0, 99.0, 100.0, 100.0),
            (100.0, 103.0, 100.0, 102.0, 200.0),  # anchor day: TP=(103+100+102)/3=101.6667
            (102.0, 106.0, 101.0, 105.0, 400.0),  # up close
        ])
        avwap = anchored_vwap(bars, anchor)
        assert avwap[0] is None
        tp1 = (103.0 + 100.0 + 102.0) / 3.0
        tp2 = (106.0 + 101.0 + 105.0) / 3.0
        assert avwap[1] == pytest.approx(tp1)
        assert avwap[2] == pytest.approx((tp1 * 200.0 + tp2 * 400.0) / 600.0)

        assert obv(bars) == [0.0, pytest.approx(200.0), pytest.approx(600.0)]
        assert mfi(bars, period=2) == [None, None, pytest.approx(100.0)]
        assert cmf(bars, period=2)[0] is None
        assert cmf(bars, period=2)[1] is not None
        assert volume_sma(bars, period=2)[1] == pytest.approx(150.0)
        assert volume_ratio(bars, period=2)[1] == pytest.approx(200.0 / 150.0)

    def test_pivots_fibonacci_and_causal_support_resistance(self) -> None:
        piv = compute_pivot_levels(110.0, 100.0, 108.0, method="classic")
        assert piv["pp"] == pytest.approx(106.0)
        assert piv["r1"] == pytest.approx(112.0)
        assert piv["s1"] == pytest.approx(102.0)
        assert compute_pivot_levels(110.0, 100.0, 108.0, method="fibonacci")["r2"] == pytest.approx(112.18)
        assert compute_pivot_levels(110.0, 100.0, 108.0, method="camarilla")["r1"] == pytest.approx(108.0 + 11.0 / 12.0)

        bars = _make_wave_bars(20)
        rp = rolling_pivot_points(bars)
        assert rp["pivot_pp"][0] is None
        assert rp["pivot_pp"][1] == pytest.approx(
            (bars[0].high + bars[0].low + bars[0].close) / 3.0
        )

        fib = fibonacci_retracement(200.0, 100.0, direction="up")
        assert fib["fib_0"] == pytest.approx(200.0)
        assert fib["fib_500"] == pytest.approx(150.0)
        assert fib["fib_618"] == pytest.approx(138.2)
        assert fib["fib_1000"] == pytest.approx(100.0)

        rfib = rolling_fibonacci_levels(bars, lookback=10)
        assert rfib["fib_500"][:9] == [None] * 9
        assert rfib["fib_500"][9] is not None

        # Swing high at index 2 (120) confirmed only once index 4 closes (pivot_window=2)
        swing_bars = _make_bars([
            (100, 105, 99, 102, 100),
            (102, 110, 101, 108, 100),
            (108, 120, 107, 115, 100),  # swing high candidate
            (115, 112, 105, 107, 100),
            (107, 109, 98, 104, 100),   # index 4 confirms index 2 swing high
            (104, 106, 92, 96, 100),    # swing low candidate at index 5 (unconfirmed)
            (96, 100, 95, 99, 100),
            (99, 103, 96, 102, 100),    # index 7 confirms index 5 swing low (92)
        ])
        sr = support_resistance(swing_bars, lookback=20, pivot_window=2, cluster_pct=0.005)
        assert sr["nearest_resistance"][3] is None
        assert sr["nearest_resistance"][4] == pytest.approx(120.0)
        assert sr["nearest_support"][6] is None
        assert sr["nearest_support"][7] == pytest.approx(92.0)

        snap = detect_support_resistance_levels(swing_bars, lookback=20, pivot_window=2)
        assert snap["nearest_resistance"] == pytest.approx(120.0)
        assert snap["nearest_support"] == pytest.approx(92.0)


# ---------------------------------------------------------------------------
# 2. Engine Guarantees: Warm-up, Caching, Validation, Zero Lookahead
# ---------------------------------------------------------------------------


class TestIndicatorEngineContracts:
    def test_no_lookahead_and_prefix_invariance_across_all_builtin_indicators(self) -> None:
        bars = _make_wave_bars(75)
        engine = IndicatorEngine()
        specs = [
            IndicatorSpec("sma", {"period": 20}),
            IndicatorSpec("ema", {"period": 21}),
            IndicatorSpec("wma", {"period": 10}),
            IndicatorSpec("vwma", {"period": 10}),
            IndicatorSpec("vwap", {"session": NSE_REGULAR}),
            IndicatorSpec("anchored_vwap", {"anchor": bars[10].timestamp}),
            IndicatorSpec("rsi", {"period": 14}),
            IndicatorSpec("macd", {"fast": 12, "slow": 26, "signal": 9}),
            IndicatorSpec("atr", {"period": 14}),
            IndicatorSpec("bollinger_bands", {"period": 20}),
            IndicatorSpec("adx", {"period": 14}),
            IndicatorSpec("supertrend", {"period": 10, "multiplier": 3.0}),
            IndicatorSpec("stochastic", {"k_period": 14, "smooth_k": 3, "d_period": 3}),
            IndicatorSpec("stoch_rsi", {"rsi_period": 14, "stoch_period": 14}),
            IndicatorSpec("obv"),
            IndicatorSpec("mfi", {"period": 14}),
            IndicatorSpec("cci", {"period": 20}),
            IndicatorSpec("roc", {"period": 10}),
            IndicatorSpec("momentum", {"period": 10}),
            IndicatorSpec("donchian_channels", {"period": 20}),
            IndicatorSpec("keltner_channels", {"ema_period": 20, "atr_period": 10}),
            IndicatorSpec("parabolic_sar"),
            IndicatorSpec("cmf", {"period": 20}),
            IndicatorSpec("volume_ratio", {"period": 20}),
            IndicatorSpec("pivot_points", {"method": "classic"}),
            IndicatorSpec("fibonacci", {"lookback": 30}),
            IndicatorSpec("support_resistance", {"lookback": 40, "pivot_window": 2}),
        ]

        full = engine.compute(bars, specs)
        cutoff = 55
        # Mutate future bars drastically after cutoff to verify zero leakage
        perturbed = list(bars[: cutoff + 1]) + [
            replace(b, open=b.open * 5, high=b.high * 5, low=b.low * 5, close=b.close * 5)
            for b in bars[cutoff + 1 :]
        ]
        truncated_res = engine.compute(bars[: cutoff + 1], specs)
        perturbed_res = engine.compute(perturbed, specs)

        for col, series in full.series.items():
            assert len(series) == len(bars)
            assert series[cutoff] == truncated_res.series[col][cutoff]
            assert series[cutoff] == perturbed_res.series[col][cutoff]

    def test_insufficient_data_validation_and_parameter_customization(self) -> None:
        engine = IndicatorEngine()
        assert engine.compute([]).bar_count == 0
        assert engine.compute_technical_indicators([]) is None

        short = _make_wave_bars(5, symbol="AAPL", timeframe="1d")
        res = engine.compute(short, [IndicatorSpec("sma", {"period": 20}), IndicatorSpec("rsi", {"period": 14})])
        assert res.latest("sma_20") is None
        assert res.latest("rsi") is None

        # Duplicate / invalid / mixed inputs rejected
        dup_bars = [short[0], short[0]]
        with pytest.raises(ValueError, match="duplicate"):
            engine.compute(dup_bars)
        assert engine.compute(dup_bars, [IndicatorSpec("obv")], deduplicate=True).bar_count == 1

        conflicting = [short[0], replace(short[0], close=short[0].close + 1.0)]
        with pytest.raises(ValueError, match="Conflicting"):
            engine.compute(conflicting, [IndicatorSpec("obv")], deduplicate=True)

        with pytest.raises(ValueError, match="one symbol"):
            engine.compute([short[0], replace(short[1], symbol="MSFT")])
        with pytest.raises(ValueError, match="one timeframe"):
            engine.compute([short[0], replace(short[1], timeframe="1h")])

        with pytest.raises(ValueError, match="Duplicate output column"):
            engine.compute(short, [IndicatorSpec("rsi", {"period": 3}), IndicatorSpec("rsi", {"period": 4})])

        # Disambiguated custom parameters work cleanly
        custom = engine.compute(short, [
            IndicatorSpec("rsi", {"period": 2}, output_prefix="rsi_2"),
            IndicatorSpec("rsi", {"period": 3}, output_prefix="rsi_3"),
        ])
        assert custom.latest("rsi_2") is not None and custom.latest("rsi_3") is not None
        assert len(custom.to_rows()) == len(short)

        # Invalid parameters & non-finite inputs fail cleanly
        with pytest.raises(ValueError, match="integer >= 1"):
            sma([1.0, 2.0], period=0)
        with pytest.raises(ValueError, match="smaller than slow"):
            macd([1.0, 2.0], fast=12, slow=6)
        with pytest.raises(ValueError, match="step must not exceed"):
            parabolic_sar(short, step=0.3, max_step=0.2)
        with pytest.raises(ValueError, match="timezone-aware"):
            anchored_vwap(short, datetime(2026, 1, 5))
        with pytest.raises(ValueError, match="Unknown indicator"):
            engine.compute(short, [IndicatorSpec("nonexistent_indicator")])

        # Non-finite series entries produce None instead of propagating NaN/Inf
        nan_sma = sma([10.0, float("nan"), 12.0, 13.0, 14.0], period=2)
        assert nan_sma[1] is None and nan_sma[2] is None
        assert nan_sma[3] == pytest.approx(12.5)
        assert nan_sma[4] == pytest.approx(13.5)

    def test_cache_reuse_extensible_registry_and_multi_timeframe(self) -> None:
        calls = 0

        def _custom_mid(bars, _params):
            nonlocal calls
            calls += 1
            return {"hl2_custom": [(b.high + b.low) / 2.0 for b in bars]}

        reg = IndicatorRegistry.default()
        reg.register("hl2_custom", _custom_mid, description="Midpoint")
        engine = IndicatorEngine(registry=reg)

        nse_15m = _make_wave_bars(40, symbol="RELIANCE.NS", timeframe="15m", step=timedelta(minutes=15))
        nse_1h = _make_wave_bars(60, symbol="RELIANCE.NS", timeframe="1h", step=timedelta(hours=1))

        first = engine.compute(nse_15m, [IndicatorSpec("hl2_custom")])
        second = engine.compute(nse_15m, [IndicatorSpec("hl2_custom")])
        assert calls == 1
        assert first.series == second.series

        mtf = engine.compute_multi_timeframe(
            {"15m": nse_15m, "1h": nse_1h},
            [IndicatorSpec("sma", {"period": 20}), IndicatorSpec("vwap", {"session": NSE_REGULAR})],
        )
        assert set(mtf.keys()) == {"15m", "1h"}
        assert isinstance(mtf["15m"], TechnicalIndicators)
        assert mtf["15m"].sma_20 is not None
        assert "vwap" in mtf["15m"].extra


# ---------------------------------------------------------------------------
# 3. Integration with Strategy Conditions and Backtest Runner
# ---------------------------------------------------------------------------


class _StubProvider(DataProviderInterface):
    def __init__(self, bars: list[OHLCV]) -> None:
        self._bars = bars

    @property
    def name(self) -> str:
        return "stub"

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity"]

    async def get_ohlcv(self, symbol, timeframe, start, end) -> list[OHLCV]:
        return list(self._bars)

    async def get_quote(self, symbol: str) -> Quote:
        raise NotImplementedError


class TestIndicatorIntegration:
    def test_condition_evaluator_resolves_extra_indicators(self) -> None:
        tech = TechnicalIndicators(
            symbol="AAPL",
            timeframe="1d",
            timestamp=datetime(2026, 1, 5, tzinfo=UTC),
            rsi=45.0,
            extra={"vwap": 100.0, "supertrend_direction": 1.0},
        )
        ctx = MarketContext(
            symbol="AAPL",
            current_price=105.0,
            ohlcv={},
            technicals={"1d": tech},
            news=[],
            fundamentals={},
            sentiment_scores=[],
            factor_signals={},
            recent_signals=[],
            memory=[],
            portfolio=PortfolioState(100_000.0, [], 100_000.0, 0.0, 0.0, []),
            config={},
        )
        assert evaluate_condition({"type": "indicator", "name": "supertrend_direction", "timeframe": "1d", "op": "==", "value": 1.0}, ctx, [])
        assert evaluate_condition({"type": "price", "field": "vwap", "timeframe": "1d", "op": ">"}, ctx, [])

    async def test_yaml_backtest_infers_fibonacci_and_accepts_custom_indicator_specs(self, tmp_path) -> None:
        bars = _make_wave_bars(70, symbol="AAPL", timeframe="1d", step=timedelta(days=1))
        yaml_file = tmp_path / "fib_custom_indicator_strat.yaml"
        yaml_file.write_text(
            """
name: fib_custom_indicator
rules:
  - name: indicator_entry
    entry_conditions:
      - type: indicator
        name: fib_618
        timeframe: "1d"
        op: ">"
        value: 0.0
      - type: indicator
        name: rsi_fast
        timeframe: "1d"
        op: ">"
        value: 0.0
    exit_conditions:
      - type: indicator
        name: fib_618
        timeframe: "1d"
        op: "<"
        value: 0.0
""".strip(),
            encoding="utf-8",
        )

        res = await run_backtest(
            symbol="AAPL",
            timeframe="1d",
            start=bars[0].timestamp,
            end=bars[-1].timestamp,
            data_provider=_StubProvider(bars),
            strategy_yaml=yaml_file,
            indicator_specs=[IndicatorSpec("rsi", {"period": 2}, output_prefix="rsi_fast")],
            state=RuntimeState(),
            market="us_equity",
        )
        assert res["strategy_name"] == "fib_custom_indicator"
        assert res["metrics"]["total_trades"] >= 1

    async def test_yaml_strategy_backtest_uses_computed_indicators(self, tmp_path) -> None:
        bars = _make_wave_bars(70, symbol="AAPL", timeframe="1d", step=timedelta(days=1))
        yaml_file = tmp_path / "indicator_strat.yaml"
        yaml_file.write_text(
            """
name: rsi_vwap_trend
rules:
  - name: trend_entry
    entry_conditions:
      - type: price
        field: sma_20
        timeframe: "1d"
        op: ">"
      - type: indicator
        name: supertrend_direction
        timeframe: "1d"
        op: "=="
        value: 1.0
    exit_conditions:
      - type: indicator
        name: supertrend_direction
        timeframe: "1d"
        op: "=="
        value: -1.0
""".strip(),
            encoding="utf-8",
        )

        res = await run_backtest(
            symbol="AAPL",
            timeframe="1d",
            start=bars[0].timestamp,
            end=bars[-1].timestamp,
            data_provider=_StubProvider(bars),
            strategy_yaml=yaml_file,
            state=RuntimeState(),
            market="us_equity",
        )
        assert res["strategy_name"] == "rsi_vwap_trend"
        assert res["metrics"]["observation_periods"] == len(bars)
        assert res["metrics"]["total_trades"] >= 1
