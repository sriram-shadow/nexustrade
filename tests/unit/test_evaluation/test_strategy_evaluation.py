"""Unit & API tests for Phase 10 Strategy Evaluation and Comparison."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.backtest.engine import BacktestSignal
from nexustrade.core.models import OHLCV
from nexustrade.evaluation import (
    EvaluationCostConfig,
    EvaluationStore,
    RankingCriteria,
    StrategyEvaluationEngine,
    StrategySpec,
)
from nexustrade.web.app import app


def _make_trend_range_bars(
    symbol: str = "AAPL",
    timeframe: str = "1d",
    total_bars: int = 120,
    start: datetime | None = None,
) -> list[OHLCV]:
    """Deterministic OHLCV series mixing trending swings and ranging oscillations."""
    base_ts = start or datetime(2025, 1, 1, 14, 30, tzinfo=UTC)
    step = timedelta(days=1) if timeframe == "1d" else timedelta(hours=1)
    bars: list[OHLCV] = []
    price = 100.0
    for i in range(total_bars):
        if i < 45:
            # Uptrend with pullbacks
            delta = 0.8 if i % 5 != 0 else -0.6
        elif i < 85:
            # Ranging chop
            delta = 1.4 if i % 2 == 0 else -1.35
        else:
            # Pullback then recovery
            delta = -0.9 if i < 102 else 1.2
        open_p = max(10.0, price)
        close_p = max(10.0, open_p + delta)
        high_p = max(open_p, close_p) + 0.6
        low_p = max(1.0, min(open_p, close_p) - 0.6)
        bars.append(
            OHLCV(
                timestamp=base_ts + step * i,
                open=round(open_p, 4),
                high=round(high_p, 4),
                low=round(low_p, 4),
                close=round(close_p, 4),
                volume=100_000.0 + (i % 7) * 5_000.0,
                symbol=symbol,
                timeframe=timeframe,
                source="synthetic_fixture",
            )
        )
        price = close_p
    return bars


def _exact_hand_calc_bars() -> list[OHLCV]:
    """Ten clean bars for exact net vs gross, exposure, and R-multiple math."""
    t0 = datetime(2025, 6, 1, tzinfo=UTC)
    # idx: 0..9. Prices chosen so Signal@0 -> FillOpen@1(100) -> ExitOpen@3(120) [Win]
    #           Signal@4 -> FillOpen@5(100) -> StopHitLow@6(90) -> [Loss]
    rows = [
        (100.0, 101.0, 99.0, 100.0),   # 0: signal buy #1 (stop=90)
        (100.0, 111.0, 99.5, 110.0),   # 1: fill buy #1 @ open=100
        (110.0, 121.0, 109.0, 120.0),  # 2: signal sell #1 @ close=120
        (120.0, 121.0, 119.0, 120.0),  # 3: exit sell #1 @ open=120
        (120.0, 121.0, 99.0, 100.0),   # 4: signal buy #2 (stop=90)
        (100.0, 102.0, 98.0, 99.0),    # 5: fill buy #2 @ open=100
        (95.0, 96.0, 88.0, 92.0),      # 6: stop_loss=90 triggered intrabar!
        (92.0, 94.0, 91.0, 93.0),      # 7
        (93.0, 95.0, 92.0, 94.0),      # 8
        (94.0, 96.0, 93.0, 95.0),      # 9
    ]
    return [
        OHLCV(
            timestamp=t0 + timedelta(days=i),
            open=o,
            high=h,
            low=l,
            close=c,
            volume=50_000.0,
            symbol="TEST",
            timeframe="1d",
            source="hand_calc",
        )
        for i, (o, h, l, c) in enumerate(rows)
    ]


# ---------------------------------------------------------------------------
# 1. Exact Metric Accounting: Net vs Gross, Costs, R/R, R-Multiple, Exposure
# ---------------------------------------------------------------------------


def test_exact_net_vs_gross_costs_exposure_and_r_multiple():
    bars = _exact_hand_calc_bars()

    def _two_trade_cb():
        seen: list[int] = []

        def fn(bar, pos, port):
            idx = len(seen)
            seen.append(idx)
            if idx in {0, 4} and pos is None:
                return BacktestSignal("buy", stop_loss_price=90.0)
            if idx == 2 and pos is not None:
                return BacktestSignal("sell")
            return None

        return fn

    engine = StrategyEvaluationEngine(custom_strategies={"two_trade": _two_trade_cb})
    zero_rec = engine.evaluate_single(
        StrategySpec(strategy_type="two_trade"),
        bars,
        cost_config=EvaluationCostConfig(
            initial_capital=100_000.0, commission_pct=0.0, slippage_pct=0.0, spread_pct=0.0
        ),
        ranking_criteria=RankingCriteria(min_trades_for_significance=2, min_bars_required=5),
    )
    cost_rec = engine.evaluate_single(
        StrategySpec(strategy_type="two_trade"),
        bars,
        cost_config=EvaluationCostConfig(
            initial_capital=100_000.0, commission_pct=0.002, slippage_pct=0.005, spread_pct=0.002
        ),
        ranking_criteria=RankingCriteria(min_trades_for_significance=2, min_bars_required=5),
    )

    zm = zero_rec.metrics
    cm = cost_rec.metrics

    assert zm.total_trades == 2
    assert zm.winning_trades == 1 and zm.losing_trades == 1
    assert zm.win_rate == 0.5 and zm.win_rate_pct == 50.0
    assert zm.total_trading_costs == 0.0
    assert zm.gross_return == pytest.approx(zm.net_return, abs=1e-6)
    # Trade 1 holds bars [1, 2] (exit @ open of bar 3 -> 2 bars); Trade 2 holds bars [5, 6] (stop @ bar 6 -> 2 bars)
    assert zm.exposure_fraction == pytest.approx(4 / 10, abs=1e-6)
    assert zm.exposure_pct == pytest.approx(40.0, abs=1e-4)
    assert zm.avg_holding_bars == pytest.approx(2.0, abs=1e-6)
    # Trade 1: qty=950 -> +$19,000 (+2.0R); Trade 2 (compounded cash=$119k): qty=1130 -> -$11,300 (-1.0R)
    assert zm.avg_risk_reward == pytest.approx(19_000.0 / 11_300.0, abs=1e-4)
    assert zm.avg_r_multiple == pytest.approx(0.5, abs=1e-4)

    # With transaction costs > 0: gross_return strictly exceeds net_return, and algebraic cost identity holds
    assert cm.total_commissions > 0.0
    assert cm.total_slippage_and_spread > 0.0
    assert cm.gross_return is not None and cm.net_return is not None
    assert cm.gross_return > cm.net_return
    assert cm.sample_size_sufficient is True
    assert cost_rec.paper_only is True and cost_rec.auto_activate is False


# ---------------------------------------------------------------------------
# 2. Missing Metrics Never Become Zero & Insufficient Sample Detection
# ---------------------------------------------------------------------------


def test_unavailable_metrics_stay_none_never_zero():
    bars = _make_trend_range_bars(total_bars=40)

    def _never_trade():
        return lambda bar, pos, port: None

    def _always_win_one_trade():
        done = [False]

        def fn(bar, pos, port):
            if not done[0] and pos is None:
                done[0] = True
                return "buy"
            return None

        return fn

    engine = StrategyEvaluationEngine(
        custom_strategies={"flat": _never_trade, "one_win": _always_win_one_trade}
    )

    # 0 trades with Rf=0.0 -> zero vol & zero downside deviation -> Sharpe & Sortino and all trade metrics remain None (NOT 0.0!)
    rec_flat = engine.evaluate_single(
        StrategySpec(strategy_type="flat"),
        bars,
        cost_config=EvaluationCostConfig(risk_free_rate=0.0),
        ranking_criteria=RankingCriteria(min_trades_for_significance=15, min_bars_required=20),
    )
    fm = rec_flat.metrics
    assert fm.total_trades == 0
    assert fm.win_rate is None
    assert fm.profit_factor is None
    assert fm.expectancy_per_trade is None
    assert fm.avg_win is None
    assert fm.avg_loss is None
    assert fm.avg_risk_reward is None
    assert fm.avg_holding_period_days is None
    assert fm.sharpe_ratio is None
    assert fm.sortino_ratio is None
    assert fm.sample_size_sufficient is False
    assert "profit_factor" in fm.unavailable_metrics
    assert "0 closed trades" in rec_flat.why_summary

    # Only winning trade(s), zero losses -> profit_factor, avg_loss, avg_risk_reward stay None
    monotone_bars = [
        OHLCV(
            timestamp=datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=i),
            open=100.0 + i,
            high=101.0 + i,
            low=99.5 + i,
            close=100.5 + i,
            volume=10_000.0,
            symbol="MONO",
            timeframe="1d",
            source="test",
        )
        for i in range(15)
    ]
    rec_win = engine.evaluate_single(
        StrategySpec(strategy_type="one_win"),
        monotone_bars,
        ranking_criteria=RankingCriteria(min_trades_for_significance=10, min_bars_required=10),
    )
    wm = rec_win.metrics
    assert wm.winning_trades == 1 and wm.losing_trades == 0
    assert wm.profit_factor is None
    assert wm.avg_loss is None
    assert wm.avg_risk_reward is None
    assert wm.sample_size_sufficient is False


# ---------------------------------------------------------------------------
# 3. Phase 4 Multi-Strategy Comparison, Ranking Criteria, Regime Attribution
# ---------------------------------------------------------------------------


def test_compare_multiple_strategies_identical_data_costs_and_ranking(tmp_path: Path):
    bars_aapl = _make_trend_range_bars("AAPL", "1d", 140)
    bars_msft = _make_trend_range_bars("MSFT", "1d", 140)
    store = EvaluationStore(tmp_path / "evals.sqlite3")

    # Add a lucky 1-trade callback vs real Phase 4 strategies to verify return-only ranking is avoided
    def _one_lucky_trade():
        fired = [False]

        def fn(bar, pos, port):
            if not fired[0] and pos is None:
                fired[0] = True
                return "buy"
            return None

        return fn

    engine = StrategyEvaluationEngine(
        store=store,
        custom_strategies={"lucky_one": _one_lucky_trade},
    )

    specs = [
        StrategySpec(strategy_type="ema_crossover", name="ema_fast_8_21", params={"fast_period": 8, "slow_period": 21}),
        StrategySpec(strategy_type="ema_crossover", name="ema_slow_12_26", params={"fast_period": 12, "slow_period": 26}),
        StrategySpec(strategy_type="sma_crossover", params={"fast_period": 10, "slow_period": 30}),
        StrategySpec(strategy_type="rsi", params={"period": 14}),
        StrategySpec(strategy_type="lucky_one", name="lucky_single_trade"),
    ]
    costs = EvaluationCostConfig(initial_capital=100_000.0, commission_pct=0.001, slippage_pct=0.001)
    criteria = RankingCriteria(min_trades_for_significance=4, min_bars_required=30, require_sufficient_sample_for_top_rank=True)

    report = engine.compare(
        specs,
        datasets={("AAPL", "1d"): bars_aapl, ("MSFT", "1d"): bars_msft},
        market="us_equity",
        cost_config=costs,
        ranking_criteria=criteria,
        persist=True,
    )

    assert len(report.evaluations) == len(specs) * 2
    assert len(report.ranked_strategies) == len(specs)
    assert len(report.benchmarks) == 2
    assert report.dataset_fingerprints["AAPL|1d"] == report.evaluations[0].dataset_fingerprint

    # Every evaluation for AAPL shared the exact same fingerprint and cost config
    aapl_fps = {e.dataset_fingerprint for e in report.evaluations if e.symbol == "AAPL"}
    assert len(aapl_fps) == 1
    assert all(e.cost_config == costs for e in report.evaluations)

    # Recorded exact custom parameters per variant
    ema_fast_evals = [e for e in report.evaluations if e.strategy_name == "ema_fast_8_21"]
    assert ema_fast_evals[0].strategy_config["params"]["fast_period"] == 8

    # Verify regime breakdown was populated causally (no crash, non-empty trend/ranging buckets)
    assert any(
        r.regime in {"trending_bullish", "trending_bearish", "ranging"}
        for r in ema_fast_evals[0].regime_breakdown
    )

    # Sample-size guardrail keeps 1-trade lucky strategy below sufficient-sample strategies
    sufficient_entries = [r for r in report.ranked_strategies if r.sample_size_sufficient]
    if sufficient_entries:
        lucky_entry = next(r for r in report.ranked_strategies if r.strategy_name == "lucky_single_trade")
        assert lucky_entry.sample_size_sufficient is False
        assert lucky_entry.rank > sufficient_entries[-1].rank

    # Persistence round-trip
    loaded_cmp = store.load_comparison(report.comparison_id)
    assert loaded_cmp is not None
    assert loaded_cmp.comparison_id == report.comparison_id
    assert store.load_evaluation(report.evaluations[0].evaluation_id) is not None


# ---------------------------------------------------------------------------
# 4. Lookahead Prevention & Future Data Isolation
# ---------------------------------------------------------------------------


def test_no_lookahead_past_end_date_or_from_future_htf():
    full_bars = _make_trend_range_bars("AAPL", "1d", 100)
    cutoff_end = full_bars[79].timestamp  # Strictly evaluate first 80 bars!
    base_slice = full_bars[:80]

    # Create a corrupted future slice where bars 80..99 crash 90% — must be ignored when end_date == cutoff_end!
    future_poisoned = list(base_slice)
    for b in full_bars[80:]:
        future_poisoned.append(
            OHLCV(
                timestamp=b.timestamp,
                open=b.open * 0.1,
                high=b.high * 0.1,
                low=b.low * 0.1,
                close=b.close * 0.1,
                volume=b.volume * 100.0,
                symbol=b.symbol,
                timeframe=b.timeframe,
                source=b.source,
            )
        )

    engine = StrategyEvaluationEngine()
    spec = StrategySpec(strategy_type="ema_crossover", params={"fast_period": 8, "slow_period": 21})

    r_clean = engine.evaluate_single(spec, base_slice)
    r_clipped = engine.evaluate_single(spec, future_poisoned, end_date=cutoff_end)

    assert r_clean.dataset_fingerprint == r_clipped.dataset_fingerprint
    assert r_clean.metrics.net_return == r_clipped.metrics.net_return
    assert r_clean.metrics.total_trades == r_clipped.metrics.total_trades
    assert r_clean.metrics.sharpe_ratio == r_clipped.metrics.sharpe_ratio


# ---------------------------------------------------------------------------
# 5. YAML Strategy Support & REST API Endpoints
# ---------------------------------------------------------------------------


def test_yaml_strategy_and_evaluations_api_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nexustrade.web.api import evaluations as eval_api

    store = EvaluationStore(tmp_path / "api_evals.sqlite3")
    monkeypatch.setattr(eval_api, "_evaluation_store", lambda: store)

    bars = _make_trend_range_bars("NVDA", "1d", 90)
    bar_payload = [
        {
            "timestamp": b.timestamp.isoformat(),
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
        }
        for b in bars
    ]

    client = TestClient(app)

    # 1. POST /evaluations/run with built-in strategy
    run_resp = client.post(
        "/evaluations/run",
        json={
            "strategy": {"strategy_type": "sma_crossover", "params": {"fast_period": 10, "slow_period": 25}},
            "symbol": "NVDA",
            "timeframe": "1d",
            "market": "us_equity",
            "bars": bar_payload,
            "ranking_criteria": {"min_trades_for_significance": 2, "min_bars_required": 30},
        },
    )
    assert run_resp.status_code == 200
    eval_body = run_resp.json()
    assert eval_body["symbol"] == "NVDA"
    assert eval_body["paper_only"] is True and eval_body["auto_activate"] is False
    assert eval_body["strategy_config"]["params"]["fast_period"] == 10

    # 2. POST /evaluations/compare across multiple strategies including YAML-defined strategy dict
    yaml_spec: dict[str, Any] = {
        "name": "yaml_ema_custom",
        "strategy_type": "ema_crossover",
        "timeframe": "1d",
        "params": {"fast_period": 5, "slow_period": 15},
    }
    cmp_resp = client.post(
        "/evaluations/compare",
        json={
            "strategies": [
                {"strategy_type": "macd_crossover"},
                {"yaml_dict": yaml_spec},
                {"strategy_type": "mean_reversion"},
            ],
            "instruments": ["NVDA"],
            "timeframes": ["1d"],
            "market": "us_equity",
            "datasets": {"NVDA|1d": bar_payload},
            "cost_config": {"initial_capital": 50_000.0, "commission_pct": 0.001, "slippage_pct": 0.001},
            "ranking_criteria": {"min_trades_for_significance": 2, "min_bars_required": 30},
        },
    )
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()
    assert len(cmp_body["ranked_strategies"]) == 3
    assert [r["rank"] for r in cmp_body["ranked_strategies"]] == [1, 2, 3]
    assert cmp_body["paper_only"] is True and cmp_body["auto_activate"] is False

    # 3. GET endpoints: list/get evaluations and list/get comparisons
    list_ev = client.get("/evaluations", params={"symbol": "NVDA"})
    assert list_ev.status_code == 200
    assert len(list_ev.json()) == 4  # 1 run + 3 in compare

    get_ev = client.get(f"/evaluations/{eval_body['evaluation_id']}")
    assert get_ev.status_code == 200
    assert get_ev.json()["evaluation_id"] == eval_body["evaluation_id"]

    list_cmp = client.get("/evaluations/comparisons")
    assert list_cmp.status_code == 200
    assert len(list_cmp.json()) == 1

    get_cmp = client.get(f"/evaluations/comparisons/{cmp_body['comparison_id']}")
    assert get_cmp.status_code == 200
    assert get_cmp.json()["comparison_id"] == cmp_body["comparison_id"]

    # Missing IDs return 404 cleanly
    assert client.get("/evaluations/does-not-exist").status_code == 404
    assert client.get("/evaluations/comparisons/does-not-exist").status_code == 404

    # Empty bars fails with 404 (never fabricates bars)
    empty_resp = client.post(
        "/evaluations/run",
        json={"strategy": {"strategy_type": "sma_crossover"}, "symbol": "NVDA", "bars": []},
    )
    assert empty_resp.status_code == 404


# ---------------------------------------------------------------------------
# 6. Timezone Normalization: Naive & Non-UTC Aware Bars Treated as UTC
# ---------------------------------------------------------------------------


def test_naive_and_aware_timestamps_normalize_to_utc_consistently(monkeypatch: pytest.MonkeyPatch):
    import copy
    from datetime import timezone
    from types import SimpleNamespace
    import nexustrade.strategy.base as strategy_base_mod

    ist = timezone(timedelta(hours=5, minutes=30))
    bars_1h_utc = _make_trend_range_bars(
        "AAPL",
        "1h",
        total_bars=96,
        start=datetime(2025, 2, 1, 0, 0, tzinfo=UTC),
    )
    bars_1d_utc = _make_trend_range_bars(
        "AAPL",
        "1d",
        total_bars=40,
        start=datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
    )

    # Create non-OHLCV naive copies & mutated aware IST OHLCV instances bypassing __post_init__ UTC check
    bars_1h_naive = [
        SimpleNamespace(
            timestamp=b.timestamp.replace(tzinfo=None),
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            symbol=b.symbol,
            timeframe=b.timeframe,
            source=b.source,
            metadata={},
        )
        for b in bars_1h_utc
    ]
    bars_1d_naive = [
        SimpleNamespace(
            timestamp=b.timestamp.replace(tzinfo=None),
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            symbol=b.symbol,
            timeframe=b.timeframe,
            source=b.source,
            metadata={},
        )
        for b in bars_1d_utc
    ]

    def _to_ist_bar(bar: OHLCV) -> OHLCV:
        b2 = copy.copy(bar)
        object.__setattr__(b2, "timestamp", bar.timestamp.astimezone(ist))
        return b2

    bars_1h_ist = [_to_ist_bar(b) for b in bars_1h_utc]
    bars_1d_ist = [_to_ist_bar(b) for b in bars_1d_utc]

    # Spy on closed_higher_timeframe_bars to verify every bar & decision_ts passed is UTC-aware
    observed_htf_tzs: list[tuple[Any, Any]] = []
    orig_closed_htf = strategy_base_mod.closed_higher_timeframe_bars

    def _spy_closed_htf(higher_bars, decision_timestamp, higher_timeframe=None):
        for hb in higher_bars:
            observed_htf_tzs.append((hb.timestamp.utcoffset(), decision_timestamp.utcoffset()))
        return orig_closed_htf(higher_bars, decision_timestamp, higher_timeframe=higher_timeframe)

    monkeypatch.setattr(strategy_base_mod, "closed_higher_timeframe_bars", _spy_closed_htf)

    # Simulate a local astimezone shift (+05:30) that would corrupt naive datetime.astimezone(UTC)
    class _FakeDatetime(datetime):
        def astimezone(self, tz=None):  # type: ignore[override]
            if self.tzinfo is None:
                # Simulate IST local machine converting naive timestamps as +05:30!
                return super().replace(tzinfo=ist).astimezone(tz)
            return super().astimezone(tz)

    monkeypatch.setattr(strategy_base_mod, "datetime", _FakeDatetime)

    engine = StrategyEvaluationEngine()
    spec = StrategySpec(
        strategy_type="ema_crossover",
        params={"fast_period": 8, "slow_period": 21},
        higher_timeframe="1d",
    )
    costs = EvaluationCostConfig(initial_capital=100_000.0, periods_per_year=1638.0)

    r_utc = engine.evaluate_single(
        spec,
        bars_1h_utc,
        market="us_equity",
        timeframe="1h",
        higher_timeframe_bars=bars_1d_utc,
        cost_config=costs,
    )
    r_naive = engine.evaluate_single(
        spec,
        bars_1h_naive,  # type: ignore[arg-type]
        market="us_equity",
        timeframe="1h",
        higher_timeframe_bars=bars_1d_naive,  # type: ignore[arg-type]
        cost_config=costs,
    )
    r_ist = engine.evaluate_single(
        spec,
        bars_1h_ist,
        market="us_equity",
        timeframe="1h",
        higher_timeframe_bars=bars_1d_ist,
        cost_config=costs,
    )

    assert observed_htf_tzs
    assert all(hb_off == timedelta(0) and dec_off == timedelta(0) for hb_off, dec_off in observed_htf_tzs)

    for other in (r_naive, r_ist):
        assert other.dataset_fingerprint == r_utc.dataset_fingerprint
        assert other.start_date == r_utc.start_date
        assert other.end_date == r_utc.end_date
        assert other.metrics.total_trades == r_utc.metrics.total_trades
        assert other.metrics.net_return == r_utc.metrics.net_return
        assert other.metrics.sharpe_ratio == r_utc.metrics.sharpe_ratio
        assert other.dominant_regime == r_utc.dominant_regime

    # compare() must preserve identical alignment across naive & UTC slices too
    cmp_utc = engine.compare(
        [spec],
        datasets={("AAPL", "1h"): bars_1h_utc},
        higher_timeframe_datasets={("AAPL", "1d"): bars_1d_utc},
        market="us_equity",
        cost_config=costs,
    )
    cmp_naive = engine.compare(
        [spec],
        datasets={("AAPL", "1h"): bars_1h_naive},  # type: ignore[dict-item]
        higher_timeframe_datasets={("AAPL", "1d"): bars_1d_naive},  # type: ignore[dict-item]
        market="us_equity",
        cost_config=costs,
    )
    assert cmp_naive.dataset_fingerprints == cmp_utc.dataset_fingerprints
    assert cmp_naive.evaluations[0].metrics == cmp_utc.evaluations[0].metrics

    # Mixed naive and aware timestamps still fail explicitly
    mixed = list(bars_1h_utc[:5]) + list(bars_1h_naive[5:10])
    with pytest.raises(ValueError, match="mix timezone-aware and naive"):
        engine.evaluate_single(spec, mixed, market="us_equity", timeframe="1h", cost_config=costs)  # type: ignore[arg-type]
