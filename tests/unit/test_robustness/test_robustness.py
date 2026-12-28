"""Unit & API tests for Phase 11 Robustness & Out-of-Sample Testing."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.core.models import OHLCV
from nexustrade.evaluation import EvaluationCostConfig, StrategySpec
from nexustrade.robustness import (
    CostStressConfig,
    CostStressScenario,
    ParameterSensitivityConfig,
    RobustnessConfig,
    RobustnessStore,
    RobustnessTester,
    RobustnessVerdict,
    SplitConfig,
    WalkForwardConfig,
)
from nexustrade.web.app import app


def _make_bars(
    symbol: str = "AAPL",
    timeframe: str = "1d",
    total_bars: int = 180,
    start: datetime | None = None,
) -> list[OHLCV]:
    """Deterministic OHLCV series mixing uptrends, ranging chop, and pullbacks."""
    base_ts = start or datetime(2024, 1, 1, 14, 30, tzinfo=UTC)
    step = timedelta(days=1) if timeframe == "1d" else timedelta(hours=1)
    bars: list[OHLCV] = []
    price = 100.0
    for i in range(total_bars):
        phase = i % 60
        if phase < 25:
            delta = 1.0 if i % 4 != 0 else -0.5
        elif phase < 45:
            delta = 1.2 if i % 2 == 0 else -1.15
        else:
            delta = -0.8 if i % 3 != 0 else 0.7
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
                volume=100_000.0 + (i % 9) * 4_000.0,
                symbol=symbol,
                timeframe=timeframe,
                source="synthetic_fixture",
            )
        )
        price = close_p
    return bars


# ---------------------------------------------------------------------------
# 1. Chronological IS/OOS Split & Zero Leakage
# ---------------------------------------------------------------------------


def test_is_oos_chronological_split_and_no_oos_leakage():
    bars = _make_bars(total_bars=160)
    tester = RobustnessTester()
    spec = StrategySpec(strategy_type="ema_crossover", params={"fast_period": 8, "slow_period": 21})

    # Ratio split with purge gap=3 bars
    clean_res = tester.run_is_oos(
        spec,
        bars,
        split_config=SplitConfig(in_sample_ratio=0.70, purge_gap_bars=3),
    )
    assert not clean_res.insufficient_history
    assert clean_res.in_sample_bars == 112
    assert clean_res.out_of_sample_bars == 160 - 112 - 3
    assert clean_res.in_sample_record is not None and clean_res.out_of_sample_record is not None
    assert clean_res.in_sample_record.end_date < clean_res.out_of_sample_record.start_date

    # Poison ALL OOS bars with a 90% crash -> IS record & fingerprint must remain identical!
    poisoned = list(bars[:115])
    for b in bars[115:]:
        poisoned.append(
            OHLCV(
                timestamp=b.timestamp,
                open=b.open * 0.1,
                high=b.high * 0.1,
                low=b.low * 0.1,
                close=b.close * 0.1,
                volume=b.volume,
                symbol=b.symbol,
                timeframe=b.timeframe,
                source=b.source,
            )
        )
    poison_res = tester.run_is_oos(
        spec,
        poisoned,
        split_config=SplitConfig(in_sample_ratio=0.70, purge_gap_bars=3),
    )
    assert poison_res.in_sample_record is not None
    assert poison_res.in_sample_record.dataset_fingerprint == clean_res.in_sample_record.dataset_fingerprint
    assert poison_res.in_sample_record.metrics.net_return == clean_res.in_sample_record.metrics.net_return
    assert poison_res.deterioration["net_return_pct"].out_of_sample_value is not None

    # Explicit split_date mode
    cutoff = bars[99].timestamp
    date_res = tester.run_is_oos(
        spec,
        bars,
        split_config=SplitConfig(split_date=cutoff),
    )
    assert date_res.split_mode == "date"
    assert date_res.in_sample_bars == 100
    assert date_res.out_of_sample_bars == 60

    # Insufficient history fails cleanly without inventing records
    tiny_res = tester.run_is_oos(
        spec,
        bars[:10],
        split_config=SplitConfig(min_in_sample_bars=30, min_out_of_sample_bars=15),
    )
    assert tiny_res.insufficient_history is True


# ---------------------------------------------------------------------------
# 2. Walk-Forward Validation (Rolling & Expanding, IS-Only Param Selection)
# ---------------------------------------------------------------------------


def test_walk_forward_rolling_expanding_and_incomplete_trailing_window():
    bars = _make_bars(total_bars=150)
    tester = RobustnessTester()
    spec = StrategySpec(strategy_type="ema_crossover", params={"fast_period": 5, "slow_period": 15})

    # Rolling with train=60, test=25, gap=5:
    # Win 0: train [0:60], test [65:90] (complete)
    # Win 1: train [25:85], test [90:115] (complete)
    # Win 2: train [50:110], test [115:140] (complete)
    # Win 3: train [75:135], test [140:150] (10 < 25 -> incomplete!)
    wf_roll = tester.run_walk_forward(
        spec,
        bars,
        walk_forward_config=WalkForwardConfig(
            mode="rolling",
            train_bars=60,
            test_bars=25,
            purge_gap_bars=5,
            candidate_params=[
                {"fast_period": 5, "slow_period": 15},
                {"fast_period": 8, "slow_period": 21},
            ],
        ),
    )
    assert wf_roll.completed_windows == 3
    assert wf_roll.incomplete_windows == 1
    assert wf_roll.windows[-1].complete is False
    assert wf_roll.windows[-1].incomplete_reason is not None
    for w in wf_roll.windows[:3]:
        assert w.train_end < w.test_start
        assert w.selection_basis == "train_multi_criteria_rank"

    # Poisoning test window 0 MUST NOT change window 0's selected_params (chosen strictly on train!)
    poisoned_w0 = list(bars)
    for i in range(65, 90):
        b = poisoned_w0[i]
        poisoned_w0[i] = OHLCV(
            timestamp=b.timestamp,
            open=b.open * 0.2,
            high=b.high * 0.2,
            low=b.low * 0.2,
            close=b.close * 0.2,
            volume=b.volume,
            symbol=b.symbol,
            timeframe=b.timeframe,
            source=b.source,
        )
    wf_poison = tester.run_walk_forward(
        spec,
        poisoned_w0,
        walk_forward_config=WalkForwardConfig(
            mode="rolling",
            train_bars=60,
            test_bars=25,
            purge_gap_bars=5,
            candidate_params=[
                {"fast_period": 5, "slow_period": 15},
                {"fast_period": 8, "slow_period": 21},
            ],
        ),
    )
    assert wf_poison.windows[0].selected_params == wf_roll.windows[0].selected_params
    assert wf_poison.windows[0].train_fingerprint == wf_roll.windows[0].train_fingerprint

    # Expanding mode keeps train_start anchored at bar 0
    wf_exp = tester.run_walk_forward(
        spec,
        bars,
        walk_forward_config=WalkForwardConfig(mode="expanding", train_bars=60, test_bars=30),
    )
    assert wf_exp.completed_windows == 3
    assert all(w.train_start == bars[0].timestamp.isoformat() for w in wf_exp.windows)
    assert wf_exp.windows[1].train_bars > wf_exp.windows[0].train_bars

    # Insufficient history produces 0 completed windows with explicit warning
    wf_tiny = tester.run_walk_forward(
        spec,
        bars[:20],
        walk_forward_config=WalkForwardConfig(train_bars=60, test_bars=20),
    )
    assert wf_tiny.completed_windows == 0
    assert wf_tiny.window_consistency_label == "insufficient_data"


# ---------------------------------------------------------------------------
# 3. Parameter Sensitivity (Handles Invalid Combos & IS-Only Selection)
# ---------------------------------------------------------------------------


def test_parameter_sensitivity_handles_invalid_combos_and_is_only():
    bars = _make_bars(total_bars=150)
    tester = RobustnessTester()
    spec = StrategySpec(strategy_type="ema_crossover")

    # Grid includes invalid fast>=slow pairs (15, 10) and (15, 15) — must record error without crashing
    ps = tester.run_parameter_sensitivity(
        spec,
        bars,
        ParameterSensitivityConfig(
            param_grid={"fast_period": [5, 15], "slow_period": [10, 15, 25]},
            stability_metric="net_return_pct",
        ),
    )
    assert ps.total_combinations == 6
    assert ps.failed_combinations >= 2
    assert ps.valid_combinations == ps.total_combinations - ps.failed_combinations
    assert ps.best_params is not None
    assert ps.stability_label in {"stable", "moderate", "fragile", "insufficient_data"}

    # Guardrail against runaway grids
    with pytest.raises(ValueError, match="max_combinations"):
        tester.run_parameter_sensitivity(
            spec,
            bars,
            ParameterSensitivityConfig(
                param_grid={"fast_period": [3, 4, 5], "slow_period": [10, 15, 20]},
                max_combinations=4,
            ),
        )


# ---------------------------------------------------------------------------
# 4. Transaction-Cost & Slippage Stress Testing
# ---------------------------------------------------------------------------


def test_cost_stress_detects_break_even_breach():
    # Frequent small positive trades that turn negative when costs rise!
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(40):
        # Gentle +0.6% alternating move so low costs profit, high slippage loses
        if i % 2 == 0:
            o, c = px, px * 1.006
        else:
            o, c = px, px * 1.001
        bars.append(
            OHLCV(
                timestamp=t0 + timedelta(days=i),
                open=o,
                high=max(o, c) + 0.1,
                low=min(o, c) - 0.1,
                close=c,
                volume=50_000.0,
                symbol="COST",
                timeframe="1d",
                source="stress_test",
            )
        )
        px = c

    def _scalp():
        def fn(bar, pos, port):
            return "buy" if pos is None else "sell"

        return fn

    tester = RobustnessTester(custom_strategies={"scalp": _scalp})
    cs = tester.run_cost_stress(
        StrategySpec(strategy_type="scalp"),
        bars,
        base_cost_config=EvaluationCostConfig(commission_pct=0.0, slippage_pct=0.0, spread_pct=0.0),
        cost_stress_config=CostStressConfig(
            scenarios=[
                CostStressScenario(name="zero", commission_pct=0.0, slippage_pct=0.0, spread_pct=0.0),
                CostStressScenario(name="high", commission_pct=0.005, slippage_pct=0.005, spread_pct=0.002),
            ]
        ),
    )
    assert cs.scenarios[0].profitable is True
    assert cs.scenarios[1].profitable is False
    assert cs.break_even_breached is True
    assert cs.first_unprofitable_scenario == "high"
    assert cs.cost_sensitivity_drop_pct is not None and cs.cost_sensitivity_drop_pct > 0.0


# ---------------------------------------------------------------------------
# 5. Full Pipeline, Bootstrap CI Reproducibility, Regime, & Timezone Safety
# ---------------------------------------------------------------------------


def test_full_robustness_evaluate_is_reproducible_and_timezone_safe(tmp_path: Path):
    bars_utc = _make_bars(total_bars=180)
    ist = timezone(timedelta(hours=5, minutes=30))

    def _to_naive(b: OHLCV) -> Any:
        return SimpleNamespace(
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

    def _to_ist(b: OHLCV) -> OHLCV:
        b2 = copy.copy(b)
        object.__setattr__(b2, "timestamp", b.timestamp.astimezone(ist))
        return b2

    store = RobustnessStore(tmp_path / "rob.sqlite3")
    tester = RobustnessTester(store=store)
    spec = StrategySpec(strategy_type="ema_crossover", params={"fast_period": 8, "slow_period": 21})
    rob_cfg = RobustnessConfig(
        split=SplitConfig(in_sample_ratio=0.7),
        walk_forward=WalkForwardConfig(mode="rolling", train_bars=60, test_bars=30),
        parameter_sensitivity=ParameterSensitivityConfig(
            param_grid={"fast_period": [5, 8], "slow_period": [20, 26]},
            use_in_sample_only=True,
        ),
        min_trades_for_significance=5,
        bootstrap_samples=200,
        bootstrap_seed=99,
    )

    r1 = tester.evaluate(spec, bars_utc, market="us_equity", robustness_config=rob_cfg)
    r2 = tester.evaluate(spec, [_to_naive(b) for b in bars_utc], market="us_equity", robustness_config=rob_cfg)  # type: ignore[arg-type]
    r3 = tester.evaluate(spec, [_to_ist(b) for b in bars_utc], market="us_equity", robustness_config=rob_cfg)

    assert r1.dataset_fingerprint == r2.dataset_fingerprint == r3.dataset_fingerprint
    assert r1.statistical_diagnostics.confidence_intervals == r2.statistical_diagnostics.confidence_intervals
    assert r1.parameter_sensitivity is not None and r1.parameter_sensitivity.evaluated_on == "in_sample"
    assert r1.regime_robustness is not None
    assert r1.paper_only is True and r1.auto_activate is False
    assert r1.verdict in set(RobustnessVerdict)

    # SQLite round-trip
    loaded = store.load_report(r1.report_id)
    assert loaded is not None
    assert loaded.report_id == r1.report_id
    assert len(store.list_reports(symbol="AAPL")) == 3


# ---------------------------------------------------------------------------
# 6. REST API Endpoints & Error Handling
# ---------------------------------------------------------------------------


def test_robustness_api_endpoints_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nexustrade.web.api import robustness as rob_api

    store = RobustnessStore(tmp_path / "api_rob.sqlite3")
    monkeypatch.setattr(rob_api, "_robustness_store", lambda: store)

    bars = _make_bars("NVDA", "1d", 140)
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

    # 1. POST /robustness/evaluate
    ev = client.post(
        "/robustness/evaluate",
        json={
            "strategy": {"strategy_type": "ema_crossover", "params": {"fast_period": 8, "slow_period": 21}},
            "symbol": "NVDA",
            "timeframe": "1d",
            "market": "us_equity",
            "bars": bar_payload,
            "robustness_config": {"min_trades_for_significance": 5, "bootstrap_samples": 100},
        },
    )
    assert ev.status_code == 200
    r1_id = ev.json()["report_id"]
    assert ev.json()["paper_only"] is True and ev.json()["auto_activate"] is False

    # 2. POST /robustness/walk-forward
    wf = client.post(
        "/robustness/walk-forward",
        json={
            "strategy": {"strategy_type": "sma_crossover", "params": {"fast_period": 8, "slow_period": 20}},
            "symbol": "NVDA",
            "timeframe": "1d",
            "market": "us_equity",
            "bars": bar_payload,
            "walk_forward_config": {"mode": "rolling", "train_bars": 50, "test_bars": 25},
        },
    )
    assert wf.status_code == 200
    r2_id = wf.json()["report_id"]
    assert wf.json()["walk_forward"]["completed_windows"] >= 1

    # 3. POST /robustness/parameter-sensitivity
    ps = client.post(
        "/robustness/parameter-sensitivity",
        json={
            "strategy": {"strategy_type": "ema_crossover"},
            "symbol": "NVDA",
            "timeframe": "1d",
            "market": "us_equity",
            "bars": bar_payload,
            "parameter_sensitivity_config": {
                "param_grid": {"fast_period": [5, 8], "slow_period": [20, 26]},
            },
        },
    )
    assert ps.status_code == 200
    assert ps.json()["parameter_sensitivity"]["total_combinations"] == 4

    # 4. POST /robustness/cost-stress
    cs = client.post(
        "/robustness/cost-stress",
        json={
            "strategy": {"strategy_type": "ema_crossover", "params": {"fast_period": 8, "slow_period": 21}},
            "symbol": "NVDA",
            "timeframe": "1d",
            "market": "us_equity",
            "bars": bar_payload,
        },
    )
    assert cs.status_code == 200
    assert len(cs.json()["cost_stress"]["scenarios"]) == 4

    # 5. POST /robustness/compare + GET list/detail endpoints
    cmp_r = client.post("/robustness/compare", json={"report_ids": [r1_id, r2_id]})
    assert cmp_r.status_code == 200
    cid = cmp_r.json()["comparison_id"]
    assert len(cmp_r.json()["entries"]) == 2
    assert cmp_r.json()["paper_only"] is True and cmp_r.json()["auto_activate"] is False

    assert len(client.get("/robustness", params={"symbol": "NVDA"}).json()) == 4
    assert client.get(f"/robustness/{r1_id}").status_code == 200
    assert len(client.get("/robustness/comparisons").json()) == 1
    assert client.get(f"/robustness/comparisons/{cid}").status_code == 200

    # Error handling
    assert client.get("/robustness/missing-id").status_code == 404
    assert client.get("/robustness/comparisons/missing-id").status_code == 404
    assert client.post("/robustness/compare", json={"report_ids": ["missing"]}).status_code == 404
    assert client.post(
        "/robustness/evaluate",
        json={"strategy": {"strategy_type": "ema_crossover"}, "symbol": "NVDA", "bars": []},
    ).status_code == 404


# ---------------------------------------------------------------------------
# 7. Independent Review Regressions: Warm-up History, HTF Causality, Regime Thresholds
# ---------------------------------------------------------------------------


def test_oos_warmup_initializes_state_and_excludes_warmup_trades():
    # 70 IS bars + 25 OOS bars (with 5-bar purge gap = 100 bars total).
    # The stateful strategy tries to BUY immediately on bar 0 (warm-up) AND again after
    # seeing >= 60 bars. Without warm-up, the 25-bar OOS window could NEVER reach >= 60 bars.
    bars = _make_bars("WARM", "1d", 100)
    runs: list[list[datetime]] = []

    def _warmup_probe():
        seen: list[datetime] = []
        runs.append(seen)
        fired_oos = [False]

        def fn(bar, pos, port):
            seen.append(bar.timestamp)
            if len(seen) == 1 and pos is None:
                # Attempted warm-up trade — MUST be suppressed inside OOS test evaluation!
                return "buy"
            if len(seen) == 76 and pos is None and not fired_oos[0]:
                # Fires strictly inside OOS (bar index 76 >= oos_start 75), impossible without warm-up!
                fired_oos[0] = True
                return "buy"
            if len(seen) == 82 and pos is not None:
                return "sell"
            return None

        return fn

    tester = RobustnessTester(custom_strategies={"warmup_probe": _warmup_probe})
    res = tester.run_is_oos(
        StrategySpec(strategy_type="warmup_probe"),
        bars,
        split_config=SplitConfig(in_sample_ratio=0.70, purge_gap_bars=5, min_out_of_sample_bars=15),
        cost_config=EvaluationCostConfig(commission_pct=0.0, slippage_pct=0.0, spread_pct=0.0),
    )

    oos_rec = res.out_of_sample_record
    assert oos_rec is not None
    # OOS window strictly covers bars [75:100] -> 25 bars, NOT 100 bars!
    assert oos_rec.metrics.bars_evaluated == 25
    assert oos_rec.start_date == bars[75].timestamp.isoformat()
    assert oos_rec.end_date == bars[99].timestamp.isoformat()
    # Second run is OOS: saw all 75 preceding warm-up bars + 25 OOS bars = 100 timestamps total
    oos_seen = runs[-1]
    assert len(oos_seen) == 100
    assert oos_seen[0] == bars[0].timestamp
    assert oos_seen[75] == bars[75].timestamp
    # Exactly 1 scored trade (the one signaled inside OOS at bar 75), ZERO warm-up trades!
    assert oos_rec.metrics.total_trades == 1
    assert oos_rec.metrics.exposure_pct is not None and oos_rec.metrics.exposure_pct < 40.0

    # Also prove real Phase 4 indicator strategy works on a short OOS window (< slow_period=30)
    real_res = tester.run_is_oos(
        StrategySpec(strategy_type="ema_crossover", params={"fast_period": 5, "slow_period": 30}),
        _make_bars("EMA", "1d", 105),
        split_config=SplitConfig(in_sample_ratio=0.75, min_out_of_sample_bars=20),
    )
    assert real_res.out_of_sample_record is not None
    assert real_res.out_of_sample_record.metrics.bars_evaluated == 27
    # Without warm-up history, regime indicators (EMA50/ADX14) would leave all 27 bars as warmup_unavailable
    assert real_res.out_of_sample_record.dominant_regime != "warmup_unavailable"


def test_walk_forward_warmup_receives_only_prior_history_and_htf_has_no_future_leak(
    monkeypatch: pytest.MonkeyPatch,
):
    import nexustrade.strategy.base as strategy_base_mod

    bars_1h = _make_bars("MTF", "1h", 140, start=datetime(2025, 1, 5, 0, 0, tzinfo=UTC))
    bars_1d = _make_bars("MTF", "1d", 30, start=datetime(2024, 12, 20, 0, 0, tzinfo=UTC))

    # Spy on actual timestamps passed into BaseStrategy.closed_higher_timeframe_bars
    htf_checks: list[tuple[datetime, datetime]] = []
    orig_closed_htf = strategy_base_mod.closed_higher_timeframe_bars

    def _spy_closed_htf(higher_bars, decision_timestamp, higher_timeframe=None):
        result = orig_closed_htf(higher_bars, decision_timestamp, higher_timeframe=higher_timeframe)
        for hb in result:
            htf_checks.append((hb.timestamp, decision_timestamp))
        return result

    monkeypatch.setattr(strategy_base_mod, "closed_higher_timeframe_bars", _spy_closed_htf)

    # Track per-window seen timestamps with a spy callback
    window_seen: list[list[datetime]] = []

    def _wf_spy():
        seen: list[datetime] = []
        window_seen.append(seen)

        def fn(bar, pos, port):
            seen.append(bar.timestamp)
            if len(seen) == 10 and pos is None:
                return "buy"  # Warm-up buy must be suppressed on test windows
            return None

        return fn

    tester_spy = RobustnessTester(custom_strategies={"wf_spy": _wf_spy})
    wf_spy_res = tester_spy.run_walk_forward(
        StrategySpec(strategy_type="wf_spy"),
        bars_1h,
        cost_config=EvaluationCostConfig(periods_per_year=1638.0),
        walk_forward_config=WalkForwardConfig(mode="rolling", train_bars=50, test_bars=25, purge_gap_bars=4),
    )
    assert wf_spy_res.completed_windows >= 2
    for w in wf_spy_res.windows:
        if not w.complete:
            continue
        assert w.test_metrics is not None
        assert w.test_metrics.bars_evaluated == 25
        assert w.test_metrics.total_trades == 0  # Warm-up buy suppressed!
        assert w.train_end < w.test_start
    # Last completed test run saw bar 0 up through its own test_end (never beyond!)
    completed_wins = [w for w in wf_spy_res.windows if w.complete]
    last_w = completed_wins[-1]
    assert window_seen[-1][0] == bars_1h[0].timestamp
    assert window_seen[-1][-1].isoformat() == last_w.test_end
    assert all(ts.isoformat() <= last_w.test_end for ts in window_seen[-1])

    # Run real MTF Phase 4 strategy through walk-forward and assert zero future HTF bars exposed
    tester_mtf = RobustnessTester()
    wf_mtf = tester_mtf.run_walk_forward(
        StrategySpec(
            strategy_type="ema_crossover",
            params={"fast_period": 5, "slow_period": 15},
            higher_timeframe="1d",
        ),
        bars_1h,
        market="us_equity",
        timeframe="1h",
        higher_timeframe_bars=bars_1d,
        cost_config=EvaluationCostConfig(periods_per_year=1638.0),
        walk_forward_config=WalkForwardConfig(
            mode="rolling",
            train_bars=60,
            test_bars=25,
            purge_gap_bars=3,
            candidate_params=[
                {"fast_period": 5, "slow_period": 15},
                {"fast_period": 8, "slow_period": 21},
            ],
        ),
    )
    assert wf_mtf.completed_windows >= 2
    assert htf_checks
    # Every visible daily HTF candle MUST have closed on or before decision_timestamp!
    assert all(hb_ts + timedelta(days=1) <= dec_ts for hb_ts, dec_ts in htf_checks)


def test_regime_robustness_excludes_under_sampled_regimes():
    from nexustrade.evaluation.models import RegimePerformance, StrategyEvaluationRecord
    from nexustrade.robustness.engine import _build_regime_robustness

    def _dummy_record(breakdown: list[RegimePerformance]) -> StrategyEvaluationRecord:
        from nexustrade.evaluation.models import EvaluationMetricsSummary

        return StrategyEvaluationRecord(
            evaluation_id="eval_reg_test",
            evaluated_at=datetime.now(UTC),
            strategy_name="reg_test",
            strategy_type="ema_crossover",
            strategy_id="reg:1",
            symbol="AAPL",
            timeframe="1d",
            start_date="2025-01-01T00:00:00+00:00",
            end_date="2025-06-01T00:00:00+00:00",
            dataset_fingerprint="abc",
            cost_config=EvaluationCostConfig(),
            metrics=EvaluationMetricsSummary(),
            dominant_regime="trending_bullish",
            volatility_regime="normal",
            regime_breakdown=breakdown,
            why_summary="test",
        )

    # 1. Mixture: 2 sufficiently sampled (1 profitable, 1 weak) + 1 under-sampled (3 < 5 trades)
    mix_rec = _dummy_record([
        RegimePerformance(
            regime="trending_bullish", bar_count=60, trades=8, winning_trades=6, losing_trades=2,
            win_rate=0.75, win_rate_pct=75.0, total_pnl=1200.0, profit_factor=2.4, expectancy=150.0,
        ),
        RegimePerformance(
            regime="trending_bearish", bar_count=40, trades=6, winning_trades=2, losing_trades=4,
            win_rate=0.33, win_rate_pct=33.3, total_pnl=-400.0, profit_factor=0.6, expectancy=-66.7,
        ),
        RegimePerformance(
            regime="ranging", bar_count=30, trades=3, winning_trades=3, losing_trades=0,
            win_rate=1.0, win_rate_pct=100.0, total_pnl=500.0, profit_factor=None, expectancy=166.7,
        ),
    ])
    mix_res = _build_regime_robustness(mix_rec, min_regime_trades=5)
    assert mix_res.active_regimes == ["trending_bullish", "trending_bearish"]
    assert mix_res.profitable_regimes == ["trending_bullish"]
    assert mix_res.weak_regimes == ["trending_bearish"]
    assert mix_res.consistency_ratio == pytest.approx(0.5, abs=1e-6)
    ranging_entry = next(e for e in mix_res.regime_entries if e.regime == "ranging")
    assert ranging_entry.trades == 3
    assert ranging_entry.insufficient_sample is True
    assert ranging_entry.consistent_positive is None
    assert any("excluded under-sampled" in w.lower() for w in mix_res.warnings)

    # 2. All regimes under-sampled -> consistency_ratio MUST be None + insufficient-evidence warning
    all_low_rec = _dummy_record([
        RegimePerformance(
            regime="trending_bullish", bar_count=50, trades=2, winning_trades=2, losing_trades=0,
            win_rate=1.0, win_rate_pct=100.0, total_pnl=300.0, profit_factor=None, expectancy=150.0,
        ),
        RegimePerformance(
            regime="ranging", bar_count=40, trades=4, winning_trades=1, losing_trades=3,
            win_rate=0.25, win_rate_pct=25.0, total_pnl=-150.0, profit_factor=0.5, expectancy=-37.5,
        ),
    ])
    low_res = _build_regime_robustness(all_low_rec, min_regime_trades=5)
    assert low_res.active_regimes == []
    assert low_res.profitable_regimes == []
    assert low_res.weak_regimes == []
    assert low_res.consistency_ratio is None
    assert all(e.insufficient_sample is True and e.consistent_positive is None for e in low_res.regime_entries)
    assert any("insufficient evidence" in w.lower() for w in low_res.warnings)
