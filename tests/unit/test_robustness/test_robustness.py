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
