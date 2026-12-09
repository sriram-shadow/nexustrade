import json
from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.backtest.gold_research import (
    donchian_20_10_breakout,
    load_deriv_gold_history,
    run_gold_research,
    sma_20_50_trend,
)
from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.models import OHLCV

pytestmark = pytest.mark.unit


def gold_bars(count=70):
    start = datetime(2026, 12, 1, tzinfo=UTC)
    result = []
    for index in range(count):
        close = 3600 + index * 0.5
        result.append({
            "timestamp": (start + timedelta(minutes=15 * index)).isoformat(),
            "open": close - 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 0.0,
            "symbol": "XAUUSD=X",
            "timeframe": "15m",
            "source": "deriv",
            "metadata": {
                "price_type": "deriv_single_price",
                "quote_type": "single_price",
                "volume_available": False,
            },
        })
    return result


def profile():
    return MarketCostProfile(
        market="precious_metals",
        commission_pct=0.0,
        spread_pct=0.001,
        slippage_pct=0.001,
        quantity_step=0.001,
        minimum_quantity=0.001,
    )


def test_loader_excludes_final_bar_and_reports_gaps_without_filling(tmp_path):
    rows = gold_bars()
    for row in rows[30:]:
        row["timestamp"] = (
            datetime.fromisoformat(row["timestamp"]) + timedelta(minutes=15)
        ).isoformat()
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(rows), encoding="utf-8")

    loaded = load_deriv_gold_history(path)

    assert len(loaded.bars) == len(rows) - 1
    assert loaded.excluded_final_bar is True
    assert loaded.excluded_final_bar_timestamp == datetime.fromisoformat(rows[-1]["timestamp"])
    assert len(loaded.gaps) == 1
    assert loaded.gaps[0].missing_bars == 1
    assert loaded.gaps[0].classification == "short_session_gap"
    assert loaded.bars[29].timestamp < loaded.bars[30].timestamp


def test_loader_can_keep_final_bar_only_when_explicitly_requested(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(gold_bars()), encoding="utf-8")

    loaded = load_deriv_gold_history(path, exclude_last_bar=False)

    assert len(loaded.bars) == 70
    assert loaded.excluded_final_bar is False


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source", "biquote", "provider"),
        ("symbol", "XAUUSD", "symbol"),
        ("timeframe", "1h", "timeframe"),
    ],
)
def test_loader_rejects_mixed_or_wrong_market_data(tmp_path, field, value, message):
    rows = gold_bars()
    rows[10][field] = value
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(rows), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_deriv_gold_history(path)


def test_loader_rejects_unavailable_volume_claim_if_volume_is_nonzero(tmp_path):
    rows = gold_bars()
    rows[5]["volume"] = 12.0
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(rows), encoding="utf-8")

    with pytest.raises(ValueError, match="volume"):
        load_deriv_gold_history(path)


def test_sma_baseline_waits_for_full_lookback():
    history = [
        OHLCV.from_dict(row)
        for row in gold_bars(49)
    ]
    assert sma_20_50_trend(history, False) is None


def test_donchian_baseline_uses_prior_bars_and_needs_21_bars():
    history = [OHLCV.from_dict(row) for row in gold_bars(20)]
    assert donchian_20_10_breakout(history, False) is None


def test_gold_research_returns_two_cost_matched_benchmark_comparisons():
    bars = [OHLCV.from_dict(row) for row in gold_bars()]
    results = run_gold_research(bars, profile(), initial_capital=10_000)

    assert set(results) == {"sma_20_50", "donchian_20_10"}
    assert all(item.benchmark_name == "buy_and_hold" for item in results.values())
    assert all(item.strategy.market == "precious_metals" for item in results.values())
    assert all(item.benchmark.market == "precious_metals" for item in results.values())


def test_gold_research_rejects_non_precious_metals_cost_profile():
    bars = [OHLCV.from_dict(row) for row in gold_bars()]
    invalid = MarketCostProfile("forex", 0.0, 0.001, 0.001, 0.001, 0.001)

    with pytest.raises(ValueError, match="precious_metals"):
        run_gold_research(bars, invalid)
