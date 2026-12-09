import json
from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.backtest.gold_research import (
    ema_trend_pullback,
    ema_trend_pullback_adx,
    load_deriv_gold_history,
    run_gold_research,
    sma_20_50_trend,
)
from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.models import OHLCV

pytestmark = pytest.mark.unit


def gold_bars(count=260):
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


def as_bars(rows):
    return [OHLCV.from_dict(row) for row in rows]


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
    assert len(loaded.bars) == 260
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
    assert sma_20_50_trend(as_bars(gold_bars(49)), False) is None


def test_ema_pullback_waits_for_sufficient_completed_hourly_history():
    assert ema_trend_pullback(as_bars(gold_bars(190)), False) is None


def test_ema_pullback_buys_only_after_reclaim_in_hourly_uptrend():
    rows = gold_bars(260)
    # Force a one-bar pullback below the 15m EMA20 followed by a reclaim.
    rows[-2]["close"] = rows[-3]["close"] - 8.0
    rows[-2]["open"] = rows[-2]["close"] + 0.2
    rows[-2]["high"] = rows[-2]["open"] + 0.5
    rows[-2]["low"] = rows[-2]["close"] - 0.5
    rows[-1]["close"] = rows[-3]["close"] + 2.0
    rows[-1]["open"] = rows[-1]["close"] - 0.2
    rows[-1]["high"] = rows[-1]["close"] + 0.5
    rows[-1]["low"] = rows[-1]["open"] - 0.5
    assert ema_trend_pullback(as_bars(rows), False) == "buy"


def test_ema_pullback_adx_requires_sufficient_trend_strength(monkeypatch):
    rows = gold_bars(260)
    rows[-2]["close"] = rows[-3]["close"] - 8.0
    rows[-2]["open"] = rows[-2]["close"] + 0.2
    rows[-2]["high"] = rows[-2]["open"] + 0.5
    rows[-2]["low"] = rows[-2]["close"] - 0.5
    rows[-1]["close"] = rows[-3]["close"] + 2.0
    rows[-1]["open"] = rows[-1]["close"] - 0.2
    rows[-1]["high"] = rows[-1]["close"] + 0.5
    rows[-1]["low"] = rows[-1]["open"] - 0.5

    monkeypatch.setattr(
        "nexustrade.backtest.gold_research._adx", lambda bars, period=14: 19.99
    )
    assert ema_trend_pullback_adx(as_bars(rows), False) is None

    monkeypatch.setattr(
        "nexustrade.backtest.gold_research._adx", lambda bars, period=14: 20.0
    )
    assert ema_trend_pullback_adx(as_bars(rows), False) == "buy"


def test_ema_pullback_adx_keeps_original_exit_rule(monkeypatch):
    rows = gold_bars(260)
    rows[-1]["close"] = rows[-20]["close"] - 10.0
    rows[-1]["open"] = rows[-1]["close"] + 0.2
    rows[-1]["high"] = rows[-1]["open"] + 0.5
    rows[-1]["low"] = rows[-1]["close"] - 0.5
    monkeypatch.setattr(
        "nexustrade.backtest.gold_research._adx", lambda bars, period=14: 10.0
    )
    assert ema_trend_pullback_adx(as_bars(rows), True) == "sell"


def test_adx_is_zero_for_flat_hourly_market():
    from nexustrade.backtest.gold_research import _adx

    start = datetime(2026, 12, 1, tzinfo=UTC)
    hourly = [
        OHLCV(
            timestamp=start + timedelta(hours=index),
            open=3600.0,
            high=3601.0,
            low=3599.0,
            close=3600.0,
            volume=0.0,
            symbol="XAUUSD=X",
            timeframe="1h",
            source="deriv",
        )
        for index in range(40)
    ]
    assert _adx(hourly, period=14) == 0.0


def test_ema_pullback_exits_when_15m_close_falls_below_ema20():
    rows = gold_bars(260)
    rows[-1]["close"] = rows[-20]["close"] - 10.0
    rows[-1]["open"] = rows[-1]["close"] + 0.2
    rows[-1]["high"] = rows[-1]["open"] + 0.5
    rows[-1]["low"] = rows[-1]["close"] - 0.5
    assert ema_trend_pullback(as_bars(rows), True) == "sell"


def test_gold_research_compares_trend_candidate_and_sma_baseline():
    results = run_gold_research(as_bars(gold_bars()), profile(), initial_capital=10_000)
    assert set(results) == {
        "ema_trend_pullback",
        "ema_trend_pullback_adx",
        "sma_20_50_baseline",
    }
    assert all(item.benchmark_name == "buy_and_hold" for item in results.values())
    assert all(item.strategy.market == "precious_metals" for item in results.values())
    assert all(item.benchmark.market == "precious_metals" for item in results.values())


def test_gold_research_rejects_non_precious_metals_cost_profile():
    invalid = MarketCostProfile("forex", 0.0, 0.001, 0.001, 0.001, 0.001)
    with pytest.raises(ValueError, match="precious_metals"):
        run_gold_research(as_bars(gold_bars()), invalid)
