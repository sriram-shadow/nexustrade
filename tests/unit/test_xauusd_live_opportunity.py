from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.research.xauusd_opportunity import (
    _normalize_bars,
    _parse_review,
    screen_latest,
)


def make_bars(timeframe: str = "15m", count: int = 80) -> list[dict]:
    minutes = {"15m": 15, "1h": 60, "4h": 240}[timeframe]
    start = datetime.now(UTC) - timedelta(minutes=minutes * (count + 2))
    rows = []
    for index in range(count):
        close = 3000.0
        rows.append({
            "timestamp": (start + timedelta(minutes=minutes * index)).isoformat(),
            "open": close - 0.1,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        })
    return rows


@pytest.mark.parametrize("timeframe", ["15m", "1h", "4h"])
def test_closed_candle_normalization_supports_all_dashboard_timeframes(timeframe):
    candles = _normalize_bars(make_bars(timeframe), timeframe)
    assert len(candles) == 80
    assert candles[-1]["timestamp"].endswith("+00:00")


def test_normalizer_excludes_forming_candle():
    bars = make_bars("15m", 80)
    bars.append({
        "timestamp": datetime.now(UTC).isoformat(),
        "open": 3000.0, "high": 3001.0, "low": 2999.0, "close": 3000.0,
    })
    candles = _normalize_bars(bars, "15m")
    assert len(candles) == 80


def test_normalizer_rejects_nonchronological_candles():
    bars = make_bars()
    bars[10]["timestamp"] = bars[9]["timestamp"]
    with pytest.raises(ValueError, match="chronological and unique"):
        _normalize_bars(bars, "15m")


def test_flat_market_does_not_create_candidate():
    result = screen_latest(_normalize_bars(make_bars(), "15m"), "15m")
    assert result["status"] == "no_setup"


def test_llm_review_parser_accepts_only_supported_values():
    result = _parse_review(
        '{"overall_bias":"HOLD","confidence":0.2,'
        '"timeframe_alignment":"mixed","key_risks":["range"],'
        '"invalidation":"close below support","decision":"NO_TRADE"}'
    )
    assert result["status"] == "ok"
    assert result["overall_bias"] == "HOLD"
    assert result["decision"] == "NO_TRADE"


@pytest.mark.parametrize("raw", [
    "not json",
    '{"overall_bias":"LONG","confidence":0.5}',
    '{"overall_bias":"BUY","confidence":1.5}',
    '{"overall_bias":"SELL","confidence":0.5,"decision":"EXECUTE"}',
])
def test_llm_review_parser_rejects_invalid_or_unsafe_values(raw):
    with pytest.raises(ValueError):
        _parse_review(raw)
