from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import yaml
import pytest

from nexustrade.agents.adapters.ai_hedge_fund import _parse_signal_response
from nexustrade.research.watchlist_opportunity import (
    AI_ANALYST_COUNT,
    _parse_review,
    _side,
    _technical_indicators,
    configured_watchlist,
    history_days_for_market,
)
from nexustrade.research.opportunity_monitor import OpportunityMonitor
from nexustrade.research.xauusd_opportunity import screen_latest


ROOT = Path(__file__).resolve().parents[2]


def test_demo_config_enables_four_distinct_ai_analysts():
    config = yaml.safe_load((ROOT / "config" / "demo.yaml").read_text(encoding="utf-8"))
    profiles = [
        entry for entry in config["agents"]["enabled"]
        if entry.get("source") == "ai_hedge_fund" and entry.get("llm_override")
    ]
    active = [entry for entry in profiles if entry.get("enabled")]
    backups = [entry for entry in profiles if not entry.get("enabled")]
    model_ids = [entry["llm_override"]["model"] for entry in profiles]
    assert len(active) == AI_ANALYST_COUNT == 4
    assert len(profiles) == 8
    assert len(backups) == 4
    assert len(set(model_ids)) == 8
    assert {entry["name"] for entry in active} == {
        "warren_buffett",
        "charlie_munger",
        "technical_analyst",
        "market_structure_analyst",
    }
    assert {entry["name"] for entry in backups} == {
        "volatility_analyst",
        "liquidity_analyst",
        "macro_analyst",
        "trade_quality_analyst",
    }


def test_candidate_route_registry_has_eight_unique_expected_routes():
    routes = json.loads(
        (ROOT / "config" / "freellmapi_candidate_routes.json").read_text(encoding="utf-8")
    )
    assert len(routes) == 8
    assert len(set(routes.values())) == 8
    assert "qwen3.8-27b" in routes
    assert "nemotron-3-nano-30b-reasoning" in routes


def test_strict_agent_parser_rejects_missing_confidence_and_direction():
    missing_confidence = _parse_signal_response(
        '{"direction":"buy","reasoning":"trend evidence"}',
        "technical_analyst",
    )
    assert missing_confidence.metadata["parse_error"] is True
    assert missing_confidence.metadata["parse_error_reason"] == "missing_or_invalid_confidence"

    missing_direction = _parse_signal_response(
        '{"confidence":0.8,"reasoning":"trend evidence"}',
        "technical_analyst",
    )
    assert missing_direction.metadata["parse_error"] is True
    assert missing_direction.metadata["parse_error_reason"] == "missing_or_invalid_direction"


def test_strict_agent_parser_rejects_non_finite_confidence():
    signal = _parse_signal_response(
        '{"direction":"buy","confidence":NaN,"reasoning":"bad confidence"}',
        "technical_analyst",
    )
    assert signal.metadata["parse_error"] is True
    assert signal.metadata["parse_error_reason"] == "missing_or_invalid_confidence"


def test_review_parser_requires_valid_schema_and_confidence():
    parsed = _parse_review(
        '{"direction":"BUY","confidence":0.7,"decision":"TRADE_SETUP",'
        '"reasoning":"four analysts agree","dissent":[]}'
    )
    assert parsed["direction"] == "BUY"
    assert parsed["decision"] == "TRADE_SETUP"
    assert parsed["confidence"] == 0.7

    try:
        _parse_review(
            '{"direction":"BUY","confidence":1.2,"decision":"TRADE_SETUP",'
            '"reasoning":"invalid","dissent":[]}'
        )
    except ValueError as exc:
        assert "confidence" in str(exc)
    else:
        raise AssertionError("Out-of-range review confidence must be rejected")


def test_technical_indicators_are_calculated_from_the_same_closed_candles():
    candles = []
    for index in range(64):
        close = 2000.0 + index * 0.25
        candles.append({
            "timestamp": f"2026-01-01T{index // 4:02d}:{(index % 4) * 15:02d}:00+00:00",
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 10.0,
        })
    indicators = _technical_indicators("XAUUSD=X", "15m", candles)
    assert indicators.sma_20 is not None
    assert indicators.sma_50 is not None
    assert indicators.ema_9 is not None
    assert indicators.ema_21 is not None
    assert indicators.rsi is not None
    assert indicators.atr is not None
    assert indicators.timestamp.tzinfo is not None


def test_watchlist_comes_only_from_configured_market_symbols():
    config = SimpleNamespace(markets={
        "us_equity": SimpleNamespace(symbols=["AAPL", "MSFT"]),
        "forex": SimpleNamespace(symbols=["EURUSD=X"]),
    })
    assert configured_watchlist(config) == [
        ("AAPL", "us_equity"),
        ("MSFT", "us_equity"),
        ("EURUSD=X", "forex"),
    ]


def test_directional_side_normalization_is_conservative():
    assert _side("strong_buy") == "BUY"
    assert _side("sell") == "SELL"
    assert _side("hold") == "HOLD"



def test_session_gap_can_be_allowed_without_bypassing_candle_validation():
    candles = []
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(64):
        close = 2000.0 + index * 0.2
        timestamp = (
            base + timedelta(minutes=15 * index)
            if index < 63
            else base + timedelta(days=2)
        )
        candles.append({
            "timestamp": timestamp.isoformat(),
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1.0,
        })
    assert screen_latest(candles, "15m", check_gap=True)["status"] == "data_gap"
    assert screen_latest(candles, "15m", check_gap=False)["status"] != "data_gap"



def test_market_specific_history_windows_cover_session_based_bar_counts():
    assert history_days_for_market("us_equity", "15m") == 7
    assert history_days_for_market("india_equity", "1h") == 30
    assert history_days_for_market("us_equity", "4h") == 60
    assert history_days_for_market("forex", "15m") == 3
    assert history_days_for_market("precious_metals", "15m") == 2



@pytest.mark.asyncio
async def test_background_monitor_scans_once_and_stops_without_trading_loop(monkeypatch):
    from nexustrade.research import opportunity_monitor

    calls = []

    async def fake_scan(loop, symbols=None, timeframes=None, max_candidates=2):
        calls.append((symbols, timeframes, max_candidates))
        return {"research_only": True, "orders_created": 0}

    monkeypatch.setattr(opportunity_monitor, "scan_watchlist_opportunities", fake_scan)
    monitor = OpportunityMonitor(SimpleNamespace())
    started = await monitor.start(
        symbols=["AAPL"],
        timeframes=["15m"],
        interval_seconds=3600,
        max_candidates=1,
    )
    assert started is True
    await asyncio.sleep(0.01)
    assert monitor.active is True
    assert monitor.scan_count == 1
    assert calls == [(["AAPL"], ["15m"], 1)]
    assert monitor.status()["trading_loop_started"] is False
    assert monitor.status()["orders_created"] == 0
    stopped = await monitor.stop()
    assert stopped is True
    assert monitor.active is False
