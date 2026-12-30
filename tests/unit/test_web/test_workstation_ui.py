"""Unit tests for the redesigned NexusTrade 2.0 Trading Workstation UI & helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest
from fastapi import HTTPException

from nexustrade.core.models import OHLCV, Quote
from nexustrade.runtime import paper_loop
from nexustrade.web.api import markets
from nexustrade.web.trading_helpers import (
    add_volume_direction_columns,
    build_candlestick_option,
    build_committee_votes_option,
    build_daily_pnl_option,
    build_equity_drawdown_option,
    build_exposure_breakdown_option,
    build_series_comparison_option,
    build_trade_distribution_option,
    classify_system_state,
    compute_daily_pnl_series,
    compute_equity_and_drawdown,
    compute_indicator_frame,
    compute_position_exposure,
    estimate_market_session_status,
    extract_ohlcv_summary,
)


def _bars(count: int = 40, symbol: str = "AAPL") -> list[OHLCV]:
    start = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    out: list[OHLCV] = []
    px = 150.0
    for i in range(count):
        delta = 0.6 if i % 2 == 0 else -0.35
        o = px
        c = round(px + delta, 4)
        out.append(
            OHLCV(
                timestamp=start + timedelta(hours=i),
                open=o,
                high=max(o, c) + 0.5,
                low=min(o, c) - 0.5,
                close=c,
                volume=1000.0 + i * 50.0,
                symbol=symbol,
                timeframe="1h",
                source="yahoo",
            )
        )
        px = c
    return out


@pytest.mark.unit
def test_classify_system_state_distinguishes_stopped_from_unreachable() -> None:
    label, color, _ = classify_system_state({"_error": "refused"}, {"_error": "refused"})
    assert label == "BACKEND UNREACHABLE" and color == "red"

    label, color, _ = classify_system_state({"status": "ok"}, {"_error": "401 unauthorized"})
    assert label == "AUTH / RUNTIME ERROR" and color == "orange"

    label, color, _ = classify_system_state({"status": "ok"}, {"kill_switch_engaged": True, "loop_running": False})
    assert label == "KILL SWITCH ENGAGED" and color == "red"

    label, color, _ = classify_system_state({"status": "ok"}, {"is_paused": True, "loop_running": False})
    assert label == "RUNTIME PAUSED" and color == "orange"

    label, color, _ = classify_system_state({"status": "ok"}, {"loop_running": True})
    assert label == "RUNTIME LIVE" and color == "green"

    label, color, _ = classify_system_state({"status": "ok"}, {"loop_running": False})
    assert label == "RUNTIME STOPPED" and color == "blue"


@pytest.mark.unit
def test_estimate_market_session_status() -> None:
    # Wednesday 14:30 UTC: US closed/pre? 14:30 UTC = 09:30/10:30 ET (open), NSE closed (20:00 IST)
    wed_open = datetime(2026, 6, 3, 15, 0, tzinfo=UTC)
    assert estimate_market_session_status("crypto", now=wed_open)[0] == "24/7 OPEN"
    assert estimate_market_session_status("us_equity", now=wed_open)[0] == "OPEN"
    assert estimate_market_session_status("forex", now=wed_open)[0] == "OPEN"
    assert estimate_market_session_status("india_equity", now=wed_open)[0] == "CLOSED"

    # Wednesday 06:00 UTC = 11:30 IST -> NSE open
    wed_ist = datetime(2026, 6, 3, 6, 0, tzinfo=UTC)
    assert estimate_market_session_status("india_equity", now=wed_ist)[0] == "OPEN"

    # Saturday -> equities & FX closed, crypto open
    sat = datetime(2026, 6, 6, 12, 0, tzinfo=UTC)
    assert estimate_market_session_status("us_equity", now=sat)[0] == "CLOSED"
    assert estimate_market_session_status("forex", now=sat)[0] == "CLOSED"
    assert estimate_market_session_status("crypto", now=sat)[0] == "24/7 OPEN"


@pytest.mark.unit
def test_candlestick_option_with_oscillators_split_volume_and_price_lines() -> None:
    bars = _bars(40)
    df = add_volume_direction_columns(
        compute_indicator_frame(bars, overlays=("EMA 21", "SMA 20"), oscillators=("RSI 14", "MACD"))
    )
    opt = build_candlestick_option(
        df,
        symbol="AAPL",
        timeframe="1h",
        overlays=("EMA 21", "SMA 20"),
        oscillators=("RSI 14", "MACD"),
        price_lines=[
            {"label": "Entry", "price": 152.0, "color": "#3B82F6"},
            {"label": "Stop", "price": 148.0, "color": "#EF4444"},
            {"label": "TP1", "price": 160.0, "color": "#10B981"},
        ],
    )
    assert len(opt["grid"]) == 4  # candles + volume + RSI + MACD
    names = {s["name"] for s in opt["series"]}
    assert "Vol (Up)" in names and "Vol (Down)" in names
    assert "RSI 14" in names and "MACD" in names and "EMA 21" in names
    candle = next(s for s in opt["series"] if s["type"] == "candlestick")
    assert len(candle["markLine"]["data"]) == 3


@pytest.mark.unit
def test_workstation_chart_builders_and_summary_helpers() -> None:
    bars = _bars(20)
    summary = extract_ohlcv_summary(bars)
    assert summary["count"] == 20 and summary["source"] == "yahoo"
    assert summary["high"] >= summary["low"]

    eq_df = compute_equity_and_drawdown(
        [
            {"timestamp": "2026-01-01T00:00:00Z", "total_value": 100_000.0},
            {"timestamp": "2026-01-02T00:00:00Z", "total_value": 102_000.0},
            {"timestamp": "2026-01-03T00:00:00Z", "total_value": 99_500.0},
        ]
    )
    assert "dataset" in build_equity_drawdown_option(eq_df)

    daily = compute_daily_pnl_series([], eq_df)
    assert not daily.empty and "cum_pnl" in daily.columns
    assert "dataset" in build_daily_pnl_option(daily)

    positions = [
        {"symbol": "AAPL", "quantity": 10, "current_price": 200.0, "market": "us_equity"},
        {"symbol": "MSFT", "quantity": 5, "current_price": 300.0, "market": "us_equity"},
    ]
    exp = compute_position_exposure(positions)
    assert exp["gross_exposure"] == pytest.approx(3500.0)
    assert exp["top_symbol"] == "AAPL"
    assert "series" in build_exposure_breakdown_option(positions, cash=10_000.0)

    vote_opt = build_committee_votes_option(
        [
            {"agent_name": "Fundamental", "verdict": "BUY", "confidence": 0.72},
            {"agent_name": "Risk", "verdict": "SELL", "confidence": 0.65},
            {"agent_name": "Technical", "verdict": "HOLD", "confidence": 0.5},
        ]
    )
    assert "dataset" in vote_opt
    assert "dataset" in build_trade_distribution_option([{"net_pnl": 120.0}, {"net_pnl": -55.0}])
    assert "dataset" in build_series_comparison_option({"strat_a": [100, 102, 105], "strat_b": [100, 99, 101]})


@pytest.mark.unit
def test_workstation_registers_nine_primary_workspaces() -> None:
    from nexustrade.web.dashboard import WORKSPACES

    expected = [
        "Trading Dashboard",
        "AI Command Center",
        "Market Terminal",
        "Opportunity Scanner",
        "AI Committee",
        "Strategy Lab",
        "Trade Setup",
        "Paper Trading",
        "Performance & Risk",
        "System Health",
    ]
    assert list(WORKSPACES.keys()) == expected


@pytest.mark.asyncio
async def test_markets_standalone_readonly_preserves_default_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)

    # Default MUST still fail closed with 503 when runtime is stopped
    with pytest.raises(HTTPException) as exc_bars:
        await markets.get_bars("AAPL", timeframe="1d", days=10)
    assert exc_bars.value.status_code == 503

    with pytest.raises(HTTPException) as exc_q:
        await markets.get_quote("AAPL")
    assert exc_q.value.status_code == 503

    # Opt-in standalone read-only works without starting the runtime
    now = datetime.now(UTC)
    fake_bar = OHLCV(
        timestamp=now - timedelta(days=1),
        open=100.0, high=102.0, low=99.0, close=101.0, volume=500.0,
        symbol="AAPL", timeframe="1d", source="yahoo",
    )
    fake_quote = Quote(
        symbol="AAPL", bid=100.9, ask=101.1, last=101.0, volume=500.0,
        timestamp=now, source="yahoo",
    )
    fake_adapter = SimpleNamespace(
        get_ohlcv=AsyncMock(return_value=[fake_bar]),
        get_quote=AsyncMock(return_value=fake_quote),
    )
    with patch.object(markets, "_build_standalone_readonly_adapter", return_value=fake_adapter):
        bars_out = await markets.get_bars("AAPL", timeframe="1d", days=10, standalone=True)
        q_out = await markets.get_quote("AAPL", standalone=True)

    assert len(bars_out) == 1 and bars_out[0]["source"] == "yahoo"
    assert q_out["standalone"] is True and q_out["source"] == "yahoo"
