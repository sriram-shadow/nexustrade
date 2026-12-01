"""Regression tests for Yahoo Finance adapter normalization."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from nexustrade.data.adapters import yahoo


class FakeTicker:
    def __init__(self, info):
        self.info = info


@pytest.mark.asyncio
async def test_get_ohlcv_filters_bars_outside_exact_requested_window(monkeypatch):
    start = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)
    end = start + timedelta(hours=2)
    index = pd.to_datetime([
        start - timedelta(minutes=1),
        start + timedelta(minutes=30),
        end + timedelta(minutes=1),
    ])
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [1000.0, 1100.0, 1200.0],
        },
        index=index,
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    bars = await yahoo.YahooFinanceAdapter().get_ohlcv("AAPL", "1h", start, end)

    assert len(bars) == 1
    assert bars[0].timestamp == start + timedelta(minutes=30)


@pytest.mark.asyncio
async def test_get_quote_returns_invalid_sentinel_for_crossed_market(monkeypatch):
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(
        yahoo,
        "yf",
        SimpleNamespace(Ticker=lambda symbol: FakeTicker({
            "bid": 200.0,
            "ask": 199.0,
            "regularMarketPrice": 199.5,
            "regularMarketVolume": 1000,
        })),
    )

    quote = await yahoo.YahooFinanceAdapter().get_quote("AAPL")

    assert quote.symbol == "AAPL"
    assert quote.bid == 0.0
    assert quote.ask == 0.0
    assert quote.last == 0.0
