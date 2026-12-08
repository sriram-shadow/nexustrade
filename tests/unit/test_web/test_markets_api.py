"""Tests for configured market-data API routing."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from nexustrade.core.models import OHLCV
from nexustrade.runtime import paper_loop
from nexustrade.web.api import markets


def _bar(symbol: str = "EURUSD=X", *, high: float = 1.12) -> OHLCV:
    return OHLCV(
        timestamp=datetime.now(UTC),
        open=1.10,
        high=high,
        low=1.08,
        close=1.11,
        volume=0.0,
        symbol=symbol,
        timeframe="1d",
        source="deriv",
        metadata={"price_type": "deriv_single_price", "volume_available": False},
    )


class _Provider:
    name = "deriv"
    supported_markets = ["forex"]

    def __init__(self, bars: list[OHLCV]) -> None:
        self.bars = bars
        self.calls: list[tuple[str, str]] = []

    async def get_ohlcv(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe))
        return self.bars


class _Router:
    def __init__(self, bars: list[OHLCV], provider: _Provider) -> None:
        self.bars = bars
        self.providers = {"deriv": provider}
        self.calls: list[tuple[str, str]] = []

    async def get_ohlcv(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe))
        return self.bars

    @staticmethod
    def _get_market_for_symbol(symbol: str) -> str:
        return "forex" if symbol.endswith("=X") else "us_equity"


@pytest.mark.asyncio
async def test_bars_use_configured_router_when_provider_is_omitted(monkeypatch):
    provider = _Provider([_bar()])
    router = _Router([_bar()], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    result = await markets.get_bars("eurusd=x", timeframe="1d", days=14)

    assert router.calls and router.calls[0][0] == "EURUSD=X"
    assert provider.calls == []
    assert result[0]["source"] == "deriv"
    assert result[0]["metadata"]["price_type"] == "deriv_single_price"


@pytest.mark.asyncio
async def test_bars_can_pin_an_explicit_registered_provider(monkeypatch):
    provider = _Provider([_bar()])
    router = _Router([], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    result = await markets.get_bars(
        "EURUSD=X", timeframe="1d", days=14, provider="deriv"
    )

    assert provider.calls == [("EURUSD=X", "1d")]
    assert router.calls == []
    assert result[0]["source"] == "deriv"


@pytest.mark.asyncio
async def test_explicit_provider_still_rejects_invalid_ohlc(monkeypatch):
    provider = _Provider([_bar(high=1.09)])
    router = _Router([], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_bars(
            "EURUSD=X", timeframe="1d", days=14, provider="deriv"
        )

    assert exc_info.value.status_code == 502
    assert "high is inconsistent" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_bars_require_initialized_runtime(monkeypatch):
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_bars("EURUSD=X")

    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_bars_reject_out_of_range_days_before_provider_call(monkeypatch):
    provider = _Provider([])
    router = _Router([], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_bars("EURUSD=X", days=0)

    assert exc_info.value.status_code == 400
    assert provider.calls == []
