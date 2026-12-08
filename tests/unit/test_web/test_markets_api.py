"""Tests for configured market-data API routing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.models import OHLCV, Quote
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



def _quote(symbol="AAPL", source="test-provider", timestamp=None, last=100.0):
    return Quote(
        symbol=symbol, bid=last - 0.01, ask=last + 0.01, last=last,
        volume=1000.0, timestamp=timestamp or datetime.now(UTC), source=source,
    )


class _QuoteRouter:
    def __init__(self):
        self.quote = _quote(source="configured-provider")
        self.quote_error = None
        self.calls = []
        self.pinned_calls = []

    async def get_quote(self, symbol):
        self.calls.append(symbol)
        if self.quote_error:
            raise self.quote_error
        return self.quote

    async def get_quote_from_provider(self, symbol, provider):
        self.pinned_calls.append((symbol, provider))
        if self.quote_error:
            raise self.quote_error
        return self.quote


@pytest.fixture
def quote_state(monkeypatch):
    from nexustrade.runtime.state import RuntimeState
    state = RuntimeState()
    monkeypatch.setattr(markets, "get_runtime_state", lambda: state)
    return state


@pytest.mark.asyncio
async def test_quote_uses_configured_router_and_returns_freshness_metadata(
    monkeypatch, quote_state
):
    router = _QuoteRouter()
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    result = await markets.get_quote("aapl")
    assert router.calls == ["AAPL"]
    assert router.pinned_calls == []
    assert result["source"] == "configured-provider"
    assert result["age_seconds"] < 1
    assert "as_of" in result
    assert quote_state.latest_quote["AAPL"]["source"] == "configured-provider"


@pytest.mark.asyncio
async def test_quote_can_pin_a_registered_provider(monkeypatch, quote_state):
    router = _QuoteRouter()
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    result = await markets.get_quote("aapl", provider="YAHOO")
    assert router.pinned_calls == [("AAPL", "yahoo")]
    assert router.calls == []
    assert result["source"] == "configured-provider"


@pytest.mark.asyncio
async def test_quote_refreshes_instead_of_serving_stale_cached_quote(
    monkeypatch, quote_state
):
    quote_state.update_quote(
        "AAPL",
        _quote(
            source="stale-cache",
            timestamp=datetime.now(UTC) - timedelta(minutes=10),
        ).to_dict(),
    )
    router = _QuoteRouter()
    router.quote = _quote(source="fresh-provider", last=101.0)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    result = await markets.get_quote("AAPL")
    assert router.calls == ["AAPL"]
    assert result["source"] == "fresh-provider"
    assert result["last"] == 101.0
    assert quote_state.latest_quote["AAPL"]["source"] == "fresh-provider"


@pytest.mark.asyncio
async def test_failed_quote_refresh_clears_old_cached_quote(monkeypatch, quote_state):
    quote_state.update_quote("AAPL", _quote(source="old-cache").to_dict())
    router = _QuoteRouter()
    router.quote_error = DataProviderError("all providers returned stale quotes")
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("AAPL")
    assert exc_info.value.status_code == 502
    assert "AAPL" not in quote_state.latest_quote


@pytest.mark.asyncio
async def test_quote_requires_initialized_runtime(monkeypatch, quote_state):
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("AAPL")
    assert exc_info.value.status_code == 503
