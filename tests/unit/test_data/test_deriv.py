"""Tests for the read-only Deriv Forex candle adapter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.adapters.deriv import DerivForexAdapter
from nexustrade.data.router import DataRouter


@pytest.mark.asyncio
async def test_deriv_candles_are_normalized_and_marked_single_price(monkeypatch):
    adapter = DerivForexAdapter()
    now = datetime.now(UTC).replace(microsecond=0)
    epoch = int((now - timedelta(minutes=1)).timestamp())
    requested = {}

    async def fake_request(code, granularity, count, end_epoch=None):
        requested.update(code=code, granularity=granularity, count=count)
        return [{
            "epoch": epoch, "open": "1.08", "high": "1.09",
            "low": "1.07", "close": "1.085",
        }]

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    bars = await adapter.get_ohlcv(
        "EUR/USD", "1m", now - timedelta(minutes=5), now + timedelta(minutes=1)
    )

    assert requested["code"] == "frxEURUSD"
    assert requested["granularity"] == 60
    assert bars[0].close == pytest.approx(1.085)
    assert bars[0].volume == 0
    assert bars[0].source == "deriv"
    assert bars[0].metadata["price_type"] == "deriv_single_price"
    assert bars[0].metadata["quote_type"] == "single_price"


@pytest.mark.parametrize("symbol", ["EURUSD=X", "EUR/USD", "GBP_USD"])
def test_deriv_symbol_normalization(symbol):
    assert DerivForexAdapter._symbol_code(symbol).startswith("frx")


def test_deriv_rejects_unsupported_symbol():
    with pytest.raises(ValueError, match="Unsupported Deriv Forex symbol"):
        DerivForexAdapter._symbol_code("EUR/JPY")


@pytest.mark.asyncio
async def test_deriv_rejects_bad_ohlc(monkeypatch):
    adapter = DerivForexAdapter()

    async def fake_request(*args):
        return [{
            "epoch": int(datetime.now(UTC).timestamp()),
            "open": 1.08, "high": 1.07, "low": 1.06, "close": 1.09,
        }]

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="invalid OHLC"):
        await adapter.get_ohlcv("EURUSD=X", "1m", now - timedelta(minutes=2), now)


class _QuoteFallback(DataProviderInterface):
    @property
    def name(self):
        return "quote_fallback"

    @property
    def supported_markets(self):
        return ["forex"]

    async def get_ohlcv(self, symbol, timeframe, start, end):
        return []

    async def get_quote(self, symbol):
        return Quote(
            symbol=symbol, bid=1.08, ask=1.081, last=1.0805, volume=0,
            timestamp=datetime.now(UTC), source=self.name,
        )


@pytest.mark.asyncio
async def test_router_skips_deriv_for_quotes_but_keeps_it_for_candles(monkeypatch):
    deriv = DerivForexAdapter()
    fallback = _QuoteFallback()
    router = DataRouter()
    router.register_provider(deriv)
    router.register_provider(fallback)
    router.configure_routing({"forex": ["deriv", "quote_fallback"]})

    quote = await router.get_quote("EUR/USD")
    assert quote.source == "quote_fallback"

    now = datetime.now(UTC).replace(microsecond=0)
    epoch = int((now - timedelta(minutes=1)).timestamp())

    async def fake_request(code, granularity, count, end_epoch=None):
        return [{
            "epoch": epoch, "open": 1.08, "high": 1.09,
            "low": 1.07, "close": 1.085,
        }]

    monkeypatch.setattr(deriv, "_request_candles", fake_request)
    bars = await router.get_ohlcv(
        "EUR/USD", "1m", now - timedelta(minutes=3), now + timedelta(minutes=1)
    )
    assert bars[0].source == "deriv"
    assert deriv.supports_quotes is False


@pytest.mark.asyncio
async def test_deriv_quote_is_never_synthesized():
    with pytest.raises(NotImplementedError, match="two-sided bid/ask"):
        await DerivForexAdapter().get_quote("EUR/USD")


@pytest.mark.asyncio
async def test_deriv_request_omits_unsupported_adjust_start(monkeypatch):
    import json
    import websockets

    adapter = DerivForexAdapter()
    sent = {}

    class FakeSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def send(self, message):
            sent.update(json.loads(message))

        async def recv(self):
            return json.dumps({"candles": []})

    def fake_connect(*args, **kwargs):
        return FakeSocket()

    monkeypatch.setattr(websockets, "connect", fake_connect)

    candles = await adapter._request_candles("frxEURUSD", 86400, 14)

    assert candles == []
    assert sent == {
        "ticks_history": "frxEURUSD",
        "count": 14,
        "end": "latest",
        "start": 1,
        "style": "candles",
        "granularity": 86400,
    }
    assert "adjust_start" not in sent
