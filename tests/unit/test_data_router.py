"""Tests for data routing."""

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.router import DataRouter


UTC_NOW = datetime.now(timezone.utc)


def make_ohlcv(
    symbol: str = "AAPL", source: str = "test", timeframe: str = "1d"
) -> OHLCV:
    return OHLCV(
        timestamp=UTC_NOW, open=185.0, high=186.0, low=184.0,
        close=185.5, volume=1_000_000, symbol=symbol,
        timeframe=timeframe, source=source,
    )


def make_quote(
    symbol: str = "AAPL",
    source: str = "test",
    timestamp: datetime | None = None,
) -> Quote:
    return Quote(
        symbol=symbol, bid=185.0, ask=185.10, last=185.05,
        volume=1_000_000, timestamp=timestamp or datetime.now(timezone.utc),
        source=source,
    )


class MockProvider(DataProviderInterface):
    """Test provider that can be configured to succeed or fail."""

    def __init__(
        self, name: str, healthy: bool = True, data: list | None = None,
        quote_data: Quote | None = None,
    ):
        self._name = name
        self._healthy = healthy
        self._data = data
        self._quote_data = quote_data

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity", "crypto"]

    async def get_ohlcv(self, symbol, timeframe, start, end) -> list[OHLCV]:
        if self._data is not None:
            return self._data
        return [make_ohlcv(symbol, self._name, timeframe)]

    async def get_quote(self, symbol) -> Quote:
        if self._quote_data is not None:
            return self._quote_data
        return make_quote(symbol, self._name)

    async def health_check(self) -> bool:
        return self._healthy


class FailingProvider(DataProviderInterface):
    @property
    def name(self) -> str:
        return "failing"

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity"]

    async def get_ohlcv(self, symbol, timeframe, start, end):
        raise ConnectionError("Provider down")

    async def get_quote(self, symbol):
        raise ConnectionError("Provider down")

    async def health_check(self) -> bool:
        return True


class TestDataRouter:
    async def test_healthy_provider_selected(self):
        router = DataRouter()
        provider = MockProvider("openbb")
        router.register_provider(provider)
        router.configure_routing({"us_equity": ["openbb"]})

        start = UTC_NOW - timedelta(days=30)
        result = await router.get_ohlcv("AAPL", "1d", start, UTC_NOW)
        assert len(result) == 1
        assert result[0].source == "openbb"

    async def test_unhealthy_provider_skipped(self):
        router = DataRouter()
        unhealthy = MockProvider("primary", healthy=False)
        healthy = MockProvider("fallback", healthy=True)
        router.register_provider(unhealthy)
        router.register_provider(healthy)
        router.configure_routing({"us_equity": ["primary", "fallback"]})

        start = UTC_NOW - timedelta(days=30)
        result = await router.get_ohlcv("AAPL", "1d", start, UTC_NOW)
        assert result[0].source == "fallback"

    async def test_failing_provider_falls_back(self):
        router = DataRouter()
        failing = FailingProvider()
        good = MockProvider("backup")
        router.register_provider(failing)
        router.register_provider(good)
        router.configure_routing({"us_equity": ["failing", "backup"]})

        start = UTC_NOW - timedelta(days=30)
        result = await router.get_ohlcv("AAPL", "1d", start, UTC_NOW)
        assert result[0].source == "backup"

    async def test_all_providers_fail_raises(self):
        router = DataRouter()
        router.register_provider(FailingProvider())
        router.configure_routing({"us_equity": ["failing"]})

        start = UTC_NOW - timedelta(days=30)
        with pytest.raises(DataProviderError, match="All providers failed"):
            await router.get_ohlcv("AAPL", "1d", start, UTC_NOW)

    async def test_quote_routing(self):
        router = DataRouter()
        router.register_provider(MockProvider("openbb"))
        router.configure_routing({"us_equity": ["openbb"]})

        quote = await router.get_quote("AAPL")
        assert quote.symbol == "AAPL"
        assert quote.source == "openbb"

    async def test_crypto_symbol_detection(self):
        router = DataRouter()
        router.register_provider(MockProvider("ccxt"))
        router.configure_routing({"crypto": ["ccxt"]})

        start = UTC_NOW - timedelta(days=7)
        result = await router.get_ohlcv("BTC/USDT", "1h", start, UTC_NOW)
        assert result[0].source == "ccxt"

    async def test_forex_symbol_detection(self):
        router = DataRouter()
        router.register_provider(MockProvider("openbb"))
        router.configure_routing({"forex": ["openbb"]})

        start = UTC_NOW - timedelta(days=7)
        result = await router.get_ohlcv("EUR/USD", "4h", start, UTC_NOW)
        assert result[0].source == "openbb"

    async def test_explicit_symbol_market_mapping(self):
        router = DataRouter()
        router.register_provider(MockProvider("broker"))
        router.configure_routing({"india_equity": ["broker"]})
        router.set_symbol_market("RELIANCE", "india_equity")

        start = UTC_NOW - timedelta(days=30)
        result = await router.get_ohlcv("RELIANCE", "1d", start, UTC_NOW)
        assert result[0].source == "broker"

    async def test_empty_result_tries_next_provider(self):
        router = DataRouter()
        empty_provider = MockProvider("empty", data=[])
        good_provider = MockProvider("good")
        router.register_provider(empty_provider)
        router.register_provider(good_provider)
        router.configure_routing({"us_equity": ["empty", "good"]})

        start = UTC_NOW - timedelta(days=30)
        result = await router.get_ohlcv("AAPL", "1d", start, UTC_NOW)
        assert result[0].source == "good"

    async def test_news_returns_empty_on_no_providers(self):
        router = DataRouter()
        result = await router.get_news("AAPL")
        assert result == []

    async def test_fundamentals_returns_empty_on_no_providers(self):
        router = DataRouter()
        result = await router.get_fundamentals("AAPL")
        assert result == {}


class TestOHLCVValidation:
    async def _router_with_data(self, primary_data, fallback_data=None):
        router = DataRouter()
        router.register_provider(MockProvider("primary", data=primary_data))
        if fallback_data is not None:
            router.register_provider(MockProvider("fallback", data=fallback_data))
            router.configure_routing({"us_equity": ["primary", "fallback"]})
        else:
            router.configure_routing({"us_equity": ["primary"]})
        return router

    async def test_rejects_non_finite_prices_and_falls_back(self):
        import math

        bad = make_ohlcv()
        bad.close = math.nan
        good = make_ohlcv(source="fallback")
        router = await self._router_with_data([bad], [good])
        result = await router.get_ohlcv(
            "AAPL", "1d", UTC_NOW - timedelta(days=1), UTC_NOW
        )
        assert result[0].source == "fallback"

    @pytest.mark.parametrize(
        "bad_bar",
        [
            make_ohlcv(symbol="MSFT"),
            OHLCV(
                timestamp=UTC_NOW, open=185, high=184, low=183, close=184,
                volume=10, symbol="AAPL", timeframe="1d", source="bad",
            ),
            OHLCV(
                timestamp=UTC_NOW, open=185, high=186, low=184, close=185,
                volume=-1, symbol="AAPL", timeframe="1d", source="bad",
            ),
        ],
    )
    async def test_rejects_wrong_symbol_invalid_ohlc_and_negative_volume(self, bad_bar):
        router = await self._router_with_data([bad_bar])
        with pytest.raises(DataProviderError, match="valid OHLCV"):
            await router.get_ohlcv(
                "AAPL", "1d", UTC_NOW - timedelta(days=1), UTC_NOW
            )

    async def test_rejects_duplicate_timestamps(self):
        first = make_ohlcv()
        second = make_ohlcv()
        router = await self._router_with_data([first, second])
        with pytest.raises(DataProviderError, match="duplicate"):
            await router.get_ohlcv(
                "AAPL", "1d", UTC_NOW - timedelta(days=1), UTC_NOW
            )

    async def test_rejects_out_of_order_timestamps(self):
        later = make_ohlcv()
        earlier = make_ohlcv()
        earlier.timestamp = UTC_NOW - timedelta(hours=1)
        router = await self._router_with_data([later, earlier])
        with pytest.raises(DataProviderError, match="out of order"):
            await router.get_ohlcv(
                "AAPL", "1d", UTC_NOW - timedelta(days=1), UTC_NOW
            )

    async def test_rejects_bars_outside_requested_window(self):
        outside = make_ohlcv()
        outside.timestamp = UTC_NOW + timedelta(seconds=1)
        router = await self._router_with_data([outside])
        with pytest.raises(DataProviderError, match="requested range"):
            await router.get_ohlcv(
                "AAPL", "1d", UTC_NOW - timedelta(days=1), UTC_NOW
            )

    async def test_validates_forex_and_india_equity_symbols(self):
        for symbol, market in (("EUR/USD", "forex"), ("RELIANCE", "india_equity")):
            bar = make_ohlcv(symbol=symbol)
            router = DataRouter()
            provider = MockProvider("market-data", data=[bar])
            router.register_provider(provider)
            router.configure_routing({market: ["market-data"]})
            result = await router.get_ohlcv(
                symbol, "1d", UTC_NOW - timedelta(days=1), UTC_NOW
            )
            assert result == [bar]


class TestQuoteValidation:
    async def _router_with_quotes(self, primary_quote, fallback_quote=None, market="us_equity"):
        router = DataRouter()
        router.register_provider(MockProvider("primary", quote_data=primary_quote))
        names = ["primary"]
        if fallback_quote is not None:
            router.register_provider(MockProvider("fallback", quote_data=fallback_quote))
            names.append("fallback")
        router.configure_routing({market: names})
        return router

    @pytest.mark.parametrize("symbol,market", [
        ("AAPL", "us_equity"),
        ("RELIANCE", "india_equity"),
        ("EUR/USD", "forex"),
    ])
    async def test_accepts_valid_quotes_across_markets(self, symbol, market):
        quote = make_quote(symbol=symbol)
        router = await self._router_with_quotes(quote, market=market)
        result = await router.get_quote(symbol)
        assert result == quote

    @pytest.mark.parametrize("field,value", [
        ("bid", 0.0), ("ask", -1.0), ("last", float("nan")),
        ("volume", float("inf")), ("volume", -1.0),
    ])
    async def test_rejects_invalid_quote_values(self, field, value):
        quote = make_quote()
        setattr(quote, field, value)
        router = await self._router_with_quotes(quote)
        with pytest.raises(DataProviderError, match="valid quote"):
            await router.get_quote("AAPL")

    async def test_rejects_crossed_market(self):
        quote = make_quote()
        quote.bid = quote.ask + 0.01
        router = await self._router_with_quotes(quote)
        with pytest.raises(DataProviderError, match="bid must not exceed ask"):
            await router.get_quote("AAPL")

    async def test_rejects_wrong_symbol_and_falls_back(self):
        bad = make_quote(symbol="MSFT")
        good = make_quote(source="fallback")
        router = await self._router_with_quotes(bad, good)
        result = await router.get_quote("AAPL")
        assert result.source == "fallback"

    async def test_rejects_invalid_quote_and_falls_back(self):
        bad = make_quote()
        bad.last = float("nan")
        good = make_quote(source="fallback")
        router = await self._router_with_quotes(bad, good)
        result = await router.get_quote("AAPL")
        assert result.source == "fallback"

    async def test_all_invalid_quotes_raise_provider_error(self):
        bad = make_quote()
        bad.bid = bad.ask + 1
        router = await self._router_with_quotes(bad)
        with pytest.raises(DataProviderError, match="valid quote"):
            await router.get_quote("AAPL")


    async def test_stale_quote_is_rejected_and_falls_back(self):
        stale = make_quote(timestamp=datetime.now(timezone.utc) - timedelta(minutes=2))
        fresh = make_quote(source="fallback")
        router = await self._router_with_quotes(stale, fresh)

        result = await router.get_quote("AAPL")

        assert result.source == "fallback"

    async def test_future_dated_quote_is_rejected_and_falls_back(self):
        future = make_quote(timestamp=datetime.now(timezone.utc) + timedelta(seconds=5))
        fresh = make_quote(source="fallback")
        router = await self._router_with_quotes(future, fresh)

        result = await router.get_quote("AAPL")

        assert result.source == "fallback"

    async def test_all_stale_quotes_raise_provider_error(self):
        stale = make_quote(timestamp=datetime.now(timezone.utc) - timedelta(minutes=2))
        router = await self._router_with_quotes(stale)

        with pytest.raises(DataProviderError, match="Quote is stale"):
            await router.get_quote("AAPL")

    async def test_router_accepts_quote_within_configured_maximum_age(self):
        older_but_allowed = make_quote(
            timestamp=datetime.now(timezone.utc) - timedelta(seconds=90)
        )
        router = DataRouter(quote_max_age_seconds=120)
        router.register_provider(MockProvider("primary", quote_data=older_but_allowed))
        router.configure_routing({"us_equity": ["primary"]})

        result = await router.get_quote("AAPL")

        assert result == older_but_allowed

    @pytest.mark.parametrize("max_age", [0, -1, float("nan"), float("inf")])
    async def test_router_rejects_invalid_quote_age_configuration(self, max_age):
        with pytest.raises(ValueError, match="quote_max_age_seconds"):
            DataRouter(quote_max_age_seconds=max_age)
