"""Tests for data routing."""

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock

from nexustrade.core.config import DataConfig, ProviderReliabilityConfig
from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.adapters.yahoo import YahooFinanceAdapter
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
        return ["us_equity", "india_equity", "crypto", "forex"]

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


class TestRouterConfiguration:
    async def test_from_config_applies_quote_freshness_and_routing(self):
        settings = DataConfig(
            routing={"us_equity": ["configured"]},
            provider_reliability=ProviderReliabilityConfig(
                quote_max_age_seconds=120,
                failure_threshold=3,
                cooldown_seconds=45,
            ),
        )
        router = DataRouter.from_config(settings)
        quote = make_quote(
            timestamp=datetime.now(timezone.utc) - timedelta(seconds=90)
        )
        router.register_provider(
            MockProvider("configured", quote_data=quote)
        )

        result = await router.get_quote("AAPL")

        assert result == quote
        assert router.providers["configured"].name == "configured"

    def test_from_config_uses_defaults_when_settings_are_omitted(self):
        router = DataRouter.from_config(DataConfig())

        assert router._quote_max_age_seconds == 60.0
        assert router._provider_health._failure_threshold == 2
        assert router._provider_health._cooldown_seconds == 30.0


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

    @pytest.mark.parametrize("symbol", ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"])
    def test_yahoo_forex_symbols_are_detected(self, symbol):
        router = DataRouter()
        assert router._get_market_for_symbol(symbol) == "forex"

    @pytest.mark.parametrize("symbol", ["EURUSD=X", "GBPUSD=X", "USDJPY=X"])
    async def test_yahoo_forex_symbols_use_forex_provider_route(self, symbol):
        router = DataRouter()
        router.register_provider(MockProvider("yahoo"))
        router.configure_routing({"forex": ["yahoo"]})

        start = UTC_NOW - timedelta(days=7)
        result = await router.get_ohlcv(symbol, "1d", start, UTC_NOW)

        assert result[0].symbol == symbol
        assert result[0].source == "yahoo"

    async def test_explicit_symbol_market_mapping(self):
        router = DataRouter()
        router.register_provider(MockProvider("broker"))
        router.configure_routing({"india_equity": ["broker"]})
        router.set_symbol_market("RELIANCE", "india_equity")

        start = UTC_NOW - timedelta(days=30)
        result = await router.get_ohlcv("RELIANCE", "1d", start, UTC_NOW)
        assert result[0].source == "broker"

    def test_yahoo_declares_indian_equity_support(self):
        assert "india_equity" in YahooFinanceAdapter().supported_markets

    @pytest.mark.parametrize("symbol", ["RELIANCE.NS", "TCS.BO", "INFY.NS"])
    def test_indian_exchange_suffixes_are_detected(self, symbol):
        router = DataRouter()
        assert router._get_market_for_symbol(symbol) == "india_equity"

    async def test_missing_market_route_does_not_probe_registered_multi_market_provider(self):
        router = DataRouter()
        provider = MockProvider("multi_market")
        router.register_provider(provider)

        with pytest.raises(DataProviderError, match="no configured provider supports the market"):
            await router.get_quote("AAPL")

    async def test_missing_india_route_does_not_fall_back_to_us_only_provider(self):
        router = DataRouter()
        us_only = FailingProvider()
        router.register_provider(us_only)

        with pytest.raises(DataProviderError, match="no configured provider supports the market"):
            await router.get_quote("RELIANCE.NS")

        assert router.provider_health["failing"]["consecutive_failures"] == 0

    async def test_configured_route_filters_provider_without_market_support(self):
        router = DataRouter()
        us_only = FailingProvider()
        india_provider = MockProvider("india")
        router.register_provider(us_only)
        router.register_provider(india_provider)
        router.configure_routing({"india_equity": ["failing", "india"]})

        result = await router.get_quote("TCS.BO")

        assert result.source == "india"
        assert router.provider_health["failing"]["consecutive_failures"] == 0

    async def test_indian_equity_quote_falls_back_from_openalgo_to_yahoo(self):
        symbol = "RELIANCE.NS"
        router = DataRouter(provider_failure_threshold=1)
        openalgo = MockProvider("broker_data", healthy=False)
        yahoo_quote = make_quote(symbol=symbol, source="yahoo")
        yahoo = MockProvider("yahoo", quote_data=yahoo_quote)
        router.register_provider(openalgo)
        router.register_provider(yahoo)
        router.configure_routing({"india_equity": ["broker_data", "yahoo"]})
        router.set_symbol_market(symbol, "india_equity")

        result = await router.get_quote(symbol)

        assert result == yahoo_quote
        assert router.provider_health["broker_data"]["cooling_down"] is True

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



class OptionalEndpointProvider(MockProvider):
    """Provider with configurable optional endpoint responses and failures."""

    def __init__(self, name, *, news=None, fundamentals=None, technicals=None,
                 chart_image=None, fail_endpoint=None, healthy=True):
        super().__init__(name, healthy=healthy)
        self.news = news
        self.fundamentals = fundamentals
        self.technicals = technicals
        self.chart_image = chart_image
        self.fail_endpoint = fail_endpoint
        self.calls = {key: 0 for key in (
            "news", "fundamentals", "technicals", "chart_image"
        )}

    async def _result(self, endpoint, value):
        self.calls[endpoint] += 1
        if self.fail_endpoint == endpoint:
            raise ConnectionError(f"{endpoint} endpoint unavailable")
        return value

    async def get_news(self, symbol, limit=10):
        return await self._result("news", self.news)

    async def get_fundamentals(self, symbol):
        return await self._result("fundamentals", self.fundamentals)

    async def get_technicals(self, symbol, timeframe):
        return await self._result("technicals", self.technicals)

    async def get_chart_image(self, symbol, timeframe):
        return await self._result("chart_image", self.chart_image)


class TestOptionalEndpointFailover:
    def _router(self, primary, fallback, *, failure_threshold=1):
        router = DataRouter(
            provider_failure_threshold=failure_threshold,
            provider_cooldown_seconds=60,
        )
        router.register_provider(primary)
        router.register_provider(fallback)
        router.configure_routing({"us_equity": [primary.name, fallback.name]})
        return router

    @pytest.mark.parametrize(
        "endpoint,call,expected",
        [
            ("news", lambda r: r.get_news("AAPL"), []),
            ("fundamentals", lambda r: r.get_fundamentals("AAPL"), {}),
            ("technicals", lambda r: r.get_technicals("AAPL"), None),
            ("chart_image", lambda r: r.get_chart_image("AAPL", "1d"), None),
        ],
    )
    async def test_optional_endpoint_exception_falls_back_and_quarantines_primary(
        self, endpoint, call, expected
    ):
        primary = OptionalEndpointProvider(
            "primary", fail_endpoint=endpoint
        )
        fallback_value = {
            "news": [object()],
            "fundamentals": {"pe_ratio": 20},
            "technicals": object(),
            "chart_image": b"png",
        }[endpoint]
        fallback = OptionalEndpointProvider(
            "fallback",
            news=fallback_value if endpoint == "news" else None,
            fundamentals=fallback_value if endpoint == "fundamentals" else None,
            technicals=fallback_value if endpoint == "technicals" else None,
            chart_image=fallback_value if endpoint == "chart_image" else None,
        )
        router = self._router(primary, fallback)

        result = await call(router)

        assert result == fallback_value
        assert primary.calls[endpoint] == 1
        assert fallback.calls[endpoint] == 1
        assert router.provider_health["primary"]["cooling_down"] is True

        # The next request skips the quarantined primary entirely.
        await call(router)
        assert primary.calls[endpoint] == 1
        assert fallback.calls[endpoint] == 2

    async def test_empty_optional_response_is_not_counted_as_provider_failure(self):
        primary = OptionalEndpointProvider("primary", news=[])
        fallback = OptionalEndpointProvider("fallback", news=[object()])
        router = self._router(primary, fallback)

        result = await router.get_news("AAPL")

        assert result == fallback.news
        assert router.provider_health["primary"]["consecutive_failures"] == 0
        assert router.provider_health["primary"]["cooling_down"] is False
