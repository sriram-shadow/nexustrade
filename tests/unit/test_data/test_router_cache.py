"""DataRouter historical cache behavior and provider policy tests."""

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.data.cache import DataCache
from nexustrade.data.router import DataRouter


class CandleProvider:
    def __init__(self, name: str):
        self.name = name
        self.supported_markets = ["forex"]
        self.calls = 0

    async def health_check(self):
        return True

    async def get_ohlcv(self, symbol, timeframe, start, end):
        self.calls += 1
        return [OHLCV(
            timestamp=end - timedelta(minutes=1),
            open=1.08, high=1.09, low=1.07, close=1.085,
            volume=0, symbol=symbol, timeframe=timeframe, source=self.name,
        )]


@pytest.mark.asyncio
async def test_router_caches_non_deriv_ohlcv_with_source_round_trip():
    provider = CandleProvider("yahoo")
    cache = DataCache(enabled=True, ttl_seconds={"ohlcv_1h": 60})
    router = DataRouter(cache=cache)
    router.register_provider(provider)
    router.configure_routing({"forex": ["yahoo"]})
    start = datetime.now(UTC) - timedelta(hours=2)
    end = datetime.now(UTC)

    first = await router.get_ohlcv("EURUSD=X", "1h", start, end)
    second = await router.get_ohlcv("EURUSD=X", "1h", start, end)

    assert provider.calls == 1
    assert first == second
    assert second[0].source == "yahoo"


@pytest.mark.asyncio
async def test_router_does_not_cache_deriv_raw_candles():
    provider = CandleProvider("deriv")
    cache = DataCache(enabled=True, ttl_seconds={"ohlcv_1h": 60})
    router = DataRouter(cache=cache)
    router.register_provider(provider)
    router.configure_routing({"forex": ["deriv"]})
    start = datetime.now(UTC) - timedelta(hours=2)
    end = datetime.now(UTC)

    await router.get_ohlcv("EURUSD=X", "1h", start, end)

    assert provider.calls == 1
    assert cache._memory == {}
