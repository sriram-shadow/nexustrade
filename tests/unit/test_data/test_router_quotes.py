"""Quote routing, freshness and provider-pinning tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.models import Quote
from nexustrade.data.router import DataRouter


def _quote(symbol, source, timestamp=None):
    return Quote(
        symbol=symbol, bid=1.09, ask=1.11, last=1.10, volume=100.0,
        timestamp=timestamp or datetime.now(UTC), source=source,
    )


class _Provider:
    def __init__(self, name, quote, supports_quotes=True):
        self.name = name
        self.supported_markets = ["forex"]
        self.supports_quotes = supports_quotes
        self.quote = quote
        self.calls = 0

    async def health_check(self):
        return True

    async def get_quote(self, symbol):
        self.calls += 1
        if self.quote is None:
            raise RuntimeError("quote unavailable")
        return self.quote


@pytest.mark.asyncio
async def test_quote_routing_skips_ohlcv_only_provider():
    router = DataRouter()
    deriv = _Provider("deriv", None, supports_quotes=False)
    yahoo = _Provider("yahoo", _quote("EURUSD=X", "yahoo"))
    router.register_provider(deriv)
    router.register_provider(yahoo)
    router.configure_routing({"forex": ["deriv", "yahoo"]})
    result = await router.get_quote("EURUSD=X")
    assert result.source == "yahoo"
    assert deriv.calls == 0
    assert yahoo.calls == 1


@pytest.mark.asyncio
async def test_stale_quote_fails_over_to_next_provider():
    router = DataRouter(quote_max_age_seconds=60)
    stale = _Provider(
        "stale",
        _quote("EURUSD=X", "stale", datetime.now(UTC) - timedelta(seconds=61)),
    )
    fresh = _Provider("fresh", _quote("EURUSD=X", "fresh"))
    router.register_provider(stale)
    router.register_provider(fresh)
    router.configure_routing({"forex": ["stale", "fresh"]})
    result = await router.get_quote("EURUSD=X")
    assert result.source == "fresh"
    assert stale.calls == 1
    assert fresh.calls == 1


@pytest.mark.asyncio
async def test_stale_quotes_from_all_providers_are_rejected():
    router = DataRouter(quote_max_age_seconds=60)
    stale = _Provider(
        "stale",
        _quote("EURUSD=X", "stale", datetime.now(UTC) - timedelta(minutes=5)),
    )
    router.register_provider(stale)
    router.configure_routing({"forex": ["stale"]})
    with pytest.raises(DataProviderError, match="All providers failed"):
        await router.get_quote("EURUSD=X")


@pytest.mark.asyncio
async def test_explicit_provider_quote_is_validated_without_fallback():
    router = DataRouter()
    stale = _Provider(
        "stale",
        _quote("EURUSD=X", "stale", datetime.now(UTC) - timedelta(minutes=5)),
    )
    fresh = _Provider("fresh", _quote("EURUSD=X", "fresh"))
    router.register_provider(stale)
    router.register_provider(fresh)
    with pytest.raises(DataProviderError, match="unusable quote"):
        await router.get_quote_from_provider("EURUSD=X", "stale")
    assert stale.calls == 1
    assert fresh.calls == 0


@pytest.mark.asyncio
async def test_explicit_provider_rejects_unknown_and_ohlcv_only_sources():
    router = DataRouter()
    deriv = _Provider("deriv", None, supports_quotes=False)
    router.register_provider(deriv)
    with pytest.raises(ValueError, match="Unknown or unregistered"):
        await router.get_quote_from_provider("EURUSD=X", "missing")
    with pytest.raises(ValueError, match="does not provide two-sided quotes"):
        await router.get_quote_from_provider("EURUSD=X", "deriv")
    assert deriv.calls == 0

@pytest.mark.asyncio
async def test_quote_error_distinguishes_market_without_provider_from_quote_unsupported():
    router = DataRouter()
    deriv = _Provider("deriv", None, supports_quotes=False)
    router.register_provider(deriv)
    router.configure_routing({"forex": ["deriv"]})

    with pytest.raises(DataProviderError, match="no configured provider supports quotes for the market"):
        await router.get_quote("EURUSD=X")

    with pytest.raises(DataProviderError, match="no configured provider supports the market"):
        await router.get_quote("RELIANCE.NS")

    assert deriv.calls == 0

