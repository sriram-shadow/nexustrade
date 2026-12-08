"""Routing tests for international precious-metal spot symbols."""

from nexustrade.data.adapters.yahoo import YahooFinanceAdapter
from nexustrade.data.router import DataRouter


def test_yahoo_declares_precious_metals_market_support():
    assert "precious_metals" in YahooFinanceAdapter().supported_markets


def test_spot_gold_symbol_routes_to_precious_metals():
    router = DataRouter()
    assert router._get_market_for_symbol("XAUUSD=X") == "precious_metals"
    assert router._get_market_for_symbol("XAU/USD") == "precious_metals"


def test_regular_forex_pair_stays_in_forex_market():
    router = DataRouter()
    assert router._get_market_for_symbol("EURUSD=X") == "forex"
    assert router._get_market_for_symbol("EUR/USD") == "forex"


def test_spot_gold_route_uses_only_configured_precious_metals_providers():
    router = DataRouter()
    yahoo = YahooFinanceAdapter()
    router.register_provider(yahoo)
    router.configure_routing({"precious_metals": ["yahoo"]})

    providers = router._get_providers_for_symbol("XAUUSD=X")
    assert [provider.name for provider in providers] == ["yahoo"]
