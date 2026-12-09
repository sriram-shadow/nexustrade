"""Routing tests for international precious-metal spot symbols."""

from nexustrade.data.adapters.deriv import DerivForexAdapter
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


def test_deriv_supports_spot_gold_as_a_separate_market():
    deriv = DerivForexAdapter()
    assert "precious_metals" in deriv.supported_markets
    assert DerivForexAdapter._symbol_code("XAUUSD=X") == "frxXAUUSD"
    assert DerivForexAdapter._symbol_code("XAU/USD") == "frxXAUUSD"


def test_deriv_is_selected_for_spot_gold_candles_but_not_quotes():
    router = DataRouter()
    deriv = DerivForexAdapter()
    yahoo = YahooFinanceAdapter()
    router.register_provider(deriv)
    router.register_provider(yahoo)
    router.configure_routing({"precious_metals": ["deriv", "yahoo"]})

    assert [p.name for p in router._get_providers_for_symbol("XAUUSD=X")] == [
        "deriv", "yahoo"
    ]
    quote_providers = [
        p.name for p in router._get_providers_for_symbol("XAUUSD=X")
        if getattr(p, "supports_quotes", True)
    ]
    assert quote_providers == ["yahoo"]
