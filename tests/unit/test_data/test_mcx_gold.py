"""Routing tests for exchange-qualified MCX Gold futures symbols."""

from nexustrade.data.adapters.broker_data import BrokerDataAdapter
from nexustrade.data.router import DataRouter


def test_mcx_gold_symbol_routes_to_indian_commodity_market():
    router = DataRouter()
    assert router._get_market_for_symbol("MCX:GOLD_SAMPLE_FUT") == "india_commodity"


def test_mcx_provider_is_selected_only_for_india_commodity_route():
    router = DataRouter()
    mcx = BrokerDataAdapter(exchange="MCX")
    router.register_provider(mcx)
    router.configure_routing({"india_commodity": ["broker_data"]})

    selected = router._get_providers_for_symbol("MCX:GOLD_SAMPLE_FUT")
    assert [provider.name for provider in selected] == ["broker_data"]
    assert router._get_providers_for_symbol("RELIANCE.NS") == []
