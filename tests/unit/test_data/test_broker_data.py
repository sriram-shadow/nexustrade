"""Unit tests for the OpenAlgo broker data adapter."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from nexustrade.data.adapters import broker_data


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self._body


class FakeAsyncClient:
    response_body = {}
    last_request = None

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json):
        type(self).last_request = {"url": url, "json": json}
        return FakeResponse(type(self).response_body)


@pytest.fixture(autouse=True)
def fake_httpx_client(monkeypatch):
    FakeAsyncClient.response_body = {}
    FakeAsyncClient.last_request = None
    monkeypatch.setattr(
        broker_data,
        "httpx",
        SimpleNamespace(AsyncClient=FakeAsyncClient),
    )


@pytest.mark.asyncio
async def test_quote_uses_documented_post_endpoint_and_json_api_key():
    FakeAsyncClient.response_body = {
        "status": "success",
        "data": {
            "bid": 100.0,
            "ask": 101.0,
            "ltp": 100.5,
            "volume": 1200,
            "timestamp": "2026-12-04T04:30:00Z",
        },
    }
    adapter = broker_data.BrokerDataAdapter(
        host="http://localhost:5000/", api_key="test-key"
    )

    quote = await adapter.get_quote("RELIANCE.NS")

    assert FakeAsyncClient.last_request == {
        "url": "http://localhost:5000/api/v1/quotes",
        "json": {
            "apikey": "test-key",
            "symbol": "RELIANCE",
            "exchange": "NSE",
        },
    }
    assert quote.symbol == "RELIANCE.NS"
    assert quote.last == 100.5
    assert quote.timestamp == datetime(2026, 12, 4, 4, 30, tzinfo=UTC)


@pytest.mark.asyncio
async def test_quote_rejects_response_without_market_timestamp():
    FakeAsyncClient.response_body = {
        "status": "success",
        "data": {"bid": 100.0, "ask": 101.0, "ltp": 100.5, "volume": 1200},
    }
    adapter = broker_data.BrokerDataAdapter(api_key="test-key")

    with pytest.raises(ValueError, match="no trustworthy market timestamp"):
        await adapter.get_quote("RELIANCE.NS")


@pytest.mark.asyncio
async def test_history_uses_documented_post_fields_and_epoch_seconds():
    epoch_seconds = 1796358600
    FakeAsyncClient.response_body = {
        "status": "success",
        "data": [
            {
                "timestamp": epoch_seconds,
                "open": 100,
                "high": 103,
                "low": 99,
                "close": 102,
                "volume": 5000,
            }
        ],
    }
    adapter = broker_data.BrokerDataAdapter(api_key="test-key")
    start = datetime(2026, 12, 4, tzinfo=UTC)
    end = datetime(2026, 12, 5, tzinfo=UTC)

    bars = await adapter.get_ohlcv("TCS.NS", "1d", start, end)

    assert FakeAsyncClient.last_request == {
        "url": "http://localhost:5000/api/v1/history",
        "json": {
            "apikey": "test-key",
            "symbol": "TCS",
            "exchange": "NSE",
            "interval": "D",
            "start_date": "2026-12-04",
            "end_date": "2026-12-05",
        },
    }
    assert len(bars) == 1
    assert bars[0].timestamp == datetime.fromtimestamp(epoch_seconds, tz=UTC)
    assert bars[0].close == 102.0


@pytest.mark.asyncio
async def test_history_maps_weekly_interval_to_openalgo_format():
    FakeAsyncClient.response_body = {"status": "success", "data": []}
    adapter = broker_data.BrokerDataAdapter(api_key="test-key")

    await adapter.get_ohlcv(
        "INFY.NS",
        "1w",
        datetime(2026, 12, 1, tzinfo=UTC),
        datetime(2026, 12, 8, tzinfo=UTC),
    )

    assert FakeAsyncClient.last_request["json"]["interval"] == "W"



def test_mcx_adapter_exposes_only_india_commodity_market():
    adapter = broker_data.BrokerDataAdapter(exchange="MCX")

    assert adapter.supported_markets == ["india_commodity"]
    assert adapter._normalize_symbol("MCX:GOLD_SAMPLE_FUT") == "GOLD_SAMPLE_FUT"


def test_openalgo_rejects_unknown_exchange():
    with pytest.raises(ValueError, match="Unsupported OpenAlgo exchange"):
        broker_data.BrokerDataAdapter(exchange="UNKNOWN")


@pytest.mark.asyncio
async def test_mcx_quote_uses_mcx_exchange_and_exchange_qualified_symbol():
    FakeAsyncClient.response_body = {
        "status": "success",
        "data": {
            "bid": 70000.0,
            "ask": 70001.0,
            "ltp": 70000.5,
            "volume": 10,
            "timestamp": "2026-12-04T04:30:00Z",
        },
    }
    adapter = broker_data.BrokerDataAdapter(
        host="http://localhost:5000", api_key="test-key", exchange="MCX"
    )

    quote = await adapter.get_quote("MCX:GOLD_SAMPLE_FUT")

    assert FakeAsyncClient.last_request["json"] == {
        "apikey": "test-key",
        "symbol": "GOLD_SAMPLE_FUT",
        "exchange": "MCX",
    }
    assert quote.symbol == "MCX:GOLD_SAMPLE_FUT"
    assert quote.source == "broker_data:openalgo"


@pytest.mark.asyncio
async def test_mcx_history_uses_mcx_exchange_and_contract_symbol():
    FakeAsyncClient.response_body = {"status": "success", "data": []}
    adapter = broker_data.BrokerDataAdapter(
        api_key="test-key", exchange="MCX"
    )

    await adapter.get_ohlcv(
        "MCX:GOLD_SAMPLE_FUT",
        "1d",
        datetime(2026, 12, 1, tzinfo=UTC),
        datetime(2026, 12, 8, tzinfo=UTC),
    )

    assert FakeAsyncClient.last_request["json"]["symbol"] == "GOLD_SAMPLE_FUT"
    assert FakeAsyncClient.last_request["json"]["exchange"] == "MCX"
