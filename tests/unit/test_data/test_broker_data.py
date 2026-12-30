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


# ---------------------------------------------------------------------------
# Phase 3: IST timestamp normalization & NSE/BSE symbol routing regressions
# ---------------------------------------------------------------------------


def test_parse_timestamp_treats_naive_iso_as_ist_and_matches_aware_equivalents():
    expected = datetime(2026, 12, 4, 3, 45, tzinfo=UTC)
    naive_ist = broker_data.BrokerDataAdapter._parse_timestamp("2026-12-04T09:15:00")
    explicit_ist = broker_data.BrokerDataAdapter._parse_timestamp(
        "2026-12-04T09:15:00+05:30"
    )
    explicit_utc = broker_data.BrokerDataAdapter._parse_timestamp("2026-12-04T03:45:00Z")

    assert naive_ist == expected
    assert explicit_ist == expected
    assert explicit_utc == expected
    assert naive_ist == explicit_ist == explicit_utc


@pytest.mark.parametrize(
    "bad_ts",
    ["", "   ", "not-a-timestamp", True, False, float("nan"), float("inf"), None],
)
def test_parse_timestamp_rejects_invalid_inputs(bad_ts):
    with pytest.raises((TypeError, ValueError)):
        broker_data.BrokerDataAdapter._parse_timestamp(bad_ts)


def test_normalize_symbol_enforces_nse_bse_mcx_exchange_match():
    nse = broker_data.BrokerDataAdapter(exchange="NSE")
    bse = broker_data.BrokerDataAdapter(exchange="BSE")
    mcx = broker_data.BrokerDataAdapter(exchange="MCX")

    assert nse._normalize_symbol_for_exchange("RELIANCE.NS") == "RELIANCE"
    assert nse._normalize_symbol_for_exchange("RELIANCE") == "RELIANCE"
    with pytest.raises(ValueError, match="BSE symbol"):
        nse._normalize_symbol_for_exchange("RELIANCE.BO")
    with pytest.raises(ValueError, match="NSE-configured"):
        nse._normalize_symbol_for_exchange("MCX:GOLD_FUT")

    assert bse._normalize_symbol_for_exchange("RELIANCE.BO") == "RELIANCE"
    assert bse._normalize_symbol_for_exchange("RELIANCE") == "RELIANCE"
    with pytest.raises(ValueError, match="NSE symbol"):
        bse._normalize_symbol_for_exchange("RELIANCE.NS")
    with pytest.raises(ValueError, match="BSE-configured"):
        bse._normalize_symbol_for_exchange("MCX:GOLD_FUT")

    assert mcx._normalize_symbol_for_exchange("MCX:GOLD_FUT") == "GOLD_FUT"
    with pytest.raises(ValueError, match="MCX-configured"):
        mcx._normalize_symbol_for_exchange("RELIANCE.NS")
    with pytest.raises(ValueError, match="MCX-configured"):
        mcx._normalize_symbol_for_exchange("RELIANCE.BO")


@pytest.mark.asyncio
async def test_nse_history_interprets_naive_iso_bar_as_ist():
    FakeAsyncClient.response_body = {
        "status": "success",
        "data": [
            {
                "timestamp": "2026-12-04T09:15:00",
                "open": 100.0,
                "high": 105.0,
                "low": 99.0,
                "close": 104.0,
                "volume": 1000,
            }
        ],
    }
    adapter = broker_data.BrokerDataAdapter(api_key="test-key", exchange="NSE")
    bars = await adapter.get_ohlcv(
        "RELIANCE.NS",
        "1h",
        datetime(2026, 12, 4, 0, 0, tzinfo=UTC),
        datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
    )
    assert len(bars) == 1
    assert bars[0].timestamp == datetime(2026, 12, 4, 3, 45, tzinfo=UTC)


@pytest.mark.parametrize("bad_sym", [".NS", ".BO", " .ns ", "MCX:", "MCX:   "])
def test_normalize_symbol_rejects_empty_root_after_stripping(bad_sym):
    with pytest.raises(ValueError):
        broker_data.BrokerDataAdapter._normalize_symbol(bad_sym)
    with pytest.raises(ValueError):
        broker_data.BrokerDataAdapter(exchange="NSE")._normalize_symbol_for_exchange(bad_sym)


@pytest.mark.asyncio
async def test_openalgo_history_skips_malformed_ohlcv_rows_and_retains_valid(caplog):
    import logging

    FakeAsyncClient.response_body = {
        "status": "success",
        "data": [
            {
                "timestamp": "2026-12-04T09:15:00",
                "open": 100.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 1000,
            },
            "not-a-dict",
            {
                "timestamp": "2026-12-04T10:15:00",
                "open": "N/A", "high": 105.0, "low": 99.0, "close": 104.0, "volume": 1000,
            },
            {
                "timestamp": "2026-12-04T11:15:00",
                "open": True, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 1000,
            },
            {
                "timestamp": "2026-12-04T12:15:00",
                "open": 100.0, "high": 102.0, "low": 99.0, "close": 105.0, "volume": 1000,
            },
            {
                "timestamp": "2026-12-04T13:15:00",
                "open": 100.0, "high": 105.0, "low": 99.0, "close": 102.0, "volume": -5,
            },
            {
                "timestamp": "2026-12-04T14:15:00",
                "open": 101.0, "high": 106.0, "low": 100.0, "close": 105.0, "volume": 500,
            },
        ],
    }
    adapter = broker_data.BrokerDataAdapter(api_key="test-key", exchange="NSE")
    with caplog.at_level(logging.WARNING, logger="nexustrade.data.adapters.broker_data"):
        bars = await adapter.get_ohlcv(
            "RELIANCE.NS",
            "1h",
            datetime(2026, 12, 4, 0, 0, tzinfo=UTC),
            datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
        )
    assert len(bars) == 2
    assert bars[0].close == 104.0
    assert bars[1].close == 105.0
    assert any("Skipped 5 invalid OpenAlgo OHLCV row(s)" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_data",
    [
        {"bid": None, "ask": 101.0, "ltp": 100.5, "volume": 10, "timestamp": "2026-12-04T04:30:00Z"},
        {"bid": True, "ask": 101.0, "ltp": 100.5, "volume": 10, "timestamp": "2026-12-04T04:30:00Z"},
        {"bid": "bad", "ask": 101.0, "ltp": 100.5, "volume": 10, "timestamp": "2026-12-04T04:30:00Z"},
        {"bid": 102.0, "ask": 101.0, "ltp": 101.5, "volume": 10, "timestamp": "2026-12-04T04:30:00Z"},
        {"bid": 100.0, "ask": 101.0, "ltp": 0.0, "volume": 10, "timestamp": "2026-12-04T04:30:00Z"},
        {"bid": 100.0, "ask": 101.0, "ltp": 100.5, "volume": -1, "timestamp": "2026-12-04T04:30:00Z"},
    ],
)
async def test_openalgo_quote_rejects_invalid_numeric_fields(bad_data):
    FakeAsyncClient.response_body = {"status": "success", "data": bad_data}
    adapter = broker_data.BrokerDataAdapter(api_key="test-key", exchange="NSE")
    with pytest.raises(ValueError):
        await adapter.get_quote("RELIANCE.NS")
