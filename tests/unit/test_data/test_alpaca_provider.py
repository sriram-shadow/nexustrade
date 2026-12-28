"""Unit tests for AlpacaMarketDataAdapter (mocked HTTP & WebSocket; zero live calls)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.models import Quote
from nexustrade.data.adapters.alpaca import AlpacaMarketDataAdapter
from nexustrade.data.router import DataRouter

_KEY = "PKTESTKEY1234567890"
_SEC = "SKTESTSECRET0987654321"


def _make_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_historical_bars_pagination_utc_and_caching() -> None:
    calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert req.headers["APCA-API-KEY-ID"] == _KEY
        assert req.headers["APCA-API-SECRET-KEY"] == _SEC
        assert req.url.params["timeframe"] == "1Hour"
        assert req.url.params["feed"] == "iex"
        if "page_token" not in req.url.params:
            return httpx.Response(
                200,
                json={
                    "bars": [
                        {"t": "2026-12-01T14:30:00Z", "o": 100.0, "h": 102.0, "l": 99.5, "c": 101.0, "v": 1000},
                    ],
                    "next_page_token": "tok_2",
                },
            )
        return httpx.Response(
            200,
            json={
                "bars": [
                    {"t": "2026-12-01T10:30:00-05:00", "o": 101.0, "h": 103.0, "l": 100.5, "c": 102.5, "v": 1200},
                ],
                "next_page_token": None,
            },
        )

    adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC, "feed": "iex", "cache_ttl_seconds": 60.0},
        http_client=_make_client(_handler),
    )
    start = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    end = datetime(2026, 12, 1, 17, 0, tzinfo=UTC)
    bars = await adapter.get_ohlcv("aapl", "1h", start, end)
    assert len(bars) == 2
    assert calls == 2
    assert all(b.symbol == "AAPL" and b.source == "alpaca:iex" for b in bars)
    assert all(b.timestamp.tzinfo == UTC for b in bars)
    assert bars[0].timestamp < bars[1].timestamp

    # Second identical call hits bounded cache (no extra HTTP requests)
    bars_cached = await adapter.get_ohlcv("AAPL", "1h", start, end)
    assert len(bars_cached) == 2
    assert calls == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_market_closed_returns_empty_list() -> None:
    adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC},
        http_client=_make_client(lambda req: httpx.Response(200, json={"bars": None})),
    )
    bars = await adapter.get_ohlcv(
        "AAPL", "1d", datetime(2026, 12, 25, tzinfo=UTC), datetime(2026, 12, 26, tzinfo=UTC)
    )
    assert bars == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rejects_malformed_duplicate_and_inverted_data() -> None:
    start = datetime(2026, 12, 1, tzinfo=UTC)
    end = datetime(2026, 12, 5, tzinfo=UTC)

    # Duplicate timestamp
    dup_adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC},
        http_client=_make_client(
            lambda req: httpx.Response(
                200,
                json={
                    "bars": [
                        {"t": "2026-12-02T00:00:00Z", "o": 100, "h": 101, "l": 99, "c": 100.5, "v": 10},
                        {"t": "2026-12-02T00:00:00Z", "o": 100, "h": 101, "l": 99, "c": 100.5, "v": 10},
                    ]
                },
            )
        ),
    )
    with pytest.raises(DataProviderError, match="duplicate"):
        await dup_adapter.get_ohlcv("AAPL", "1d", start, end)

    # Invalid OHLC ordering (high < close)
    bad_ohlc = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC},
        http_client=_make_client(
            lambda req: httpx.Response(
                200,
                json={
                    "bars": [
                        {"t": "2026-12-02T00:00:00Z", "o": 100, "h": 99, "l": 95, "c": 102, "v": 10},
                    ]
                },
            )
        ),
    )
    with pytest.raises(DataProviderError, match="OHLC"):
        await bad_ohlc.get_ohlcv("AAPL", "1d", start, end)

    # Inverted quote (ask < bid)
    bad_quote = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC},
        http_client=_make_client(
            lambda req: httpx.Response(
                200,
                json={"quote": {"bp": 101.0, "ap": 100.0, "bs": 5, "as": 5, "t": "2026-12-02T14:30:00Z"}},
            )
        ),
    )
    with pytest.raises(DataProviderError, match="crossed|inverted"):
        await bad_quote.get_quote("AAPL")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sip_entitlement_error_and_secret_redaction() -> None:
    calls = 0

    def _sip_403(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(403, json={"message": f"subscription does not permit querying recent SIP data {_SEC}"})

    adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC, "feed": "sip", "max_retries": 3},
        http_client=_make_client(_sip_403),
    )
    with pytest.raises(DataProviderError, match="not entitled") as exc_info:
        await adapter.get_quote("AAPL")
    assert calls == 1  # Never retries 403 entitlement errors
    assert adapter.capabilities()["feed_entitled"] is False
    assert _KEY not in repr(adapter) and _SEC not in repr(adapter)
    assert _SEC not in str(exc_info.value)
    assert _SEC not in json.dumps(adapter.capabilities())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rate_limit_retry_and_success() -> None:
    attempts = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        return httpx.Response(
            200,
            json={"quote": {"bp": 150.0, "ap": 150.1, "bs": 10, "as": 20, "t": datetime.now(UTC).isoformat()}},
        )

    adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC, "max_retries": 2, "retry_backoff_seconds": 0.0},
        http_client=_make_client(_handler),
    )
    q = await adapter.get_quote("AAPL")
    assert attempts == 2
    assert q.bid == 150.0 and q.ask == 150.1
    assert q.source == "alpaca:iex"
    assert q.volume == 0.0  # Quote ticks never report bid_size + ask_size as traded volume
    assert q.metadata["volume_available"] is False
    assert q.metadata["bid_size"] == 10.0
    assert q.metadata["ask_size"] == 20.0
    assert adapter.capabilities()["rate_limit_hits"] == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_symbol_and_timeframe_validation() -> None:
    adapter = AlpacaMarketDataAdapter({"api_key": _KEY, "secret_key": _SEC})
    with pytest.raises(ValueError, match="US equities"):
        await adapter.get_quote("RELIANCE.NS")
    with pytest.raises(ValueError, match="Unsupported Alpaca timeframe"):
        await adapter.get_ohlcv(
            "AAPL", "2m", datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC)
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_streaming_lifecycle_yields_validated_quotes() -> None:
    sent_messages: list[dict[str, Any]] = []

    class _FakeWS:
        def __init__(self) -> None:
            self._msgs = [
                json.dumps([{"T": "success", "msg": "authenticated"}]),
                json.dumps([{"T": "q", "S": "AAPL", "bp": 200.0, "ap": 200.2, "bs": 3, "as": 7, "t": "2026-12-20T15:00:00Z"}]),
            ]

        async def send(self, raw: str) -> None:
            sent_messages.append(json.loads(raw))

        def __aiter__(self):
            self._it = iter(self._msgs)
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._it)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    @asynccontextmanager
    async def _fake_connect(url: str, **kwargs: Any):
        assert url.endswith("/iex")
        yield _FakeWS()

    adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC, "feed": "iex"},
        ws_connector=_fake_connect,
    )
    quotes = [q async for q in adapter.stream(["AAPL"])]
    assert sent_messages[0]["action"] == "auth"
    assert sent_messages[1] == {"action": "subscribe", "quotes": ["AAPL"]}
    assert len(quotes) == 1
    assert quotes[0].symbol == "AAPL" and quotes[0].source == "alpaca:iex"
    assert quotes[0].volume == 0.0
    assert quotes[0].metadata["volume_available"] is False
    assert quotes[0].metadata["bid_size"] == 3.0
    assert quotes[0].metadata["ask_size"] == 7.0
    assert quotes[0].timestamp.tzinfo == UTC


@pytest.mark.unit
@pytest.mark.asyncio
async def test_data_router_fallback_from_alpaca_to_secondary() -> None:
    class _StubFallback:
        name = "yahoo"
        supported_markets = ["us_equity"]
        supports_quotes = True

        async def get_quote(self, symbol: str) -> Quote:
            return Quote(
                symbol=symbol,
                bid=100.0,
                ask=100.2,
                last=100.1,
                volume=5000.0,
                timestamp=datetime.now(UTC),
                source="yahoo",
            )

        async def health_check(self) -> bool:
            return True

    alpaca = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC, "feed": "sip", "max_retries": 0},
        http_client=_make_client(lambda req: httpx.Response(403, text="SIP not entitled")),
    )
    router = DataRouter()
    router.register_provider(alpaca)
    router.register_provider(_StubFallback())  # type: ignore[arg-type]
    router.configure_routing({"us_equity": ["alpaca", "yahoo"]})

    q = await router.get_quote("AAPL")
    assert q.source == "yahoo"
    assert router.fallback_events
    assert router.fallback_events[-1]["primary_provider"] == "alpaca"
    assert router.fallback_events[-1]["served_by"] == "yahoo"
