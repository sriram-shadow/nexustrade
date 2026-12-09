"""Tests for the read-only Deriv Forex candle adapter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.adapters.deriv import DerivForexAdapter
from nexustrade.data.router import DataRouter


@pytest.mark.asyncio
async def test_deriv_candles_are_normalized_and_marked_single_price(monkeypatch):
    adapter = DerivForexAdapter()
    now = datetime.now(UTC).replace(microsecond=0)
    epoch = int((now - timedelta(minutes=1)).timestamp())
    requested = {}

    async def fake_request(code, granularity, count, end_epoch=None, start_epoch=1):
        requested.update(code=code, granularity=granularity, count=count)
        return [{
            "epoch": epoch, "open": "1.08", "high": "1.09",
            "low": "1.07", "close": "1.085",
        }]

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    bars = await adapter.get_ohlcv(
        "EUR/USD", "1m", datetime.fromtimestamp(epoch, tz=UTC),
        now + timedelta(minutes=1)
    )

    assert requested["code"] == "frxEURUSD"
    assert requested["granularity"] == 60
    assert bars[0].close == pytest.approx(1.085)
    assert bars[0].volume == 0
    assert bars[0].source == "deriv"
    assert bars[0].metadata["price_type"] == "deriv_single_price"
    assert bars[0].metadata["quote_type"] == "single_price"


@pytest.mark.parametrize("symbol", ["EURUSD=X", "EUR/USD", "GBP_USD"])
def test_deriv_symbol_normalization(symbol):
    assert DerivForexAdapter._symbol_code(symbol).startswith("frx")


def test_deriv_rejects_unsupported_symbol():
    with pytest.raises(ValueError, match="Unsupported Deriv Forex symbol"):
        DerivForexAdapter._symbol_code("EUR/JPY")


@pytest.mark.asyncio
async def test_deriv_rejects_bad_ohlc(monkeypatch):
    adapter = DerivForexAdapter()
    now = datetime.now(UTC).replace(microsecond=0)
    candle_epoch = int((now - timedelta(minutes=1)).timestamp())

    async def fake_request(*args, **kwargs):
        return [{
            "epoch": candle_epoch,
            "open": 1.08, "high": 1.07, "low": 1.06, "close": 1.09,
        }]

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    with pytest.raises(ValueError, match="invalid OHLC"):
        await adapter.get_ohlcv(
            "EURUSD=X", "1m",
            datetime.fromtimestamp(candle_epoch, tz=UTC), now
        )


class _QuoteFallback(DataProviderInterface):
    @property
    def name(self):
        return "quote_fallback"

    @property
    def supported_markets(self):
        return ["forex"]

    async def get_ohlcv(self, symbol, timeframe, start, end):
        return []

    async def get_quote(self, symbol):
        return Quote(
            symbol=symbol, bid=1.08, ask=1.081, last=1.0805, volume=0,
            timestamp=datetime.now(UTC), source=self.name,
        )


@pytest.mark.asyncio
async def test_router_skips_deriv_for_quotes_but_keeps_it_for_candles(monkeypatch):
    deriv = DerivForexAdapter()
    fallback = _QuoteFallback()
    router = DataRouter()
    router.register_provider(deriv)
    router.register_provider(fallback)
    router.configure_routing({"forex": ["deriv", "quote_fallback"]})

    quote = await router.get_quote("EUR/USD")
    assert quote.source == "quote_fallback"

    now = datetime.now(UTC).replace(microsecond=0)
    epoch = int((now - timedelta(minutes=1)).timestamp())

    async def fake_request(code, granularity, count, end_epoch=None, start_epoch=1):
        return [{
            "epoch": epoch, "open": 1.08, "high": 1.09,
            "low": 1.07, "close": 1.085,
        }]

    monkeypatch.setattr(deriv, "_request_candles", fake_request)
    bars = await router.get_ohlcv(
        "EUR/USD", "1m", datetime.fromtimestamp(epoch, tz=UTC),
        now + timedelta(minutes=1)
    )
    assert bars[0].source == "deriv"
    assert deriv.supports_quotes is False


@pytest.mark.asyncio
async def test_deriv_quote_is_never_synthesized():
    with pytest.raises(NotImplementedError, match="two-sided bid/ask"):
        await DerivForexAdapter().get_quote("EUR/USD")


@pytest.mark.asyncio
async def test_deriv_request_omits_unsupported_adjust_start(monkeypatch):
    import json
    import websockets

    adapter = DerivForexAdapter()
    sent = {}

    class FakeSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def send(self, message):
            sent.update(json.loads(message))

        async def recv(self):
            return json.dumps({"candles": []})

    def fake_connect(*args, **kwargs):
        return FakeSocket()

    monkeypatch.setattr(websockets, "connect", fake_connect)

    candles = await adapter._request_candles("frxEURUSD", 86400, 14)

    assert candles == []
    assert sent == {
        "ticks_history": "frxEURUSD",
        "count": 14,
        "end": "latest",
        "start": 1,
        "style": "candles",
        "granularity": 86400,
    }
    assert "adjust_start" not in sent



@pytest.mark.parametrize(
    ("symbol", "expected_code"),
    [
        ("EURUSD=X", "frxEURUSD"),
        ("GBPUSD=X", "frxGBPUSD"),
        ("USDJPY=X", "frxUSDJPY"),
        ("AUDUSD=X", "frxAUDUSD"),
        ("USDCHF=X", "frxUSDCHF"),
        ("USDCAD=X", "frxUSDCAD"),
        ("NZDUSD=X", "frxNZDUSD"),
    ],
)
def test_all_configured_major_forex_pairs_resolve(symbol, expected_code):
    """The seven configured major pairs must map to Deriv's exact symbols."""
    assert DerivForexAdapter._symbol_code(symbol) == expected_code


@pytest.mark.parametrize(
    ("timeframe", "expected_seconds"),
    [
        ("1m", 60),
        ("5m", 300),
        ("15m", 900),
        ("30m", 1800),
        ("1h", 3600),
        ("4h", 14400),
        ("1d", 86400),
    ],
)
@pytest.mark.asyncio
async def test_supported_forex_timeframes_request_expected_granularity(
    monkeypatch, timeframe, expected_seconds
):
    adapter = DerivForexAdapter()
    now = datetime.now(UTC).replace(microsecond=0)
    requested = {}

    async def fake_request(code, granularity, count, end_epoch=None, start_epoch=1):
        requested.update(code=code, granularity=granularity, count=count)
        return []

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    result = await adapter.get_ohlcv(
        "EURUSD=X", timeframe, now - timedelta(days=2), now
    )

    assert result == []
    assert requested["code"] == "frxEURUSD"
    assert requested["granularity"] == expected_seconds
    assert 1 <= requested["count"] <= 5000


@pytest.mark.parametrize("timeframe", ["2m", "10m", "2h", "1w", ""])
@pytest.mark.asyncio
async def test_unsupported_forex_timeframes_fail_closed(timeframe):
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="Unsupported Deriv timeframe"):
        await DerivForexAdapter().get_ohlcv(
            "EURUSD=X", timeframe, now - timedelta(hours=1), now
        )


@pytest.mark.asyncio
async def test_deriv_filters_candles_to_requested_time_window(monkeypatch):
    adapter = DerivForexAdapter()
    now = datetime.now(UTC).replace(microsecond=0)
    before = int((now - timedelta(minutes=3)).timestamp())
    inside = int((now - timedelta(minutes=1)).timestamp())
    after = int((now + timedelta(minutes=2)).timestamp())

    async def fake_request(*args, **kwargs):
        return [
            {"epoch": after, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
            {"epoch": before, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
            {"epoch": inside, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
        ]

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    bars = await adapter.get_ohlcv(
        "EURUSD=X", "1m", now - timedelta(minutes=2), now
    )

    assert len(bars) == 1
    assert bars[0].timestamp == datetime.fromtimestamp(inside, tz=UTC)


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (datetime(2026, 1, 1), datetime(2026, 1, 2, tzinfo=UTC), "timezone-aware"),
        (datetime.now(UTC).replace(microsecond=0) - timedelta(days=1), datetime(2026, 1, 2), "timezone-aware"),
        (datetime.now(UTC).replace(microsecond=0), datetime.now(UTC).replace(microsecond=0) - timedelta(days=1), "before end"),
    ],
)
@pytest.mark.asyncio
async def test_deriv_rejects_invalid_time_ranges(start, end, message):
    with pytest.raises(ValueError, match=message):
        await DerivForexAdapter().get_ohlcv("EURUSD=X", "1h", start, end)


@pytest.mark.asyncio
async def test_deriv_rejects_non_finite_or_non_positive_prices(monkeypatch):
    adapter = DerivForexAdapter()
    now = datetime.now(UTC)

    async def fake_request(*args, **kwargs):
        return [{
            "epoch": int(now.timestamp()),
            "open": 1.08, "high": float("inf"), "low": 1.07, "close": 1.085,
        }]

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    with pytest.raises(ValueError, match="invalid OHLC"):
        await adapter.get_ohlcv(
            "EURUSD=X", "1m",
            datetime.fromtimestamp(int(now.timestamp()), tz=UTC),
            now + timedelta(minutes=1)
        )



@pytest.mark.asyncio
async def test_deriv_request_uses_requested_historical_end_epoch(monkeypatch):
    import json
    import websockets

    adapter = DerivForexAdapter()
    requested = {}
    end_epoch = 1_798_000_000

    class FakeSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def send(self, message):
            requested.update(json.loads(message))

        async def recv(self):
            return json.dumps({"candles": []})

    monkeypatch.setattr(websockets, "connect", lambda *args, **kwargs: FakeSocket())
    await adapter._request_candles("frxEURUSD", 3600, 24, end_epoch)

    assert requested["end"] == end_epoch
    assert requested["count"] == 24


@pytest.mark.asyncio
async def test_deriv_ohlcv_passes_requested_end_time_to_history_request(monkeypatch):
    adapter = DerivForexAdapter()
    requested = {}
    end = datetime.now(UTC).replace(microsecond=0) - timedelta(days=2)

    async def fake_request(code, granularity, count, end_epoch=None, start_epoch=1):
        requested.update(
            code=code,
            granularity=granularity,
            count=count,
            end_epoch=end_epoch,
        )
        return []

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    await adapter.get_ohlcv(
        "EURUSD=X", "1h", end - timedelta(days=1), end
    )

    assert requested["end_epoch"] == int(end.timestamp())



@pytest.mark.asyncio
async def test_deriv_paginates_history_older_than_one_request(monkeypatch):
    adapter = DerivForexAdapter({"max_candles": 3})
    start = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)
    end = start + timedelta(minutes=7)
    requests = []
    base_epoch = int(start.timestamp())

    def candle(epoch):
        return {
            "epoch": epoch, "open": 1.08, "high": 1.09,
            "low": 1.07, "close": 1.085,
        }

    async def fake_request(code, granularity, count, end_epoch=None, start_epoch=1):
        requests.append((code, granularity, count, end_epoch))
        if len(requests) == 1:
            return [candle(base_epoch + 300), candle(base_epoch + 240), candle(base_epoch + 180)]
        if len(requests) == 2:
            return [candle(base_epoch + 120), candle(base_epoch + 60), candle(base_epoch)]
        return []

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    bars = await adapter.get_ohlcv("EURUSD=X", "1m", start, end)

    assert len(requests) == 2
    assert requests[0][2] == 3
    assert requests[1][3] == base_epoch + 179
    assert [int(bar.timestamp.timestamp()) for bar in bars] == [
        base_epoch, base_epoch + 60, base_epoch + 120, base_epoch + 180,
        base_epoch + 240, base_epoch + 300
    ]


@pytest.mark.asyncio
async def test_deriv_pagination_rejects_a_stalled_page(monkeypatch):
    adapter = DerivForexAdapter({"max_candles": 2})
    start = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)
    end = start + timedelta(minutes=5)
    base_epoch = int(start.timestamp())
    page = [
        {"epoch": base_epoch + 240, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
        {"epoch": base_epoch + 180, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
    ]

    async def fake_request(*args, **kwargs):
        return page

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    with pytest.raises(RuntimeError, match="no backward progress"):
        await adapter.get_ohlcv("EURUSD=X", "1m", start, end)


@pytest.mark.asyncio
async def test_deriv_pagination_fails_instead_of_returning_partial_history(monkeypatch):
    adapter = DerivForexAdapter({"max_candles": 2})
    start = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)
    end = start + timedelta(minutes=5)
    base_epoch = int(start.timestamp())
    page = [
        {"epoch": base_epoch + 240, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
        {"epoch": base_epoch + 180, "open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085},
    ]
    calls = 0

    async def fake_request(code, granularity, count, end_epoch=None, start_epoch=1):
        nonlocal calls
        calls += 1
        return page if calls == 1 else []

    monkeypatch.setattr(adapter, "_request_candles", fake_request)
    with pytest.raises(RuntimeError, match="incomplete candle range"):
        await adapter.get_ohlcv("EURUSD=X", "1m", start, end)
