"""Tests for the read-only Biquote XAUUSD candle fallback."""

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.data.adapters.biquote import BiquoteGoldAdapter
from nexustrade.data.adapters.deriv import DerivForexAdapter
from nexustrade.data.router import DataRouter


def _bar(timestamp: datetime, *, is_open: bool = False, close: float = 3770.0):
    return {
        "openTime": timestamp.isoformat().replace("+00:00", "Z"),
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": 0,
        "tickVolume": 120,
        "isOpen": is_open,
    }


def test_biquote_is_gold_only_and_does_not_claim_quote_support():
    adapter = BiquoteGoldAdapter()
    assert adapter.name == "biquote"
    assert adapter.supported_markets == ["precious_metals"]
    assert adapter.supports_quotes is False
    assert BiquoteGoldAdapter._normalize_symbol("XAUUSD=X") == "XAUUSD"
    assert BiquoteGoldAdapter._normalize_symbol("XAU/USD") == "XAUUSD"
    with pytest.raises(ValueError, match="Unsupported Biquote Gold symbol"):
        BiquoteGoldAdapter._normalize_symbol("EURUSD=X")


@pytest.mark.asyncio
async def test_biquote_normalizes_closed_bars_and_discards_forming_bar(monkeypatch):
    adapter = BiquoteGoldAdapter()
    end = datetime.now(UTC).replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % 15)
    start = end - timedelta(minutes=30)
    captured = {}

    async def fake_request(interval, limit, requested_start, requested_end):
        captured.update(
            interval=interval, limit=limit,
            start=requested_start, end=requested_end,
        )
        return {
            "symbol": "XAUUSD",
            "interval": "15m",
            "bars": [
                _bar(end, is_open=True),
                _bar(end - timedelta(minutes=15), close=3771.25),
                _bar(start, close=3770.5),
            ],
        }

    monkeypatch.setattr(adapter, "_request_bars", fake_request)
    bars = await adapter.get_ohlcv("XAUUSD=X", "15m", start, end)

    assert captured["interval"] == "15m"
    assert captured["limit"] == 2
    assert len(bars) == 2
    assert bars[0].timestamp == start
    assert bars[1].timestamp == end - timedelta(minutes=15)
    assert bars[1].close == pytest.approx(3771.25)
    assert bars[1].source == "biquote"
    assert bars[1].volume == 0
    assert bars[1].metadata["price_type"] == "mid"
    assert bars[1].metadata["tick_volume"] == 120


@pytest.mark.asyncio
async def test_biquote_rejects_invalid_ohlc(monkeypatch):
    adapter = BiquoteGoldAdapter()
    end = datetime.now(UTC).replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % 15)
    start = end - timedelta(minutes=15)
    bad = _bar(start)
    bad["high"] = bad["open"] - 1

    async def fake_request(*args):
        return {"symbol": "XAUUSD", "interval": "15m", "bars": [bad]}

    monkeypatch.setattr(adapter, "_request_bars", fake_request)
    with pytest.raises(ValueError, match="invalid OHLC"):
        await adapter.get_ohlcv("XAUUSD=X", "15m", start, end)


@pytest.mark.asyncio
async def test_biquote_rejects_duplicate_timestamps(monkeypatch):
    adapter = BiquoteGoldAdapter()
    end = datetime.now(UTC).replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % 15)
    start = end - timedelta(minutes=15)
    duplicate = _bar(start)

    async def fake_request(*args):
        return {
            "symbol": "XAUUSD",
            "interval": "15m",
            "bars": [duplicate, dict(duplicate)],
        }

    monkeypatch.setattr(adapter, "_request_bars", fake_request)
    with pytest.raises(ValueError, match="duplicate"):
        await adapter.get_ohlcv("XAUUSD=X", "15m", start, end)


@pytest.mark.asyncio
async def test_biquote_fails_closed_when_requested_range_exceeds_rolling_window(
    monkeypatch,
):
    adapter = BiquoteGoldAdapter()
    end = datetime.now(UTC)
    start = end - timedelta(days=3)
    request_called = False

    async def fake_request(*args):
        nonlocal request_called
        request_called = True
        return {"symbol": "XAUUSD", "interval": "15m", "bars": []}

    monkeypatch.setattr(adapter, "_request_bars", fake_request)
    with pytest.raises(ValueError, match="rolling-window limit"):
        await adapter.get_ohlcv("XAUUSD=X", "15m", start, end)
    assert request_called is False


@pytest.mark.asyncio
async def test_biquote_rejects_unsupported_timeframe():
    adapter = BiquoteGoldAdapter()
    end = datetime.now(UTC)
    with pytest.raises(ValueError, match="Unsupported Biquote timeframe"):
        await adapter.get_ohlcv("XAUUSD=X", "2h", end - timedelta(hours=1), end)


@pytest.mark.asyncio
async def test_biquote_is_used_only_after_deriv_candle_failure(monkeypatch):
    deriv = DerivForexAdapter()
    biquote = BiquoteGoldAdapter()
    router = DataRouter()
    router.register_provider(deriv)
    router.register_provider(biquote)
    router.configure_routing({"precious_metals": ["deriv", "biquote"]})

    async def fail_deriv(*args, **kwargs):
        raise RuntimeError("simulated Deriv outage")

    monkeypatch.setattr(deriv, "get_ohlcv", fail_deriv)

    end = datetime.now(UTC).replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % 15)
    start = end - timedelta(minutes=15)

    async def fake_request(interval, limit, requested_start, requested_end):
        return {
            "symbol": "XAUUSD",
            "interval": "15m",
            "bars": [_bar(start)],
        }

    monkeypatch.setattr(biquote, "_request_bars", fake_request)
    bars = await router.get_ohlcv("XAUUSD=X", "15m", start, end)

    assert bars[0].source == "biquote"
    assert [p.name for p in router._get_providers_for_symbol("XAUUSD=X")] == [
        "deriv", "biquote"
    ]


@pytest.mark.asyncio
async def test_biquote_does_not_supply_synthetic_quotes():
    adapter = BiquoteGoldAdapter()
    with pytest.raises(NotImplementedError, match="two-sided quote routing"):
        await adapter.get_quote("XAUUSD=X")
