"""Tests for configured market-data API routing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.models import OHLCV, Quote
from nexustrade.runtime import paper_loop
from nexustrade.web.api import markets


def _bar(symbol: str = "EURUSD=X", *, high: float = 1.12) -> OHLCV:
    return OHLCV(
        timestamp=datetime.now(UTC),
        open=1.10,
        high=high,
        low=1.08,
        close=1.11,
        volume=0.0,
        symbol=symbol,
        timeframe="1d",
        source="deriv",
        metadata={"price_type": "deriv_single_price", "volume_available": False},
    )


class _Provider:
    name = "deriv"
    supported_markets = ["forex"]

    def __init__(self, bars: list[OHLCV]) -> None:
        self.bars = bars
        self.calls: list[tuple[str, str]] = []

    async def get_ohlcv(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe))
        return self.bars


class _Router:
    def __init__(self, bars: list[OHLCV], provider: _Provider) -> None:
        self.bars = bars
        self.providers = {"deriv": provider}
        self.calls: list[tuple[str, str]] = []

    async def get_ohlcv(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe))
        return self.bars

    @staticmethod
    def _get_market_for_symbol(symbol: str) -> str:
        return "forex" if symbol.endswith("=X") else "us_equity"


@pytest.mark.asyncio
async def test_bars_use_configured_router_when_provider_is_omitted(monkeypatch):
    provider = _Provider([_bar()])
    router = _Router([_bar()], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    result = await markets.get_bars("eurusd=x", timeframe="1d", days=14)

    assert router.calls and router.calls[0][0] == "EURUSD=X"
    assert provider.calls == []
    assert result[0]["source"] == "deriv"
    assert result[0]["metadata"]["price_type"] == "deriv_single_price"


@pytest.mark.asyncio
async def test_bars_can_pin_an_explicit_registered_provider(monkeypatch):
    provider = _Provider([_bar()])
    router = _Router([], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    result = await markets.get_bars(
        "EURUSD=X", timeframe="1d", days=14, provider="deriv"
    )

    assert provider.calls == [("EURUSD=X", "1d")]
    assert router.calls == []
    assert result[0]["source"] == "deriv"


@pytest.mark.asyncio
async def test_explicit_provider_still_rejects_invalid_ohlc(monkeypatch):
    provider = _Provider([_bar(high=1.09)])
    router = _Router([], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_bars(
            "EURUSD=X", timeframe="1d", days=14, provider="deriv"
        )

    assert exc_info.value.status_code == 502
    assert "high is inconsistent" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_bars_require_initialized_runtime(monkeypatch):
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_bars("EURUSD=X")

    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_bars_reject_out_of_range_days_before_provider_call(monkeypatch):
    provider = _Provider([])
    router = _Router([], provider)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_bars("EURUSD=X", days=0)

    assert exc_info.value.status_code == 400
    assert provider.calls == []



def _quote(symbol="AAPL", source="test-provider", timestamp=None, last=100.0):
    return Quote(
        symbol=symbol, bid=last - 0.01, ask=last + 0.01, last=last,
        volume=1000.0, timestamp=timestamp or datetime.now(UTC), source=source,
    )


class _QuoteRouter:
    def __init__(self):
        self.quote = _quote(source="configured-provider")
        self.quote_error = None
        self.calls = []
        self.pinned_calls = []

    async def get_quote(self, symbol):
        self.calls.append(symbol)
        if self.quote_error:
            raise self.quote_error
        return self.quote

    async def get_quote_from_provider(self, symbol, provider):
        self.pinned_calls.append((symbol, provider))
        if self.quote_error:
            raise self.quote_error
        return self.quote


@pytest.fixture
def quote_state(monkeypatch):
    from nexustrade.runtime.state import RuntimeState
    state = RuntimeState()
    monkeypatch.setattr(markets, "get_runtime_state", lambda: state)
    return state


@pytest.mark.asyncio
async def test_quote_uses_configured_router_and_returns_freshness_metadata(
    monkeypatch, quote_state
):
    router = _QuoteRouter()
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    result = await markets.get_quote("aapl")
    assert router.calls == ["AAPL"]
    assert router.pinned_calls == []
    assert result["source"] == "configured-provider"
    assert result["age_seconds"] < 1
    assert "as_of" in result
    assert quote_state.latest_quote["AAPL"]["source"] == "configured-provider"


@pytest.mark.asyncio
async def test_quote_can_pin_a_registered_provider(monkeypatch, quote_state):
    router = _QuoteRouter()
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    result = await markets.get_quote("aapl", provider="YAHOO")
    assert router.pinned_calls == [("AAPL", "yahoo")]
    assert router.calls == []
    assert result["source"] == "configured-provider"


@pytest.mark.asyncio
async def test_quote_refreshes_instead_of_serving_stale_cached_quote(
    monkeypatch, quote_state
):
    quote_state.update_quote(
        "AAPL",
        _quote(
            source="stale-cache",
            timestamp=datetime.now(UTC) - timedelta(minutes=10),
        ).to_dict(),
    )
    router = _QuoteRouter()
    router.quote = _quote(source="fresh-provider", last=101.0)
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    result = await markets.get_quote("AAPL")
    assert router.calls == ["AAPL"]
    assert result["source"] == "fresh-provider"
    assert result["last"] == 101.0
    assert quote_state.latest_quote["AAPL"]["source"] == "fresh-provider"


@pytest.mark.asyncio
async def test_failed_quote_refresh_clears_old_cached_quote(monkeypatch, quote_state):
    quote_state.update_quote("AAPL", _quote(source="old-cache").to_dict())
    router = _QuoteRouter()
    router.quote_error = DataProviderError("all providers returned stale quotes")
    monkeypatch.setattr(
        paper_loop, "get_running_loop", lambda: SimpleNamespace(data_provider=router)
    )
    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("AAPL")
    assert exc_info.value.status_code == 502
    assert "AAPL" not in quote_state.latest_quote


@pytest.mark.asyncio
async def test_quote_requires_initialized_runtime(monkeypatch, quote_state):
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("AAPL")
    assert exc_info.value.status_code == 503


# ---------------------------------------------------------------------------
# Phase 3: Standalone quote validation & FX/XAUUSD routing regressions
# ---------------------------------------------------------------------------


class _FakeStandaloneQuoteAdapter:
    def __init__(self, quote: Quote) -> None:
        self._quote = quote

    async def get_quote(self, symbol: str) -> Quote:
        return self._quote


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_quote",
    [
        Quote(
            symbol="EURUSD=X", bid=0.0, ask=0.0, last=0.0,
            volume=0.0, timestamp=datetime.now(UTC), source="yahoo",
        ),
        Quote(
            symbol="EURUSD=X", bid=1.08, ask=1.07, last=1.075,
            volume=0.0, timestamp=datetime.now(UTC), source="yahoo",
        ),
        Quote(
            symbol="EURUSD=X", bid=1.07, ask=1.08, last=1.075,
            volume=0.0, timestamp=datetime.now(UTC) - timedelta(hours=2), source="yahoo",
        ),
    ],
)
async def test_standalone_quote_rejects_zero_crossed_and_stale_fx_quotes(
    monkeypatch, bad_quote
):
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    monkeypatch.setattr(
        markets,
        "_build_standalone_readonly_adapter",
        lambda symbol, provider=None: _FakeStandaloneQuoteAdapter(bad_quote),
    )

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("EURUSD=X", standalone=True)
    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_standalone_quote_rejects_ohlcv_only_providers_and_xauusd(monkeypatch):
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)

    for provider in ("deriv", "biquote"):
        with pytest.raises(HTTPException) as exc_info:
            await markets.get_quote("EURUSD=X", provider=provider, standalone=True)
        assert exc_info.value.status_code == 400

    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("XAUUSD=X", standalone=True)
    assert exc_info.value.status_code == 502


def test_validate_standalone_quote_distinguishes_closed_market_last_known():
    # Saturday 12:00 UTC -> US equity regular session is closed.
    saturday_now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    friday_close = datetime(2026, 12, 25, 21, 0, tzinfo=UTC)
    q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=1_000_000.0,
        timestamp=friday_close,
        source="yahoo",
    )
    meta = markets._validate_standalone_quote(q, symbol="AAPL", now=saturday_now)
    assert meta == {
        "is_stale": True,
        "data_freshness": "last_known_closed",
        "market_status": "closed",
    }

    # Monday 15:00 UTC (10:00 ET) -> US equity regular session is OPEN; old quote must fail closed.
    monday_open = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="Quote is stale"):
        markets._validate_standalone_quote(q, symbol="AAPL", now=monday_open)

    # Normal open-market fresh quote (<= 60s) -> open & not stale.
    fresh_open_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=1_000_000.0,
        timestamp=monday_open - timedelta(seconds=20),
        source="yahoo",
    )
    assert markets._validate_standalone_quote(
        fresh_open_q, symbol="AAPL", now=monday_open
    ) == {
        "is_stale": False,
        "data_freshness": "live_or_delayed",
        "market_status": "open",
    }

    # Fresh quote outside regular session reports market_status='closed', not 'unknown'.
    fresh_closed_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=1_000_000.0,
        timestamp=saturday_now - timedelta(seconds=20),
        source="yahoo",
    )
    assert markets._validate_standalone_quote(
        fresh_closed_q, symbol="AAPL", now=saturday_now
    ) == {
        "is_stale": False,
        "data_freshness": "live_or_delayed",
        "market_status": "closed",
    }

    # Older than 7-day closed-market allowance MUST fail closed even on a weekend.
    too_old_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=1_000_000.0,
        timestamp=saturday_now - timedelta(days=7, seconds=1),
        source="yahoo",
    )
    with pytest.raises(ValueError, match="Quote is stale"):
        markets._validate_standalone_quote(too_old_q, symbol="AAPL", now=saturday_now)

    # Future timestamps MUST fail closed during both closed and open sessions.
    future_closed_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=1_000_000.0,
        timestamp=saturday_now + timedelta(seconds=30),
        source="yahoo",
    )
    with pytest.raises(ValueError, match="future"):
        markets._validate_standalone_quote(future_closed_q, symbol="AAPL", now=saturday_now)

    future_open_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=1_000_000.0,
        timestamp=monday_open + timedelta(seconds=30),
        source="yahoo",
    )
    with pytest.raises(ValueError, match="future"):
        markets._validate_standalone_quote(future_open_q, symbol="AAPL", now=monday_open)

    # 24h FX market gets NO closed-market bypass even on Saturday.
    stale_fx_q = Quote(
        symbol="EURUSD=X",
        bid=1.08,
        ask=1.0802,
        last=1.0801,
        volume=0.0,
        timestamp=saturday_now - timedelta(hours=2),
        source="yahoo",
    )
    with pytest.raises(ValueError, match="Quote is stale"):
        markets._validate_standalone_quote(stale_fx_q, symbol="EURUSD=X", now=saturday_now)


@pytest.mark.asyncio
async def test_standalone_get_quote_rejects_over_7d_and_does_not_pollute_runtime_state(
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from nexustrade.runtime.state import get_runtime_state

    saturday_now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return saturday_now if tz is None else saturday_now.astimezone(tz)

    state = get_runtime_state()
    state.clear_quote("AAPL")

    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    monkeypatch.setattr(markets, "datetime", _FrozenDatetime)

    old_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=100.0,
        timestamp=saturday_now - timedelta(days=8),
        source="yahoo",
    )
    adapter = SimpleNamespace(get_quote=AsyncMock(return_value=old_q))
    monkeypatch.setattr(markets, "_build_standalone_readonly_adapter", lambda *a, **k: adapter)
    with pytest.raises(HTTPException) as exc_info:
        await markets.get_quote("AAPL", standalone=True)
    assert exc_info.value.status_code == 502

    # Valid closed-market weekend quote returns explicit stale metadata without mutating state.
    friday_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=100.0,
        timestamp=datetime(2026, 12, 25, 21, 0, tzinfo=UTC),
        source="yahoo",
    )
    adapter.get_quote = AsyncMock(return_value=friday_q)
    out = await markets.get_quote("AAPL", standalone=True)
    assert out["standalone"] is True
    assert out["is_stale"] is True
    assert out["data_freshness"] == "last_known_closed"
    assert out["market_status"] == "closed"
    assert "AAPL" not in state.latest_quote

    # Future timestamp via HTTP endpoint also fails closed with 502.
    future_q = Quote(
        symbol="AAPL",
        bid=342.0,
        ask=343.0,
        last=342.5,
        volume=100.0,
        timestamp=saturday_now + timedelta(seconds=60),
        source="yahoo",
    )
    adapter.get_quote = AsyncMock(return_value=future_q)
    with pytest.raises(HTTPException) as exc_future:
        await markets.get_quote("AAPL", standalone=True)
    assert exc_future.value.status_code == 502


@pytest.mark.asyncio
async def test_standalone_bars_routes_xauusd_deriv_with_biquote_fallback(monkeypatch):
    class _FailDeriv:
        name = "deriv"

        async def get_ohlcv(self, symbol, timeframe, start, end):
            raise RuntimeError("deriv unavailable")

    class _OkBiquote:
        name = "biquote"

        async def get_ohlcv(self, symbol, timeframe, start, end):
            return [
                OHLCV(
                    timestamp=end - timedelta(hours=1),
                    open=3550.0, high=3560.0, low=3545.0, close=3555.0,
                    volume=0.0, symbol=symbol, timeframe=timeframe, source="biquote",
                )
            ]

    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    monkeypatch.setattr(
        markets,
        "_build_standalone_bar_adapters",
        lambda symbol, provider=None: [_FailDeriv(), _OkBiquote()],
    )

    bars = await markets.get_bars("XAUUSD=X", timeframe="1h", days=2, standalone=True)
    assert len(bars) == 1
    assert bars[0]["source"] == "biquote"
    assert bars[0]["symbol"] == "XAUUSD=X"


def test_standalone_bar_adapters_prefer_deriv_for_fx_and_xauusd():
    xau_names = [a.name for a in markets._build_standalone_bar_adapters("XAUUSD=X")]
    fx_names = [a.name for a in markets._build_standalone_bar_adapters("EURUSD=X")]
    eq_names = [a.name for a in markets._build_standalone_bar_adapters("AAPL")]

    assert xau_names == ["deriv", "biquote"]
    assert fx_names == ["deriv", "yahoo"]
    assert eq_names == ["yahoo"]


def test_symbol_session_does_not_misclassify_non_us_exchanges():
    assert markets._symbol_session("9988.HK") is None
    assert markets._symbol_session("7203.T") is None
    assert markets._symbol_session("SAP.DE") is None
    assert markets._symbol_session("RELIANCE.NS") is markets.NSE_REGULAR
    assert markets._symbol_session("AAPL") is markets.US_EQUITY_REGULAR


@pytest.mark.asyncio
async def test_standalone_get_quote_captures_now_after_provider_fetch(monkeypatch):
    t_start = datetime(2026, 12, 28, 15, 0, 0, tzinfo=UTC)
    t_quote = datetime(2026, 12, 28, 15, 0, 2, tzinfo=UTC)
    t_after = datetime(2026, 12, 28, 15, 0, 5, tzinfo=UTC)
    clock = {"now": t_start}

    class _AdvancingDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = clock["now"]
            return current if tz is None else current.astimezone(tz)

    class _SlowAdapter:
        async def get_quote(self, symbol: str) -> Quote:
            # Simulate network latency where provider stamps quote after request began.
            clock["now"] = t_after
            return Quote(
                symbol=symbol,
                bid=100.0,
                ask=101.0,
                last=100.5,
                volume=500.0,
                timestamp=t_quote,
                source="yahoo",
            )

    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: None)
    monkeypatch.setattr(markets, "datetime", _AdvancingDatetime)
    monkeypatch.setattr(
        markets, "_build_standalone_readonly_adapter", lambda *a, **k: _SlowAdapter()
    )

    out = await markets.get_quote("AAPL", standalone=True)
    assert out["standalone"] is True
    assert out["is_stale"] is False
    assert out["market_status"] == "open"
    assert out["age_seconds"] == 3.0


def test_validate_ohlcv_bars_rejects_naive_timestamp_and_boolean_values():
    from nexustrade.data.validation import validate_ohlcv_bars

    start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    end = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)

    # Use duck-typed objects to bypass OHLCV.__post_init__ and test defense-in-depth.
    naive_bar = SimpleNamespace(
        timestamp=datetime(2026, 12, 1, 12, 0),
        open=100.0, high=101.0, low=99.0, close=100.5, volume=10.0,
        symbol="AAPL", timeframe="1d", source="yahoo",
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_ohlcv_bars([naive_bar], symbol="AAPL", timeframe="1d", start=start, end=end)  # type: ignore[list-item]

    bool_bar = SimpleNamespace(
        timestamp=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
        open=True, high=2.0, low=1.0, close=1.5, volume=10.0,
        symbol="AAPL", timeframe="1d", source="yahoo",
    )
    with pytest.raises(ValueError, match="must be numeric"):
        validate_ohlcv_bars([bool_bar], symbol="AAPL", timeframe="1d", start=start, end=end)  # type: ignore[list-item]
