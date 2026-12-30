"""Regression tests for Yahoo Finance adapter normalization."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from nexustrade.data.adapters import yahoo
from nexustrade.data.validation import validate_quote


class FakeTicker:
    def __init__(self, info):
        self.info = info


@pytest.mark.asyncio
async def test_get_ohlcv_filters_bars_outside_exact_requested_window(monkeypatch):
    start = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)
    end = start + timedelta(hours=2)
    index = pd.to_datetime([
        start - timedelta(minutes=1),
        start + timedelta(minutes=30),
        end + timedelta(minutes=1),
    ], utc=True)
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [1000.0, 1100.0, 1200.0],
        },
        index=index,
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    bars = await yahoo.YahooFinanceAdapter().get_ohlcv("AAPL", "1h", start, end)

    assert len(bars) == 1
    assert bars[0].timestamp == start + timedelta(minutes=30)


@pytest.mark.asyncio
async def test_yahoo_historical_request_includes_end_calendar_day(monkeypatch):
    start = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)
    end = datetime(2026, 11, 30, 17, 0, tzinfo=UTC)
    captured = {}

    def fake_download(symbol, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=fake_download))

    await yahoo.YahooFinanceAdapter().get_ohlcv("AAPL", "1h", start, end)

    assert captured["start"] == "2026-11-30"
    assert captured["end"] == "2026-12-01"


@pytest.mark.asyncio
async def test_get_quote_returns_invalid_sentinel_for_crossed_market(monkeypatch):
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(
        yahoo,
        "yf",
        SimpleNamespace(Ticker=lambda symbol: FakeTicker({
            "bid": 200.0,
            "ask": 199.0,
            "regularMarketPrice": 199.5,
            "regularMarketVolume": 1000,
            "regularMarketTime": datetime.now(UTC).timestamp(),
        })),
    )

    quote = await yahoo.YahooFinanceAdapter().get_quote("AAPL")

    assert quote.symbol == "AAPL"
    assert quote.bid == 0.0
    assert quote.ask == 0.0
    assert quote.last == 0.0


@pytest.mark.asyncio
async def test_get_quote_uses_yahoo_market_timestamp_not_fetch_time(monkeypatch):
    market_timestamp = datetime.now(UTC) - timedelta(minutes=5)
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(
        yahoo,
        "yf",
        SimpleNamespace(Ticker=lambda symbol: FakeTicker({
            "bid": 199.0,
            "ask": 200.0,
            "regularMarketPrice": 199.5,
            "regularMarketVolume": 1000,
            "regularMarketTime": market_timestamp.timestamp(),
        })),
    )

    quote = await yahoo.YahooFinanceAdapter().get_quote("AAPL")

    assert quote.timestamp == market_timestamp
    with pytest.raises(ValueError, match="stale"):
        validate_quote(quote, symbol="AAPL", max_age_seconds=60)


@pytest.mark.asyncio
async def test_get_quote_rejects_missing_market_timestamp(monkeypatch):
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(
        yahoo,
        "yf",
        SimpleNamespace(Ticker=lambda symbol: FakeTicker({
            "bid": 199.0,
            "ask": 200.0,
            "regularMarketPrice": 199.5,
            "regularMarketVolume": 1000,
        })),
    )

    quote = await yahoo.YahooFinanceAdapter().get_quote("AAPL")

    assert quote.bid == 0.0
    assert quote.ask == 0.0
    assert quote.last == 0.0



@pytest.mark.asyncio
async def test_yahoo_4h_bars_are_resampled_from_hourly_with_us_session_alignment(monkeypatch):
    start = datetime(2026, 1, 5, 14, 0, tzinfo=UTC)
    timestamps = pd.date_range(
        "2026-01-05 14:30:00+00:00", periods=5, freq="1h"
    )
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [10.0, 20.0, 30.0, 40.0, 50.0],
        },
        index=timestamps,
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
        "AAPL", "4h", start, datetime(2026, 1, 5, 20, 0, tzinfo=UTC)
    )

    assert len(bars) == 2
    assert [bar.timeframe for bar in bars] == ["4h", "4h"]
    assert bars[0].timestamp == datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
    assert bars[0].open == 100.0
    assert bars[0].high == 104.0
    assert bars[0].low == 99.0
    assert bars[0].close == 103.5
    assert bars[0].volume == 100.0
    assert bars[1].timestamp == datetime(2026, 1, 5, 18, 30, tzinfo=UTC)



@pytest.mark.asyncio
async def test_yahoo_localizes_naive_us_equity_candles_to_new_york_time(monkeypatch):
    frame = pd.DataFrame(
        {
            "Open": [100.0], "High": [101.0], "Low": [99.0],
            "Close": [100.5], "Volume": [1000.0],
        },
        index=pd.DatetimeIndex(["2026-01-05 09:30:00"]),
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
        "AAPL", "1h",
        datetime(2026, 1, 5, 14, 0, tzinfo=UTC),
        datetime(2026, 1, 5, 16, 0, tzinfo=UTC),
    )

    assert len(bars) == 1
    assert bars[0].timestamp == datetime(2026, 1, 5, 14, 30, tzinfo=UTC)


@pytest.mark.asyncio
async def test_yahoo_localizes_naive_us_equity_candles_to_utc(monkeypatch):
    frame = pd.DataFrame(
        {"Open": [100.0], "High": [101.0], "Low": [99.0],
         "Close": [100.5], "Volume": [1000.0]},
        index=pd.DatetimeIndex(["2026-01-05 09:30:00"]),
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))
    bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
        "AAPL", "1h", datetime(2026, 1, 5, 14, 0, tzinfo=UTC),
        datetime(2026, 1, 5, 16, 0, tzinfo=UTC))
    assert len(bars) == 1
    assert bars[0].timestamp == datetime(2026, 1, 5, 14, 30, tzinfo=UTC)


@pytest.mark.asyncio
async def test_yahoo_rejects_unknown_timeframe_instead_of_fetching_daily(monkeypatch):
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    with pytest.raises(ValueError, match="Unsupported Yahoo timeframe"):
        await yahoo.YahooFinanceAdapter().get_ohlcv(
            "AAPL", "2h", datetime(2026, 1, 5, tzinfo=UTC),
            datetime(2026, 1, 6, tzinfo=UTC))


@pytest.mark.asyncio
async def test_yahoo_4h_start_inside_bucket_does_not_return_partial_candle(monkeypatch):
    index = pd.date_range("2026-01-05 14:30:00+00:00", periods=5, freq="1h")
    frame = pd.DataFrame(
        {"Open": [100,101,102,103,104], "High": [101,102,103,104,105],
         "Low": [99,100,101,102,103], "Close": [100,101,102,103,104],
         "Volume": [10,20,30,40,50]}, index=index)
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))
    bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
        "AAPL", "4h", datetime(2026, 1, 5, 16, 30, tzinfo=UTC),
        datetime(2026, 1, 5, 22, 0, tzinfo=UTC))
    assert len(bars) == 1
    assert bars[0].timestamp == datetime(2026, 1, 5, 18, 30, tzinfo=UTC)
    assert bars[0].open == 104


@pytest.mark.asyncio
async def test_yahoo_accepts_one_week_alias(monkeypatch):
    captured = {}
    def fake_download(symbol, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame()
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=fake_download))
    await yahoo.YahooFinanceAdapter().get_ohlcv(
        "AAPL", "1wk", datetime(2026, 1, 5, tzinfo=UTC),
        datetime(2026, 1, 12, tzinfo=UTC))
    assert captured["interval"] == "1wk"


@pytest.mark.asyncio
async def test_yahoo_skips_corrupt_ohlcv_rows_and_keeps_valid_bars(monkeypatch, caplog):
    import logging

    index = pd.date_range("2026-12-01 00:00:00+00:00", periods=4, freq="1D")
    frame = pd.DataFrame(
        {
            "Open": [1.08, 1.08, 1.08, 1.08],
            "High": [1.09, 1.08427, 1.09, float("nan")],
            "Low": [1.07, 1.07, 1.07648, 1.07],
            "Close": [1.085, 1.08441, 1.07619, 1.08],  # row1 C>H, row2 C<L, row3 NaN
            "Volume": [0.0, 0.0, 0.0, 0.0],
        },
        index=index,
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    with caplog.at_level(logging.WARNING, logger="nexustrade.data.adapters.yahoo"):
        bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
            "EURUSD=X",
            "1d",
            datetime(2026, 11, 30, tzinfo=UTC),
            datetime(2026, 12, 10, tzinfo=UTC),
        )

    assert len(bars) == 1
    assert bars[0].timestamp == datetime(2026, 12, 1, tzinfo=UTC)
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "Skipped 3 invalid Yahoo OHLCV row(s)" in m
        and "inconsistent_ohlc=2" in m
        and "non_finite=1" in m
        for m in messages
    )


@pytest.mark.asyncio
async def test_yahoo_skips_non_numeric_missing_inf_and_retains_surrounding_valid_rows(
    monkeypatch, caplog
):
    import logging

    index = pd.date_range("2026-12-01 00:00:00+00:00", periods=9, freq="1D")
    frame = pd.DataFrame(
        {
            "Open": [100.0, "N/A", None, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0],
            "High": [105.0, 105.0, 105.0, float("nan"), float("inf"), 108.0, 107.0, 110.0, 111.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, float("-inf"), 104.0, 105.0, 106.0],
            "Close": [102.0, 101.0, 101.0, 101.0, 101.0, 105.0, 108.0, 104.0, 109.0],
            "Volume": [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 2000],
        },
        index=index,
        dtype=object,
    )
    # Row 0: valid (2026-12-01)
    # Row 1: "N/A" -> non_numeric_or_missing
    # Row 2: None -> non_numeric_or_missing
    # Row 3: NaN -> non_finite
    # Row 4: +inf -> non_finite
    # Row 5: -inf -> non_finite
    # Row 6: Close 108 > High 107 -> inconsistent_ohlc
    # Row 7: Close 104 < Low 105 -> inconsistent_ohlc
    # Row 8: valid (2026-12-09)
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    with caplog.at_level(logging.WARNING, logger="nexustrade.data.adapters.yahoo"):
        bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
            "AAPL",
            "1d",
            datetime(2026, 11, 30, tzinfo=UTC),
            datetime(2026, 12, 10, tzinfo=UTC),
        )

    assert [b.timestamp for b in bars] == [
        datetime(2026, 12, 1, tzinfo=UTC),
        datetime(2026, 12, 9, tzinfo=UTC),
    ]
    assert [b.close for b in bars] == [102.0, 109.0]
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "Skipped 7 invalid Yahoo OHLCV row(s)" in m
        and "non_numeric_or_missing=2" in m
        and "non_finite=3" in m
        and "inconsistent_ohlc=2" in m
        for m in messages
    )


@pytest.mark.asyncio
async def test_yahoo_skips_nat_timestamp_and_retains_valid_rows(monkeypatch, caplog):
    import logging

    index = pd.DatetimeIndex(
        ["2026-12-01 00:00:00+00:00", pd.NaT, "2026-12-03 00:00:00+00:00"]
    )
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [105.0, 106.0, 107.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [102.0, 103.0, 104.0],
            "Volume": [100, 100, 100],
        },
        index=index,
    )
    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(download=lambda *a, **k: frame))

    with caplog.at_level(logging.WARNING, logger="nexustrade.data.adapters.yahoo"):
        bars = await yahoo.YahooFinanceAdapter().get_ohlcv(
            "AAPL",
            "1d",
            datetime(2026, 11, 30, tzinfo=UTC),
            datetime(2026, 12, 5, tzinfo=UTC),
        )

    assert [b.close for b in bars] == [102.0, 104.0]
    assert any("invalid_timestamp=1" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_yahoo_quote_rejects_boolean_fields(monkeypatch):
    class _FakeTicker:
        info = {
            "bid": True,
            "ask": 2.0,
            "regularMarketPrice": 1.5,
            "regularMarketVolume": 100,
            "regularMarketTime": int(datetime(2026, 12, 28, 15, 0, tzinfo=UTC).timestamp()),
        }

    monkeypatch.setattr(yahoo, "_YF_AVAILABLE", True)
    monkeypatch.setattr(yahoo, "yf", SimpleNamespace(Ticker=lambda s: _FakeTicker()))
    q = await yahoo.YahooFinanceAdapter().get_quote("AAPL")
    assert q.last == 0.0
