"""Tests for historical OHLCV normalization, resampling and persistence."""

from datetime import UTC, datetime, timedelta
from dataclasses import replace

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.data.historical import (
    HistoricalBarStore,
    normalize_ohlcv_bars,
    resample_ohlcv,
)


def _bar(minute: int, *, source: str = "yahoo", close: float | None = None):
    timestamp = datetime(2026, 1, 5, 9, minute, tzinfo=UTC)
    price = close if close is not None else 100 + minute
    return OHLCV(
        timestamp=timestamp, open=price - 0.5, high=price + 1,
        low=price - 1, close=price, volume=10, symbol="AAPL",
        timeframe="5m", source=source,
    )


def test_normalization_sorts_and_deduplicates_identical_bars():
    bars = [_bar(10), _bar(0), _bar(10)]
    result = normalize_ohlcv_bars(bars)
    assert [bar.timestamp.minute for bar in result] == [0, 10]


def test_normalization_rejects_conflicting_duplicate_timestamp():
    with pytest.raises(ValueError, match="Conflicting or duplicate"):
        normalize_ohlcv_bars([_bar(10), _bar(10, close=105)])


def test_resample_aggregates_ohlcv_without_inventing_missing_bars():
    bars = [_bar(0, close=100), _bar(5, close=102), _bar(10, close=101)]
    result = resample_ohlcv(bars, "15m")
    assert len(result) == 1
    bar = result[0]
    assert bar.timestamp == datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    assert bar.open == pytest.approx(99.5)
    assert bar.high == pytest.approx(103)
    assert bar.low == pytest.approx(99)
    assert bar.close == pytest.approx(101)
    assert bar.volume == 30
    assert bar.metadata["source_bar_count"] == 3


def test_resample_rejects_invalid_mixed_source_and_non_multiple_timeframe():
    with pytest.raises(ValueError, match="one symbol, source"):
        resample_ohlcv([_bar(0), _bar(5, source="other")], "15m")
    # 5m -> 1h is a valid multiple; 2m -> 5m is not.
    with pytest.raises(ValueError, match="multiple"):
        resample_ohlcv([replace(_bar(0), timeframe="2m")], "5m")


def test_resample_supports_utc_calendar_buckets():
    bars = [
        _bar(0). __class__(
            timestamp=datetime(2026, 1, 5, 23, 55, tzinfo=UTC),
            open=100, high=101, low=99, close=100, volume=5,
            symbol="AAPL", timeframe="5m", source="yahoo",
        ),
        _bar(0). __class__(
            timestamp=datetime(2026, 1, 6, 0, 0, tzinfo=UTC),
            open=100, high=102, low=98, close=101, volume=6,
            symbol="AAPL", timeframe="5m", source="yahoo",
        ),
    ]
    daily = resample_ohlcv(bars, "1d")
    assert len(daily) == 2
    assert daily[0].timestamp == datetime(2026, 1, 5, tzinfo=UTC)
    weekly = resample_ohlcv(bars, "1w")
    assert len(weekly) == 1
    monthly = resample_ohlcv(bars, "1M")
    assert len(monthly) == 1


def test_store_round_trip_range_filter_and_source_provenance(tmp_path):
    store = HistoricalBarStore(tmp_path / "bars.sqlite3")
    bars = [_bar(0), _bar(5)]
    assert store.save(bars) == 2
    assert store.save(bars) == 2
    loaded = store.load(
        "AAPL", "5m", bars[0].timestamp, bars[1].timestamp, source="yahoo"
    )
    assert len(loaded) == 2
    assert loaded[0].source == "yahoo"
    assert loaded[0].metadata == {}


def test_store_rejects_conflicting_bar_across_separate_saves(tmp_path):
    store = HistoricalBarStore(tmp_path / "bars.sqlite3")
    original = _bar(0, close=100)
    changed = _bar(0, close=105)
    assert store.save([original]) == 1
    with pytest.raises(ValueError, match="Conflicting historical OHLCV bar"):
        store.save([changed])
    loaded = store.load(
        "AAPL", "5m", original.timestamp, original.timestamp, source="yahoo"
    )
    assert len(loaded) == 1
    assert loaded[0].close == original.close


def test_store_rejects_invalid_ohlcv_before_persisting(tmp_path):
    store = HistoricalBarStore(tmp_path / "bars.sqlite3")
    invalid = _bar(0)
    invalid.high = invalid.low - 1
    with pytest.raises(ValueError, match="high is inconsistent"):
        store.save([invalid])
    assert store.load(
        "AAPL", "5m", invalid.timestamp, invalid.timestamp
    ) == []


def test_store_refuses_to_archive_deriv_raw_feed(tmp_path):
    store = HistoricalBarStore(tmp_path / "bars.sqlite3")
    with pytest.raises(ValueError, match="prohibit durable raw-bar storage"):
        store.save([_bar(0, source="deriv")])


def test_store_rejects_naive_ranges(tmp_path):
    store = HistoricalBarStore(tmp_path / "bars.sqlite3")
    with pytest.raises(ValueError, match="timezone-aware"):
        store.load(
            "AAPL", "5m", datetime(2026, 1, 1), datetime(2026, 1, 2)
        )


def test_resample_daily_bars_into_weekly_and_monthly_buckets():
    daily = [
        replace(_bar(0), timestamp=datetime(2026, 1, day, tzinfo=UTC),
                timeframe="1d", open=100, high=102, low=98, close=101, volume=10)
        for day in (5, 6, 7)
    ]
    weekly = resample_ohlcv(daily, "1w")
    monthly = resample_ohlcv(daily, "1M")
    assert len(weekly) == len(monthly) == 1
    assert weekly[0].volume == monthly[0].volume == 30


def test_store_refuses_prefixed_deriv_source(tmp_path):
    store = HistoricalBarStore(tmp_path / "bars.sqlite3")
    with pytest.raises(ValueError, match="prohibit durable raw-bar storage"):
        store.save([replace(_bar(0), source="deriv:frxXAUUSD")])
