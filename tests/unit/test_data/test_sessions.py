"""Exchange session timezone and holiday tests."""

from datetime import UTC, date, datetime, time

import pytest

from nexustrade.data.sessions import NSE_REGULAR, US_EQUITY_REGULAR, TradingSession


def test_nse_session_uses_india_local_time_and_utc_conversion():
    bounds = NSE_REGULAR.session_bounds(date(2026, 1, 5))
    assert bounds == (
        datetime(2026, 1, 5, 3, 45, tzinfo=UTC),
        datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
    )
    assert NSE_REGULAR.is_open(datetime(2026, 1, 5, 5, 0, tzinfo=UTC))
    assert not NSE_REGULAR.is_open(datetime(2026, 1, 5, 10, 0, tzinfo=UTC))


def test_us_session_observes_dst_without_hardcoded_utc_offsets():
    winter = US_EQUITY_REGULAR.session_bounds(date(2026, 1, 5))
    summer = US_EQUITY_REGULAR.session_bounds(date(2026, 7, 6))
    assert winter[0] == datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
    assert summer[0] == datetime(2026, 7, 6, 13, 30, tzinfo=UTC)


def test_session_excludes_weekends_and_explicit_holidays():
    session = TradingSession(
        name="test", timezone="UTC", open_time=time(9), close_time=time(17),
        holidays=frozenset({date(2026, 1, 5)}),
    )
    assert session.session_bounds(date(2026, 1, 3)) is None
    assert session.session_bounds(date(2026, 1, 5)) is None
    assert session.session_bounds(date(2026, 1, 6)) is not None


def test_session_requires_aware_timestamp_and_valid_wall_clock_range():
    with pytest.raises(ValueError, match="timezone-aware"):
        NSE_REGULAR.is_open(datetime(2026, 1, 5, 10))
    with pytest.raises(ValueError, match="Overnight"):
        TradingSession(
            name="overnight", timezone="UTC",
            open_time=time(22), close_time=time(6),
        )
