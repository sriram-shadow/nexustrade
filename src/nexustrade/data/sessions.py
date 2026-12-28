"""Exchange-session helpers with explicit IANA timezone handling.

Holiday calendars are caller-supplied; this module never guesses holidays or
silently treats UTC midnight as an exchange session boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True)
class TradingSession:
    name: str
    timezone: str
    open_time: time
    close_time: time
    weekdays: frozenset[int] = field(default_factory=lambda: frozenset(range(5)))
    holidays: frozenset[date] = frozenset()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Session name must not be empty")
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone: {self.timezone}") from exc
        if self.open_time.tzinfo is not None or self.close_time.tzinfo is not None:
            raise ValueError("Session wall-clock times must be timezone-naive")
        if self.open_time >= self.close_time:
            raise ValueError("Overnight sessions are not supported; split them by date")
        if not self.weekdays or any(day < 0 or day > 6 for day in self.weekdays):
            raise ValueError("weekdays must contain values from 0 (Monday) to 6 (Sunday)")

    @property
    def zone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def session_bounds(self, session_date: date) -> tuple[datetime, datetime] | None:
        """Return the exchange session's UTC open/close, or None on a holiday."""
        if session_date.weekday() not in self.weekdays or session_date in self.holidays:
            return None
        local_open = datetime.combine(session_date, self.open_time, tzinfo=self.zone)
        local_close = datetime.combine(session_date, self.close_time, tzinfo=self.zone)
        return local_open.astimezone(UTC), local_close.astimezone(UTC)

    def is_open(self, timestamp: datetime) -> bool:
        """Whether an aware timestamp falls inside the regular session [open, close)."""
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Session timestamp must be timezone-aware")
        local = timestamp.astimezone(self.zone)
        bounds = self.session_bounds(local.date())
        if bounds is None:
            return False
        open_utc, close_utc = bounds
        instant = timestamp.astimezone(UTC)
        return open_utc <= instant < close_utc


NSE_REGULAR = TradingSession(
    name="NSE regular",
    timezone="Asia/Kolkata",
    open_time=time(9, 15),
    close_time=time(15, 30),
)
US_EQUITY_REGULAR = TradingSession(
    name="US equity regular",
    timezone="America/New_York",
    open_time=time(9, 30),
    close_time=time(16, 0),
)
