"""Validation for canonical OHLCV bars returned by market-data providers."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from nexustrade.core.models import OHLCV, Quote


def validate_ohlcv_bars(
    bars: list[OHLCV],
    *,
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
) -> None:
    """Raise ValueError when a provider returns unsafe or inconsistent bars.

    We deliberately do not infer missing candles from elapsed time: equity
    holidays, exchange sessions, and the Forex weekend make a generic gap
    detector unreliable without an exchange calendar.
    """
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("OHLCV request start must be timezone-aware")
    if end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("OHLCV request end must be timezone-aware")
    if start > end:
        raise ValueError("OHLCV request start must not be after end")
    if not bars:
        raise ValueError("OHLCV response is empty")

    previous_timestamp: datetime | None = None
    for index, bar in enumerate(bars):
        prefix = f"OHLCV bar {index}"
        if bar.symbol != symbol:
            raise ValueError(f"{prefix} symbol mismatch: expected {symbol}, got {bar.symbol}")
        if bar.timeframe != timeframe:
            raise ValueError(
                f"{prefix} timeframe mismatch: expected {timeframe}, got {bar.timeframe}"
            )
        timestamp = bar.timestamp
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError(f"{prefix} timestamp must be timezone-aware")
        if timestamp < start or timestamp > end:
            raise ValueError(f"{prefix} timestamp is outside the requested range")
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            reason = "duplicate" if timestamp == previous_timestamp else "out of order"
            raise ValueError(f"{prefix} timestamp is {reason}")
        previous_timestamp = timestamp

        values = {
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
        }
        for field_name, value in values.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{prefix} {field_name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{prefix} {field_name} must be finite")

        if min(bar.open, bar.high, bar.low, bar.close) <= 0:
            raise ValueError(f"{prefix} OHLC prices must be positive")
        if bar.volume < 0:
            raise ValueError(f"{prefix} volume must not be negative")
        if bar.high < max(bar.open, bar.low, bar.close):
            raise ValueError(f"{prefix} high is inconsistent with OHLC prices")
        if bar.low > min(bar.open, bar.high, bar.close):
            raise ValueError(f"{prefix} low is inconsistent with OHLC prices")


def validate_quote(
    quote: Quote,
    *,
    symbol: str,
    max_age_seconds: float = 60.0,
    now: datetime | None = None,
) -> None:
    """Raise ValueError for unsafe, inconsistent, or stale provider quotes.

    max_age_seconds is configurable by the DataRouter caller. now is
    injectable to keep freshness checks deterministic in tests.
    """
    if (
        not isinstance(max_age_seconds, (int, float))
        or isinstance(max_age_seconds, bool)
        or not math.isfinite(max_age_seconds)
        or max_age_seconds <= 0
    ):
        raise ValueError("Quote maximum age must be a finite positive number")
    if quote.symbol != symbol:
        raise ValueError(
            f"Quote symbol mismatch: expected {symbol}, got {quote.symbol}"
        )

    for field_name in ("bid", "ask", "last", "volume"):
        value = getattr(quote, field_name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"Quote {field_name} must be numeric")
        if not math.isfinite(value):
            raise ValueError(f"Quote {field_name} must be finite")

    if quote.bid <= 0 or quote.ask <= 0 or quote.last <= 0:
        raise ValueError("Quote bid, ask, and last prices must be positive")
    if quote.volume < 0:
        raise ValueError("Quote volume must not be negative")
    if quote.bid > quote.ask:
        raise ValueError("Quote bid must not exceed ask")

    if (
        quote.timestamp.tzinfo is None
        or quote.timestamp.utcoffset() is None
    ):
        raise ValueError("Quote timestamp must be timezone-aware")

    current_time = now or datetime.now(UTC)
    if current_time.tzinfo is None or current_time.utcoffset() is None:
        raise ValueError("Quote validation time must be timezone-aware")
    age_seconds = (current_time - quote.timestamp).total_seconds()
    if age_seconds < 0:
        raise ValueError("Quote timestamp is in the future")
    if age_seconds > max_age_seconds:
        raise ValueError(
            f"Quote is stale: age {age_seconds:.3f}s exceeds "
            f"maximum {max_age_seconds:.3f}s"
        )
