"""Shared closed-candle validation and staleness filtering."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from nexustrade.context.models import RejectedCandidate, RejectionReason
from nexustrade.core.models import OHLCV
from nexustrade.strategy.base import timeframe_duration


def _is_finite_pos(value: float | None) -> bool:
    return (
        value is not None
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def validate_and_filter_closed_bars(
    bars: Sequence[OHLCV],
    *,
    symbol: str,
    market: str,
    timeframe: str,
    as_of_utc: datetime,
    min_candles: int,
    max_stale_age_seconds: Mapping[str, int],
) -> tuple[list[OHLCV] | None, RejectedCandidate | None]:
    """Validate OHLCV integrity, exclude unclosed/future bars, and enforce freshness."""
    if not bars:
        return None, RejectedCandidate(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            reason_code=RejectionReason.EMPTY_DATA,
            reason_detail="Provider or dataset returned zero bars",
        )

    duration = timeframe_duration(timeframe)
    expected_sym = symbol.strip().upper()
    prev_ts: datetime | None = None
    closed: list[OHLCV] = []

    for idx, bar in enumerate(bars):
        if bar.symbol.strip().upper() != expected_sym:
            return None, RejectedCandidate(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                reason_code=RejectionReason.INVALID_OHLCV,
                reason_detail=f"Bar {idx} symbol mismatch: expected {symbol}, got {bar.symbol}",
            )
        if bar.timeframe != timeframe:
            return None, RejectedCandidate(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                reason_code=RejectionReason.INVALID_OHLCV,
                reason_detail=(
                    f"Bar {idx} timeframe mismatch: expected {timeframe}, got {bar.timeframe}"
                ),
            )
        ts = bar.timestamp
        if ts.tzinfo is None or ts.utcoffset() is None:
            return None, RejectedCandidate(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                reason_code=RejectionReason.INVALID_OHLCV,
                reason_detail=f"Bar {idx} timestamp is missing timezone info",
            )
        ts_utc = ts.astimezone(UTC)
        if prev_ts is not None and ts_utc <= prev_ts:
            kind = "duplicate" if ts_utc == prev_ts else "out-of-order"
            return None, RejectedCandidate(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                reason_code=RejectionReason.INVALID_OHLCV,
                reason_detail=f"Bar {idx} timestamp is {kind}",
            )
        prev_ts = ts_utc

        for fld in ("open", "high", "low", "close"):
            val = getattr(bar, fld)
            if not _is_finite_pos(val):
                return None, RejectedCandidate(
                    symbol=symbol,
                    market=market,
                    timeframe=timeframe,
                    reason_code=RejectionReason.INVALID_OHLCV,
                    reason_detail=f"Bar {idx} {fld} must be finite and positive",
                )
        if (
            isinstance(bar.volume, bool)
            or not math.isfinite(float(bar.volume))
            or float(bar.volume) < 0.0
        ):
            return None, RejectedCandidate(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                reason_code=RejectionReason.INVALID_OHLCV,
                reason_detail=f"Bar {idx} volume must be finite and non-negative",
            )
        if bar.high < max(bar.open, bar.low, bar.close) or bar.low > min(
            bar.open, bar.high, bar.close
        ):
            return None, RejectedCandidate(
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                reason_code=RejectionReason.INVALID_OHLCV,
                reason_detail=f"Bar {idx} high/low inconsistent with open/close",
            )

        if ts_utc + duration <= as_of_utc:
            closed.append(bar)

    if not closed:
        return None, RejectedCandidate(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            reason_code=RejectionReason.NO_CLOSED_CANDLES,
            reason_detail=f"No candles closed on or before {as_of_utc.isoformat()}",
        )

    if len(closed) < min_candles:
        return None, RejectedCandidate(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            reason_code=RejectionReason.INSUFFICIENT_CANDLES,
            reason_detail=(
                f"Only {len(closed)} closed candles available; require at least {min_candles}"
            ),
        )

    last_close_ts = closed[-1].timestamp.astimezone(UTC) + duration
    age_seconds = max(0.0, (as_of_utc - last_close_ts).total_seconds())
    max_age = max_stale_age_seconds.get(timeframe)
    if max_age is not None and age_seconds > max_age:
        return None, RejectedCandidate(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            reason_code=RejectionReason.STALE_DATA,
            reason_detail=(
                f"Latest closed candle age {age_seconds:.0f}s exceeds limit {max_age}s "
                f"(last closed at {last_close_ts.isoformat()})"
            ),
            evidence={
                "age_seconds": round(age_seconds, 1),
                "max_age_seconds": float(max_age),
            },
        )

    return closed, None
