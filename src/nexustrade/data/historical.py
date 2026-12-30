"""Historical OHLCV utilities and a provider-aware SQLite bar store.

Bars remain UTC and retain their original source. The store intentionally
refuses providers whose terms prohibit archival of their raw market feed.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nexustrade.core.models import OHLCV
from nexustrade.data.sessions import TradingSession
from nexustrade.data.validation import validate_ohlcv_bars

_FIXED_SECONDS = {
    "1m": 60, "2m": 120, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400,
}
_SUPPORTED_TARGETS = {*_FIXED_SECONDS, "1d", "1w", "1M"}
# Deriv's public feed terms limit caching to 24 hours and prohibit archiving
# its raw feed. Keep that source out of durable historical storage.
_NON_ARCHIVABLE_SOURCES = {"deriv"}


def normalize_ohlcv_bars(
    bars: Iterable[OHLCV], *, deduplicate: bool = True
) -> list[OHLCV]:
    """Return chronological bars, optionally removing exact duplicate rows.

    Conflicting bars at the same symbol/timeframe/source/timestamp are rejected
    rather than silently choosing one provider payload.
    """
    indexed: dict[tuple[str, str, str, datetime], OHLCV] = {}
    for bar in bars:
        key = (bar.symbol, bar.timeframe, bar.source, bar.timestamp)
        previous = indexed.get(key)
        if previous is not None:
            same = (
                previous.open, previous.high, previous.low, previous.close,
                previous.volume, previous.metadata,
            ) == (
                bar.open, bar.high, bar.low, bar.close, bar.volume, bar.metadata,
            )
            if not deduplicate or not same:
                raise ValueError(f"Conflicting or duplicate OHLCV bar at {bar.timestamp}")
            continue
        indexed[key] = bar
    return sorted(indexed.values(), key=lambda bar: (bar.timestamp, bar.source))


def _validate_groups(bars: list[OHLCV]) -> None:
    """Validate each provider/symbol/timeframe series before use or storage."""
    groups: dict[tuple[str, str, str], list[OHLCV]] = defaultdict(list)
    for bar in bars:
        groups[(bar.symbol, bar.timeframe, bar.source)].append(bar)
    for (symbol, timeframe, _source), group in groups.items():
        validate_ohlcv_bars(
            group, symbol=symbol, timeframe=timeframe,
            start=group[0].timestamp, end=group[-1].timestamp,
        )


def _bucket_start(timestamp: datetime, timeframe: str) -> datetime:
    if timeframe in _FIXED_SECONDS:
        seconds = int(timestamp.timestamp())
        return datetime.fromtimestamp(
            seconds - seconds % _FIXED_SECONDS[timeframe], tz=UTC
        )
    if timeframe == "1d":
        return timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
    if timeframe == "1w":
        day = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        return day - timedelta(days=day.weekday())
    if timeframe == "1M":
        return timestamp.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    raise ValueError(f"Unsupported target timeframe: {timeframe}")


def resample_ohlcv(
    bars: Iterable[OHLCV], target_timeframe: str,
    *, session: TradingSession | None = None,
) -> list[OHLCV]:
    """Aggregate lower-timeframe bars into UTC-aligned OHLCV buckets.

    This function does not fabricate missing candles. Without a session,
    buckets are UTC-aligned. Supplying a TradingSession anchors intraday
    buckets to each exchange's local session open and rejects out-of-session
    bars. Daily/weekly/monthly buckets remain UTC calendar buckets.
    """
    if target_timeframe not in _SUPPORTED_TARGETS:
        raise ValueError(f"Unsupported target timeframe: {target_timeframe}")
    source_bars = normalize_ohlcv_bars(bars)
    if not source_bars:
        return []
    _validate_groups(source_bars)
    symbols = {bar.symbol for bar in source_bars}
    timeframes = {bar.timeframe for bar in source_bars}
    sources = {bar.source for bar in source_bars}
    if len(symbols) != 1 or len(timeframes) != 1 or len(sources) != 1:
        raise ValueError("Resampling requires one symbol, source, and source timeframe")
    source_tf = next(iter(timeframes))
    calendar_aggregation = source_tf == "1d" and target_timeframe in {"1w", "1M"}
    if source_tf not in _FIXED_SECONDS and not calendar_aggregation:
        raise ValueError(
            "Resampling source must be intraday, except daily bars may be aggregated weekly or "
            "monthly"
        )
    if target_timeframe in _FIXED_SECONDS:
        if _FIXED_SECONDS[target_timeframe] <= _FIXED_SECONDS[source_tf]:
            raise ValueError("Target timeframe must be larger than source timeframe")
        if _FIXED_SECONDS[target_timeframe] % _FIXED_SECONDS[source_tf]:
            raise ValueError("Target timeframe must be a multiple of source timeframe")

    grouped: dict[datetime, list[OHLCV]] = defaultdict(list)
    for bar in source_bars:
        if session is not None and target_timeframe in _FIXED_SECONDS:
            bounds = session.session_bounds(bar.timestamp.astimezone(session.zone).date())
            if bounds is None or not bounds[0] <= bar.timestamp < bounds[1]:
                raise ValueError(
                    f"Bar at {bar.timestamp} is outside the {session.name} session"
                )
            elapsed = int((bar.timestamp - bounds[0]).total_seconds())
            bucket = bounds[0] + timedelta(
                seconds=(elapsed // _FIXED_SECONDS[target_timeframe])
                * _FIXED_SECONDS[target_timeframe]
            )
        else:
            bucket = _bucket_start(bar.timestamp, target_timeframe)
        grouped[bucket].append(bar)

    result: list[OHLCV] = []
    for bucket, members in sorted(grouped.items()):
        members.sort(key=lambda item: item.timestamp)
        result.append(OHLCV(
            timestamp=bucket,
            open=members[0].open,
            high=max(item.high for item in members),
            low=min(item.low for item in members),
            close=members[-1].close,
            volume=sum(item.volume for item in members),
            symbol=members[0].symbol,
            timeframe=target_timeframe,
            source=members[0].source,
            metadata={
                "resampled": True,
                "source_timeframe": source_tf,
                "source_bar_count": len(members),
                "source_timestamps": [item.timestamp.isoformat() for item in members],
            },
        ))
    return result


class HistoricalBarStore:
    """SQLite OHLCV store with source-aware keys and deterministic retrieval."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_bars (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    metadata TEXT NOT NULL,
                    PRIMARY KEY (symbol, timeframe, timestamp, source)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_historical_bars_range
                ON historical_bars(symbol, timeframe, timestamp)
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def save(self, bars: Iterable[OHLCV]) -> int:
        normalized = normalize_ohlcv_bars(bars)
        _validate_groups(normalized)
        forbidden = sorted({
            bar.source.strip().lower() for bar in normalized
            if bar.source.strip().lower().split(":", 1)[0] in _NON_ARCHIVABLE_SOURCES
        })
        if forbidden:
            raise ValueError(
                f"Provider terms prohibit durable raw-bar storage for: {', '.join(forbidden)}"
            )
        if not normalized:
            return 0
        rows = [(
            bar.symbol, bar.timeframe, bar.timestamp.isoformat(), bar.source,
            bar.open, bar.high, bar.low, bar.close, bar.volume,
            json.dumps(bar.metadata, sort_keys=True, default=str),
        ) for bar in normalized]
        with closing(self._connect()) as connection, connection:
            # Existing source/timestamp records are immutable: repeated saves
            # of identical data are idempotent, while changed provider payloads
            # must be handled explicitly rather than silently rewriting history.
            for row in rows:
                existing = connection.execute(
                    """
                    SELECT open, high, low, close, volume, metadata
                    FROM historical_bars
                    WHERE symbol=? AND timeframe=? AND timestamp=? AND source=?
                    """,
                    row[:4],
                ).fetchone()
                if existing is not None and tuple(existing) != tuple(row[4:]):
                    raise ValueError(
                        "Conflicting historical OHLCV bar already exists "
                        f"for {row[0]} {row[1]} {row[2]} ({row[3]})"
                    )
            connection.executemany("""
                INSERT OR IGNORE INTO historical_bars
                (symbol,timeframe,timestamp,source,open,high,low,close,volume,metadata)
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, rows)
        return len(rows)

    def load(
        self, symbol: str, timeframe: str, start: datetime, end: datetime,
        *, source: str | None = None,
    ) -> list[OHLCV]:
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Historical range must use timezone-aware timestamps")
        if start > end:
            raise ValueError("Historical range start must not be after end")
        query = """
            SELECT * FROM historical_bars
            WHERE symbol=? AND timeframe=? AND timestamp>=? AND timestamp<=?
        """
        params: list[object] = [
            symbol, timeframe, start.astimezone(UTC).isoformat(),
            end.astimezone(UTC).isoformat(),
        ]
        if source is not None:
            query += " AND source=?"
            params.append(source)
        query += " ORDER BY timestamp ASC, source ASC"
        with closing(self._connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        return [OHLCV(
            timestamp=datetime.fromisoformat(row["timestamp"]).astimezone(UTC),
            open=row["open"], high=row["high"], low=row["low"],
            close=row["close"], volume=row["volume"], symbol=row["symbol"],
            timeframe=row["timeframe"], source=row["source"],
            metadata=json.loads(row["metadata"]),
        ) for row in rows]

    def list_available_series(self) -> list[dict[str, object]]:
        """Summarize stored historical (symbol, timeframe, source) series."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT symbol, timeframe, source,
                       MIN(timestamp) AS first_ts,
                       MAX(timestamp) AS last_ts,
                       COUNT(*) AS bar_count
                FROM historical_bars
                GROUP BY symbol, timeframe, source
                ORDER BY symbol ASC, timeframe ASC, source ASC
                """
            ).fetchall()
        return [
            {
                "symbol": row["symbol"],
                "timeframe": row["timeframe"],
                "source": row["source"],
                "start": datetime.fromisoformat(row["first_ts"]).astimezone(UTC),
                "end": datetime.fromisoformat(row["last_ts"]).astimezone(UTC),
                "bar_count": int(row["bar_count"]),
            }
            for row in rows
        ]
