"""Yahoo Finance data adapter.

Wraps the ``yfinance`` library to provide OHLCV bars, quotes, news,
and fundamental data for US and Indian equities, crypto pairs, and forex.
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, NewsItem, Quote
from nexustrade.data.historical import resample_ohlcv
from nexustrade.data.sessions import NSE_REGULAR, US_EQUITY_REGULAR

logger = logging.getLogger(__name__)

# Attempt to import yfinance; adapter degrades gracefully if absent.
try:
    import yfinance as yf

    _YF_AVAILABLE = True
except ImportError:  # pragma: no cover
    _YF_AVAILABLE = False
    yf = None  # type: ignore[assignment]

# Map NexusTrade canonical timeframes to yfinance interval strings.
_TIMEFRAME_MAP: dict[str, str] = {
    "1m": "1m",
    "2m": "2m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "1h",  # yfinance has no 4h; we'll resample if needed
    "1d": "1d",
    "1w": "1wk",
    "1wk": "1wk",
    "1M": "1mo",
}


class YahooFinanceAdapter(DataProviderInterface):
    """Data provider backed by Yahoo Finance (via ``yfinance``)."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._config = config or {}

    # -- identity ------------------------------------------------------------

    @property
    def name(self) -> str:
        return "yahoo"

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity", "india_equity", "crypto", "forex", "precious_metals"]

    # -- required ------------------------------------------------------------

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[OHLCV]:
        """Download OHLCV bars from Yahoo Finance."""
        if not _YF_AVAILABLE:
            logger.warning("yfinance is not installed; returning empty OHLCV")
            return []

        if timeframe not in _TIMEFRAME_MAP:
            raise ValueError(f"Unsupported Yahoo timeframe: {timeframe}")
        interval = _TIMEFRAME_MAP[timeframe]
        source_timeframe = "1h" if timeframe == "4h" else timeframe
        start_utc = (
            start.replace(tzinfo=UTC)
            if start.tzinfo is None or start.utcoffset() is None
            else start.astimezone(UTC)
        )
        end_utc = (
            end.replace(tzinfo=UTC)
            if end.tzinfo is None or end.utcoffset() is None
            else end.astimezone(UTC)
        )

        def _download() -> list[OHLCV]:
            try:
                df = yf.download(
                    symbol,
                    # Yahoo treats the end date as exclusive. Include the
                    # final calendar day, then enforce the exact UTC range below.
                    start=start_utc.date().isoformat(),
                    end=(end_utc.date() + timedelta(days=1)).isoformat(),
                    interval=interval,
                    progress=False,
                    auto_adjust=True,
                )
                if df is None or df.empty:
                    return []

                # yfinance >= 0.2.31 returns multi-level columns for
                # single-ticker downloads. Flatten them.
                if isinstance(df.columns, __import__("pandas").MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                bars: list[OHLCV] = []
                skip_reasons: dict[str, int] = {}

                def _record_skip(reason: str) -> None:
                    skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

                for ts, row in df.iterrows():
                    try:
                        raw_values = (
                            row["Open"],
                            row["High"],
                            row["Low"],
                            row["Close"],
                            row["Volume"],
                        )
                        if any(isinstance(val, bool) or val is None for val in raw_values):
                            _record_skip("non_numeric_or_missing")
                            continue
                        o, h, l_, c, v = (float(val) for val in raw_values)
                    except (KeyError, TypeError, ValueError, OverflowError):
                        _record_skip("non_numeric_or_missing")
                        continue

                    if not all(math.isfinite(val) for val in (o, h, l_, c, v)):
                        _record_skip("non_finite")
                        continue
                    if min(o, h, l_, c) <= 0.0:
                        _record_skip("non_positive_price")
                        continue
                    if v < 0.0:
                        _record_skip("negative_volume")
                        continue
                    if h < max(o, l_, c) or l_ > min(o, h, c):
                        _record_skip("inconsistent_ohlc")
                        continue

                    try:
                        bar_ts = ts.to_pydatetime()  # type: ignore[union-attr]
                        if not isinstance(bar_ts, datetime) or bar_ts is None:
                            _record_skip("invalid_timestamp")
                            continue
                        if bar_ts.tzinfo is None:
                            # Naive Yahoo indexes represent exchange wall time for
                            # equities; do not silently reinterpret them as UTC.
                            bar_ts = bar_ts.replace(
                                tzinfo=ZoneInfo(self._exchange_timezone(symbol))
                            ).astimezone(UTC)
                        else:
                            bar_ts = bar_ts.astimezone(UTC)
                    except (AttributeError, TypeError, ValueError, OverflowError):
                        _record_skip("invalid_timestamp")
                        continue

                    if timeframe != "4h" and (bar_ts < start_utc or bar_ts > end_utc):
                        logger.debug(
                            "Skipping out-of-range Yahoo bar for %s at %s",
                            symbol,
                            bar_ts,
                        )
                        continue

                    bars.append(
                        OHLCV(
                            timestamp=bar_ts,
                            open=o,
                            high=h,
                            low=l_,
                            close=c,
                            volume=v,
                            symbol=symbol,
                            timeframe=source_timeframe,
                            source=self.name,
                        )
                    )
                if skip_reasons:
                    total_skipped = sum(skip_reasons.values())
                    reasons_text = ", ".join(
                        f"{reason}={count}"
                        for reason, count in sorted(skip_reasons.items())
                    )
                    logger.warning(
                        "Skipped %d invalid Yahoo OHLCV row(s) for %s (%s): %s",
                        total_skipped,
                        symbol,
                        timeframe,
                        reasons_text,
                    )
                return bars
            except Exception:
                logger.exception("Yahoo OHLCV download failed for %s", symbol)
                return []

        bars = await asyncio.to_thread(_download)
        if timeframe == "4h" and bars:
            normalized = symbol.strip().upper()
            session = None
            if normalized.endswith((".NS", ".BO")):
                session = NSE_REGULAR
            elif not any((
                normalized.endswith((".L", ".TO", ".AX", ".HK", ".T", ".DE")),
                "=" in normalized, "/" in normalized,
                normalized.endswith(("-USD", "-EUR", "-GBP", "-JPY", "-BTC", "-ETH")),
            )):
                session = US_EQUITY_REGULAR
            resampled = resample_ohlcv(bars, "4h", session=session)
            return [bar for bar in resampled if start_utc <= bar.timestamp <= end_utc]
        return bars

    async def get_quote(self, symbol: str) -> Quote:
        """Return the latest quote for *symbol* with Yahoo's market timestamp."""
        if not _YF_AVAILABLE:
            logger.warning("yfinance is not installed; returning stub Quote")
            return self._empty_quote(symbol)

        def _fetch_quote() -> Quote:
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.info or {}

                raw_bid = info.get("bid")
                raw_ask = info.get("ask")
                raw_last = (
                    info.get("regularMarketPrice")
                    or info.get("currentPrice")
                    or info.get("previousClose")
                )
                raw_volume = info.get("regularMarketVolume")
                if raw_volume is None:
                    raw_volume = info.get("volume")
                if any(
                    isinstance(val, bool)
                    for val in (raw_bid, raw_ask, raw_last, raw_volume)
                ):
                    logger.warning(
                        "Yahoo returned boolean quote field(s) for %s; "
                        "requesting provider failover",
                        symbol,
                    )
                    return self._empty_quote(symbol)
                bid = float(raw_bid or 0.0)
                ask = float(raw_ask or 0.0)
                last = float(raw_last or 0.0)
                volume = float(raw_volume or 0.0)

                # Yahoo's regularMarketTime is the source timestamp. Never stamp
                # a quote with local fetch time: that would make old prices look
                # fresh to DataRouter's max-age validation.
                raw_timestamp = info.get("regularMarketTime")
                try:
                    if isinstance(raw_timestamp, bool) or raw_timestamp is None:
                        raise ValueError("missing regularMarketTime")
                    timestamp_value = float(raw_timestamp)
                    if not math.isfinite(timestamp_value) or timestamp_value <= 0:
                        raise ValueError("invalid regularMarketTime")
                    quote_timestamp = datetime.fromtimestamp(
                        timestamp_value, tz=UTC
                    )
                except (TypeError, ValueError, OverflowError, OSError):
                    logger.warning(
                        "Yahoo returned no usable market timestamp for %s; "
                        "requesting provider failover",
                        symbol,
                    )
                    return self._empty_quote(symbol)

                if (
                    not all(math.isfinite(value) for value in (bid, ask, last, volume))
                    or bid <= 0
                    or ask <= 0
                    or last <= 0
                    or volume < 0
                    or bid > ask
                ):
                    logger.warning(
                        "Yahoo returned an invalid quote for %s "
                        "(bid=%s, ask=%s, last=%s); requesting provider failover",
                        symbol,
                        bid,
                        ask,
                        last,
                    )
                    return self._empty_quote(symbol)

                return Quote(
                    symbol=symbol,
                    bid=bid,
                    ask=ask,
                    last=last,
                    volume=volume,
                    timestamp=quote_timestamp,
                    source=self.name,
                )
            except Exception:
                logger.exception("Yahoo quote fetch failed for %s", symbol)
                return self._empty_quote(symbol)

        return await asyncio.to_thread(_fetch_quote)

    # -- optional overrides --------------------------------------------------

    async def get_news(
        self,
        symbol: str,
        limit: int = 10,
    ) -> list[NewsItem]:
        """Return recent news items from Yahoo Finance."""
        if not _YF_AVAILABLE:
            return []

        def _fetch_news() -> list[NewsItem]:
            try:
                ticker = yf.Ticker(symbol)
                raw_news = ticker.news or []
                items: list[NewsItem] = []
                for article in raw_news[:limit]:
                    pub_ts = article.get("providerPublishTime")
                    if pub_ts is not None:
                        ts = datetime.fromtimestamp(pub_ts, tz=UTC)
                    else:
                        ts = datetime.now(UTC)

                    items.append(
                        NewsItem(
                            timestamp=ts,
                            headline=article.get("title", ""),
                            source=article.get("publisher", "yahoo"),
                            symbols=[symbol],
                            url=article.get("link"),
                        )
                    )
                return items
            except Exception:
                logger.exception("Yahoo news fetch failed for %s", symbol)
                return []

        return await asyncio.to_thread(_fetch_news)

    async def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        """Return fundamental data from Yahoo Finance."""
        if not _YF_AVAILABLE:
            return {}

        def _fetch_fundamentals() -> dict[str, Any]:
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.info or {}
                keys = [
                    "trailingPE",
                    "forwardPE",
                    "trailingEps",
                    "forwardEps",
                    "totalRevenue",
                    "revenueGrowth",
                    "grossMargins",
                    "operatingMargins",
                    "profitMargins",
                    "returnOnEquity",
                    "debtToEquity",
                    "currentRatio",
                    "bookValue",
                    "priceToBook",
                    "marketCap",
                    "enterpriseValue",
                    "dividendYield",
                    "payoutRatio",
                    "beta",
                    "fiftyTwoWeekHigh",
                    "fiftyTwoWeekLow",
                    "sector",
                    "industry",
                    "longBusinessSummary",
                ]
                return {k: info.get(k) for k in keys if info.get(k) is not None}
            except Exception:
                logger.exception("Yahoo fundamentals fetch failed for %s", symbol)
                return {}

        return await asyncio.to_thread(_fetch_fundamentals)

    async def health_check(self) -> bool:
        """Verify that yfinance can reach Yahoo servers."""
        if not _YF_AVAILABLE:
            return False

        def _check() -> bool:
            try:
                ticker = yf.Ticker("AAPL")
                info = ticker.info
                return info is not None and len(info) > 0
            except Exception:
                return False

        return await asyncio.to_thread(_check)

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _exchange_timezone(symbol: str) -> str:
        """Best-effort exchange timezone for naive provider candle indexes."""
        normalized = symbol.strip().upper()
        if normalized.endswith((".NS", ".BO")):
            return "Asia/Kolkata"
        if normalized.endswith("=F"):
            return "America/Chicago"
        if normalized.endswith(".L"):
            return "Europe/London"
        if normalized.endswith(".TO"):
            return "America/Toronto"
        if normalized.endswith(".AX"):
            return "Australia/Sydney"
        if normalized.endswith(".HK"):
            return "Asia/Hong_Kong"
        if normalized.endswith(".T"):
            return "Asia/Tokyo"
        if normalized.endswith(".DE"):
            return "Europe/Berlin"
        if ("=" in normalized or "/" in normalized or
                normalized.endswith(("-USD", "-EUR", "-GBP", "-JPY", "-BTC", "-ETH"))):
            return "UTC"
        return "America/New_York"

    @staticmethod
    def _empty_quote(symbol: str) -> Quote:
        return Quote(
            symbol=symbol,
            bid=0.0,
            ask=0.0,
            last=0.0,
            volume=0.0,
            timestamp=datetime.now(UTC),
            source="yahoo",
        )
