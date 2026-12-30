"""Broker data adapter for OpenAlgo-powered Indian broker data feeds.

Provides OHLCV and quote data from Indian exchanges (NSE/BSE) via the
OpenAlgo REST API running on localhost (or a remote instance).
"""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote

logger = logging.getLogger(__name__)

try:
    import httpx

    _HTTPX_AVAILABLE = True
except ImportError:
    httpx = None  # type: ignore[assignment]
    _HTTPX_AVAILABLE = False


class BrokerDataAdapter(DataProviderInterface):
    """Indian market data via the OpenAlgo REST API."""

    def __init__(
        self,
        host: str = "http://localhost:5000",
        api_key: str = "",
        exchange: str = "NSE",
        market: str | None = None,
        provider_name: str = "broker_data",
    ) -> None:
        if not _HTTPX_AVAILABLE:
            raise ImportError(
                "httpx is not installed. Install it with: pip install httpx"
            )
        normalized_exchange = exchange.strip().upper()
        if normalized_exchange not in {"NSE", "BSE", "MCX"}:
            raise ValueError(f"Unsupported OpenAlgo exchange: {exchange}")
        self._host = host.rstrip("/")
        self._api_key = api_key
        self._exchange = normalized_exchange
        default_markets = (
            ["india_commodity"] if normalized_exchange == "MCX"
            else ["india_equity", "india_fno"]
        )
        self._markets = [market] if market else default_markets
        self._name = provider_name.strip() or "broker_data"
        self._exchange_timezone = "Asia/Kolkata"

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_markets(self) -> list[str]:
        return list(self._markets)

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[OHLCV]:
        """Fetch historical bars using POST /api/v1/history."""
        interval = {"1d": "D", "1w": "W", "1M": "M"}.get(
            timeframe, timeframe
        )
        payload = {
            "apikey": self._api_key,
            "symbol": self._normalize_symbol_for_exchange(symbol),
            "exchange": self._exchange,
            "interval": interval,
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
        }
        response = await self._post("/api/v1/history", payload)
        if response is None:
            return []
        self._check_success(response, "history")

        records = response.get("data", [])
        if not isinstance(records, list):
            raise ValueError("OpenAlgo history response data must be a list")

        bars: list[OHLCV] = []
        skip_reasons: dict[str, int] = {}

        def _record_skip(reason: str) -> None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

        for row in records:
            if not isinstance(row, dict):
                _record_skip("malformed_row")
                continue
            raw_timestamp = row.get("timestamp")
            if raw_timestamp is None:
                raw_timestamp = row.get("date") or row.get("time")
            try:
                timestamp = self._parse_timestamp(
                    raw_timestamp, naive_tz=self._exchange_timezone
                )
            except (TypeError, ValueError, OverflowError):
                logger.warning("Skipping OpenAlgo bar with invalid timestamp: %r", raw_timestamp)
                _record_skip("invalid_timestamp")
                continue

            raw_values = (
                row.get("open"),
                row.get("high"),
                row.get("low"),
                row.get("close"),
                row.get("volume", 0),
            )
            if any(val is None or isinstance(val, bool) for val in raw_values):
                _record_skip("non_numeric_or_missing")
                continue
            try:
                o, h, l_, c, v = (float(val) for val in raw_values)  # type: ignore[arg-type]
            except (TypeError, ValueError, OverflowError):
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

            bars.append(
                OHLCV(
                    timestamp=timestamp,
                    open=o,
                    high=h,
                    low=l_,
                    close=c,
                    volume=v,
                    symbol=symbol,
                    timeframe=timeframe,
                    source="broker_data:openalgo",
                )
            )
        if skip_reasons:
            total_skipped = sum(skip_reasons.values())
            reasons_text = ", ".join(
                f"{reason}={count}" for reason, count in sorted(skip_reasons.items())
            )
            logger.warning(
                "Skipped %d invalid OpenAlgo OHLCV row(s) for %s (%s): %s",
                total_skipped,
                symbol,
                timeframe,
                reasons_text,
            )
        return bars

    async def get_quote(self, symbol: str) -> Quote:
        """Fetch a quote using POST /api/v1/quotes.

        OpenAlgo's documented standard quote response does not guarantee a
        market timestamp. Such responses are rejected rather than stamped
        with local fetch time, which would falsely imply freshness.
        """
        payload = {
            "apikey": self._api_key,
            "symbol": self._normalize_symbol_for_exchange(symbol),
            "exchange": self._exchange,
        }
        response = await self._post("/api/v1/quotes", payload)
        if response is None:
            raise ConnectionError(
                f"Failed to fetch quote for {symbol} from OpenAlgo"
            )
        self._check_success(response, "quote")

        quote_data = response.get("data", {})
        if not isinstance(quote_data, dict):
            raise ValueError("OpenAlgo quote response data must be an object")
        raw_timestamp = quote_data.get("timestamp")
        if raw_timestamp is None:
            raise ValueError(
                "OpenAlgo quote response has no trustworthy market timestamp"
            )
        try:
            timestamp = self._parse_timestamp(
                raw_timestamp, naive_tz=self._exchange_timezone
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "OpenAlgo quote response has an invalid market timestamp"
            ) from exc

        raw_bid = quote_data.get("bid", 0)
        raw_ask = quote_data.get("ask", 0)
        raw_last = quote_data.get("ltp")
        if raw_last is None or raw_last == 0:
            raw_last = quote_data.get("last", 0)
        raw_volume = quote_data.get("volume", 0)
        if any(
            val is None or isinstance(val, bool)
            for val in (raw_bid, raw_ask, raw_last, raw_volume)
        ):
            raise ValueError("OpenAlgo quote response contains invalid numeric field(s)")
        try:
            bid = float(raw_bid)
            ask = float(raw_ask)
            last = float(raw_last)
            volume = float(raw_volume)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("OpenAlgo quote response contains non-numeric field(s)") from exc
        if (
            not all(math.isfinite(val) for val in (bid, ask, last, volume))
            or bid <= 0.0
            or ask <= 0.0
            or last <= 0.0
            or volume < 0.0
            or bid > ask
        ):
            raise ValueError("OpenAlgo quote response contains invalid price or volume values")

        return Quote(
            symbol=symbol,
            bid=bid,
            ask=ask,
            last=last,
            volume=volume,
            timestamp=timestamp,
            source="broker_data:openalgo",
        )

    async def health_check(self) -> bool:
        """Check whether the OpenAlgo web service is reachable."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self._host}/")
                return response.status_code == 200
        except Exception:
            logger.warning("OpenAlgo health check failed at %s", self._host)
            return False

    def _normalize_symbol_for_exchange(self, symbol: str) -> str:
        """Normalize *symbol* and reject mismatches against ``self._exchange``."""
        return self._normalize_symbol(symbol, exchange=self._exchange)

    @staticmethod
    def _normalize_symbol(symbol: str, *, exchange: str | None = None) -> str:
        """Convert NexusTrade's exchange-qualified symbol to OpenAlgo format.

        When *exchange* is provided, cross-exchange suffixes are rejected
        instead of silently querying the wrong exchange.
        """
        normalized = symbol.strip()
        if not normalized:
            raise ValueError("Symbol must not be empty")
        upper = normalized.upper()
        ex = exchange.strip().upper() if exchange is not None else None

        if ex == "MCX":
            if upper.endswith((".NS", ".BO")):
                raise ValueError(
                    f"Symbol {symbol!r} does not match MCX-configured OpenAlgo adapter"
                )
            if upper.startswith("MCX:"):
                stripped = normalized.split(":", 1)[1].strip()
                if not stripped:
                    raise ValueError(f"Invalid MCX symbol: {symbol!r}")
                return stripped
            return normalized
        if ex in ("NSE", "BSE"):
            if upper.startswith("MCX:"):
                raise ValueError(
                    f"Symbol {symbol!r} does not match {ex}-configured OpenAlgo adapter"
                )
            if ex == "NSE":
                if upper.endswith(".BO"):
                    raise ValueError(
                        f"Symbol {symbol!r} is a BSE symbol and cannot be queried "
                        "through an NSE-configured OpenAlgo adapter"
                    )
                if upper.endswith(".NS"):
                    stripped = normalized[:-3].strip()
                    if not stripped:
                        raise ValueError(f"Invalid NSE symbol: {symbol!r}")
                    return stripped
                return normalized
            if upper.endswith(".NS"):
                raise ValueError(
                    f"Symbol {symbol!r} is an NSE symbol and cannot be queried "
                    "through a BSE-configured OpenAlgo adapter"
                )
            if upper.endswith(".BO"):
                stripped = normalized[:-3].strip()
                if not stripped:
                    raise ValueError(f"Invalid BSE symbol: {symbol!r}")
                return stripped
            return normalized

        if upper.startswith("MCX:"):
            stripped = normalized.split(":", 1)[1].strip()
            if not stripped:
                raise ValueError(f"Invalid MCX symbol: {symbol!r}")
            return stripped
        if upper.endswith((".NS", ".BO")):
            stripped = normalized[:-3].strip()
            if not stripped:
                raise ValueError(f"Invalid exchange-qualified symbol: {symbol!r}")
            return stripped
        return normalized

    @staticmethod
    def _parse_timestamp(
        value: Any,
        *,
        naive_tz: str = "Asia/Kolkata",
    ) -> datetime:
        """Parse ISO timestamps or Unix epoch seconds into aware UTC datetimes.

        Naive ISO timestamps are interpreted in ``naive_tz`` (``Asia/Kolkata``
        for NSE/BSE/MCX) and then converted to UTC. Unix epoch timestamps are
        always interpreted as UTC.
        """
        if isinstance(value, bool):
            raise TypeError(f"Unsupported timestamp: {value!r}")
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, (int, float)):
            if not math.isfinite(value):
                raise ValueError(f"Non-finite timestamp: {value!r}")
            parsed = datetime.fromtimestamp(value, tz=UTC)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                raise ValueError("Timestamp string must not be empty")
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                numeric = float(text)
                if not math.isfinite(numeric):
                    raise ValueError(f"Non-finite timestamp: {value!r}")
                parsed = datetime.fromtimestamp(numeric, tz=UTC)
        else:
            raise TypeError(f"Unsupported timestamp: {value!r}")

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            parsed = parsed.replace(tzinfo=ZoneInfo(naive_tz))
        return parsed.astimezone(UTC)

    @staticmethod
    def _check_success(response: dict[str, Any], endpoint: str) -> None:
        status = response.get("status")
        if status not in (None, "success", True):
            message = response.get("message") or response.get("error") or status
            raise RuntimeError(f"OpenAlgo {endpoint} request failed: {message}")

    async def _post(
        self, path: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Execute an OpenAlgo API POST with its documented JSON auth field."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self._host}{path}",
                    json=payload,
                )
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("OpenAlgo response must be a JSON object")
                return body
        except httpx.HTTPStatusError as exc:
            logger.error(
                "OpenAlgo request failed: %s %s -> %s",
                exc.request.method,
                exc.request.url,
                exc.response.status_code,
            )
            return None
        except httpx.ConnectError:
            logger.error("Cannot connect to OpenAlgo at %s", self._host)
            return None
        except Exception:
            logger.exception("Unexpected error calling OpenAlgo")
            return None
