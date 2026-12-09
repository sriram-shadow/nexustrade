"""Broker data adapter for OpenAlgo-powered Indian broker data feeds.

Provides OHLCV and quote data from Indian exchanges (NSE/BSE) via the
OpenAlgo REST API running on localhost (or a remote instance).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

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
            "symbol": self._normalize_symbol(symbol),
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
        for row in records:
            if not isinstance(row, dict):
                continue
            raw_timestamp = row.get("timestamp")
            if raw_timestamp is None:
                raw_timestamp = row.get("date") or row.get("time")
            try:
                timestamp = self._parse_timestamp(raw_timestamp)
            except (TypeError, ValueError, OverflowError):
                logger.warning("Skipping OpenAlgo bar with invalid timestamp: %r", raw_timestamp)
                continue

            bars.append(
                OHLCV(
                    timestamp=timestamp,
                    open=float(row.get("open", 0)),
                    high=float(row.get("high", 0)),
                    low=float(row.get("low", 0)),
                    close=float(row.get("close", 0)),
                    volume=float(row.get("volume", 0)),
                    symbol=symbol,
                    timeframe=timeframe,
                    source="broker_data:openalgo",
                )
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
            "symbol": self._normalize_symbol(symbol),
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
            timestamp = self._parse_timestamp(raw_timestamp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "OpenAlgo quote response has an invalid market timestamp"
            ) from exc

        return Quote(
            symbol=symbol,
            bid=float(quote_data.get("bid", 0)),
            ask=float(quote_data.get("ask", 0)),
            last=float(quote_data.get("ltp", 0) or quote_data.get("last", 0)),
            volume=float(quote_data.get("volume", 0)),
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

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        """Convert NexusTrade's exchange-qualified symbol to OpenAlgo format."""
        normalized = symbol.strip()
        if normalized.upper().startswith("MCX:"):
            return normalized.split(":", 1)[1]
        if normalized.upper().endswith((".NS", ".BO")):
            return normalized[:-3]
        return normalized

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime:
        """Parse ISO timestamps or Unix epoch timestamps (seconds)."""
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, (int, float)):
            parsed = datetime.fromtimestamp(value, tz=UTC)
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                parsed = datetime.fromtimestamp(float(value), tz=UTC)
        else:
            raise TypeError(f"Unsupported timestamp: {value!r}")

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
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
