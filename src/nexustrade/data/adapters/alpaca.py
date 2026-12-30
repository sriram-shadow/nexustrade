"""Alpaca Market Data API v2 adapter (US equities, REST + WebSocket streaming).

Uses ``httpx`` and ``websockets`` directly (core NexusTrade dependencies; no
mandatory ``alpaca-py`` install required). Strictly validates timestamps (UTC),
OHLCV integrity, quotes, feed entitlements (``iex`` vs ``sip``), rate limits,
and retries without fabricating market data or leaking credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote

logger = logging.getLogger(__name__)

_DEFAULT_DATA_URL = "https://data.alpaca.markets"
_DEFAULT_STREAM_URL = "wss://stream.data.alpaca.markets/v2"
_ALLOWED_FEEDS = frozenset({"iex", "sip", "delayed_sip", "boats", "otc"})

_TIMEFRAME_MAP: dict[str, str] = {
    "1m": "1Min",
    "5m": "5Min",
    "15m": "15Min",
    "30m": "30Min",
    "1h": "1Hour",
    "4h": "4Hour",
    "1d": "1Day",
    "1w": "1Week",
    "1M": "1Month",
}


def _redact_secrets(text: str, *secrets: str) -> str:
    """Scrub API credentials from error messages and log strings."""
    cleaned = str(text)
    for sec in secrets:
        if sec and len(sec) >= 4:
            cleaned = cleaned.replace(sec, "***REDACTED***")
    return cleaned


def _parse_utc_timestamp(raw: Any) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise DataProviderError("Alpaca timestamp is missing or invalid")
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataProviderError(f"Malformed Alpaca timestamp: {raw!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _positive_finite(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise DataProviderError(f"Alpaca {field_name} must be numeric")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise DataProviderError(f"Alpaca {field_name} is missing or non-numeric: {val!r}") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise DataProviderError(f"Alpaca {field_name} must be finite and > 0 (got {val!r})")
    return num


def _nonneg_finite(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise DataProviderError(f"Alpaca {field_name} must be numeric")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise DataProviderError(f"Alpaca {field_name} is missing or non-numeric: {val!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise DataProviderError(f"Alpaca {field_name} must be finite and >= 0 (got {val!r})")
    return num


class _BoundedTTLCache:
    """Simple bounded LRU/TTL cache for market-data responses."""

    def __init__(self, *, max_entries: int = 256, ttl_seconds: float = 30.0) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._items: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        if self._ttl_seconds <= 0.0:
            return None
        entry = self._items.get(key)
        if entry is None:
            return None
        ts, val = entry
        if (time.monotonic() - ts) > self._ttl_seconds:
            self._items.pop(key, None)
            return None
        self._items.move_to_end(key)
        return val

    def set(self, key: Any, value: Any) -> None:
        if self._ttl_seconds <= 0.0:
            return
        self._items[key] = (time.monotonic(), value)
        self._items.move_to_end(key)
        while len(self._items) > self._max_entries:
            self._items.popitem(last=False)


class AlpacaMarketDataAdapter(DataProviderInterface):
    """US-equity historical OHLCV, latest quotes, and live streaming via Alpaca Data v2."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        ws_connector: Callable[..., Any] | None = None,
    ) -> None:
        cfg = config or {}
        self._api_key = str(
            cfg.get("api_key")
            or os.getenv("ALPACA_API_KEY")
            or os.getenv("APCA_API_KEY_ID")
            or ""
        ).strip()
        self._secret_key = str(
            cfg.get("secret_key")
            or os.getenv("ALPACA_SECRET_KEY")
            or os.getenv("APCA_API_SECRET_KEY")
            or ""
        ).strip()
        self._feed = str(cfg.get("feed") or os.getenv("ALPACA_DATA_FEED") or "iex").strip().lower()
        if self._feed not in _ALLOWED_FEEDS:
            raise ValueError(
                f"Unsupported Alpaca data feed {self._feed!r}; expected one of "
                f"{sorted(_ALLOWED_FEEDS)}"
            )
        self._base_url = str(cfg.get("data_base_url") or _DEFAULT_DATA_URL).rstrip("/")
        if not self._base_url.startswith(("https://", "http://")):
            raise ValueError("data_base_url must be an HTTP(S) URL")
        self._stream_base_url = str(cfg.get("stream_base_url") or _DEFAULT_STREAM_URL).rstrip("/")
        self._timeout_seconds = float(cfg.get("timeout_seconds", 15.0))
        if not math.isfinite(self._timeout_seconds) or self._timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be a finite positive number")
        self._max_retries = max(0, min(int(cfg.get("max_retries", 2)), 5))
        self._retry_backoff = max(0.0, float(cfg.get("retry_backoff_seconds", 0.25)))
        self._max_pages = max(1, min(int(cfg.get("max_pages", 20)), 100))

        cache_ttl = float(cfg.get("cache_ttl_seconds", 30.0))
        cache_max = int(cfg.get("cache_max_entries", 256))
        self._bar_cache = _BoundedTTLCache(max_entries=cache_max, ttl_seconds=cache_ttl)
        self._quote_cache = _BoundedTTLCache(max_entries=cache_max, ttl_seconds=min(cache_ttl, 5.0))

        self._external_client = http_client
        self._ws_connector = ws_connector
        self._last_error: str | None = None
        self._feed_entitled: bool | None = None
        self._rate_limit_hits: int = 0
        self._last_success_at: datetime | None = None

    def __repr__(self) -> str:
        return (
            f"AlpacaMarketDataAdapter(feed={self._feed!r}, "
            f"configured={bool(self._api_key and self._secret_key)})"
        )

    # -- DataProviderInterface properties -----------------------------------

    @property
    def name(self) -> str:
        return "alpaca"

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity"]

    @property
    def supports_quotes(self) -> bool:
        return True

    @property
    def feed(self) -> str:
        return self._feed

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._secret_key)

    def capabilities(self) -> dict[str, Any]:
        """Return honest capability and feed-entitlement metadata (never includes secrets)."""
        return {
            "provider": "alpaca",
            "configured": self.is_configured,
            "supported_markets": self.supported_markets,
            "historical_bars": True,
            "latest_quotes": True,
            "live_streaming": True,
            "feed": self._feed,
            "feed_coverage": "full_us_market"
            if self._feed == "sip"
            else ("delayed_15m" if self._feed == "delayed_sip" else "iex_only"),
            "feed_entitled": self._feed_entitled,
            "rate_limit_hits": self._rate_limit_hits,
            "last_success_at": self._last_success_at.isoformat() if self._last_success_at else None,
            "last_error": self._last_error,
        }

    # -- Internal helpers ----------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._secret_key,
            "Accept": "application/json",
        }

    def _ensure_credentials(self) -> None:
        if not self.is_configured:
            msg = (
                "Alpaca market-data credentials not configured. "
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY."
            )
            self._last_error = msg
            raise DataProviderError(msg)

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        clean = (symbol or "").strip().upper()
        if not clean:
            raise ValueError("Symbol must not be empty")
        if "/" in clean or clean.endswith(".NS") or clean.endswith(".BO"):
            raise ValueError(
                f"AlpacaMarketDataAdapter supports US equities only; unsupported symbol {symbol!r}"
            )
        return clean

    async def _request_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_credentials()
        url = f"{self._base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                if self._external_client is not None:
                    resp = await self._external_client.get(
                        url, params=params, headers=self._headers(), timeout=self._timeout_seconds
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                        resp = await client.get(url, params=params, headers=self._headers())

                status = resp.status_code
                if status == 401:
                    msg = "Alpaca market-data authentication failed (HTTP 401). Check credentials."
                    self._last_error = msg
                    raise DataProviderError(msg)
                if status == 403:
                    body_low = resp.text.lower()
                    if (
                        "subscription" in body_low
                        or "sip" in body_low
                        or "feed" in body_low
                        or self._feed == "sip"
                    ):
                        self._feed_entitled = False
                        msg = (
                            f"Alpaca feed '{self._feed}' is not entitled on this account (HTTP "
                            "403). "
                            "Select 'iex' or upgrade your Alpaca market-data subscription."
                        )
                    else:
                        msg = (
                            f"Alpaca market-data access denied (HTTP 403) for feed '{self._feed}'."
                        )
                    self._last_error = msg
                    raise DataProviderError(msg)
                if status == 429:
                    self._rate_limit_hits += 1
                    retry_after_raw = resp.headers.get("Retry-After")
                    delay = self._retry_backoff * (2**attempt)
                    if retry_after_raw:
                        try:
                            delay = min(5.0, max(0.0, float(retry_after_raw)))
                        except ValueError:
                            pass
                    last_exc = DataProviderError(
                        "Alpaca market-data rate limit exceeded (HTTP 429)"
                    )
                    self._last_error = str(last_exc)
                    if attempt < self._max_retries:
                        if delay > 0:
                            await asyncio.sleep(delay)
                        continue
                    raise last_exc
                if status >= 500:
                    last_exc = DataProviderError(
                        f"Alpaca market-data upstream error (HTTP {status})"
                    )
                    self._last_error = str(last_exc)
                    if attempt < self._max_retries:
                        if self._retry_backoff > 0:
                            await asyncio.sleep(self._retry_backoff * (2**attempt))
                        continue
                    raise last_exc
                if status >= 400:
                    safe_detail = _redact_secrets(resp.text[:240], self._api_key, self._secret_key)
                    msg = f"Alpaca market-data request failed (HTTP {status}): {safe_detail}"
                    self._last_error = msg
                    raise DataProviderError(msg)

                data = resp.json()
                if not isinstance(data, dict):
                    raise DataProviderError("Alpaca returned a malformed non-object JSON payload")
                self._feed_entitled = True
                self._last_error = None
                self._last_success_at = datetime.now(UTC)
                return data
            except DataProviderError:
                raise
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                safe_msg = _redact_secrets(str(exc), self._api_key, self._secret_key)
                last_exc = DataProviderError(
                    f"Alpaca market-data network/timeout error: {safe_msg}"
                )
                self._last_error = str(last_exc)
                if attempt < self._max_retries:
                    if self._retry_backoff > 0:
                        await asyncio.sleep(self._retry_backoff * (2**attempt))
                    continue
                raise last_exc from exc
            except ValueError as exc:
                safe_msg = _redact_secrets(str(exc), self._api_key, self._secret_key)
                msg = f"Alpaca returned malformed JSON: {safe_msg}"
                self._last_error = msg
                raise DataProviderError(msg) from exc

        raise last_exc or DataProviderError("Alpaca market-data request failed")

    # -- Public API ----------------------------------------------------------

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[OHLCV]:
        norm_sym = self._normalize_symbol(symbol)
        if timeframe not in _TIMEFRAME_MAP:
            raise ValueError(
                f"Unsupported Alpaca timeframe {timeframe!r}; supported: {sorted(_TIMEFRAME_MAP)}"
            )
        if (
            start.tzinfo is None or start.utcoffset() is None
            or end.tzinfo is None or end.utcoffset() is None
        ):
            raise ValueError("Alpaca get_ohlcv requires timezone-aware start and end datetimes")
        start_utc = start.astimezone(UTC)
        end_utc = end.astimezone(UTC)
        if start_utc >= end_utc:
            raise ValueError("Alpaca get_ohlcv start must be strictly before end")

        cache_key = (norm_sym, timeframe, start_utc.isoformat(), end_utc.isoformat(), self._feed)
        cached = self._bar_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        alpaca_tf = _TIMEFRAME_MAP[timeframe]
        params: dict[str, Any] = {
            "timeframe": alpaca_tf,
            "start": start_utc.isoformat().replace("+00:00", "Z"),
            "end": end_utc.isoformat().replace("+00:00", "Z"),
            "feed": self._feed,
            "adjustment": "raw",
            "limit": 1000,
        }

        raw_bars: list[Any] = []
        for _ in range(self._max_pages):
            payload = await self._request_json(f"/v2/stocks/{norm_sym}/bars", params=params)
            page_bars = payload.get("bars")
            if page_bars is None:
                # Alpaca returns {"bars": null} when market was closed or no bars exist.
                break
            if not isinstance(page_bars, list):
                raise DataProviderError("Alpaca bars response field 'bars' is malformed")
            raw_bars.extend(page_bars)
            next_token = payload.get("next_page_token")
            if not next_token:
                break
            params["page_token"] = str(next_token)

        bars: list[OHLCV] = []
        seen_ts: set[datetime] = set()
        for raw in raw_bars:
            if not isinstance(raw, dict):
                raise DataProviderError("Alpaca returned a malformed bar entry")
            ts = _parse_utc_timestamp(raw.get("t"))
            if ts in seen_ts:
                raise DataProviderError(
                    f"Alpaca returned duplicate candle timestamp {ts.isoformat()} for {norm_sym}"
                )
            o = _positive_finite(raw.get("o"), "open")
            h = _positive_finite(raw.get("h"), "high")
            lo = _positive_finite(raw.get("l"), "low")
            c = _positive_finite(raw.get("c"), "close")
            v = _nonneg_finite(raw.get("v"), "volume")
            if h < lo or h < max(o, c) or lo > min(o, c):
                raise DataProviderError(
                    f"Alpaca returned invalid OHLC ordering for {norm_sym} at {ts.isoformat()}"
                )
            seen_ts.add(ts)
            bars.append(
                OHLCV(
                    timestamp=ts,
                    open=o,
                    high=h,
                    low=lo,
                    close=c,
                    volume=v,
                    symbol=norm_sym,
                    timeframe=timeframe,
                    source=f"alpaca:{self._feed}",
                )
            )

        bars.sort(key=lambda b: b.timestamp)
        self._bar_cache.set(cache_key, tuple(bars))
        return bars

    async def get_quote(self, symbol: str) -> Quote:
        norm_sym = self._normalize_symbol(symbol)
        cache_key = (norm_sym, self._feed)
        cached = self._quote_cache.get(cache_key)
        if cached is not None:
            return cached

        payload = await self._request_json(
            f"/v2/stocks/{norm_sym}/quotes/latest",
            params={"feed": self._feed},
        )
        raw_q = payload.get("quote")
        if not isinstance(raw_q, dict):
            raise DataProviderError(f"Alpaca quote response missing 'quote' object for {norm_sym}")

        bid = _positive_finite(raw_q.get("bp"), "bid")
        ask = _positive_finite(raw_q.get("ap"), "ask")
        if ask < bid:
            raise DataProviderError(
                f"Alpaca returned crossed/inverted quote for {norm_sym}: bid={bid}, ask={ask}"
            )
        ts = _parse_utc_timestamp(raw_q.get("t"))
        bid_size = _nonneg_finite(raw_q.get("bs", 0.0), "bid_size")
        ask_size = _nonneg_finite(raw_q.get("as", 0.0), "ask_size")
        last = round((bid + ask) / 2.0, 6)

        # Displayed top-of-book bid/ask sizes represent resting liquidity, NOT executed
        # trade volume. Keep volume=0.0 (unavailable on quote ticks) and preserve sizes
        # separately in metadata so downstream volume logic never misreads liquidity.
        quote = Quote(
            symbol=norm_sym,
            bid=bid,
            ask=ask,
            last=last,
            volume=0.0,
            timestamp=ts,
            source=f"alpaca:{self._feed}",
            metadata={
                "volume_available": False,
                "volume_note": "Quote tick does not carry executed trading volume.",
                "bid_size": bid_size,
                "ask_size": ask_size,
                "quote_type": "top_of_book",
                "feed": self._feed,
            },
        )
        self._quote_cache.set(cache_key, quote)
        return quote

    async def stream(self, symbols: list[str]) -> AsyncIterator[Quote]:
        """Yield validated real-time UTC Quote objects from Alpaca's v2 stock WebSocket."""
        self._ensure_credentials()
        norm_symbols = [self._normalize_symbol(s) for s in symbols if s and s.strip()]
        if not norm_symbols:
            raise ValueError("Alpaca stream requires at least one US-equity symbol")

        ws_url = f"{self._stream_base_url}/{self._feed}"
        if self._ws_connector is not None:
            connector = self._ws_connector
        else:
            import websockets

            connector = websockets.connect

        async with connector(ws_url, open_timeout=self._timeout_seconds) as ws:
            await ws.send(
                json.dumps(
                    {
                        "action": "auth",
                        "key": self._api_key,
                        "secret": self._secret_key,
                    }
                )
            )
            await ws.send(json.dumps({"action": "subscribe", "quotes": norm_symbols}))

            async for raw_msg in ws:
                if isinstance(raw_msg, bytes):
                    raw_msg = raw_msg.decode("utf-8", errors="replace")
                items = json.loads(raw_msg)
                if not isinstance(items, list):
                    items = [items]
                for msg in items:
                    if not isinstance(msg, dict):
                        continue
                    msg_type = msg.get("T")
                    if msg_type == "error":
                        code = msg.get("code")
                        detail = _redact_secrets(
                            str(msg.get("msg", "")), self._api_key, self._secret_key
                        )
                        if (
                            code == 406
                            or "subscription" in detail.lower()
                            or "insufficient" in detail.lower()
                        ):
                            self._feed_entitled = False
                        raise DataProviderError(f"Alpaca stream error ({code}): {detail}")
                    if msg_type != "q":
                        continue
                    sym = str(msg.get("S") or "").strip().upper()
                    if not sym:
                        continue
                    bid = _positive_finite(msg.get("bp"), "bid")
                    ask = _positive_finite(msg.get("ap"), "ask")
                    if ask < bid:
                        continue
                    ts = _parse_utc_timestamp(msg.get("t"))
                    bs = _nonneg_finite(msg.get("bs", 0.0), "bid_size")
                    a_s = _nonneg_finite(msg.get("as", 0.0), "ask_size")
                    yield Quote(
                        symbol=sym,
                        bid=bid,
                        ask=ask,
                        last=round((bid + ask) / 2.0, 6),
                        volume=0.0,
                        timestamp=ts,
                        source=f"alpaca:{self._feed}",
                        metadata={
                            "volume_available": False,
                            "volume_note": "Quote tick does not carry executed trading volume.",
                            "bid_size": bs,
                            "ask_size": a_s,
                            "quote_type": "top_of_book",
                            "feed": self._feed,
                        },
                    )

    async def health_check(self) -> bool:
        """Verify Alpaca market-data reachability and feed entitlement without leaking secrets."""
        if not self.is_configured:
            self._last_error = "Alpaca market-data credentials not configured"
            return False
        try:
            await self.get_quote("AAPL")
            return True
        except Exception as exc:
            self._last_error = _redact_secrets(str(exc), self._api_key, self._secret_key)
            return False
