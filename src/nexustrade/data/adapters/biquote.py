"""Read-only Biquote XAU/USD OHLC fallback adapter.

Biquote exposes a rolling OHLC window built from mid prices. It is used only
for international spot Gold candles, never for executable quotes. The adapter
drops the currently forming candle and fails closed when a requested range is
larger than the provider's documented rolling history window.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import httpx

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote

_BASE_URL = "https://biquote.io"
_INTERVALS: dict[str, tuple[int, int]] = {
    # timeframe: (seconds per bar, maximum closed bars in the rolling window)
    "1m": (60, 300),
    "5m": (300, 288),
    "15m": (900, 192),
    "30m": (1800, 192),
    "1h": (3600, 168),
    "4h": (14400, 180),
    "1d": (86400, 500),
}


class BiquoteGoldAdapter(DataProviderInterface):
    """Free, read-only Biquote XAUUSD candle adapter."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self._base_url = str(config.get("base_url", _BASE_URL)).rstrip("/")
        self._timeout_seconds = float(config.get("timeout_seconds", 15))
        if not math.isfinite(self._timeout_seconds) or self._timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number")
        if not self._base_url.startswith(("https://", "http://")):
            raise ValueError("base_url must be an HTTP(S) URL")

    @property
    def name(self) -> str:
        return "biquote"

    @property
    def supported_markets(self) -> list[str]:
        return ["precious_metals"]

    @property
    def supports_quotes(self) -> bool:
        # Candle validation does not establish a safe two-sided quote contract.
        return False

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        normalized = symbol.strip().upper().replace("/", "").replace("_", "")
        if normalized.endswith("=X"):
            normalized = normalized[:-2]
        if normalized != "XAUUSD":
            raise ValueError(f"Unsupported Biquote Gold symbol: {symbol}")
        return normalized

    async def _request_bars(
        self,
        interval: str,
        limit: int,
        start: datetime,
        end: datetime,
    ) -> dict[str, Any]:
        params = {
            "interval": interval,
            "limit": limit,
            "from": start.isoformat().replace("+00:00", "Z"),
            "to": end.isoformat().replace("+00:00", "Z"),
        }
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            response = await client.get(
                f"{self._base_url}/api/XAUUSD/ohlc",
                params=params,
            )
            response.raise_for_status()
            payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("Biquote returned a malformed OHLC response")
        if str(payload.get("symbol", "")).upper() != "XAUUSD":
            raise ValueError("Biquote returned an unexpected symbol")
        if payload.get("interval") != interval:
            raise ValueError("Biquote returned an unexpected candle interval")
        if not isinstance(payload.get("bars"), list):
            raise ValueError("Biquote response is missing its bars list")
        return payload

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[OHLCV]:
        normalized_symbol = self._normalize_symbol(symbol)
        if timeframe not in _INTERVALS:
            raise ValueError(f"Unsupported Biquote timeframe: {timeframe}")
        if (
            start.tzinfo is None or start.utcoffset() is None
            or end.tzinfo is None or end.utcoffset() is None
        ):
            raise ValueError("Biquote candle range must use timezone-aware datetimes")

        start_utc = start.astimezone(UTC)
        end_utc = end.astimezone(UTC)
        if start_utc >= end_utc:
            raise ValueError("Biquote candle start must be before end")

        now = datetime.now(UTC)
        effective_end = min(end_utc, now)
        if start_utc >= effective_end:
            raise ValueError("Biquote cannot return candles for a future-only range")

        seconds, max_bars = _INTERVALS[timeframe]
        requested_bars = max(
            1,
            math.ceil((effective_end - start_utc).total_seconds() / seconds),
        )
        if requested_bars > max_bars:
            raise ValueError(
                f"Requested {requested_bars} {timeframe} candles exceeds "
                f"Biquote's rolling-window limit of {max_bars}; "
                "use Deriv for the longer historical range"
            )

        payload = await self._request_bars(
            timeframe, requested_bars, start_utc, effective_end
        )

        bars: list[OHLCV] = []
        seen: set[datetime] = set()
        for raw in payload["bars"]:
            if not isinstance(raw, dict):
                raise ValueError("Biquote returned a malformed candle")
            is_open = raw.get("isOpen")
            if not isinstance(is_open, bool):
                raise ValueError("Biquote candle is missing its isOpen flag")
            if is_open:
                continue

            try:
                raw_timestamp = str(raw["openTime"])
                timestamp = datetime.fromisoformat(
                    raw_timestamp.replace("Z", "+00:00")
                )
                if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                    raise ValueError("candle timestamp must include a timezone")
                timestamp = timestamp.astimezone(UTC)
                values = {
                    field: float(raw[field])
                    for field in ("open", "high", "low", "close")
                }
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Biquote returned a malformed candle") from exc

            if timestamp < start_utc or timestamp > effective_end:
                continue
            if timestamp.timestamp() % seconds != 0:
                raise ValueError("Biquote returned an off-grid candle timestamp")
            if timestamp in seen:
                raise ValueError("Biquote returned duplicate candle timestamps")
            seen.add(timestamp)

            if (
                not all(math.isfinite(value) and value > 0 for value in values.values())
                or values["high"] < max(values["open"], values["close"], values["low"])
                or values["low"] > min(values["open"], values["close"], values["high"])
            ):
                raise ValueError("Biquote returned invalid OHLC values")

            raw_tick_volume = raw.get("tickVolume")
            tick_volume: int | None = None
            if raw_tick_volume is not None:
                numeric_tick_volume = float(raw_tick_volume)
                if (
                    not math.isfinite(numeric_tick_volume)
                    or numeric_tick_volume < 0
                ):
                    raise ValueError("Biquote returned invalid tick volume")
                tick_volume = int(numeric_tick_volume)

            bars.append(OHLCV(
                timestamp=timestamp,
                open=values["open"],
                high=values["high"],
                low=values["low"],
                close=values["close"],
                # Biquote documents volume as zero for Forex/CFD sources.
                # Preserve tick count only as metadata, not exchange volume.
                volume=0.0,
                symbol=symbol,
                timeframe=timeframe,
                source=self.name,
                metadata={
                    "price_type": "mid",
                    "quote_type": "single_price",
                    "volume_available": False,
                    "tick_volume": tick_volume,
                },
            ))

        bars.sort(key=lambda bar: bar.timestamp)
        if not bars:
            raise ValueError("Biquote returned no closed candles in the requested range")
        return bars

    async def get_quote(self, symbol: str) -> Quote:
        raise NotImplementedError(
            "Biquote Gold candle validation does not enable two-sided quote routing"
        )

    async def health_check(self) -> bool:
        # The OHLC request itself is the authoritative reachability check.
        return True
