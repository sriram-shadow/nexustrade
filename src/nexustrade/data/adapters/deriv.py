"""Deriv public Forex candle adapter.

Deriv's public feed is a single-price stream, not a two-sided bid/ask market.
This adapter deliberately exposes historical candles only and opts out of
quote routing. It does not create synthetic bid/ask values or execute orders.

Deriv's API terms limit feed caching to 24 hours; keep configured cache TTLs
below that limit and do not archive this provider's raw feed.
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime
from typing import Any

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, Quote

_GRANULARITY = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}
_SYMBOLS = {
    "EURUSD": "frxEURUSD",
    "GBPUSD": "frxGBPUSD",
    "USDJPY": "frxUSDJPY",
    "AUDUSD": "frxAUDUSD",
    "USDCHF": "frxUSDCHF",
    "USDCAD": "frxUSDCAD",
    "NZDUSD": "frxNZDUSD",
    "XAUUSD": "frxXAUUSD",
}
_DEFAULT_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"


class DerivForexAdapter(DataProviderInterface):
    """Read-only Deriv Forex OHLCV provider using its public WebSocket API."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self._ws_url = str(config.get("ws_url", _DEFAULT_WS_URL))
        self._max_candles = int(config.get("max_candles", 5000))
        if not 1 <= self._max_candles <= 5000:
            raise ValueError("max_candles must be between 1 and 5000")

    @property
    def name(self) -> str:
        return "deriv"

    @property
    def supported_markets(self) -> list[str]:
        return ["forex", "precious_metals"]

    @property
    def supports_quotes(self) -> bool:
        return False

    @staticmethod
    def _symbol_code(symbol: str) -> str:
        normalized = symbol.strip().upper().replace("/", "").replace("_", "")
        if normalized.endswith("=X"):
            normalized = normalized[:-2]
        try:
            return _SYMBOLS[normalized]
        except KeyError as exc:
            raise ValueError(f"Unsupported Deriv Forex symbol: {symbol}") from exc

    async def _request_candles(
        self, code: str, granularity: int, count: int,
        end_epoch: int | None = None,
    ) -> list[dict[str, Any]]:
        try:
            import websockets
        except ImportError as exc:  # pragma: no cover - dependency install failure
            raise RuntimeError(
                "Deriv provider requires the 'websockets' package; install nexustrade[data]"
            ) from exc

        request = {
            "ticks_history": code,
            "count": count,
            "end": end_epoch if end_epoch is not None else "latest",
            "start": 1,
            "style": "candles",
            "granularity": granularity,
        }
        async with websockets.connect(
            self._ws_url, open_timeout=10, close_timeout=5, ping_interval=20,
        ) as socket:
            await socket.send(json.dumps(request))
            while True:
                raw = await asyncio.wait_for(socket.recv(), timeout=20)
                payload = json.loads(raw)
                if payload.get("error"):
                    error = payload["error"]
                    raise RuntimeError(str(error.get("message", error)))
                candles = payload.get("candles")
                if candles is not None:
                    return candles

    async def get_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime,
    ) -> list[OHLCV]:
        if timeframe not in _GRANULARITY:
            raise ValueError(f"Unsupported Deriv timeframe: {timeframe}")
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Deriv candle range must use timezone-aware datetimes")
        if start >= end:
            raise ValueError("Deriv candle start must be before end")

        seconds = _GRANULARITY[timeframe]
        required_count = max(
            1, math.ceil((end - start).total_seconds() / seconds) + 2,
        )
        if required_count > self._max_candles:
            raise ValueError(
                f"Requested {required_count} candles exceeds Deriv maximum of "
                f"{self._max_candles}; split the requested time range"
            )
        count = required_count
        code = self._symbol_code(symbol)
        # Ask Deriv for candles ending at the requested time. A future end is
        # clamped to the live feed by using "latest"; historical backtests must
        # not silently receive only the most recent candles.
        end_epoch = (
            int(end.timestamp())
            if end.timestamp() <= datetime.now(UTC).timestamp()
            else None
        )
        candles = await self._request_candles(code, seconds, count, end_epoch)

        bars: list[OHLCV] = []
        for candle in candles:
            try:
                timestamp = datetime.fromtimestamp(int(candle["epoch"]), tz=UTC)
                values = {
                    key: float(candle[key])
                    for key in ("open", "high", "low", "close")
                }
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Deriv returned a malformed candle") from exc
            if (
                not all(math.isfinite(value) and value > 0 for value in values.values())
                or values["high"] < max(values["open"], values["close"], values["low"])
                or values["low"] > min(values["open"], values["close"], values["high"])
            ):
                raise ValueError("Deriv returned invalid OHLC values")
            if start <= timestamp <= end:
                bars.append(OHLCV(
                    timestamp=timestamp,
                    open=values["open"],
                    high=values["high"],
                    low=values["low"],
                    close=values["close"],
                    volume=0.0,
                    symbol=symbol,
                    timeframe=timeframe,
                    source=self.name,
                    metadata={
                        "price_type": "deriv_single_price",
                        "quote_type": "single_price",
                        "volume_available": False,
                    },
                ))
        bars.sort(key=lambda bar: bar.timestamp)
        return bars

    async def get_quote(self, symbol: str) -> Quote:
        raise NotImplementedError(
            "Deriv public Forex data has no two-sided bid/ask quote; quote routing is disabled"
        )

    async def health_check(self) -> bool:
        # Reachability is checked by the actual candle request. Avoid opening a
        # throwaway socket before every OHLCV call.
        return True
