"""Smart data routing — selects the best provider per market/data-type.

Reads routing config (market → provider priority list), checks provider
health, and falls back on failure or invalid market data.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from datetime import UTC, datetime
from typing import Any

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, NewsItem, Quote, TechnicalIndicators
from nexustrade.data.cache import DataCache
from nexustrade.data.provider_health import ProviderHealthTracker
from nexustrade.data.validation import validate_ohlcv_bars, validate_quote

logger = logging.getLogger(__name__)


class DataRouter(DataProviderInterface):
    """Routes data requests to the best available provider."""

    @classmethod
    def from_config(cls, data_config: Any) -> DataRouter:
        reliability = data_config.provider_reliability
        router = cls(
            quote_max_age_seconds=reliability.quote_max_age_seconds,
            provider_failure_threshold=reliability.failure_threshold,
            provider_cooldown_seconds=reliability.cooldown_seconds,
            request_timeout_seconds=reliability.request_timeout_seconds,
            cache=DataCache(
                enabled=data_config.cache.enabled,
                ttl_seconds=data_config.cache.ttl_seconds,
            ),
        )
        router.configure_routing(data_config.routing)
        return router

    @property
    def name(self) -> str:
        return "data_router"

    @property
    def quote_max_age_seconds(self) -> float:
        """Maximum accepted provider quote age, in seconds."""
        return self._quote_max_age_seconds

    @property
    def supported_markets(self) -> list[str]:
        return sorted({
            market
            for provider in self._providers.values()
            for market in provider.supported_markets
        })

    def __init__(
        self,
        *,
        quote_max_age_seconds: float = 60.0,
        provider_failure_threshold: int = 2,
        provider_cooldown_seconds: float = 30.0,
        request_timeout_seconds: float = 15.0,
        cache: DataCache | None = None,
    ) -> None:
        if (
            not isinstance(quote_max_age_seconds, (int, float))
            or isinstance(quote_max_age_seconds, bool)
            or not math.isfinite(quote_max_age_seconds)
            or quote_max_age_seconds <= 0
        ):
            raise ValueError("quote_max_age_seconds must be positive")
        if (
            not isinstance(request_timeout_seconds, (int, float))
            or isinstance(request_timeout_seconds, bool)
            or not math.isfinite(request_timeout_seconds)
            or request_timeout_seconds <= 0
        ):
            raise ValueError("request_timeout_seconds must be positive")
        self._quote_max_age_seconds = float(quote_max_age_seconds)
        self._request_timeout_seconds = float(request_timeout_seconds)
        self._provider_health = ProviderHealthTracker(
            failure_threshold=provider_failure_threshold,
            cooldown_seconds=provider_cooldown_seconds,
        )
        self._fallback_events: deque[dict[str, Any]] = deque(maxlen=100)
        self._cache = cache
        self._providers: dict[str, DataProviderInterface] = {}
        self._routing: dict[str, list[str]] = {}
        self._symbol_market: dict[str, str] = {}

    @property
    def fallback_events(self) -> list[dict[str, Any]]:
        """Recent provider fallback events so degradation is always visible."""
        return [dict(item) for item in self._fallback_events]

    def _record_fallback(
        self, *, symbol: str, data_type: str, primary: str, served_by: str
    ) -> None:
        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "symbol": symbol,
            "data_type": data_type,
            "primary_provider": primary,
            "served_by": served_by,
        }
        self._fallback_events.append(event)
        logger.warning(
            "DataRouter fallback for %s (%s): primary=%s failed, served_by=%s",
            symbol, data_type, primary, served_by,
        )

    @property
    def provider_health(self) -> dict:
        snapshot = self._provider_health.snapshot()
        for name in self._providers:
            snapshot.setdefault(name, {
                "status": "healthy",
                "consecutive_failures": 0,
                "cooling_down": False,
                "cooldown_remaining_seconds": 0.0,
                "last_error": None,
            })
        return snapshot

    @property
    def provider_events(self) -> list[dict[str, Any]]:
        return self._provider_health.events()

    async def _provider_is_healthy(self, provider: DataProviderInterface) -> bool:
        if self._provider_health.is_in_cooldown(provider.name):
            logger.warning("Provider %s is cooling down, skipping", provider.name)
            return False
        try:
            healthy = await asyncio.wait_for(
                provider.health_check(), timeout=self._request_timeout_seconds
            )
        except Exception as exc:
            self._provider_health.record_failure(provider.name, str(exc))
            logger.warning("Provider %s health check failed: %s", provider.name, exc)
            return False
        if not healthy:
            self._provider_health.record_failure(
                provider.name, "health_check returned false"
            )
            logger.warning("Provider %s unhealthy, skipping", provider.name)
            return False
        return True

    def register_provider(self, provider: DataProviderInterface) -> None:
        if provider.name in self._providers:
            logger.warning(
                "Replacing already-registered data provider: %s", provider.name
            )
        self._providers[provider.name] = provider
        logger.info("Registered data provider: %s", provider.name)

    def configure_routing(
        self,
        routing: dict[str, list[str]],
        symbol_market_map: dict[str, str] | None = None,
    ) -> None:
        self._routing = {
            market: list(dict.fromkeys(names)) for market, names in routing.items()
        }
        if symbol_market_map:
            self._symbol_market.update(symbol_market_map)

    def set_symbol_market(self, symbol: str, market: str) -> None:
        self._symbol_market[symbol] = market

    def _get_market_for_symbol(self, symbol: str) -> str:
        """Resolve explicit mappings first, then common exchange/symbol formats."""
        if symbol in self._symbol_market:
            return self._symbol_market[symbol]
        normalized = symbol.strip().upper()
        if normalized.startswith("MCX:"):
            return "india_commodity"
        # Yahoo Finance XAUUSD=X is international spot gold, not an FX pair.
        if normalized in {"XAUUSD=X", "XAU/USD"}:
            return "precious_metals"
        if normalized.endswith((".NS", ".BO")):
            return "india_equity"
        # Yahoo Finance encodes major FX pairs as six currency letters + "=X",
        # for example EURUSD=X. Detect this before the generic US-equity default.
        if (
            len(normalized) == 8
            and normalized.endswith("=X")
            and normalized[:6].isalpha()
        ):
            return "forex"
        if "/" in normalized:
            parts = normalized.split("/")
            if len(parts) == 2 and len(parts[0]) == 3 and len(parts[1]) == 3:
                if parts[1] in ("USDT", "BUSD", "USDC", "BTC", "ETH"):
                    return "crypto"
                return "forex"
            return "crypto"
        if normalized.endswith(("-USD", "-USDT")):
            return "crypto"
        if "india_equity" in self._routing and "us_equity" not in self._routing:
            return "india_equity"
        return "us_equity"

    def _get_providers_for_symbol(self, symbol: str) -> list[DataProviderInterface]:
        """Return only configured providers that explicitly support this market.

        An empty/missing route never means 'try every provider': that can send
        an NSE ticker to a US-only adapter and return misleading data.
        """
        market = self._get_market_for_symbol(symbol)
        provider_names = self._routing.get(market, [])
        # A missing route is a configuration gap, not permission to probe
        # every registered adapter. Explicit market routing prevents an
        # unrelated provider from returning plausible but wrong instruments.
        candidates = [
            self._providers[name] for name in provider_names
            if name in self._providers
        ]
        return [
            provider for provider in candidates
            if market in provider.supported_markets
        ]

    async def get_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime,
    ) -> list[OHLCV]:
        if start.tzinfo is None or start.utcoffset() is None:
            raise ValueError("OHLCV request start must be timezone-aware")
        if end.tzinfo is None or end.utcoffset() is None:
            raise ValueError("OHLCV request end must be timezone-aware")
        if start > end:
            raise ValueError("OHLCV request start must not be after end")
        providers = self._get_providers_for_symbol(symbol)
        cache_type = f"ohlcv_{timeframe}"
        cache_args = {
            "timeframe": timeframe,
            "start": start.astimezone(UTC).isoformat(),
            "end": end.astimezone(UTC).isoformat(),
            "provider_route": ",".join(provider.name for provider in providers),
        }
        if self._cache is not None:
            try:
                cached = await self._cache.get(cache_type, symbol, **cache_args)
                if cached is not None:
                    bars = [
                        item if isinstance(item, OHLCV) else OHLCV.from_dict(item)
                        for item in cached
                    ]
                    validate_ohlcv_bars(
                        bars, symbol=symbol, timeframe=timeframe, start=start, end=end
                    )
                    return bars
            except Exception as exc:
                logger.warning("Ignoring invalid OHLCV cache entry for %s: %s", symbol, exc)
                try:
                    await self._cache.invalidate(cache_type, symbol, **cache_args)
                except Exception:
                    logger.debug("Could not invalidate bad OHLCV cache entry")

        failures: list[str] = []
        primary_name = providers[0].name if providers else None
        for provider in providers:
            try:
                if not await self._provider_is_healthy(provider):
                    failures.append(f"{provider.name}: unhealthy or cooling down")
                    continue
                result = await asyncio.wait_for(
                    provider.get_ohlcv(symbol, timeframe, start, end),
                    timeout=self._request_timeout_seconds,
                )
                validate_ohlcv_bars(
                    result, symbol=symbol, timeframe=timeframe, start=start, end=end
                )
                self._provider_health.record_success(provider.name)
                if primary_name and provider.name != primary_name:
                    self._record_fallback(
                        symbol=symbol,
                        data_type=f"ohlcv_{timeframe}",
                        primary=primary_name,
                        served_by=provider.name,
                    )
                # Deriv's raw feed is not durably archived or cached. Other
                # provider bars can use the configured timeframe-specific TTL.
                if (
                    self._cache is not None
                    and not any(
                        bar.source.strip().lower().split(":", 1)[0] == "deriv"
                        for bar in result
                    )
                ):
                    try:
                        await self._cache.set(
                            cache_type, symbol, [bar.to_dict() for bar in result],
                            **cache_args,
                        )
                    except Exception as exc:
                        logger.warning("OHLCV cache write failed for %s: %s", symbol, exc)
                logger.debug(
                    "Got %d validated bars for %s from %s",
                    len(result), symbol, provider.name,
                )
                return result
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning(
                    "Provider %s returned unusable OHLCV for %s: %s",
                    provider.name, symbol, exc,
                )
                failures.append(f"{provider.name}: {exc}")
        detail = "; ".join(failures) if failures else "no configured provider supports the market"
        raise DataProviderError(
            f"All providers failed to fetch valid OHLCV for {symbol} ({detail})"
        )

    async def _fetch_valid_quote(
        self, provider: DataProviderInterface, symbol: str
    ) -> Quote:
        if not await self._provider_is_healthy(provider):
            raise DataProviderError(
                f"Provider {provider.name} is unhealthy or cooling down"
            )
        try:
            quote = await asyncio.wait_for(
                provider.get_quote(symbol), timeout=self._request_timeout_seconds
            )
            validate_quote(
                quote, symbol=symbol,
                max_age_seconds=self._quote_max_age_seconds,
            )
        except Exception as exc:
            self._provider_health.record_failure(provider.name, str(exc))
            logger.warning(
                "Provider %s returned unusable quote for %s: %s",
                provider.name, symbol, exc,
            )
            raise DataProviderError(
                f"Provider {provider.name} returned an unusable quote for {symbol}: {exc}"
            ) from exc
        self._provider_health.record_success(provider.name)
        return quote

    async def get_quote(self, symbol: str) -> Quote:
        """Fetch a fresh quote using configured provider priority and failover."""
        failures: list[str] = []
        market_providers = self._get_providers_for_symbol(symbol)
        providers = [
            provider for provider in market_providers
            if getattr(provider, "supports_quotes", True)
        ]
        primary_name = providers[0].name if providers else None
        for provider in providers:
            try:
                quote = await self._fetch_valid_quote(provider, symbol)
                if primary_name and provider.name != primary_name:
                    self._record_fallback(
                        symbol=symbol,
                        data_type="quote",
                        primary=primary_name,
                        served_by=provider.name,
                    )
                return quote
            except Exception as exc:
                failures.append(f"{provider.name}: {exc}")
        if failures:
            detail = "; ".join(failures)
        elif not market_providers:
            detail = "no configured provider supports the market"
        else:
            detail = "no configured provider supports quotes for the market"
        raise DataProviderError(
            f"All providers failed to fetch valid quote for {symbol} ({detail})"
        )

    async def get_quote_from_provider(
        self, symbol: str, provider_name: str
    ) -> Quote:
        """Fetch a validated quote from one named provider without failover."""
        normalized_name = provider_name.strip().lower()
        provider = self._providers.get(normalized_name)
        if provider is None:
            raise ValueError(f"Unknown or unregistered data provider: {provider_name}")
        market = self._get_market_for_symbol(symbol)
        if market not in provider.supported_markets:
            raise ValueError(
                f"Provider {provider_name} does not support market {market}"
            )
        if not getattr(provider, "supports_quotes", True):
            raise ValueError(
                f"Provider {provider_name} does not provide two-sided quotes"
            )
        return await self._fetch_valid_quote(provider, symbol)

    async def get_news(self, symbol: str, limit: int = 20) -> list[NewsItem]:
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_news(symbol, limit)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning((
                    "Provider %s failed to fetch news for %s: %s"
                ), provider.name, symbol, exc)
                continue
            self._provider_health.record_success(provider.name)
            if result:
                return result
        return []

    async def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_fundamentals(symbol)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning((
                    "Provider %s failed to fetch fundamentals for %s: %s"
                ), provider.name, symbol, exc)
                continue
            self._provider_health.record_success(provider.name)
            if result:
                return result
        return {}

    async def get_technicals(
        self, symbol: str, timeframe: str = "1d"
    ) -> TechnicalIndicators | None:
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_technicals(symbol, timeframe)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning((
                    "Provider %s failed to fetch technicals for %s: %s"
                ), provider.name, symbol, exc)
                continue
            self._provider_health.record_success(provider.name)
            if result is not None:
                return result
        return None

    async def get_chart_image(self, symbol: str, timeframe: str) -> bytes | None:
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_chart_image(symbol, timeframe)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning((
                    "Provider %s failed to fetch chart image for %s: %s"
                ), provider.name, symbol, exc)
                continue
            self._provider_health.record_success(provider.name)
            if result is not None:
                return result
        return None

    @property
    def providers(self) -> dict[str, DataProviderInterface]:
        return dict(self._providers)
