"""Smart data routing — selects the best provider per market/data-type.

Reads routing config (market → provider priority list), checks provider
health, and falls back on failure or invalid market data.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any

from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, NewsItem, Quote, TechnicalIndicators
from nexustrade.data.provider_health import ProviderHealthTracker
from nexustrade.data.validation import validate_ohlcv_bars, validate_quote

logger = logging.getLogger(__name__)


class DataRouter(DataProviderInterface):
    """Routes data requests to the best available provider.

    Uses a priority list per market. On failure or unhealthy provider,
    automatically falls back to the next provider in the list.
    """

    @classmethod
    def from_config(cls, data_config: Any) -> "DataRouter":
        """Build a router using the application's validated data settings."""
        reliability = data_config.provider_reliability
        router = cls(
            quote_max_age_seconds=reliability.quote_max_age_seconds,
            provider_failure_threshold=reliability.failure_threshold,
            provider_cooldown_seconds=reliability.cooldown_seconds,
        )
        router.configure_routing(data_config.routing)
        return router

    @property
    def name(self) -> str:
        """Stable interface name for the aggregated data router."""
        return "data_router"

    @property
    def supported_markets(self) -> list[str]:
        """Return the markets supported by at least one registered provider."""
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
    ) -> None:
        if (
            not isinstance(quote_max_age_seconds, (int, float))
            or isinstance(quote_max_age_seconds, bool)
            or not math.isfinite(quote_max_age_seconds)
            or quote_max_age_seconds <= 0
        ):
            raise ValueError("quote_max_age_seconds must be positive")
        self._quote_max_age_seconds = float(quote_max_age_seconds)
        self._provider_health = ProviderHealthTracker(
            failure_threshold=provider_failure_threshold,
            cooldown_seconds=provider_cooldown_seconds,
        )
        self._providers: dict[str, DataProviderInterface] = {}
        self._routing: dict[str, list[str]] = {}
        self._symbol_market: dict[str, str] = {}

    @property
    def provider_health(self) -> dict:
        """Return health details for every registered provider."""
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
        """Return recent provider health transitions, oldest first."""
        return self._provider_health.events()

    async def _provider_is_healthy(self, provider: DataProviderInterface) -> bool:
        """Skip cooling providers and record failed health probes."""
        if self._provider_health.is_in_cooldown(provider.name):
            logger.warning("Provider %s is cooling down, skipping", provider.name)
            return False
        try:
            healthy = await provider.health_check()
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
        """Register a data provider instance."""
        self._providers[provider.name] = provider
        logger.info("Registered data provider: %s", provider.name)

    def configure_routing(
        self,
        routing: dict[str, list[str]],
        symbol_market_map: dict[str, str] | None = None,
    ) -> None:
        """Set the market → provider priority routing table."""
        self._routing = routing
        if symbol_market_map:
            self._symbol_market = symbol_market_map

    def set_symbol_market(self, symbol: str, market: str) -> None:
        """Map a symbol to its market for routing."""
        self._symbol_market[symbol] = market

    def _get_market_for_symbol(self, symbol: str) -> str:
        """Infer market from symbol format or lookup table."""
        if symbol in self._symbol_market:
            return self._symbol_market[symbol]
        if "/" in symbol:
            parts = symbol.split("/")
            if len(parts) == 2 and len(parts[0]) == 3 and len(parts[1]) == 3:
                if parts[1] in ("USDT", "BUSD", "USDC", "BTC", "ETH"):
                    return "crypto"
                return "forex"
            return "crypto"
        return "us_equity"

    def _get_providers_for_symbol(self, symbol: str) -> list[DataProviderInterface]:
        """Get ordered list of providers for a symbol."""
        market = self._get_market_for_symbol(symbol)
        provider_names = self._routing.get(market, [])
        providers = [
            self._providers[name] for name in provider_names if name in self._providers
        ]
        if not providers:
            providers = list(self._providers.values())
        return providers

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[OHLCV]:
        """Fetch validated OHLCV data, falling back when a provider is invalid."""
        failures: list[str] = []
        for provider in self._get_providers_for_symbol(symbol):
            try:
                if not await self._provider_is_healthy(provider):
                    failures.append(f"{provider.name}: unhealthy or cooling down")
                    continue
                result = await provider.get_ohlcv(symbol, timeframe, start, end)
                validate_ohlcv_bars(
                    result, symbol=symbol, timeframe=timeframe, start=start, end=end
                )
                self._provider_health.record_success(provider.name)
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

        detail = "; ".join(failures)
        raise DataProviderError(
            f"All providers failed to fetch valid OHLCV for {symbol}"
            + (f" ({detail})" if detail else "")
        )

    async def get_quote(self, symbol: str) -> Quote:
        """Fetch a validated quote, falling back when a provider is invalid."""
        failures: list[str] = []
        for provider in self._get_providers_for_symbol(symbol):
            try:
                if not await self._provider_is_healthy(provider):
                    failures.append(f"{provider.name}: unhealthy or cooling down")
                    continue
                quote = await provider.get_quote(symbol)
                validate_quote(
                    quote, symbol=symbol,
                    max_age_seconds=self._quote_max_age_seconds,
                )
                self._provider_health.record_success(provider.name)
                return quote
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning(
                    "Provider %s returned unusable quote for %s: %s",
                    provider.name, symbol, exc,
                )
                failures.append(f"{provider.name}: {exc}")
        detail = "; ".join(failures)
        raise DataProviderError(
            f"All providers failed to fetch valid quote for {symbol}"
            + (f" ({detail})" if detail else "")
        )

    async def get_news(self, symbol: str, limit: int = 20) -> list[NewsItem]:
        """Fetch news with health checks, cooldowns, and provider fallback."""
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_news(symbol, limit)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning(
                    "Provider %s failed to fetch news for %s: %s",
                    provider.name, symbol, exc,
                )
                continue
            self._provider_health.record_success(provider.name)
            if result:
                return result
        return []

    async def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        """Fetch fundamentals with health checks, cooldowns, and fallback."""
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_fundamentals(symbol)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning(
                    "Provider %s failed to fetch fundamentals for %s: %s",
                    provider.name, symbol, exc,
                )
                continue
            self._provider_health.record_success(provider.name)
            if result:
                return result
        return {}

    async def get_technicals(
        self, symbol: str, timeframe: str = "1d"
    ) -> TechnicalIndicators | None:
        """Fetch technicals with health checks, cooldowns, and fallback."""
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_technicals(symbol, timeframe)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning(
                    "Provider %s failed to fetch technicals for %s: %s",
                    provider.name, symbol, exc,
                )
                continue
            self._provider_health.record_success(provider.name)
            if result is not None:
                return result
        return None

    async def get_chart_image(self, symbol: str, timeframe: str) -> bytes | None:
        """Fetch chart images with health checks, cooldowns, and fallback."""
        for provider in self._get_providers_for_symbol(symbol):
            if not await self._provider_is_healthy(provider):
                continue
            try:
                result = await provider.get_chart_image(symbol, timeframe)
            except Exception as exc:
                self._provider_health.record_failure(provider.name, str(exc))
                logger.warning(
                    "Provider %s failed to fetch chart image for %s: %s",
                    provider.name, symbol, exc,
                )
                continue
            self._provider_health.record_success(provider.name)
            if result is not None:
                return result
        return None

    @property
    def providers(self) -> dict[str, DataProviderInterface]:
        return dict(self._providers)
