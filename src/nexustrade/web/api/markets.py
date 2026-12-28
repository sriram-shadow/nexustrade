"""Market data endpoints — quotes and bars."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from nexustrade.data.validation import validate_ohlcv_bars
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


@router.get("/{symbol}/quote")
async def get_quote(symbol: str, provider: str | None = None) -> dict[str, Any]:
    """Return a fresh, validated quote through the initialized data router.

    Cached dashboard quotes are not served as live API responses because their
    provider timestamp may have become stale. Omitting provider uses configured
    routing and failover; supplying it pins the request for diagnostics.
    """
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Market data runtime is not initialized; initialize the runtime first",
        )

    normalized_symbol = symbol.strip().upper()
    if not normalized_symbol:
        raise HTTPException(400, "symbol must not be empty")

    state = get_runtime_state()
    try:
        if provider is None:
            quote = await loop.data_provider.get_quote(normalized_symbol)
        else:
            requested_provider = provider.strip().lower()
            if not requested_provider:
                raise HTTPException(400, "provider must not be empty")
            get_pinned_quote = getattr(
                loop.data_provider, "get_quote_from_provider", None
            )
            if not callable(get_pinned_quote):
                raise HTTPException(
                    400,
                    "The configured data router does not support explicit provider selection",
                )
            quote = await get_pinned_quote(normalized_symbol, requested_provider)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        # Remove any old quote so other consumers cannot mistake it for current data.
        state.clear_quote(normalized_symbol)
        raise HTTPException(502, str(exc)) from exc

    state.update_quote(normalized_symbol, quote.to_dict())
    response = dict(state.latest_quote[normalized_symbol])
    response["age_seconds"] = round(
        max(0.0, (datetime.now(UTC) - quote.timestamp).total_seconds()), 3
    )
    return response


@router.get("/{symbol}/bars")
async def get_bars(
    symbol: str,
    timeframe: str = "1d",
    days: int = 90,
    provider: str | None = None,
) -> list[dict[str, Any]]:
    """Return validated candles using configured routing by default.

    An explicit provider pins the request to that registered provider.
    Omitting it delegates priority, health checks, validation, and failover
    to the runtime DataRouter.
    """
    if days < 1 or days > 3650:
        raise HTTPException(400, "days must be between 1 and 3650")
    if not timeframe.strip():
        raise HTTPException(400, "timeframe must not be empty")

    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Market data runtime is not initialized; initialize the runtime first",
        )

    normalized_symbol = symbol.strip().upper()
    end = datetime.now(UTC)
    start = end - timedelta(days=days)
    data_provider = loop.data_provider

    try:
        if provider is None:
            bars = await data_provider.get_ohlcv(
                normalized_symbol, timeframe, start, end
            )
        else:
            # Explicit provider selection is useful for diagnostics. It
            # bypasses fallback intentionally, but retains strict validation.
            providers = getattr(data_provider, "providers", {})
            adapter = providers.get(provider.strip().lower())
            if adapter is None:
                raise HTTPException(
                    400, f"Unknown or unregistered data provider: {provider}"
                )
            market_resolver = getattr(data_provider, "_get_market_for_symbol", None)
            market = (
                market_resolver(normalized_symbol)
                if callable(market_resolver)
                else None
            )
            if market and market not in adapter.supported_markets:
                raise HTTPException(
                    400,
                    f"Provider {provider} does not support market {market}",
                )
            bars = await adapter.get_ohlcv(
                normalized_symbol, timeframe, start, end
            )
            validate_ohlcv_bars(
                bars,
                symbol=normalized_symbol,
                timeframe=timeframe,
                start=start,
                end=end,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, str(exc)) from exc

    return [bar.to_dict() for bar in bars]
