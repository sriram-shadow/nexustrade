"""Market data endpoints — quotes and bars."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from nexustrade.data.validation import validate_ohlcv_bars
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


def _build_standalone_readonly_adapter(symbol: str, provider: str | None = None) -> Any:
    """Create a read-only market-data adapter when the trading runtime is stopped.

    Never starts the automated trading loop and never feeds execution paths.
    """
    req = (provider or "").strip().lower()
    if req == "ccxt" or (not req and "/" in symbol):
        from nexustrade.data.adapters.ccxt_data import CCXTDataAdapter

        return CCXTDataAdapter({})
    if req in ("", "yahoo"):
        from nexustrade.data.adapters.yahoo import YahooFinanceAdapter

        return YahooFinanceAdapter({})
    raise HTTPException(
        400,
        f"Standalone read-only mode does not support provider '{provider}'. "
        "Use 'yahoo' or 'ccxt', or initialize the trading runtime.",
    )


@router.get("/{symbol}/quote")
async def get_quote(
    symbol: str,
    provider: str | None = None,
    standalone: bool = False,
) -> dict[str, Any]:
    """Return a fresh, validated quote through the initialized data router.

    Cached dashboard quotes are not served as live API responses because their
    provider timestamp may have become stale. Omitting provider uses configured
    routing and failover; supplying it pins the request for diagnostics.

    When ``standalone=True`` and the automated runtime is stopped, a read-only
    quote is fetched directly from the public adapter (clearly marked
    ``standalone=True``) without starting the runtime or modifying execution state.
    """
    from nexustrade.runtime.paper_loop import get_running_loop

    normalized_symbol = symbol.strip().upper()
    if not normalized_symbol:
        raise HTTPException(400, "symbol must not be empty")

    loop = get_running_loop()
    if loop is None:
        if not standalone:
            raise HTTPException(
                503,
                "Market data runtime is not initialized; initialize the runtime first",
            )
        adapter = _build_standalone_readonly_adapter(normalized_symbol, provider)
        try:
            quote = await adapter.get_quote(normalized_symbol)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc
        response = quote.to_dict()
        response["age_seconds"] = round(
            max(0.0, (datetime.now(UTC) - quote.timestamp).total_seconds()), 3
        )
        response["standalone"] = True
        return response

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
    standalone: bool = False,
) -> list[dict[str, Any]]:
    """Return validated candles using configured routing by default.

    An explicit provider pins the request to that registered provider.
    Omitting it delegates priority, health checks, validation, and failover
    to the runtime DataRouter.

    When ``standalone=True`` and the automated runtime is stopped, validated
    historical OHLCV candles are fetched read-only without starting the runtime.
    """
    if days < 1 or days > 3650:
        raise HTTPException(400, "days must be between 1 and 3650")
    if not timeframe.strip():
        raise HTTPException(400, "timeframe must not be empty")

    from nexustrade.runtime.paper_loop import get_running_loop

    normalized_symbol = symbol.strip().upper()
    end = datetime.now(UTC)
    start = end - timedelta(days=days)

    loop = get_running_loop()
    if loop is None:
        if not standalone:
            raise HTTPException(
                503,
                "Market data runtime is not initialized; initialize the runtime first",
            )
        adapter = _build_standalone_readonly_adapter(normalized_symbol, provider)
        try:
            bars = await adapter.get_ohlcv(normalized_symbol, timeframe, start, end)
            validate_ohlcv_bars(
                bars,
                symbol=normalized_symbol,
                timeframe=timeframe,
                start=start,
                end=end,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc
        return [bar.to_dict() for bar in bars]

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
