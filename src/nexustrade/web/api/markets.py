"""Market data endpoints — quotes and bars."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from nexustrade.data.sessions import NSE_REGULAR, US_EQUITY_REGULAR, TradingSession
from nexustrade.data.validation import validate_ohlcv_bars, validate_quote
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])

_STANDALONE_MAX_QUOTE_AGE_SECONDS = 60.0
_CLOSED_MARKET_MAX_QUOTE_AGE_SECONDS = 7 * 24 * 3600.0
_OHLCV_ONLY_PROVIDERS = frozenset({"deriv", "biquote"})
_XAUUSD_SYMBOLS = frozenset({"XAUUSD", "XAUUSD=X", "XAU/USD", "XAU_USD"})


def _is_xauusd_symbol(symbol: str) -> bool:
    return symbol.strip().upper() in _XAUUSD_SYMBOLS


def _is_forex_symbol(symbol: str) -> bool:
    upper = symbol.strip().upper()
    if _is_xauusd_symbol(upper):
        return False
    return upper.endswith("=X") or (
        "/" in upper and all(part.isalpha() and len(part) == 3 for part in upper.split("/", 1))
    )


def _symbol_session(symbol: str) -> TradingSession | None:
    """Return regular equity session for *symbol*, or None for 24h markets."""
    upper = symbol.strip().upper()
    if upper.endswith((".NS", ".BO")):
        return NSE_REGULAR
    if (
        "=" in upper
        or "/" in upper
        or upper.startswith("MCX:")
        or upper.endswith(
            ("-USD", "-EUR", "-GBP", "-JPY", "-BTC", "-ETH", ".L", ".TO", ".AX", ".HK", ".T", ".DE")
        )
    ):
        return None
    return US_EQUITY_REGULAR


def _validate_standalone_quote(
    quote: Any,
    *,
    symbol: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate a standalone quote using existing validation and session context.

    Invalid, zero, negative, crossed, missing-timestamp, and open-market stale
    quotes fail closed. During closed equity sessions, a structurally valid
    last-known close within the closed-market window is preserved with explicit
    ``is_stale=True`` and ``data_freshness="last_known_closed"`` metadata.
    """
    current_time = now or datetime.now(UTC)
    session = _symbol_session(symbol)
    try:
        validate_quote(
            quote,
            symbol=symbol,
            max_age_seconds=_STANDALONE_MAX_QUOTE_AGE_SECONDS,
            now=current_time,
        )
        return {
            "is_stale": False,
            "data_freshness": "live_or_delayed",
            "market_status": (
                "unknown"
                if session is None
                else ("open" if session.is_open(current_time) else "closed")
            ),
        }
    except ValueError as exc:
        if "Quote is stale" not in str(exc):
            raise
        if session is not None and not session.is_open(current_time):
            validate_quote(
                quote,
                symbol=symbol,
                max_age_seconds=_CLOSED_MARKET_MAX_QUOTE_AGE_SECONDS,
                now=current_time,
            )
            return {
                "is_stale": True,
                "data_freshness": "last_known_closed",
                "market_status": "closed",
            }
        raise


def _build_standalone_readonly_adapter(symbol: str, provider: str | None = None) -> Any:
    """Create a read-only quote adapter when the trading runtime is stopped.

    Never starts the automated trading loop and never feeds execution paths.
    OHLCV-only providers (``deriv``, ``biquote``) are rejected for quotes.
    """
    req = (provider or "").strip().lower()
    if req in _OHLCV_ONLY_PROVIDERS:
        raise HTTPException(
            400,
            f"Provider '{provider}' provides historical OHLCV candles only and does not "
            "support two-sided quotes.",
        )
    if req == "ccxt" or (not req and "/" in symbol and not _is_xauusd_symbol(symbol)):
        from nexustrade.data.adapters.ccxt_data import CCXTDataAdapter

        return CCXTDataAdapter()
    if req in ("", "yahoo"):
        if _is_xauusd_symbol(symbol):
            raise HTTPException(
                502,
                "No reliable standalone live quote provider is configured for XAUUSD "
                "(Deriv/Biquote are OHLCV-only and Yahoo XAUUSD quotes are unavailable).",
            )
        from nexustrade.data.adapters.yahoo import YahooFinanceAdapter

        return YahooFinanceAdapter()
    raise HTTPException(
        400,
        f"Standalone read-only mode does not support provider '{provider}'. "
        "Use 'yahoo' or 'ccxt', or initialize the trading runtime.",
    )


def _build_standalone_bar_adapters(symbol: str, provider: str | None = None) -> list[Any]:
    """Return ordered read-only OHLCV adapters for standalone bar requests."""
    req = (provider or "").strip().lower()
    if req == "deriv":
        from nexustrade.data.adapters.deriv import DerivForexAdapter

        return [DerivForexAdapter()]
    if req == "biquote":
        from nexustrade.data.adapters.biquote import BiquoteGoldAdapter

        return [BiquoteGoldAdapter()]
    if req == "yahoo":
        from nexustrade.data.adapters.yahoo import YahooFinanceAdapter

        return [YahooFinanceAdapter()]
    if req == "ccxt":
        from nexustrade.data.adapters.ccxt_data import CCXTDataAdapter

        return [CCXTDataAdapter()]
    if req:
        raise HTTPException(
            400,
            f"Standalone read-only mode does not support provider '{provider}'. "
            "Use 'deriv', 'biquote', 'yahoo', or 'ccxt', or initialize the trading runtime.",
        )

    if _is_xauusd_symbol(symbol):
        from nexustrade.data.adapters.biquote import BiquoteGoldAdapter
        from nexustrade.data.adapters.deriv import DerivForexAdapter

        return [DerivForexAdapter(), BiquoteGoldAdapter()]
    if _is_forex_symbol(symbol):
        from nexustrade.data.adapters.deriv import DerivForexAdapter
        from nexustrade.data.adapters.yahoo import YahooFinanceAdapter

        return [DerivForexAdapter(), YahooFinanceAdapter()]
    if "/" in symbol:
        return [_build_standalone_readonly_adapter(symbol, "ccxt")]
    return [_build_standalone_readonly_adapter(symbol, "yahoo")]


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
    ``standalone=True``) and validated against integrity, timestamp, and
    market-session staleness rules without starting the runtime or modifying
    execution state.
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
            now = datetime.now(UTC)
            freshness = _validate_standalone_quote(
                quote, symbol=normalized_symbol, now=now
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(502, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc
        response = quote.to_dict()
        response["age_seconds"] = round(
            max(0.0, (now - quote.timestamp.astimezone(UTC)).total_seconds()), 3
        )
        response["standalone"] = True
        response.update(freshness)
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
        adapters = _build_standalone_bar_adapters(normalized_symbol, provider)
        errors: list[str] = []
        for adapter in adapters:
            try:
                bars = await adapter.get_ohlcv(normalized_symbol, timeframe, start, end)
                validate_ohlcv_bars(
                    bars,
                    symbol=normalized_symbol,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                )
                return [bar.to_dict() for bar in bars]
            except HTTPException:
                raise
            except Exception as exc:
                errors.append(f"{getattr(adapter, 'name', 'unknown')}: {exc}")
        raise HTTPException(
            502,
            f"All standalone OHLCV providers failed for {normalized_symbol} "
            f"({'; '.join(errors)})",
        )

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
