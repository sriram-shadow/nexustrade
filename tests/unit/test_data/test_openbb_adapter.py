"""Unit tests for the OpenBB market-specific endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from nexustrade.data.adapters import openbb_adapter
from nexustrade.data.adapters.openbb_adapter import OpenBBAdapter


class _Frame:
    empty = False

    def iterrows(self):
        return [
            (
                datetime(2026, 12, 3, tzinfo=UTC),
                {"open": 1.08, "high": 1.09, "low": 1.07, "close": 1.085, "volume": 0},
            )
        ]


class _Result:
    def to_dataframe(self) -> _Frame:
        return _Frame()


@pytest.mark.asyncio
async def test_forex_ohlcv_uses_openbb_currency_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def historical(**kwargs: Any) -> _Result:
        captured.update(kwargs)
        return _Result()

    fake_obb = SimpleNamespace(
        currency=SimpleNamespace(
            price=SimpleNamespace(historical=historical)
        ),
        equity=SimpleNamespace(
            price=SimpleNamespace(
                historical=lambda **kwargs: pytest.fail(
                    "Forex history must not use the equity endpoint"
                )
            )
        ),
    )
    monkeypatch.setattr(openbb_adapter, "_OBB_AVAILABLE", True)
    monkeypatch.setattr(openbb_adapter, "obb", fake_obb)

    adapter = OpenBBAdapter({"sub_provider": "yfinance"})
    bars = await adapter.get_ohlcv(
        "EURUSD=X",
        "1d",
        datetime(2026, 12, 1, tzinfo=UTC),
        datetime(2026, 12, 4, tzinfo=UTC),
    )

    assert captured["symbol"] == "EURUSD"
    assert captured["provider"] == "yfinance"
    assert len(bars) == 1
    assert bars[0].symbol == "EURUSD=X"
    assert bars[0].close == pytest.approx(1.085)
    assert bars[0].source == "openbb"


@pytest.mark.asyncio
async def test_forex_quote_does_not_use_equity_quote_or_invent_spread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def equity_quote(**kwargs: Any) -> None:
        pytest.fail("Forex quote must not use the equity quote endpoint")

    fake_obb = SimpleNamespace(
        equity=SimpleNamespace(price=SimpleNamespace(quote=equity_quote))
    )
    monkeypatch.setattr(openbb_adapter, "_OBB_AVAILABLE", True)
    monkeypatch.setattr(openbb_adapter, "obb", fake_obb)

    quote = await OpenBBAdapter().get_quote("EUR/USD")

    assert quote.symbol == "EUR/USD"
    assert quote.bid == 0
    assert quote.ask == 0
    assert quote.last == 0
