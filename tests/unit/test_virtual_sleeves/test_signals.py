"""Read-only frozen V2.2.1 seven-sleeve signal adapter tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from nexustrade.core.models import OHLCV
from nexustrade.virtual_sleeves.signals import (
    eval_ibs_latest,
    generate_latest_signals,
)
import pytest

pytestmark = pytest.mark.unit


def _synthetic_bars(symbol: str = "SPY", count: int = 240) -> list[OHLCV]:
    base = datetime(2025, 1, 1, 21, 0, tzinfo=UTC)
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(count):
        # Gentle uptrend with a sharp pullback on the last bar to trigger mean reversion.
        px = px * (1.002 if i < count - 5 else 0.97)
        o = px * 1.005
        h = px * 1.015
        low = px * 0.99
        c = px * 0.991 if i == count - 1 else px
        bars.append(
            OHLCV(
                symbol=symbol,
                timestamp=base + timedelta(days=i),
                open=o,
                high=max(h, o, c),
                low=min(low, o, c),
                close=c,
                volume=1_000_000.0,
                timeframe="1d",
                source="synthetic_unit_test",
            )
        )
    return bars


def test_ibs_triggers_enter_long_and_never_auto_submits() -> None:
    bars = _synthetic_bars("SPY", 5)
    sig = eval_ibs_latest(bars, "us_equity")
    assert sig is not None
    assert sig.sleeve_id == "ibs_1d"
    assert sig.action == "enter_long"
    assert sig.auto_submitted is False


def test_generate_latest_signals_runs_all_seven_read_only() -> None:
    bars = _synthetic_bars("SPY", 240)
    sigs = generate_latest_signals({"SPY": bars}, {"SPY": "us_equity"})
    assert len(sigs) >= 1
    assert all(s.auto_submitted is False for s in sigs)
    # Same symbol may appear from multiple sleeves (no duplicate suppression!).
    assert all(s.symbol == "SPY" for s in sigs)
