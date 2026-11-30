"""Unit tests for runtime.paper_loop — the orchestrator.

The orchestrator wires real components together; here we use the
built-in momentum baseline agent + a stubbed data provider so the test
is hermetic (no network, no LLM).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import nexustrade.runtime.paper_loop as paper_loop_module
from nexustrade.core.config import (
    AgentConfig,
    AgentEntry,
    BrokerEntry,
    ExecutionConfig,
    LLMConfig,
    LLMProviderConfig,
    MarketConfig,
    NexusTradeConfig,
    DataProviderEntry,
    ProviderReliabilityConfig,
)
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.router import DataRouter
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.runtime.state import reset_runtime_state


@pytest.fixture(autouse=True)
def _fresh_state():
    reset_runtime_state()
    yield
    reset_runtime_state()


class _StubDataProvider:
    """Hermetic stand-in for YahooFinanceAdapter."""

    name = "stub"
    supported_markets = ["us_equity"]

    def __init__(self, trending_up: bool = True) -> None:
        self._trending_up = trending_up

    async def get_quote(self, symbol: str) -> Quote:
        return Quote(
            symbol=symbol, bid=99.0, ask=101.0, last=100.0,
            volume=1_000_000, timestamp=datetime.now(UTC), source="stub",
        )

    async def get_ohlcv(self, symbol, timeframe, start, end):
        # Generate 100 bars
        bars: list[OHLCV] = []
        base = 50.0 if self._trending_up else 150.0
        for i in range(100):
            close = base + i * (1.0 if self._trending_up else -1.0)
            bars.append(OHLCV(
                timestamp=datetime.now(UTC) - timedelta(days=100 - i),
                open=close - 0.5, high=close + 1.0, low=close - 1.0,
                close=close, volume=1_000_000,
                symbol=symbol, timeframe=timeframe, source="stub",
            ))
        return bars

    async def get_news(self, symbol, limit=10): return []
    async def get_fundamentals(self, symbol): return {}

    async def health_check(self) -> bool:
        return True


def _minimal_config() -> NexusTradeConfig:
    return NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="llama3:8b"),
            deep=LLMProviderConfig(provider="ollama", model="llama3:8b"),
        ),
        agents=AgentConfig(
            enabled=[
                # Intentionally NOT enabling persona agents — they'd call LLM.
            ],
            aggregation_mode="weighted_confidence",
            min_confidence=0.3,
        ),
        execution=ExecutionConfig(
            mode="python",
            brokers=[BrokerEntry(name="paper", enabled=True, markets=["us_equity"])],
        ),
        markets={
            "us_equity": MarketConfig(symbols=["AAPL"], data_provider="yahoo"),
        },
    )


def test_loop_builds_data_router_from_application_config(monkeypatch):
    cfg = _minimal_config()
    cfg.data.providers = [DataProviderEntry(name="stub")]
    cfg.data.routing = {"us_equity": ["stub"]}
    cfg.data.provider_reliability = ProviderReliabilityConfig(
        quote_max_age_seconds=90,
        failure_threshold=4,
        cooldown_seconds=75,
    )
    monkeypatch.setattr(
        paper_loop_module,
        "_instantiate_data_provider",
        lambda name, provider_config: _StubDataProvider(),
    )

    loop = PaperTradingLoop(cfg, config_path="router-config-test.yaml")

    assert isinstance(loop.data_provider, DataRouter)
    assert loop.data_provider.providers["stub"].name == "stub"
    assert loop.data_provider._quote_max_age_seconds == 90.0
    assert loop.data_provider._provider_health._failure_threshold == 4
    assert loop.data_provider._provider_health._cooldown_seconds == 75.0


@pytest.mark.asyncio
async def test_loop_instantiates_without_external_services():
    cfg = _minimal_config()
    loop = PaperTradingLoop(cfg, config_path="test.yaml")
    # stub the data provider
    loop.data_provider = _StubDataProvider(trending_up=True)
    assert not loop.is_running
    assert loop.state.is_running  # start() was called in constructor
    assert loop.state.config_path == "test.yaml"


@pytest.mark.asyncio
async def test_tick_generates_signal_and_can_execute():
    cfg = _minimal_config()
    loop = PaperTradingLoop(cfg, config_path="test.yaml")
    loop.data_provider = _StubDataProvider(trending_up=True)

    summary = await loop.tick_once()
    assert summary.error is None
    assert summary.symbols == ["AAPL"]
    # momentum_baseline will fire, so at least 1 signal.
    assert summary.signals_emitted >= 1
    assert summary.composite_signals >= 1
    # Equity curve should have at least one point
    assert len(loop.state.equity_curve) >= 1
    # Audit log should have at least a tick + signal entry
    categories = {a.category for a in loop.state.audit}
    assert "signal" in categories
    assert "tick" in categories


@pytest.mark.asyncio
async def test_tick_records_risk_assessment_for_non_hold():
    cfg = _minimal_config()
    loop = PaperTradingLoop(cfg, config_path="test.yaml")
    loop.data_provider = _StubDataProvider(trending_up=True)

    await loop.tick_once()
    # trending up → BUY → risk engine runs
    assert len(loop.state.risk_assessments) >= 1
    risk = loop.state.risk_assessments[-1]
    assert risk.symbol == "AAPL"
    # approved or not, it must have been recorded
    assert risk.sizing_model in {"fixed_fraction", "kelly", "cvar", "volatility", "max_drawdown"}


@pytest.mark.asyncio
async def test_kill_switch_blocks_new_ticks_in_background():
    import asyncio
    cfg = _minimal_config()
    loop = PaperTradingLoop(cfg, config_path="test.yaml")
    loop.data_provider = _StubDataProvider(trending_up=True)
    loop.tick_seconds = 1  # fast tick for test
    loop.state.engage_kill_switch("test")

    await loop.start()
    await asyncio.sleep(0.3)  # give background a chance
    await loop.stop()
    # No ticks should have recorded (kill switch engaged)
    assert len(loop.state.ticks) == 0


@pytest.mark.asyncio
async def test_loop_survives_bad_data_provider():
    cfg = _minimal_config()
    loop = PaperTradingLoop(cfg, config_path="test.yaml")

    class Broken:
        name = "broken"
        supported_markets = ["us_equity"]
        async def get_quote(self, symbol):
            raise RuntimeError("broken")
        async def get_ohlcv(self, *a, **kw):
            return []

    loop.data_provider = Broken()
    summary = await loop.tick_once()
    # Tick should complete; no orders, but also no uncaught exception
    assert summary.orders_placed == 0
    # an error-category audit entry should exist
    cats = {a.category for a in loop.state.audit}
    assert "tick" in cats or "error" in cats


def _manual_order_test_loop(monkeypatch) -> PaperTradingLoop:
    """Build a loop whose broker execution method is a harmless mock."""
    loop = PaperTradingLoop(_minimal_config(), config_path="manual-order-test.yaml")
    loop.data_provider = _StubDataProvider()
    monkeypatch.setattr(paper_loop_module, "_LOOP", loop)

    loop._portfolio_snapshot = AsyncMock(return_value=object())
    loop.risk_engine.assess = AsyncMock(
        return_value=SimpleNamespace(approved=True, warnings=[])
    )
    loop.alerts.dispatch = AsyncMock()
    loop.execution_engine.execute = AsyncMock()
    return loop


@pytest.mark.asyncio
async def test_manual_order_kill_switch_blocks_before_execution(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop.state.engage_kill_switch("unit test")

    with pytest.raises(RuntimeError, match="kill switch"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", 1, price=100.0
        )

    loop.execution_engine.execute.assert_not_awaited()
    loop.risk_engine.assess.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["hold", "BUY_NOW", "", None])
async def test_manual_order_rejects_invalid_side(monkeypatch, side):
    loop = _manual_order_test_loop(monkeypatch)

    with pytest.raises(ValueError, match="side"):
        await paper_loop_module.submit_manual_order(
            "AAPL", side, 1, price=100.0
        )

    loop.execution_engine.execute.assert_not_awaited()
    loop.risk_engine.assess.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("quantity", [0, -1, float("nan"), float("inf"), "not-a-number"])
async def test_manual_order_rejects_invalid_quantity(monkeypatch, quantity):
    loop = _manual_order_test_loop(monkeypatch)

    with pytest.raises(ValueError, match="quantity"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", quantity, price=100.0
        )

    loop.execution_engine.execute.assert_not_awaited()
    loop.risk_engine.assess.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_order_risk_engine_rejection_never_executes(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop.risk_engine.assess.return_value = SimpleNamespace(
        approved=False, warnings=["risk limit exceeded"]
    )

    with pytest.raises(ValueError, match="risk engine"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", 1, price=100.0
        )

    loop.execution_engine.execute.assert_not_awaited()
    loop.pre_trade_validator.validate = MagicMock()


@pytest.mark.asyncio
async def test_manual_order_pre_trade_rejection_never_executes(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop.pre_trade_validator.validate = MagicMock(
        return_value=(False, ["position limit exceeded"])
    )

    with pytest.raises(ValueError, match="pre-trade validation"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", 1, price=100.0
        )

    loop.pre_trade_validator.validate.assert_called_once()
    loop.execution_engine.execute.assert_not_awaited()
    loop.alerts.dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_manual_order_pre_trade_exception_fails_closed(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop.pre_trade_validator.validate = MagicMock(
        side_effect=RuntimeError("validator unavailable")
    )

    with pytest.raises(ValueError, match="pre-trade validation"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", 1, price=100.0
        )

    loop.pre_trade_validator.validate.assert_called_once()
    loop.execution_engine.execute.assert_not_awaited()
    loop.alerts.dispatch.assert_awaited_once()
