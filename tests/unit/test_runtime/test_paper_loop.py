"""Unit tests for runtime.paper_loop — the orchestrator.

The orchestrator wires real components together; here we use the
built-in momentum baseline agent + a stubbed data provider so the test
is hermetic (no network, no LLM).
"""

from __future__ import annotations

import sqlite3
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
from nexustrade.core.models import (
    AgentSignal,
    CompositeSignal,
    OHLCV,
    Order,
    OrderSide,
    OrderType,
    PortfolioState,
    Quote,
    SignalDirection,
)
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


def test_loop_passes_configured_portfolio_risk_to_validator():
    cfg = _minimal_config()
    cfg.risk.max_position_pct = 0.05
    cfg.risk.max_portfolio_risk = 0.20

    loop = PaperTradingLoop(cfg, config_path="portfolio-risk-config-test.yaml")

    assert loop.risk_engine.config["max_portfolio_risk"] == pytest.approx(0.20)
    assert loop.pre_trade_validator.max_portfolio_risk == pytest.approx(0.20)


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
async def test_tick_generates_signal_without_automatic_execution():
    cfg = _minimal_config()
    loop = PaperTradingLoop(cfg, config_path="test.yaml")
    loop.data_provider = _StubDataProvider(trending_up=True)

    summary = await loop.tick_once()
    assert summary.error is None
    assert summary.symbols == ["AAPL"]
    # Strategy signals may be queued, but the paper broker must not fill them.
    assert summary.signals_emitted >= 1
    assert summary.composite_signals >= 1
    assert summary.orders_placed == 0
    assert len(loop.state.fills) == 0
    assert (await loop.broker.get_account())["num_trades"] == 0
    # Equity curve should have at least one point
    assert len(loop.state.equity_curve) >= 1
    # Audit log should have at least a tick + signal entry
    categories = {a.category for a in loop.state.audit}
    assert "signal" in categories
    assert "tick" in categories


@pytest.mark.asyncio
async def test_candle_only_provider_allows_analysis_but_never_queues_an_order():
    class CandleOnlyProvider(_StubDataProvider):
        async def get_quote(self, symbol: str) -> Quote:
            raise NotImplementedError("provider exposes candles only")

        async def get_ohlcv(self, symbol, timeframe, start, end):
            bars = await super().get_ohlcv(symbol, timeframe, start, end)
            recent_timestamp = datetime.now(UTC) - timedelta(minutes=1)
            for bar in bars:
                bar.timestamp = recent_timestamp
            return bars

    loop = PaperTradingLoop(_minimal_config(), config_path="candle-only-test.yaml")
    loop.data_provider = CandleOnlyProvider(trending_up=True)

    summary = await loop.tick_once()

    assert summary.error is None
    assert summary.signals_emitted >= 1
    assert summary.composite_signals >= 1
    assert summary.orders_pending == 0
    assert summary.orders_placed == 0
    assert loop.state.latest_quote.get("AAPL") is None
    assert loop.list_pending_approvals() == []
    assert len(loop.state.fills) == 0
    assert any(
        "Analysis-only candle price used" in event.message
        for event in loop.state.audit
    )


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


def _healthy_portfolio() -> PortfolioState:
    return PortfolioState(
        cash=100_000.0,
        positions=[],
        total_value=100_000.0,
        daily_pnl=0.0,
        total_pnl=0.0,
        open_orders=[],
    )


def _manual_order_test_loop(monkeypatch) -> PaperTradingLoop:
    """Build a loop whose broker execution method is a harmless mock."""
    loop = PaperTradingLoop(_minimal_config(), config_path="manual-order-test.yaml")
    loop.data_provider = _StubDataProvider()
    monkeypatch.setattr(paper_loop_module, "_LOOP", loop)

    loop._portfolio_snapshot = AsyncMock(return_value=_healthy_portfolio())
    loop.risk_engine.assess = AsyncMock(
        return_value=SimpleNamespace(approved=True, position_size=5.0, warnings=[])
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
            "AAPL", "buy", 1, price=100.0, stop_loss=95.0
        )

    loop.execution_engine.execute.assert_not_awaited()
    loop.risk_engine.assess.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["hold", "BUY_NOW", "", None])
async def test_manual_order_rejects_invalid_side(monkeypatch, side):
    loop = _manual_order_test_loop(monkeypatch)

    with pytest.raises(ValueError, match="side"):
        await paper_loop_module.submit_manual_order(
            "AAPL", side, 1, price=100.0, stop_loss=95.0
        )

    loop.execution_engine.execute.assert_not_awaited()
    loop.risk_engine.assess.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("quantity", [0, -1, float("nan"), float("inf"), "not-a-number"])
async def test_manual_order_rejects_invalid_quantity(monkeypatch, quantity):
    loop = _manual_order_test_loop(monkeypatch)

    with pytest.raises(ValueError, match="quantity"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", quantity, price=100.0, stop_loss=95.0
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
            "AAPL", "buy", 1, price=100.0, stop_loss=95.0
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
            "AAPL", "buy", 1, price=100.0, stop_loss=95.0
        )

    loop.pre_trade_validator.validate.assert_called_once()
    loop.execution_engine.execute.assert_not_awaited()
    loop.alerts.dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_manual_order_is_queued_and_never_filled_before_approval(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))

    result = await paper_loop_module.submit_manual_order(
        "AAPL", "buy", 1, price=100.0, stop_loss=95.0
    )

    assert result["status"] == "pending"
    assert result["symbol"] == "AAPL"
    assert result["side"] == "buy"
    assert result["quantity"] == 1.0
    assert result["approval_id"]
    assert len(loop.list_pending_approvals()) == 1
    assert loop.list_pending_approvals()[0]["strategy_name"] == "manual"
    loop.execution_engine.execute.assert_not_awaited()
    loop.alerts.dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_manual_order_quantity_above_risk_size_is_rejected(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop.risk_engine.assess.return_value = SimpleNamespace(
        approved=True, position_size=0.5, warnings=[]
    )

    with pytest.raises(ValueError, match="risk-approved position size"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", 1, price=100.0, stop_loss=95.0
        )

    assert loop.list_pending_approvals() == []
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_order_pre_trade_exception_fails_closed(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop.pre_trade_validator.validate = MagicMock(
        side_effect=RuntimeError("validator unavailable")
    )

    with pytest.raises(ValueError, match="pre-trade validation"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "buy", 1, price=100.0, stop_loss=95.0
        )

    loop.pre_trade_validator.validate.assert_called_once()
    loop.execution_engine.execute.assert_not_awaited()
    loop.alerts.dispatch.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_automatic_strategy_order_is_queued_not_executed():
    loop = PaperTradingLoop(_minimal_config(), config_path="approval-test.yaml")
    loop.execution_engine.execute = AsyncMock()
    loop.state.update_quote("AAPL", {"last": 100.0})
    loop._portfolio_snapshot = AsyncMock(return_value=_healthy_portfolio())
    loop.risk_engine.assess = AsyncMock(return_value=SimpleNamespace(
        symbol="AAPL", approved=True, position_size=5.0,
        stop_loss_price=98.0, take_profit_price=106.0,
        risk_reward_ratio=3.0, max_loss_amount=10.0,
        sizing_model="fixed_fraction", risk_debate_summary=None, warnings=[],
    ))
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    composite = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.BUY, confidence=0.8,
        contributing_signals=[
            AgentSignal(
                direction=SignalDirection.BUY,
                confidence=0.8,
                reasoning="test strategy signal",
                agent_name="strategy",
                agent_type="strategy",
                metadata={"stop_loss_price": 98.0, "take_profit_price": 106.0},
            )
        ],
        aggregation_mode="weighted_confidence",
        reasoning="test strategy signal", timestamp=datetime.now(UTC),
    )

    result = await loop._maybe_execute(composite, "us_equity", "corr-test")

    assert result == "pending"
    assert len(loop.list_pending_approvals()) == 1
    assert loop.list_pending_approvals()[0]["symbol"] == "AAPL"
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.asyncio
async def test_pending_approval_is_blocked_by_kill_switch():
    loop = PaperTradingLoop(_minimal_config(), config_path="approval-test.yaml")
    loop.execution_engine.execute = AsyncMock()
    loop._pending_approvals["approval-1"] = {
        "order": SimpleNamespace(symbol="AAPL"),
        "composite": None, "market": "us_equity",
        "correlation_id": "corr-test", "created_at": datetime.now(UTC).isoformat(),
    }
    loop.state.engage_kill_switch("test")

    with pytest.raises(RuntimeError, match="kill switch"):
        await loop.approve_pending_approval("approval-1")

    loop.execution_engine.execute.assert_not_awaited()
    assert "approval-1" in loop._pending_approvals


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.asyncio
async def test_reject_pending_approval_removes_order_without_execution():
    loop = PaperTradingLoop(_minimal_config(), config_path="approval-test.yaml")
    loop.execution_engine.execute = AsyncMock()
    loop.alerts.dispatch = AsyncMock()
    order = SimpleNamespace(symbol="AAPL", side=SimpleNamespace(value="buy"), quantity=2)
    loop._pending_approvals["approval-1"] = {
        "order": order, "composite": None, "market": "us_equity",
        "correlation_id": "corr-test", "created_at": datetime.now(UTC).isoformat(),
    }

    result = await loop.reject_pending_approval("approval-1")

    assert result == {"approval_id": "approval-1", "status": "rejected"}
    assert loop.list_pending_approvals() == []
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.unit
def test_runtime_forces_python_paper_execution_even_if_config_requests_other_mode():
    cfg = _minimal_config()
    cfg.execution.mode = "both"

    loop = PaperTradingLoop(cfg, config_path="paper-only-test.yaml")

    assert loop.broker.is_paper is True
    assert loop.execution_engine.mode == "python"


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.asyncio
async def test_approval_requires_second_confirmation_after_quote_changes():
    loop = PaperTradingLoop(_minimal_config(), config_path="approval-test.yaml")
    loop.execution_engine.execute = AsyncMock()
    loop.data_provider = _StubDataProvider()
    loop.state.update_quote("AAPL", {"last": 100.0})
    loop._portfolio_snapshot = AsyncMock(return_value=_healthy_portfolio())
    loop.risk_engine.assess = AsyncMock(return_value=SimpleNamespace(
        symbol="AAPL", approved=True, position_size=5.0,
        stop_loss_price=98.0, take_profit_price=106.0,
        risk_reward_ratio=3.0, max_loss_amount=10.0,
        sizing_model="fixed_fraction", risk_debate_summary=None, warnings=[],
    ))
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    composite = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.BUY, confidence=0.8,
        contributing_signals=[
            AgentSignal(
                direction=SignalDirection.BUY,
                confidence=0.8,
                reasoning="test strategy signal",
                agent_name="strategy",
                agent_type="strategy",
                metadata={"stop_loss_price": 98.0, "take_profit_price": 106.0},
            )
        ],
        aggregation_mode="weighted_confidence",
        reasoning="test strategy signal", timestamp=datetime.now(UTC),
    )
    assert await loop._maybe_execute(composite, "us_equity", "corr-test") == "pending"
    approval_id = loop.list_pending_approvals()[0]["approval_id"]

    class MovedQuoteProvider(_StubDataProvider):
        async def get_quote(self, symbol: str) -> Quote:
            return Quote(
                symbol=symbol, bid=100.0, ask=102.0, last=101.0,
                volume=1_000_000, timestamp=datetime.now(UTC), source="stub",
            )

    loop.data_provider = MovedQuoteProvider()
    with pytest.raises(RuntimeError, match="review the updated order"):
        await loop.approve_pending_approval(approval_id)

    assert loop.list_pending_approvals()[0]["price"] == 101.0
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider_name", "module_name", "class_name", "config"),
    [
        ("tradingview_mcp", "nexustrade.data.adapters.tradingview_mcp",
         "TradingViewMCPAdapter", {"server_path": "/tmp/tv-mcp", "auto_start": False}),
        ("broker_data", "nexustrade.data.adapters.broker_data",
         "BrokerDataAdapter", {"host": "http://127.0.0.1:5000", "api_key": "test-key"}),
    ],
)
def test_provider_factory_registers_optional_multi_market_adapters(
    monkeypatch, provider_name, module_name, class_name, config
):
    import sys
    from types import ModuleType

    class Adapter:
        def __init__(self, **kwargs):
            self.config = kwargs

    class TradingViewAdapter:
        def __init__(self, cfg):
            self.config = cfg

    module = ModuleType(module_name)
    adapter_class = (
        TradingViewAdapter if provider_name == "tradingview_mcp" else Adapter
    )
    setattr(module, class_name, adapter_class)
    monkeypatch.setitem(sys.modules, module_name, module)

    provider = paper_loop_module._instantiate_data_provider(provider_name, config)

    assert isinstance(provider, adapter_class)
    if provider_name == "tradingview_mcp":
        assert provider.config == config
    else:
        expected_config = {
            **config,
            "exchange": "NSE",
            "market": None,
            "provider_name": "broker_data",
        }
        assert provider.config == expected_config


@pytest.mark.unit
def test_runtime_routes_symbols_using_configured_market():
    router = DataRouter()
    router.set_symbol_market("RELIANCE.NS", "india_equity")
    router.set_symbol_market("EUR/USD", "forex")

    assert router._get_market_for_symbol("RELIANCE.NS") == "india_equity"
    assert router._get_market_for_symbol("EUR/USD") == "forex"


@pytest.mark.unit
def test_openalgo_adapter_normalizes_yahoo_nse_symbols():
    from nexustrade.data.adapters.broker_data import BrokerDataAdapter

    assert BrokerDataAdapter._normalize_symbol("RELIANCE.NS") == "RELIANCE"
    assert BrokerDataAdapter._normalize_symbol("TCS") == "TCS"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_strategy_order_duplicate_same_symbol_and_side_is_blocked():
    loop = PaperTradingLoop(_minimal_config(), config_path="approval-test.yaml")
    loop.execution_engine.execute = AsyncMock()
    loop.state.update_quote("AAPL", {"last": 100.0})
    loop._portfolio_snapshot = AsyncMock(return_value=_healthy_portfolio())
    loop.risk_engine.assess = AsyncMock(return_value=SimpleNamespace(
        symbol="AAPL", approved=True, position_size=5.0,
        stop_loss_price=98.0, take_profit_price=106.0,
        risk_reward_ratio=3.0, max_loss_amount=10.0,
        sizing_model="fixed_fraction", risk_debate_summary=None, warnings=[],
    ))
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    composite = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.BUY, confidence=0.8,
        contributing_signals=[
            AgentSignal(
                direction=SignalDirection.BUY,
                confidence=0.8,
                reasoning="test strategy signal",
                agent_name="strategy",
                agent_type="strategy",
                metadata={"stop_loss_price": 98.0, "take_profit_price": 106.0},
            )
        ],
        aggregation_mode="weighted_confidence",
        reasoning="test strategy signal", timestamp=datetime.now(UTC),
    )

    first = await loop._maybe_execute(composite, "us_equity", "corr-first")
    second = await loop._maybe_execute(composite, "us_equity", "corr-second")

    assert first == "pending"
    assert second is False
    pending = loop.list_pending_approvals()
    assert len(pending) == 1
    assert pending[0]["symbol"] == "AAPL"
    assert pending[0]["side"] == "buy"
    assert any("Duplicate strategy order blocked" in event.message for event in loop.state.audit)
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_manual_order_duplicate_same_symbol_and_side_is_rejected(monkeypatch):
    loop = _manual_order_test_loop(monkeypatch)
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))

    first = await paper_loop_module.submit_manual_order(
        "AAPL", "buy", 1, price=100.0, stop_loss=95.0
    )
    with pytest.raises(ValueError, match="already awaiting approval"):
        await paper_loop_module.submit_manual_order(
            "AAPL", "BUY", 1, price=100.0, stop_loss=95.0
        )

    assert first["status"] == "pending"
    assert len(loop.list_pending_approvals()) == 1
    assert any("Duplicate manual order blocked" in event.message for event in loop.state.audit)
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pending_order_guard_allows_opposite_side_for_same_symbol():
    cfg = _minimal_config()
    cfg.execution.brokers[0].config["shortable_markets"] = ["us_equity"]
    loop = PaperTradingLoop(cfg, config_path="approval-test.yaml")
    loop.execution_engine.execute = AsyncMock()
    loop.state.update_quote("AAPL", {"last": 100.0})
    loop._portfolio_snapshot = AsyncMock(return_value=_healthy_portfolio())
    loop.risk_engine.assess = AsyncMock(return_value=SimpleNamespace(
        symbol="AAPL", approved=True, position_size=5.0,
        stop_loss_price=98.0, take_profit_price=106.0,
        risk_reward_ratio=3.0, max_loss_amount=10.0,
        sizing_model="fixed_fraction", risk_debate_summary=None, warnings=[],
    ))
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    buy = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.BUY, confidence=0.8,
        contributing_signals=[
            AgentSignal(
                direction=SignalDirection.BUY,
                confidence=0.8,
                reasoning="buy",
                agent_name="strategy",
                agent_type="strategy",
                metadata={"stop_loss_price": 98.0, "take_profit_price": 106.0},
            )
        ],
        aggregation_mode="weighted_confidence",
        reasoning="buy", timestamp=datetime.now(UTC),
    )
    sell = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.SELL, confidence=0.8,
        contributing_signals=[
            AgentSignal(
                direction=SignalDirection.SELL,
                confidence=0.8,
                reasoning="sell",
                agent_name="strategy",
                agent_type="strategy",
                metadata={"stop_loss_price": 102.0, "take_profit_price": 94.0},
            )
        ],
        aggregation_mode="weighted_confidence",
        reasoning="sell", timestamp=datetime.now(UTC),
    )

    assert await loop._maybe_execute(buy, "us_equity", "corr-buy") == "pending"
    assert await loop._maybe_execute(sell, "us_equity", "corr-sell") == "pending"
    assert [item["side"] for item in loop.list_pending_approvals()] == ["buy", "sell"]
    loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pending_approvals_survive_loop_recreation_and_reject_removes_from_store(tmp_path):
    cfg = _minimal_config()
    cfg.execution.brokers[0].config["approval_database_path"] = str(
        tmp_path / "pending-approvals.sqlite3"
    )
    first_loop = PaperTradingLoop(cfg, config_path="persistence-test.yaml")
    first_loop.execution_engine.execute = AsyncMock()
    first_loop.state.update_quote("AAPL", {"last": 100.0})
    first_loop._portfolio_snapshot = AsyncMock(return_value=_healthy_portfolio())
    first_loop.risk_engine.assess = AsyncMock(return_value=SimpleNamespace(
        symbol="AAPL", approved=True, position_size=5.0,
        stop_loss_price=98.0, take_profit_price=106.0,
        risk_reward_ratio=3.0, max_loss_amount=10.0,
        sizing_model="fixed_fraction", risk_debate_summary=None, warnings=[],
    ))
    first_loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    first_loop.alerts.dispatch = AsyncMock()
    composite = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.BUY, confidence=0.8,
        contributing_signals=[
            AgentSignal(
                direction=SignalDirection.BUY,
                confidence=0.8,
                reasoning="persist this approval",
                agent_name="strategy",
                agent_type="strategy",
                metadata={"stop_loss_price": 98.0, "take_profit_price": 106.0},
            )
        ],
        aggregation_mode="weighted_confidence",
        reasoning="persist this approval", timestamp=datetime.now(UTC),
    )

    assert await first_loop._maybe_execute(composite, "us_equity", "persist-correlation") == "pending"
    original = first_loop.list_pending_approvals()[0]

    restored_loop = PaperTradingLoop(cfg, config_path="persistence-test.yaml")
    restored = restored_loop.list_pending_approvals()

    assert len(restored) == 1
    assert restored[0]["approval_id"] == original["approval_id"]
    assert restored[0]["symbol"] == "AAPL"
    assert restored[0]["side"] == "buy"
    assert restored[0]["quantity"] == 5.0
    assert restored[0]["reasoning"] == "persist this approval"
    assert restored_loop._find_pending_order("aapl", restored_loop._pending_approvals[
        original["approval_id"]
    ]["order"].side) == original["approval_id"]

    result = await restored_loop.reject_pending_approval(original["approval_id"])
    assert result["status"] == "rejected"

    after_rejection = PaperTradingLoop(cfg, config_path="persistence-test.yaml")
    assert after_rejection.list_pending_approvals() == []
    first_loop.execution_engine.execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expired_persisted_pending_approval_is_not_restored(tmp_path):
    cfg = _minimal_config()
    cfg.execution.brokers[0].config["approval_database_path"] = str(
        tmp_path / "expired-approvals.sqlite3"
    )
    loop = PaperTradingLoop(cfg, config_path="expiry-persistence-test.yaml")
    order = Order(
        symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET,
        quantity=1.0, price=100.0,
    )
    composite = CompositeSignal(
        symbol="AAPL", direction=SignalDirection.BUY, confidence=0.8,
        contributing_signals=[], aggregation_mode="weighted_confidence",
        reasoning="expired approval", timestamp=datetime.now(UTC),
    )
    approval_id = "expired-approval"
    item = {
        "order": order,
        "composite": composite,
        "market": "us_equity",
        "correlation_id": "expired-correlation",
        "created_at": (datetime.now(UTC) - timedelta(minutes=31)).isoformat(),
    }
    loop._persist_pending_approval(approval_id, item)

    restored_loop = PaperTradingLoop(cfg, config_path="expiry-persistence-test.yaml")

    assert restored_loop.list_pending_approvals() == []
    assert restored_loop._approval_database_path is not None
    with sqlite3.connect(restored_loop._approval_database_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM pending_approvals WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()[0]
    assert count == 0
