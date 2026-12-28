"""Hermetic integration tests for the paper-trading order lifecycle.

These tests exercise the FastAPI routes, runtime singleton, approval queue,
and real PaperBackend together. Market data and risk decisions are controlled
test doubles; no broker, exchange, LLM, Redis, or network service is contacted.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from nexustrade.core.config import (
    AgentConfig,
    BrokerEntry,
    ExecutionConfig,
    LLMConfig,
    LLMProviderConfig,
    MarketConfig,
    NexusTradeConfig,
)
from nexustrade.core.models import Quote
from nexustrade.runtime import paper_loop as paper_loop_module
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.runtime.state import reset_runtime_state
from nexustrade.web.app import app


class _StubQuoteProvider:
    """Deterministic quote source used instead of a live market-data adapter."""

    name = "integration_stub"
    supported_markets = ["us_equity"]

    async def get_quote(self, symbol: str) -> Quote:
        return Quote(
            symbol=symbol,
            bid=99.95,
            ask=100.05,
            last=100.0,
            volume=1_000_000,
            timestamp=datetime.now(UTC),
            source=self.name,
        )


@pytest.fixture(autouse=True)
def _reset_runtime(monkeypatch: pytest.MonkeyPatch):
    reset_runtime_state()
    monkeypatch.setattr(paper_loop_module, "_LOOP", None)
    yield
    reset_runtime_state()


def _install_paper_loop(monkeypatch: pytest.MonkeyPatch) -> PaperTradingLoop:
    """Install a real paper loop with deterministic data and risk outcomes."""
    config = NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="test-model"),
            deep=LLMProviderConfig(provider="ollama", model="test-model"),
        ),
        agents=AgentConfig(enabled=[], min_confidence=0.3),
        execution=ExecutionConfig(
            mode="python",
            brokers=[
                BrokerEntry(
                    name="paper",
                    enabled=True,
                    markets=["us_equity"],
                    config={"initial_cash": 100_000.0},
                )
            ],
        ),
        markets={"us_equity": MarketConfig(symbols=["AAPL"])},
    )
    loop = PaperTradingLoop(config, config_path="integration-test.yaml")
    loop.data_provider = _StubQuoteProvider()
    loop.risk_engine.assess = AsyncMock(
        return_value=SimpleNamespace(
            approved=True,
            position_size=5.0,
            warnings=[],
        )
    )
    loop._validate_order_before_execution = AsyncMock(return_value=(True, []))
    loop.alerts.dispatch = AsyncMock()
    monkeypatch.setattr(paper_loop_module, "_LOOP", loop)
    return loop


@pytest.fixture
async def api_client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://nexustrade.test",
    ) as client:
        yield client


@pytest.mark.integration
@pytest.mark.asyncio
async def test_manual_order_requires_approval_then_fills_in_paper_account(
    monkeypatch: pytest.MonkeyPatch,
    api_client: httpx.AsyncClient,
) -> None:
    """The HTTP order path queues first and fills only after explicit approval."""
    loop = _install_paper_loop(monkeypatch)

    submitted = await api_client.post(
        "/orders/manual",
        json={"symbol": "aapl", "side": "buy", "quantity": 1, "price": 100.0, "stop_loss": 95.0},
    )
    assert submitted.status_code == 200
    queued = submitted.json()
    assert queued["status"] == "pending"
    assert queued["symbol"] == "AAPL"

    pending = await api_client.get("/orders/pending")
    assert pending.status_code == 200
    assert [item["approval_id"] for item in pending.json()] == [queued["approval_id"]]

    fills_before_approval = await api_client.get("/orders/fills")
    assert fills_before_approval.status_code == 200
    assert fills_before_approval.json() == []
    assert (await loop.broker.get_account())["num_trades"] == 0

    approved = await api_client.post(
        f"/orders/pending/{queued['approval_id']}/approve"
    )
    assert approved.status_code == 200
    result = approved.json()
    assert result["status"] == "filled"
    assert result["symbol"] == "AAPL"
    assert result["filled_qty"] == 1.0
    assert result["order_id"]

    pending_after_approval = await api_client.get("/orders/pending")
    fills_after_approval = await api_client.get("/orders/fills")
    assert pending_after_approval.json() == []
    assert len(fills_after_approval.json()) == 1
    assert fills_after_approval.json()[0]["symbol"] == "AAPL"
    assert (await loop.broker.get_account())["num_trades"] == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rejected_manual_order_never_creates_a_paper_fill(
    monkeypatch: pytest.MonkeyPatch,
    api_client: httpx.AsyncClient,
) -> None:
    """Rejecting a queued order removes it without touching the paper broker."""
    loop = _install_paper_loop(monkeypatch)
    submitted = await api_client.post(
        "/orders/manual",
        json={"symbol": "AAPL", "side": "buy", "quantity": 1, "price": 100.0, "stop_loss": 95.0},
    )
    assert submitted.status_code == 200
    approval_id = submitted.json()["approval_id"]

    rejected = await api_client.post(
        f"/orders/pending/{approval_id}/reject"
    )
    assert rejected.status_code == 200
    assert rejected.json() == {
        "approval_id": approval_id,
        "status": "rejected",
    }

    assert (await api_client.get("/orders/pending")).json() == []
    assert (await api_client.get("/orders/fills")).json() == []
    assert (await loop.broker.get_account())["num_trades"] == 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_kill_switch_blocks_approval_and_preserves_pending_order(
    monkeypatch: pytest.MonkeyPatch,
    api_client: httpx.AsyncClient,
) -> None:
    """A queued ticket cannot be filled after the runtime kill switch engages."""
    loop = _install_paper_loop(monkeypatch)
    submitted = await api_client.post(
        "/orders/manual",
        json={"symbol": "AAPL", "side": "buy", "quantity": 1, "price": 100.0, "stop_loss": 95.0},
    )
    assert submitted.status_code == 200
    approval_id = submitted.json()["approval_id"]

    kill_switch = await api_client.post(
        "/runtime/kill-switch",
        params={"reason": "integration safety check"},
    )
    assert kill_switch.status_code == 200
    assert loop.state.kill_switch_engaged is True

    blocked = await api_client.post(
        f"/orders/pending/{approval_id}/approve"
    )
    assert blocked.status_code == 409
    assert "kill switch" in blocked.json()["detail"].lower()

    assert [item["approval_id"] for item in (await api_client.get("/orders/pending")).json()] == [
        approval_id
    ]
    assert (await api_client.get("/orders/fills")).json() == []
    assert (await loop.broker.get_account())["num_trades"] == 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_manual_order_without_stop_or_plan_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    api_client: httpx.AsyncClient,
) -> None:
    """Manual orders cannot bypass structural stop / trade-plan requirements."""
    loop = _install_paper_loop(monkeypatch)
    rejected = await api_client.post(
        "/orders/manual",
        json={"symbol": "AAPL", "side": "buy", "quantity": 1, "price": 100.0},
    )
    assert rejected.status_code == 400
    assert (await api_client.get("/orders/pending")).json() == []
    assert (await loop.broker.get_account())["num_trades"] == 0
