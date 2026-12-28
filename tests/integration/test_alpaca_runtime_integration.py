"""Runtime-level integration tests for final Alpaca integration corrections.

Covers:
A. Broker wiring in PaperTradingLoop + ExecutionEngine, missing credentials,
   disabled state, paper-only enforcement, Kite/OpenAlgo preservation,
   single authoritative internal ledger, and non-mutating reconciliation.
B. Market-data routing wiring via config/default.yaml and DataRouter priority,
   fallback, disabled exclusion, duplicate-registration safety, and /health/providers.
C. Quote-volume semantics (top-of-book liquidity never reported as traded volume
   and paper engine volume participation cap ignores unavailable quote volume).
D. Server-side manual-approval trust boundary (rejects injected metadata flags,
   post-approval edits, reused/revoked/expired tokens, strips API payload flags).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from nexustrade.core.config import (
    AgentConfig,
    BrokerEntry,
    DataConfig,
    DataProviderEntry,
    ExecutionConfig,
    LLMConfig,
    LLMProviderConfig,
    MarketConfig,
    NexusTradeConfig,
)
from nexustrade.core.models import Order, OrderSide, OrderType, Quote
from nexustrade.data.adapters.alpaca import AlpacaMarketDataAdapter
from nexustrade.data.router import DataRouter
from nexustrade.data.validation import validate_quote
from nexustrade.execution.approval_auth import (
    ApprovalAuthorizationError,
    ApprovalAuthorizationRegistry,
)
from nexustrade.execution.backends.alpaca import AlpacaBackend
from nexustrade.execution.backends.openalgo import OpenAlgoBackend
from nexustrade.paper_trading import (
    PaperCostModel,
    RealisticPaperTradingEngine,
    reset_shared_paper_engine,
)
from nexustrade.runtime import paper_loop as paper_loop_mod
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.web.app import app

_KEY = "PKRUNTIMEKEY1234567890"
_SEC = "SKRUNTIMESECRET0987654321"


def _make_cfg(
    *,
    alpaca_broker_enabled: bool = False,
    alpaca_broker_cfg: dict[str, Any] | None = None,
    alpaca_data_enabled: bool = False,
    alpaca_data_cfg: dict[str, Any] | None = None,
    us_routing: list[str] | None = None,
) -> NexusTradeConfig:
    providers: list[DataProviderEntry] = [DataProviderEntry(name="yahoo", enabled=True)]
    if alpaca_data_enabled:
        providers.append(
            DataProviderEntry(
                name="alpaca", enabled=True, config=dict(alpaca_data_cfg or {})
            )
        )
    brokers = [
        BrokerEntry(name="paper", enabled=True, markets=["us_equity"]),
        BrokerEntry(
            name="alpaca",
            enabled=alpaca_broker_enabled,
            markets=["us_equity"],
            config=dict(alpaca_broker_cfg or {}),
        ),
    ]
    return NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="test"),
            deep=LLMProviderConfig(provider="ollama", model="test"),
        ),
        agents=AgentConfig(enabled=[]),
        execution=ExecutionConfig(mode="python", brokers=brokers),
        markets={"us_equity": MarketConfig(symbols=["AAPL"])},
        data=DataConfig(
            providers=providers,
            routing={"us_equity": us_routing or ["alpaca", "yahoo"]},
        ),
    )


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(paper_loop_mod, "_LOOP", None)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    reset_shared_paper_engine()
    yield
    reset_shared_paper_engine()


# ----------------------------------------------------------------------
# A. Runtime Broker Selection & Health
# ----------------------------------------------------------------------


@pytest.mark.integration
def test_runtime_registers_alpaca_broker_without_replacing_authoritative_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(
        alpaca_broker_enabled=True,
        alpaca_broker_cfg={"api_key": _KEY, "secret_key": _SEC, "paper": True},
    )
    loop = PaperTradingLoop(cfg, config_path="alpaca-broker-test.yaml")
    assert loop.alpaca_broker is not None
    assert "alpaca" in loop.execution_engine.brokers
    assert loop.execution_engine.brokers["alpaca"] is loop.alpaca_broker
    assert loop.alpaca_broker.is_paper is True
    assert loop.alpaca_broker.approval_registry is loop.approval_registry
    # When Alpaca is explicitly enabled & configured for us_equity, us_equity routes to alpaca
    # while RealisticPaperTradingEngine remains the single authoritative internal ledger!
    assert loop.execution_engine.get_broker("us_equity").name == "alpaca"
    assert loop.paper_engine is not None

    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)
    client = TestClient(app)
    r = client.get("/health/brokers")
    assert r.status_code == 200
    body = r.json()
    assert body["authoritative_ledger"] == "realistic_paper_engine"
    assert body["brokers"]["alpaca"]["paper"] is True
    assert body["brokers"]["alpaca"]["authoritative"] is False
    assert body["brokers"]["alpaca"]["registered"] is True
    assert _SEC not in r.text and _KEY not in r.text


@pytest.mark.integration
def test_disabled_or_unconfigured_alpaca_broker_and_paper_only_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disabled -> not instantiated, not registered
    loop_off = PaperTradingLoop(_make_cfg(alpaca_broker_enabled=False))
    assert loop_off.alpaca_broker is None
    assert "alpaca" not in loop_off.execution_engine.brokers

    # Enabled without credentials -> fails visibly (unconfigured), not registered
    loop_nocred = PaperTradingLoop(_make_cfg(alpaca_broker_enabled=True))
    assert loop_nocred.alpaca_broker is None
    assert "alpaca" not in loop_nocred.execution_engine.brokers
    assert loop_nocred._broker_status["alpaca"]["status"] == "unconfigured"
    assert loop_nocred._broker_status["alpaca"]["registered"] is False

    # paper=False rejected loudly!
    with pytest.raises(ValueError, match="paper=True|prohibited"):
        PaperTradingLoop(
            _make_cfg(
                alpaca_broker_enabled=True,
                alpaca_broker_cfg={"api_key": _KEY, "secret_key": _SEC, "paper": False},
            )
        )

    # OpenAlgo/Kite remains independently instantiable & unaffected
    kite = OpenAlgoBackend(host="http://localhost:5000", api_key="test")
    assert kite.name == "openalgo"
    assert "india_equity" in kite.supported_markets


# ----------------------------------------------------------------------
# B. Market-Data Routing Integration & default.yaml
# ----------------------------------------------------------------------


@pytest.mark.integration
def test_default_yaml_includes_alpaca_in_us_routing_and_preserves_other_markets() -> None:
    raw = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    routing = raw["data"]["routing"]
    assert "alpaca" in routing["us_equity"]
    assert "openbb" in routing["us_equity"]
    assert "yahoo" in routing["us_equity"]
    assert routing["india_equity"] == ["broker_data", "openbb"]
    assert routing["crypto"] == ["ccxt", "openbb"]
    assert "deriv" in routing["forex"]
    providers_by_name = {p["name"]: p for p in raw["data"]["providers"]}
    assert providers_by_name["alpaca"]["enabled"] is False
    assert providers_by_name["alpaca"]["config"]["feed"] == "iex"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_runtime_data_provider_routing_and_fallback_and_dedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Enabled Alpaca data provider is instantiated & registered by PaperTradingLoop
    loop = PaperTradingLoop(
        _make_cfg(
            alpaca_data_enabled=True,
            alpaca_data_cfg={"api_key": _KEY, "secret_key": _SEC, "feed": "iex"},
            us_routing=["alpaca", "yahoo", "alpaca"],
        )
    )
    assert isinstance(loop.data_provider, DataRouter)
    assert "alpaca" in loop.data_provider.providers
    # Deduplicated routing list
    assert loop.data_provider._routing["us_equity"] == ["alpaca", "yahoo"]

    # Disabled Alpaca data provider is NOT instantiated
    loop_off = PaperTradingLoop(_make_cfg(alpaca_data_enabled=False))
    assert "alpaca" not in loop_off.data_provider.providers

    # Entitlement 403 -> visible in capabilities & /health/providers, falls back cleanly
    class _StubYahoo:
        name = "yahoo"
        supported_markets = ["us_equity"]
        supports_quotes = True

        async def get_quote(self, symbol: str) -> Quote:
            return Quote(
                symbol=symbol, bid=100.0, ask=100.2, last=100.1,
                volume=1000.0, timestamp=datetime.now(UTC), source="yahoo",
            )

        async def health_check(self) -> bool:
            return True

    alpaca_sip = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC, "feed": "sip", "max_retries": 0},
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(403, text="SIP not entitled"))
        ),
    )
    loop.data_provider.register_provider(alpaca_sip)
    loop.data_provider.register_provider(_StubYahoo())  # type: ignore[arg-type]

    q = await loop.data_provider.get_quote("AAPL")
    assert q.source == "yahoo"
    monkeypatch.setattr(paper_loop_mod, "_LOOP", loop)
    health_resp = TestClient(app).get("/health/providers")
    assert health_resp.status_code == 200
    prov_alpaca = health_resp.json()["providers"]["alpaca"]
    assert prov_alpaca["feed"] == "sip"
    assert prov_alpaca["feed_entitled"] is False


# ----------------------------------------------------------------------
# C. Quote-Volume Semantics Integration
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_alpaca_quote_liquidity_never_misused_as_traded_volume() -> None:
    adapter = AlpacaMarketDataAdapter(
        {"api_key": _KEY, "secret_key": _SEC},
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "quote": {
                            "bp": 150.0,
                            "ap": 150.1,
                            "bs": 4.0,
                            "as": 6.0,
                            "t": datetime.now(UTC).isoformat(),
                        }
                    },
                )
            )
        ),
    )
    q = await adapter.get_quote("AAPL")
    assert q.volume == 0.0  # NOT 10.0!
    assert q.metadata["volume_available"] is False
    assert q.metadata["bid_size"] == 4.0
    assert q.metadata["ask_size"] == 6.0
    validate_quote(q, symbol="AAPL", max_age_seconds=60.0)

    # Paper engine volume participation cap ignores unavailable quote volume (0.0)
    # instead of falsely capping order size to (bid_size + ask_size) * pct.
    eng = RealisticPaperTradingEngine(
        initial_cash=100_000.0,
        cost_model=PaperCostModel(max_volume_participation_pct=0.10),
    )
    order = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=10.0, reference_price=150.0, stop_loss=140.0
    )
    fill_qty = eng._determine_fill_qty(order, q)
    assert fill_qty == 10.0


# ----------------------------------------------------------------------
# D. Manual-Approval Trust Boundary Security Tests
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_approval_registry_binds_fingerprint_blocks_reuse_revoke_expiry_and_api_injection() -> None:
    reg = ApprovalAuthorizationRegistry(default_ttl_seconds=60.0)
    base_order = Order(
        symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.LIMIT,
        quantity=5.0, price=150.0, metadata={"client_order_id": "cid-sec-1"},
    )

    # 1. Valid approval succeeds once
    tok = reg.issue_approval(base_order, approval_id="ap-ok", approved_by="alice")
    auth = reg.verify_and_consume(tok, base_order)
    assert auth.approved_by == "alice"

    # 2. Reuse blocked
    with pytest.raises(ApprovalAuthorizationError, match="already been consumed"):
        reg.verify_and_consume(tok, base_order)

    # 3. Post-approval modification blocked
    tok_mod = reg.issue_approval(base_order, approval_id="ap-mod", approved_by="alice")
    tampered = Order(
        symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.LIMIT,
        quantity=50.0, price=150.0, metadata={"client_order_id": "cid-sec-1"},
    )
    with pytest.raises(ApprovalAuthorizationError, match="post-approval modification"):
        reg.verify_and_consume(tok_mod, tampered)

    # 4. Revoked approval blocked
    tok_rev = reg.issue_approval(base_order, approval_id="ap-rev", approved_by="alice")
    assert reg.revoke(approval_id="ap-rev", reason="User changed mind") is True
    with pytest.raises(ApprovalAuthorizationError, match="revoked"):
        reg.verify_and_consume(tok_rev, base_order)

    # 5. Expired approval blocked
    now = datetime.now(UTC)
    tok_exp = reg.issue_approval(
        base_order, approval_id="ap-exp", approved_by="alice", ttl_seconds=1.0, now=now
    )
    with pytest.raises(ApprovalAuthorizationError, match="expired"):
        reg.verify_and_consume(tok_exp, base_order, now=now + timedelta(seconds=10))

    # 6. API strips injected caller metadata flags on POST /paper-trading/orders
    client = TestClient(app)
    r = client.post(
        "/paper-trading/orders",
        json={
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 5,
            "reference_price": 150.0,
            "stop_loss": 140.0,
            "metadata": {
                "manual_approval_confirmed": True,
                "approved_by_user": True,
                "_approval_token": "injected",
                "note": "legit",
            },
        },
    )
    assert r.status_code == 200
    saved_meta = r.json()["metadata"]
    assert "manual_approval_confirmed" not in saved_meta
    assert "approved_by_user" not in saved_meta
    assert "_approval_token" not in saved_meta
    assert saved_meta["note"] == "legit"
