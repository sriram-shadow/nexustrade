"""Safety regression tests for Alpaca external-fill reconciliation corrections."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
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
from nexustrade.paper_trading import PaperOrderStatus, PaperTradingStore, RealisticPaperTradingEngine, reset_shared_paper_engine
from nexustrade.paper_trading.engine import ExternalFillDiscrepancyError
from nexustrade.runtime import paper_loop as paper_loop_mod
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.runtime.state import reset_runtime_state

_KEY = "PKSAFETYKEY1234567890"
_SEC = "SKSAFETYSECRET0987654321"


def _build_loop(db_path: Path, handler: Any) -> PaperTradingLoop:
    cfg = NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="test"),
            deep=LLMProviderConfig(provider="ollama", model="test"),
        ),
        agents=AgentConfig(enabled=[]),
        execution=ExecutionConfig(
            mode="python",
            brokers=[
                BrokerEntry(
                    name="paper",
                    enabled=True,
                    markets=["us_equity"],
                    config={"database_path": str(db_path), "initial_cash": 100_000.0},
                ),
                BrokerEntry(
                    name="alpaca",
                    enabled=True,
                    markets=["us_equity"],
                    config={"api_key": _KEY, "secret_key": _SEC, "paper": True},
                ),
            ],
        ),
        markets={"us_equity": MarketConfig(symbols=["AAPL"])},
    )
    loop = PaperTradingLoop(cfg, config_path="safety-test.yaml")
    assert loop.alpaca_broker is not None
    loop.alpaca_broker._external_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )
    return loop


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    reset_runtime_state()
    reset_shared_paper_engine()
    monkeypatch.setattr(paper_loop_mod, "_LOOP", None)
    yield
    reset_runtime_state()
    reset_shared_paper_engine()


# ----------------------------------------------------------------------
# 1. Overfill Protection
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_overfill_blocked_preserves_approved_qty_and_deduplicates_audit(
    tmp_path: Path,
) -> None:
    broker_resp: dict[str, Any] = {
        "id": "alp_of_1",
        "symbol": "AAPL",
        "qty": "10",
        "filled_qty": "11",
        "filled_avg_price": "100.00",
        "side": "buy",
        "status": "filled",
    }
    loop = _build_loop(tmp_path / "of.sqlite3", lambda req: httpx.Response(200, json=dict(broker_resp)))
    assert loop.paper_engine is not None
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_of_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
        reference_price=100.0,
        stop_loss=95.0,
    )

    # First overfill poll (11 vs 10) -> deferred, NOT applied, approved qty immutable!
    s1 = await loop.reconcile_pending_external_orders(now_mono=10.0)
    assert s1["deferred_discrepancies"] == 1
    assert s1["reconciled_fills"] == 0
    ord1 = loop.paper_engine.get_order("ext_alp_of_1")
    assert ord1 is not None
    assert ord1.requested_qty == pytest.approx(10.0)
    assert ord1.filled_qty == 0.0
    assert ord1.metadata["pending_external_reconciliation"] is True
    assert ord1.metadata["discrepancy_code"] == "overfill"
    assert loop.paper_engine.list_executions() == []
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(100_000.0)

    # Repeated identical overfill response -> NO duplicate discrepancy audit event!
    s2 = await loop.reconcile_pending_external_orders(now_mono=100.0)
    assert s2["deferred_discrepancies"] == 1
    disc_events = [e for e in loop.paper_engine._audit if e.event_type == "external_reconciliation_discrepancy"]
    assert len(disc_events) == 1

    # Direct engine call also rejects overfill explicitly!
    with pytest.raises(ExternalFillDiscrepancyError) as exc_info:
        loop.paper_engine.record_external_paper_fill(
            broker="alpaca",
            external_order_id="alp_of_1",
            symbol="AAPL",
            market="us_equity",
            side="buy",
            requested_qty=10.0,
            cumulative_filled_qty=11.0,
            cumulative_avg_price=100.0,
        )
    assert exc_info.value.code == "overfill"

    # Overfill after a legitimate partial fill (4) preserves 4 and refuses 11!
    broker_resp.update({"status": "partially_filled", "filled_qty": "4", "filled_avg_price": "100.00"})
    s_ok = await loop.reconcile_pending_external_orders(now_mono=500.0)
    assert s_ok["reconciled_fills"] == 1
    broker_resp.update({"status": "filled", "filled_qty": "11", "filled_avg_price": "101.00"})
    s_of2 = await loop.reconcile_pending_external_orders(now_mono=600.0)
    assert s_of2["deferred_discrepancies"] == 1
    ord2 = loop.paper_engine.get_order("ext_alp_of_1")
    assert ord2 is not None
    assert ord2.requested_qty == pytest.approx(10.0)
    assert ord2.filled_qty == pytest.approx(4.0)
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(99_600.0)


# ----------------------------------------------------------------------
# 2. Terminal Orders With Missing Fill Price & Partial-Fill Terminal Safety
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("term_status,expected_status", [
    ("canceled", PaperOrderStatus.CANCELLED),
    ("rejected", PaperOrderStatus.REJECTED),
    ("expired", PaperOrderStatus.EXPIRED),
])
async def test_terminal_order_with_missing_price_defers_then_reconciles_completely(
    tmp_path: Path, term_status: str, expected_status: PaperOrderStatus
) -> None:
    broker_resp: dict[str, Any] = {
        "id": f"alp_term_{term_status}",
        "symbol": "AAPL",
        "qty": "10",
        "filled_qty": "5",
        "filled_avg_price": None,
        "side": "buy",
        "status": term_status,
    }
    loop = _build_loop(tmp_path / f"term_{term_status}.sqlite3", lambda req: httpx.Response(200, json=dict(broker_resp)))
    assert loop.paper_engine is not None
    ext_id = f"alp_term_{term_status}"
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id=ext_id,
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
        reference_price=100.0,
        stop_loss=95.0,
    )
    # Previously reconciled 3 shares @ 100.00
    loop.paper_engine.record_external_paper_fill(
        broker="alpaca",
        external_order_id=ext_id,
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
        cumulative_filled_qty=3.0,
        cumulative_avg_price=100.0,
    )

    # Broker now reports terminal status with 5 cumulative shares but NO average price -> MUST DEFER!
    s_def = await loop.reconcile_pending_external_orders(now_mono=10.0)
    assert s_def["deferred_discrepancies"] == 1
    assert s_def["terminal_updates"] == 0
    ord_mid = loop.paper_engine.get_order(f"ext_{ext_id}")
    assert ord_mid is not None
    assert ord_mid.status == PaperOrderStatus.PARTIALLY_FILLED
    assert ord_mid.metadata["pending_external_reconciliation"] is True
    assert ord_mid.metadata["pending_external_status"] == term_status
    assert ord_mid.filled_qty == pytest.approx(3.0)

    # Direct terminal finalization must also refuse while 2 shares remain unreconciled!
    with pytest.raises(ExternalFillDiscrepancyError) as exc_info:
        loop.paper_engine.update_external_order_terminal_status(
            broker="alpaca",
            external_order_id=ext_id,
            terminal_status=expected_status.value,  # type: ignore[arg-type]
            broker_reported_filled_qty=5.0,
        )
    assert exc_info.value.code == "unreconciled_terminal_fill"

    # Price becomes available on retry -> reconciles 2 incremental shares THEN finalizes terminal status!
    broker_resp["filled_avg_price"] = "102.00"  # (5*102 - 3*100) / 2 = 105.00
    s_fin = await loop.reconcile_pending_external_orders(now_mono=100.0)
    assert s_fin["reconciled_fills"] == 1
    assert s_fin["terminal_updates"] == 1
    ord_fin = loop.paper_engine.get_order(f"ext_{ext_id}")
    assert ord_fin is not None
    assert ord_fin.status == expected_status
    assert ord_fin.filled_qty == pytest.approx(5.0)
    assert ord_fin.remaining_qty == 0.0
    assert ord_fin.metadata["pending_external_reconciliation"] is False
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(100_000.0 - 5 * 102.0)

    # Repeated terminal poll after finalization is a no-op (zero duplicate fills)
    s_rep = await loop.reconcile_pending_external_orders(now_mono=200.0)
    assert s_rep["checked"] == 0
    assert len(loop.paper_engine.list_executions()) == 2


# ----------------------------------------------------------------------
# 3. Reconciliation Continues While Paused or Kill-Switch Engaged
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("flag_name", ["is_paused", "kill_switch_engaged"])
async def test_reconciliation_runs_while_paused_or_kill_switch_engaged(
    tmp_path: Path, flag_name: str
) -> None:
    broker_resp = {
        "id": f"alp_pause_{flag_name}",
        "symbol": "AAPL",
        "qty": "5",
        "filled_qty": "5",
        "filled_avg_price": "100.00",
        "side": "buy",
        "status": "filled",
    }
    loop = _build_loop(tmp_path / f"{flag_name}.sqlite3", lambda req: httpx.Response(200, json=dict(broker_resp)))
    loop.tick_once = AsyncMock()
    assert loop.paper_engine is not None
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id=f"alp_pause_{flag_name}",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=5.0,
    )
    setattr(loop.state, flag_name, True)

    await loop.start()
    try:
        for _ in range(20):
            if loop.paper_engine.list_executions():
                break
            await asyncio.sleep(0.05)
    finally:
        await loop.stop()

    assert len(loop.paper_engine.list_executions()) == 1
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(99_500.0)
    loop.tick_once.assert_not_awaited()  # NO new strategy trading while paused/kill-switched!
    assert loop.is_running is False


# ----------------------------------------------------------------------
# 4. Cumulative Price, Regression & Non-Finite Data Validation
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cumulative_price_regression_and_invalid_notional_rejected(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "price_val.sqlite3"
    broker_resp: dict[str, Any] = {
        "id": "alp_px_1",
        "symbol": "AAPL",
        "qty": "10",
        "filled_qty": "4",
        "filled_avg_price": "100.00",
        "side": "buy",
        "status": "partially_filled",
    }
    loop = _build_loop(db_path, lambda req: httpx.Response(200, json=dict(broker_resp)))
    assert loop.paper_engine is not None
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_px_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
    )
    assert (await loop.reconcile_pending_external_orders(now_mono=10.0))["reconciled_fills"] == 1
    cash_after_4 = loop.paper_engine.get_portfolio_state().cash

    # 1. Cumulative quantity regression (4 -> 2)
    broker_resp.update({"filled_qty": "2", "filled_avg_price": "100.00"})
    assert (await loop.reconcile_pending_external_orders(now_mono=50.0))["deferred_discrepancies"] == 1
    assert loop.paper_engine.get_order("ext_alp_px_1").filled_qty == pytest.approx(4.0)  # type: ignore[union-attr]

    # 2. Invalid non-finite / non-positive prices
    for bad_px in ["0", "-5.0", "NaN", "inf", "not-a-number"]:
        broker_resp.update({"filled_qty": "6", "filled_avg_price": bad_px})
        with pytest.raises(ExternalFillDiscrepancyError):
            loop.paper_engine.record_external_paper_fill(
                broker="alpaca",
                external_order_id="alp_px_1",
                symbol="AAPL",
                market="us_equity",
                side="buy",
                requested_qty=10.0,
                cumulative_filled_qty=6.0,
                cumulative_avg_price=float(bad_px) if bad_px != "not-a-number" else None,
            )

    # 3. Impossible negative incremental notional (4@100 -> 6@50 => 300 - 400 = -100)
    broker_resp.update({"filled_qty": "6", "filled_avg_price": "50.00"})
    s_bad_not = await loop.reconcile_pending_external_orders(now_mono=200.0)
    assert s_bad_not["deferred_discrepancies"] == 1
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(cash_after_4)
    assert len(loop.paper_engine.list_executions()) == 1

    # 4. Valid weighted-average continuation (4@100 -> 6@101 => incremental 2@103)
    broker_resp.update({"filled_qty": "6", "filled_avg_price": "101.00"})
    s_ok = await loop.reconcile_pending_external_orders(now_mono=400.0)
    assert s_ok["reconciled_fills"] == 1
    execs = loop.paper_engine.list_executions()
    assert [e.filled_qty for e in execs] == [4.0, 2.0]
    assert execs[1].fill_price == pytest.approx(103.0)
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(100_000.0 - 6 * 101.0)


# ----------------------------------------------------------------------
# 5. Stale Discrepancy-Metadata Cleanup & Historical Audit Preservation
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_discrepancy_metadata_cleared_on_resolution_and_history_preserved(
    tmp_path: Path,
) -> None:
    broker_resp: dict[str, Any] = {
        "id": "alp_clean_1",
        "symbol": "AAPL",
        "qty": "10",
        "filled_qty": "5",
        "filled_avg_price": None,  # triggers missing_fill_price discrepancy
        "side": "buy",
        "status": "canceled",
    }
    loop = _build_loop(
        tmp_path / "clean.sqlite3",
        lambda req: httpx.Response(200, json=dict(broker_resp)),
    )
    assert loop.paper_engine is not None
    loop.paper_engine.record_pending_external_order(
        broker="alpaca",
        external_order_id="alp_clean_1",
        symbol="AAPL",
        market="us_equity",
        side="buy",
        requested_qty=10.0,
    )

    # 1. Discrepancy recorded and retained while deferred
    s1 = await loop.reconcile_pending_external_orders(now_mono=10.0)
    assert s1["deferred_discrepancies"] == 1
    mid = loop.paper_engine.get_order("ext_alp_clean_1")
    assert mid is not None
    assert mid.metadata["discrepancy_code"] == "missing_fill_price"
    assert mid.metadata["pending_external_status"] == "canceled"
    assert mid.metadata["pending_external_reconciliation"] is True
    assert "reconciliation_discrepancy" in mid.metadata
    assert len(
        [e for e in loop.paper_engine._audit if e.event_type == "external_reconciliation_discrepancy"]
    ) == 1

    # 2. Discrepancy resolved with valid price -> active metadata cleared, historical audit preserved!
    broker_resp["filled_avg_price"] = "101.00"
    s2 = await loop.reconcile_pending_external_orders(now_mono=100.0)
    assert s2["reconciled_fills"] == 1
    assert s2["terminal_updates"] == 1
    done = loop.paper_engine.get_order("ext_alp_clean_1")
    assert done is not None
    assert done.status == PaperOrderStatus.CANCELLED
    assert done.filled_qty == pytest.approx(5.0)
    assert done.metadata["pending_external_reconciliation"] is False
    for stale_key in (
        "reconciliation_discrepancy",
        "discrepancy_code",
        "pending_external_status",
        "last_discrepancy_signature",
        "reported_cumulative_qty",
        "reported_avg_price",
    ):
        assert stale_key not in done.metadata
    # Historical audit record MUST remain intact!
    assert len(
        [e for e in loop.paper_engine._audit if e.event_type == "external_reconciliation_discrepancy"]
    ) == 1

    # 3. Guarded cleanup never erases a newer discrepancy with a different signature
    from nexustrade.paper_trading.engine import _clear_active_discrepancy_metadata

    meta_guard = {
        "discrepancy_code": "overfill",
        "reconciliation_discrepancy": "newer overfill",
        "last_discrepancy_signature": "sig-new",
        "pending_external_status": "filled",
    }
    assert _clear_active_discrepancy_metadata(meta_guard, expected_signature="sig-old") is False
    assert meta_guard["discrepancy_code"] == "overfill"
    assert meta_guard["reconciliation_discrepancy"] == "newer overfill"
    assert meta_guard["pending_external_status"] == "filled"
    assert _clear_active_discrepancy_metadata(meta_guard, expected_signature="sig-new") is True
    assert "discrepancy_code" not in meta_guard

