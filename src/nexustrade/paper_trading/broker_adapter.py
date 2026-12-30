"""BrokerBackendInterface adapter delegating to RealisticPaperTradingEngine.

Ensures legacy PaperTradingLoop interfaces read and write the exact same
authoritative SQLite-backed paper account, positions, orders, and executions
used by ``/paper-trading/*`` without duplicating accounting state.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, Literal

from nexustrade.core.interfaces import BrokerBackendInterface
from nexustrade.core.models import (
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    Position,
    Quote,
)
from nexustrade.paper_trading.engine import RealisticPaperTradingEngine
from nexustrade.paper_trading.models import PaperExecutionRecord, PaperOrderStatus


def _exec_to_fill(ex: PaperExecutionRecord) -> Fill:
    side = OrderSide.BUY if ex.side == "buy" else OrderSide.SELL
    status = OrderStatus.PARTIAL if ex.is_partial else OrderStatus.FILLED
    return Fill(
        order_id=ex.order_id,
        symbol=ex.symbol,
        side=side,
        filled_qty=ex.filled_qty,
        avg_price=ex.fill_price,
        timestamp=ex.executed_at,
        broker="paper",
        status=status,
        fees=ex.brokerage_fee + ex.exchange_fee + ex.tax_fee,
        slippage=ex.slippage_cost,
        latency_ms=ex.latency_ms,
        metadata={
            "execution_id": ex.execution_id,
            "simulated": True,
            "market": ex.market,
            "brokerage_fee": ex.brokerage_fee,
            "exchange_fee": ex.exchange_fee,
            "tax_fee": ex.tax_fee,
            "spread_cost": ex.spread_cost,
            "slippage_cost": ex.slippage_cost,
            "provider_source": ex.provider_source,
            "quote_timestamp": ex.quote_timestamp,
            "realized_pnl": ex.realized_pnl_net,
            "realized_pnl_gross": ex.realized_pnl_gross,
            "daily_pnl_delta": ex.realized_pnl_net,
        },
    )


class RealisticPaperBrokerAdapter(BrokerBackendInterface):
    """Thin BrokerBackendInterface wrapper over the authoritative paper engine."""

    def __init__(self, engine: RealisticPaperTradingEngine) -> None:
        self._engine = engine

    @property
    def engine(self) -> RealisticPaperTradingEngine:
        return self._engine

    @property
    def _shortable_markets(self) -> set[str]:
        return set(self._engine._shortable_markets)

    @property
    def name(self) -> str:
        return "paper"

    @property
    def is_paper(self) -> bool:
        return True

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity", "india_equity", "india_fno", "crypto", "forex", "precious_metals"]

    async def place_order(self, order: Order) -> Fill:
        """Stage and execute one explicitly approved paper order via the authoritative engine."""
        if not order.price or not math.isfinite(float(order.price)) or float(order.price) <= 0:
            raise RuntimeError("Order requires a finite positive reference price.")

        market = str(order.metadata.get("market", "us_equity")).lower()
        side: Literal["buy", "sell"] = "buy" if order.side == OrderSide.BUY else "sell"
        plan_id = order.metadata.get("plan_id")
        is_fno = order.metadata.get("is_fno")
        lot_size = order.metadata.get("lot_size")
        client_order_id = order.metadata.get("client_order_id")

        raw_otype = order.order_type.value
        paper_otype: Literal["market", "limit", "stop", "stop_limit"]
        if raw_otype == "limit":
            paper_otype = "limit"
        elif raw_otype == "stop":
            paper_otype = "stop"
        elif raw_otype == "stop_limit":
            paper_otype = "stop_limit"
        else:
            paper_otype = "market"

        staged = self._engine.submit_order_for_approval(
            symbol=order.symbol,
            side=side,
            quantity=float(order.quantity),
            order_type=paper_otype,
            market=market,
            reference_price=float(order.price),
            stop_loss=float(order.stop_loss) if order.stop_loss is not None else None,
            take_profit=float(order.take_profit) if order.take_profit is not None else None,
            plan_id=str(plan_id) if plan_id else None,
            is_fno=bool(is_fno) if is_fno is not None else None,
            lot_size=float(lot_size) if lot_size is not None else None,
            client_order_id=str(client_order_id) if client_order_id else None,
            metadata=dict(order.metadata or {}),
        )
        if staged.status == PaperOrderStatus.REJECTED:
            raise RuntimeError(staged.rejection_reason or "Paper order rejected by risk controls.")

        # Prefer fetching directly from the trusted data_provider; only reuse a quote
        # whose real provider timestamp and source were already verified by the caller.
        raw_q_ts = order.metadata.get("quote_timestamp")
        raw_q_src = order.metadata.get("quote_source")
        if raw_q_ts and raw_q_src:
            q_ts = datetime.fromisoformat(str(raw_q_ts).replace("Z", "+00:00"))
            q_ts = q_ts.replace(tzinfo=UTC) if q_ts.tzinfo is None else q_ts.astimezone(UTC)
            verified_quote = Quote(
                symbol=order.symbol.strip().upper(),
                bid=float(order.metadata.get("quote_bid") or 0.0),
                ask=float(order.metadata.get("quote_ask") or 0.0),
                last=float(order.price),
                volume=float(order.metadata.get("quote_volume") or 0.0),
                timestamp=q_ts,
                source=str(raw_q_src),
            )
            _, execution = await self._engine.approve_and_execute_async(
                staged.order_id, quote=verified_quote
            )
        else:
            _, execution = await self._engine.approve_and_execute_async(
                staged.order_id, quote=None
            )
        if execution is None:
            raise RuntimeError(
                f"Order {staged.order_id} did not execute (status={staged.status.value})."
            )
        return _exec_to_fill(execution)

    async def cancel_order(self, order_id: str) -> bool:
        try:
            self._engine.cancel_order(order_id, reason="Cancelled via broker adapter")
            return True
        except ValueError:
            return False

    async def get_positions(self) -> list[Position]:
        return [
            Position(
                symbol=p.symbol,
                quantity=p.quantity,
                avg_entry_price=p.avg_entry_price,
                current_price=p.current_price,
                unrealized_pnl=p.unrealized_pnl,
                realized_pnl=p.realized_pnl,
                broker="paper",
                market=p.market,
            )
            for p in self._engine.list_positions(include_closed=False)
        ]

    async def get_account(self) -> dict[str, Any]:
        state = self._engine.get_portfolio_state()
        perf = self._engine.get_performance_summary()
        positions_value = sum(p.quantity * p.current_price for p in state.positions)
        return {
            "cash": state.cash,
            "positions_value": positions_value,
            "total_value": state.total_value,
            "total_pnl": state.total_pnl,
            "daily_pnl": state.daily_pnl,
            "realized_pnl": perf.realized_pnl,
            "unrealized_pnl": perf.unrealized_pnl,
            "initial_cash": perf.initial_cash,
            "num_positions": len(state.positions),
            "num_trades": perf.fills_total,
            "paper_only": True,
        }

    async def get_order_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return [_exec_to_fill(ex).to_dict() for ex in self._engine.list_executions(limit=limit)]

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """Refresh position marks from validated positive prices."""
        now = datetime.now(UTC)
        for symbol, raw_price in prices.items():
            try:
                px = float(raw_price)
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(px) or px <= 0:
                continue
            sym_u = symbol.strip().upper()
            pos = self._engine._positions.get(sym_u)
            if pos is None or pos.status != "open" or pos.quantity == 0:
                continue
            pos.current_price = px
            pos.market_value = pos.quantity * px
            pos.unrealized_pnl = (px - pos.avg_entry_price) * pos.quantity
            pos.updated_at = now
            if self._engine.store is not None:
                self._engine.store.save_position(pos)
