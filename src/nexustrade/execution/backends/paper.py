"""Paper trading backend with deterministic fills and optional SQLite recovery.

The backend is deliberately independent of live broker integrations. Short
positions are disabled by default and require an explicit market allow-list.
"""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.core.interfaces import BrokerBackendInterface
from nexustrade.core.models import Fill, Order, OrderSide, OrderStatus, Position


class PaperBackend(BrokerBackendInterface):
    """In-memory paper broker with optional SQLite persistence."""

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        slippage_pct: float = 0.001,
        commission_pct: float = 0.0005,
        database_path: str | Path | None = None,
        shortable_markets: list[str] | None = None,
        short_margin_pct: float = 1.5,
        spread_pct: float = 0.0,
        exchange_fee_pct: float = 0.0,
        tax_pct: float = 0.0,
        latency_ms: float = 0.0,
    ) -> None:
        for name, value in (
            ("initial_cash", initial_cash),
            ("slippage_pct", slippage_pct),
            ("commission_pct", commission_pct),
            ("short_margin_pct", short_margin_pct),
            ("spread_pct", spread_pct),
            ("exchange_fee_pct", exchange_fee_pct),
            ("tax_pct", tax_pct),
            ("latency_ms", latency_ms),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        if (
            slippage_pct < 0
            or commission_pct < 0
            or spread_pct < 0
            or exchange_fee_pct < 0
            or tax_pct < 0
            or latency_ms < 0
        ):
            raise ValueError("Cost and latency parameters cannot be negative")
        if short_margin_pct < 1.0:
            raise ValueError("short_margin_pct must be at least 1.0")

        self._initial_cash = float(initial_cash)
        self._cash = float(initial_cash)
        self._slippage_pct = float(slippage_pct)
        self._commission_pct = float(commission_pct)
        self._spread_pct = float(spread_pct)
        self._exchange_fee_pct = float(exchange_fee_pct)
        self._tax_pct = float(tax_pct)
        self._latency_ms = float(latency_ms)
        self._shortable_markets = {m.lower() for m in (shortable_markets or [])}
        self._short_margin_pct = float(short_margin_pct)
        self._database_path = str(Path(database_path).expanduser()) if database_path else None
        self._positions: dict[str, Position] = {}
        self._pending_orders: dict[str, Order] = {}
        self._trade_history: list[Fill] = []
        self._daily_pnl = 0.0
        self._daily_pnl_date = datetime.now(UTC).date().isoformat()

        if self._database_path:
            Path(self._database_path).expanduser().parent.mkdir(
                parents=True, exist_ok=True
            )
            self._load_state()

    @property
    def name(self) -> str:
        return "paper"

    @property
    def is_paper(self) -> bool:
        return True

    @property
    def supported_markets(self) -> list[str]:
        return ["us_equity", "india_equity", "crypto", "forex"]

    async def place_order(self, order: Order) -> Fill:
        """Validate and execute an order using simulated slippage and fees."""
        try:
            quantity = float(order.quantity)
            base_price = float(order.price) if order.price is not None else 0.0
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError("Paper backend requires finite quantity and price") from exc
        if not math.isfinite(quantity) or quantity <= 0:
            raise RuntimeError("Paper backend requires a finite positive order quantity")
        if not math.isfinite(base_price) or base_price <= 0:
            raise RuntimeError(
                "Paper backend requires order.price to be set to a finite positive value"
            )
        if order.side not in (OrderSide.BUY, OrderSide.SELL):
            raise RuntimeError("Paper backend supports only BUY and SELL orders")

        market = str(order.metadata.get("market", "us_equity")).lower()
        old_position = self._positions.get(order.symbol)
        old_qty = old_position.quantity if old_position else 0.0
        if order.side == OrderSide.SELL and quantity > max(old_qty, 0.0):
            short_remainder = quantity - max(old_qty, 0.0)
            if short_remainder > 0 and market not in self._shortable_markets:
                raise RuntimeError(
                    f"Short selling is disabled for market '{market}'; "
                    "sell quantity exceeds the existing long position"
                )

        half_spread_pct = self._spread_pct / 2.0
        spread_adjusted_price = base_price * (
            1.0 + half_spread_pct
            if order.side == OrderSide.BUY
            else 1.0 - half_spread_pct
        )
        fill_price = spread_adjusted_price * (
            1.0 + self._slippage_pct
            if order.side == OrderSide.BUY
            else 1.0 - self._slippage_pct
        )
        if not math.isfinite(fill_price) or fill_price <= 0:
            raise RuntimeError("Calculated fill price is invalid")
        notional = fill_price * quantity
        brokerage_fee = notional * self._commission_pct
        exchange_fee = notional * self._exchange_fee_pct
        tax_fee = notional * self._tax_pct
        commission = brokerage_fee + exchange_fee + tax_fee
        spread_cost = abs(spread_adjusted_price - base_price) * quantity
        slippage_cost = abs(fill_price - spread_adjusted_price) * quantity
        if not math.isfinite(notional) or not math.isfinite(commission):
            raise RuntimeError("Order notional or commission is not finite")

        if order.side == OrderSide.BUY:
            total_cost = notional + commission
            if total_cost > self._cash:
                raise RuntimeError(
                    f"Insufficient cash: need {total_cost:.2f}, have {self._cash:.2f}"
                )

        projected_quantities = {
            symbol: position.quantity for symbol, position in self._positions.items()
        }
        projected_quantities[order.symbol] = old_qty + (
            quantity if order.side == OrderSide.BUY else -quantity
        )
        required_margin = 0.0
        existing_margin = 0.0
        for symbol, position in self._positions.items():
            if position.quantity < 0:
                existing_margin += (
                    abs(position.quantity) * position.current_price * self._short_margin_pct
                )
        for symbol, projected_qty in projected_quantities.items():
            if projected_qty >= 0:
                continue
            mark = fill_price if symbol == order.symbol else self._positions[symbol].current_price
            required_margin += abs(projected_qty) * mark * self._short_margin_pct
        if required_margin > existing_margin and required_margin > self._cash:
            raise RuntimeError(
                f"Insufficient cash for short margin: need "
                f"{required_margin:.2f}, have {self._cash:.2f}"
            )

        if order.side == OrderSide.BUY:
            self._cash -= notional + commission
        else:
            self._cash += notional - commission

        realized_gross = self._update_position(order, fill_price)
        # Daily P&L includes all fees; loss streaks count only realized trade exits.
        realized_net = realized_gross - commission
        closing_qty = min(abs(old_qty), quantity) if (
            old_qty != 0
            and ((old_qty > 0 and order.side == OrderSide.SELL)
                 or (old_qty < 0 and order.side == OrderSide.BUY))
        ) else 0.0
        realized_trade_pnl = (
            realized_gross - commission * (closing_qty / quantity)
            if closing_qty > 0 else 0.0
        )
        self._roll_daily_pnl_date()
        self._daily_pnl += realized_net

        fill = Fill(
            order_id=uuid.uuid4().hex[:12],
            symbol=order.symbol,
            side=order.side,
            filled_qty=quantity,
            avg_price=fill_price,
            timestamp=datetime.now(UTC),
            broker="paper",
            status=OrderStatus.FILLED,
            fees=commission,
            slippage=abs(fill_price - base_price) * quantity,
            latency_ms=self._latency_ms,
            metadata={
                "simulated": True,
                "realized_pnl": realized_trade_pnl,
                "daily_pnl_delta": realized_net,
                "realized_pnl_gross": realized_gross,
                "market": market,
                "brokerage_fee": brokerage_fee,
                "exchange_fee": exchange_fee,
                "tax_fee": tax_fee,
                "spread_cost": spread_cost,
                "slippage_cost": slippage_cost,
            },
        )
        self._trade_history.append(fill)
        self._save_state()
        return fill

    async def cancel_order(self, order_id: str) -> bool:
        return self._pending_orders.pop(order_id, None) is not None

    async def get_positions(self) -> list[Position]:
        return [p for p in self._positions.values() if p.quantity != 0]

    async def get_account(self) -> dict[str, Any]:
        self._roll_daily_pnl_date()
        positions_value = sum(
            p.quantity * p.current_price for p in self._positions.values()
        )
        total_value = self._cash + positions_value
        return {
            "cash": self._cash,
            "positions_value": positions_value,
            "total_value": total_value,
            "total_pnl": total_value - self._initial_cash,
            "daily_pnl": self._daily_pnl,
            "initial_cash": self._initial_cash,
            "num_positions": len(await self.get_positions()),
            "num_trades": len(self._trade_history),
        }

    async def get_order_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return [fill.to_dict() for fill in self._trade_history[-limit:]]

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """Refresh open-position marks and unrealized P&L from validated prices."""
        changed = False
        for symbol, raw_price in prices.items():
            try:
                price = float(raw_price)
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(price) or price <= 0:
                continue
            position = self._positions.get(symbol)
            if position is None or position.quantity == 0:
                continue
            position.current_price = price
            position.unrealized_pnl = (
                price - position.avg_entry_price
            ) * position.quantity
            changed = True
        if changed:
            self._save_state()

    def _update_position(self, order: Order, fill_price: float) -> float:
        """Update a position and return gross realized P&L for this fill."""
        symbol = order.symbol
        delta = order.quantity if order.side == OrderSide.BUY else -order.quantity
        pos = self._positions.get(symbol)
        if pos is None or pos.quantity == 0:
            self._positions[symbol] = Position(
                symbol=symbol,
                quantity=delta,
                avg_entry_price=fill_price,
                current_price=fill_price,
                unrealized_pnl=0.0,
                realized_pnl=0.0,
                broker="paper",
                market=str(order.metadata.get("market", "")),
            )
            return 0.0

        old_qty = pos.quantity
        new_qty = old_qty + delta
        closing_qty = min(abs(old_qty), abs(delta)) if old_qty * delta < 0 else 0.0
        realized = (fill_price - pos.avg_entry_price) * closing_qty
        if old_qty < 0:
            realized = -realized

        if new_qty == 0:
            pos.quantity = 0.0
            pos.avg_entry_price = 0.0
            pos.current_price = fill_price
            pos.unrealized_pnl = 0.0
            pos.realized_pnl += realized
        elif old_qty * new_qty > 0:
            if old_qty * delta > 0:
                pos.avg_entry_price = (
                    pos.avg_entry_price * abs(old_qty) + fill_price * abs(delta)
                ) / abs(new_qty)
            pos.quantity = new_qty
            pos.current_price = fill_price
            pos.unrealized_pnl = (fill_price - pos.avg_entry_price) * new_qty
            pos.realized_pnl += realized
        else:
            pos.quantity = new_qty
            pos.avg_entry_price = fill_price
            pos.current_price = fill_price
            pos.unrealized_pnl = 0.0
            pos.realized_pnl += realized
        return realized

    def _roll_daily_pnl_date(self) -> None:
        today = datetime.now(UTC).date().isoformat()
        if today != self._daily_pnl_date:
            self._daily_pnl = 0.0
            self._daily_pnl_date = today

    def _save_state(self) -> None:
        if not self._database_path:
            return
        state = {
            "initial_cash": self._initial_cash,
            "cash": self._cash,
            "daily_pnl": self._daily_pnl,
            "daily_pnl_date": self._daily_pnl_date,
            "positions": {k: v.to_dict() for k, v in self._positions.items()},
            "fills": [f.to_dict() for f in self._trade_history],
        }
        with sqlite3.connect(self._database_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS paper_state "
                "(id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO paper_state (id, payload) VALUES (1, ?) "
                "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                (json.dumps(state),),
            )

    def _load_state(self) -> None:
        assert self._database_path is not None
        with sqlite3.connect(self._database_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS paper_state "
                "(id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL)"
            )
            row = conn.execute(
                "SELECT payload FROM paper_state WHERE id = 1"
            ).fetchone()
        if row is None:
            self._save_state()
            return
        state = json.loads(row[0])
        self._initial_cash = float(state["initial_cash"])
        self._cash = float(state["cash"])
        self._daily_pnl = float(state.get("daily_pnl", 0.0))
        self._daily_pnl_date = state.get(
            "daily_pnl_date", datetime.now(UTC).date().isoformat()
        )
        self._positions = {
            symbol: Position(**data)
            for symbol, data in state.get("positions", {}).items()
        }
        self._trade_history = []
        for data in state.get("fills", []):
            fill_data = dict(data)
            fill_data["timestamp"] = datetime.fromisoformat(fill_data["timestamp"])
            fill_data["side"] = OrderSide(fill_data["side"])
            fill_data["status"] = OrderStatus(fill_data["status"])
            self._trade_history.append(Fill(**fill_data))
        self._roll_daily_pnl_date()
