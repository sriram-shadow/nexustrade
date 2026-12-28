"""Portfolio endpoints — read account, positions, and trade history
from :class:`RuntimeState`.

Falls back to a sensible empty snapshot when no orchestrator has been
started yet (so the dashboard can render before the first tick).
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends

from nexustrade.paper_trading import PaperOrderStatus
from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.api.paper_trading import _paper_engine
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])
logger = logging.getLogger(__name__)


def _authoritative_account_snapshot() -> dict[str, Any]:
    """Read account, positions, and open orders from the single authoritative paper engine."""
    engine = _paper_engine()
    state = engine.get_portfolio_state()
    perf = engine.get_performance_summary()
    positions = engine.list_positions(include_closed=False)
    open_orders = [
        o
        for o in engine.list_orders(limit=200)
        if o.status in (PaperOrderStatus.OPEN, PaperOrderStatus.PARTIALLY_FILLED)
    ]
    positions_value = sum(p.quantity * p.current_price for p in positions)
    return {
        "cash": state.cash,
        "positions_value": positions_value,
        "total_value": state.total_value,
        "total_pnl": state.total_pnl,
        "daily_pnl": state.daily_pnl,
        "realized_pnl": perf.realized_pnl,
        "unrealized_pnl": perf.unrealized_pnl,
        "initial_cash": perf.initial_cash,
        "num_positions": len(positions),
        "num_trades": perf.fills_total,
        "circuit_breaker_active": state.circuit_breaker_active,
        "paper_only": True,
        "source": "realistic_paper_engine",
        "positions": [
            {
                "symbol": p.symbol,
                "quantity": p.quantity,
                "avg_entry_price": p.avg_entry_price,
                "current_price": p.current_price,
                "unrealized_pnl": p.unrealized_pnl,
                "realized_pnl": p.realized_pnl,
                "broker": "paper",
                "market": p.market,
            }
            for p in positions
        ],
        "open_orders": [o.model_dump(mode="json") for o in open_orders],
    }


@router.get("")
async def get_portfolio() -> dict[str, Any]:
    """Return the current authoritative paper portfolio state."""
    return _authoritative_account_snapshot()


@router.get("/positions")
async def get_positions() -> list[dict[str, Any]]:
    return _authoritative_account_snapshot()["positions"]


@router.get("/history")
async def get_trade_history(limit: int = 200) -> list[dict[str, Any]]:
    engine = _paper_engine()
    return [e.model_dump(mode="json") for e in engine.list_executions(limit=limit)]


@router.get("/equity")
async def get_equity_curve(limit: int = 4096) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.equity_curve)[-limit:]
    return [asdict(p) for p in items]


def _position_dict(p: Any) -> dict[str, Any]:
    if hasattr(p, "to_dict"):
        return p.to_dict()
    if hasattr(p, "__dataclass_fields__"):
        return asdict(p)
    if isinstance(p, dict):
        return p
    return {"raw": str(p)}


def _order_dict(o: Any) -> dict[str, Any]:
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if isinstance(o, dict):
        return o
    return {"raw": str(o)}
