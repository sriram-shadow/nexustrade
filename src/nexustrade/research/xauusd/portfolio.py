"""Single-position, cost-aware sequential XAUUSD research replay.

This module is deliberately disconnected from broker and paper-trading execution.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Sequence

from nexustrade.core.models import OHLCV

from .models import Opportunity, ReplayRecord
from .setups import review_opportunity


@dataclass(frozen=True)
class CostModel:
    """Fractional costs; 0.001 means 0.1%.

    Spread is a full quoted spread, split across entry and exit. Slippage and
    commission are charged on each side. These are scenario inputs, not claims
    about any particular broker's actual XAUUSD execution costs.
    """

    spread_pct: float = 0.0
    slippage_pct: float = 0.0
    commission_pct: float = 0.0

    def __post_init__(self) -> None:
        values = (self.spread_pct, self.slippage_pct, self.commission_pct)
        if not all(math.isfinite(value) and 0 <= value < 0.1 for value in values):
            raise ValueError("Cost percentages must be finite fractions in [0, 0.1)")

    @property
    def adverse_price_fraction(self) -> float:
        return self.spread_pct / 2.0 + self.slippage_pct


@dataclass(frozen=True)
class SequentialTrade:
    trade_id: int
    setup: str
    side: str
    signal_timestamp: str
    entry_timestamp: str
    entry_mid: float
    entry_fill: float
    stop_price: float
    target_price: float | None
    exit_timestamp: str
    exit_mid: float
    exit_fill: float
    exit_reason: str
    quantity: float
    gross_pnl: float
    spread_slippage_cost: float
    commission_cost: float
    net_pnl: float
    risk_cash: float
    net_r: float
    equity_before: float
    equity_after: float


def _exit_mid(
    opportunity: Opportunity, bar: OHLCV
) -> tuple[float, str] | None:
    """Return conservative mid-price exit; ambiguous bars resolve stop-first."""
    if opportunity.side == "long":
        if bar.low <= opportunity.invalidation_price:
            return min(bar.open, opportunity.invalidation_price), "stop"
        if opportunity.target_price is not None and bar.high >= opportunity.target_price:
            return max(bar.open, opportunity.target_price), "target"
    else:
        if bar.high >= opportunity.invalidation_price:
            return max(bar.open, opportunity.invalidation_price), "stop"
        if opportunity.target_price is not None and bar.low <= opportunity.target_price:
            return min(bar.open, opportunity.target_price), "target"
    return None


def _adverse_fill(mid: float, side: str, *, is_entry: bool, cost: CostModel) -> float:
    fraction = cost.adverse_price_fraction
    # A long enters by buying and exits by selling; a short does the reverse.
    buy = (side == "long" and is_entry) or (side == "short" and not is_entry)
    return mid * (1.0 + fraction if buy else 1.0 - fraction)


def simulate_sequential_portfolio(
    bars: Sequence[OHLCV],
    records: Sequence[ReplayRecord],
    *,
    initial_equity: float = 100_000.0,
    risk_fraction: float = 0.005,
    cost: CostModel | None = None,
    max_holding_bars: int = 96,
    quantity_step: float = 0.001,
    maximum_notional_fraction: float = 1.0,
) -> dict:
    """Simulate one abstract XAUUSD position at a time, without broker calls.

    Candidates are ordered by signal timestamp, then stable detector priority
    (trend pullback, sweep/reclaim, breakout/retest), then setup name. Signals
    arriving before the prior position's exit candle has closed are rejected.
    The first eligible candidate at a timestamp wins; later same-time signals
    are counted as busy-position rejections.
    """
    if initial_equity <= 0 or not math.isfinite(initial_equity):
        raise ValueError("initial_equity must be finite and positive")
    if not 0 < risk_fraction <= 0.02 or not math.isfinite(risk_fraction):
        raise ValueError("risk_fraction must be in (0, 0.02]")
    if max_holding_bars < 1 or quantity_step <= 0:
        raise ValueError("max_holding_bars and quantity_step must be positive")
    if not 0 < maximum_notional_fraction <= 1:
        raise ValueError("maximum_notional_fraction must be in (0, 1]")
    selected_cost = cost or CostModel()
    if any(a.timestamp >= b.timestamp for a, b in zip(bars, bars[1:])):
        raise ValueError("Bars must be strictly chronological and unique")

    priority = {
        "trend_pullback_ema20": 0,
        "previous_day_low_sweep_reclaim": 1,
        "previous_day_high_sweep_reclaim": 1,
        "breakout_retest": 2,
    }
    candidates: list[Opportunity] = [
        opportunity
        for record in records
        for opportunity in record.opportunities
    ]
    candidates.sort(key=lambda item: (
        item.timestamp, priority.get(item.setup, 99), item.setup, item.side
    ))

    equity = initial_equity
    peak_equity = initial_equity
    max_drawdown = 0.0
    active_until = None
    trades: list[SequentialTrade] = []
    rejected = {
        "active_position": 0,
        "risk_gate": 0,
        "entry_invalidated": 0,
        "entry_gap_beyond_target": 0,
        "no_future_bars": 0,
    }

    for opportunity in candidates:
        if active_until is not None and opportunity.timestamp < active_until:
            rejected["active_position"] += 1
            continue

        review = review_opportunity(
            opportunity, equity=equity, risk_fraction=risk_fraction,
            quantity_step=quantity_step,
            maximum_notional_fraction=maximum_notional_fraction,
        )
        if not review.approved_for_consideration:
            rejected["risk_gate"] += 1
            continue

        future = [bar for bar in bars if bar.timestamp >= opportunity.timestamp]
        future = future[:max_holding_bars]
        if not future:
            rejected["no_future_bars"] += 1
            continue

        entry_bar = future[0]
        entry_mid = entry_bar.open
        if (
            (opportunity.side == "long" and entry_mid <= opportunity.invalidation_price)
            or (opportunity.side == "short" and entry_mid >= opportunity.invalidation_price)
        ):
            rejected["entry_invalidated"] += 1
            continue
        if (
            opportunity.target_price is not None
            and (
                (opportunity.side == "long" and entry_mid >= opportunity.target_price)
                or (opportunity.side == "short" and entry_mid <= opportunity.target_price)
            )
        ):
            rejected["entry_gap_beyond_target"] += 1
            continue

        entry_fill = _adverse_fill(entry_mid, opportunity.side, is_entry=True, cost=selected_cost)
        stop_distance = abs(entry_fill - opportunity.invalidation_price)
        if stop_distance <= 0:
            rejected["risk_gate"] += 1
            continue
        risk_cash = equity * risk_fraction
        raw_quantity = risk_cash / stop_distance
        notional_cap = equity * maximum_notional_fraction / entry_fill
        quantity = math.floor(min(raw_quantity, notional_cap) / quantity_step) * quantity_step
        if quantity < quantity_step:
            rejected["risk_gate"] += 1
            continue

        exit_mid = future[-1].close
        exit_bar = future[-1]
        exit_reason = "time_exit"
        for bar in future:
            hit = _exit_mid(opportunity, bar)
            if hit is not None:
                exit_mid, exit_reason = hit
                exit_bar = bar
                break

        exit_fill = _adverse_fill(exit_mid, opportunity.side, is_entry=False, cost=selected_cost)
        direction = 1.0 if opportunity.side == "long" else -1.0
        gross_pnl = direction * (exit_mid - entry_mid) * quantity
        net_pnl_before_commission = direction * (exit_fill - entry_fill) * quantity
        spread_slippage_cost = gross_pnl - net_pnl_before_commission
        commission_cost = (
            (abs(entry_fill) + abs(exit_fill)) * quantity * selected_cost.commission_pct
        )
        net_pnl = net_pnl_before_commission - commission_cost
        net_risk = stop_distance * quantity
        net_r = net_pnl / net_risk if net_risk > 0 else 0.0
        equity_before = equity
        equity = max(0.0, equity + net_pnl)
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0:
            max_drawdown = max(max_drawdown, (peak_equity - equity) / peak_equity)

        trades.append(SequentialTrade(
            trade_id=len(trades) + 1,
            setup=opportunity.setup,
            side=opportunity.side,
            signal_timestamp=opportunity.timestamp.isoformat(),
            entry_timestamp=entry_bar.timestamp.isoformat(),
            entry_mid=entry_mid,
            entry_fill=entry_fill,
            stop_price=opportunity.invalidation_price,
            target_price=opportunity.target_price,
            exit_timestamp=exit_bar.timestamp.isoformat(),
            exit_mid=exit_mid,
            exit_fill=exit_fill,
            exit_reason=exit_reason,
            quantity=quantity,
            gross_pnl=gross_pnl,
            spread_slippage_cost=spread_slippage_cost,
            commission_cost=commission_cost,
            net_pnl=net_pnl,
            risk_cash=net_risk,
            net_r=net_r,
            equity_before=equity_before,
            equity_after=equity,
        ))
        # Block new signals until the exit candle has completed. OHLC cannot
        # reveal the intrabar exit instant, so this is intentionally conservative.
        active_until = exit_bar.timestamp + timedelta(minutes=15)

    winners = [trade.net_pnl for trade in trades if trade.net_pnl > 0]
    losers = [trade.net_pnl for trade in trades if trade.net_pnl < 0]
    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    return {
        "schema_version": "xauusd-sequential-portfolio-v1",
        "initial_equity": initial_equity,
        "ending_equity": equity,
        "net_pnl": equity - initial_equity,
        "return_pct": (equity / initial_equity - 1.0) * 100.0,
        "max_drawdown_pct": max_drawdown * 100.0,
        "trade_count": len(trades),
        "win_count": len(winners),
        "loss_count": len(losers),
        "win_rate_pct": (len(winners) / len(trades) * 100.0) if trades else 0.0,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else None,
        "average_net_r": (
            sum(trade.net_r for trade in trades) / len(trades) if trades else 0.0
        ),
        "total_spread_slippage_cost": sum(trade.spread_slippage_cost for trade in trades),
        "total_commission_cost": sum(trade.commission_cost for trade in trades),
        "rejected_signal_count": sum(rejected.values()),
        "rejected_signals": rejected,
        "maximum_simultaneous_positions": 1 if trades else 0,
        "cost_model": asdict(selected_cost),
        "trades": [asdict(trade) for trade in trades],
        "equity_curve": [
            {"trade_id": trade.trade_id, "timestamp": trade.exit_timestamp,
             "equity": trade.equity_after}
            for trade in trades
        ],
        "methodology": {
            "position_limit": 1,
            "same_timestamp_priority": [
                "trend_pullback_ema20", "sweep_reclaim", "breakout_retest"
            ],
            "busy_signal_policy": "Reject signals until the prior exit candle has closed.",
            "fill_model": "Adverse half-spread plus slippage on entry and exit; commission charged on both sides.",
            "exit_model": "Stop-first OHLC exits; gap-through fills at the worse of bar open and stop/target; otherwise time exit at final close.",
            "risk_sizing": "Abstract price units sized from current equity risk fraction and capped by notional fraction; not broker contract sizing.",
            "costs_are_broker_verified": False,
            "not_a_broker_or_paper_order": True,
        },
    }


def build_cost_sensitivity_report(
    bars: Sequence[OHLCV],
    records: Sequence[ReplayRecord],
    *,
    initial_equity: float = 100_000.0,
    risk_fraction: float = 0.005,
    configured_cost: CostModel | None = None,
    max_holding_bars: int = 96,
) -> dict:
    """Run zero-cost, configured-cost and 2x-stress sequential scenarios."""
    configured = configured_cost or CostModel()
    scenarios = (
        ("zero_cost_diagnostic", CostModel()),
        ("configured_cost", configured),
        ("double_cost_stress", CostModel(
            spread_pct=configured.spread_pct * 2,
            slippage_pct=configured.slippage_pct * 2,
            commission_pct=configured.commission_pct * 2,
        )),
    )
    results = []
    for name, cost in scenarios:
        result = simulate_sequential_portfolio(
            bars, records, initial_equity=initial_equity,
            risk_fraction=risk_fraction, cost=cost,
            max_holding_bars=max_holding_bars,
        )
        results.append({
            "scenario": name,
            "summary": {key: value for key, value in result.items()
                        if key not in {"trades", "equity_curve", "methodology"}},
            "trades": result["trades"],
            "equity_curve": result["equity_curve"],
            "methodology": result["methodology"],
        })
    return {
        "schema_version": "xauusd-cost-sensitivity-v1",
        "scenarios": results,
        "warning": "Cost inputs are hypothetical until verified against the intended broker and account. These are research simulations, not orders or a validated strategy.",
    }
