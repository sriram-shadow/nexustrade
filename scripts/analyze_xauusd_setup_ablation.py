"""Compare baseline XAUUSD replay with one setup/side bucket excluded at a time.

This is a diagnostic ablation on the same sample, not parameter optimization or
out-of-sample validation. It never calls a broker or creates orders.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from nexustrade.backtest.gold_research import load_deriv_gold_history
from nexustrade.research.xauusd import (
    CostModel,
    XAUUSDMarketStateEngine,
    replay_market_states,
    simulate_sequential_portfolio,
)


def _summary(result: dict) -> dict:
    keys = (
        "trade_count", "win_count", "loss_count", "win_rate_pct",
        "return_pct", "max_drawdown_pct", "profit_factor",
        "average_net_r", "net_pnl", "total_spread_slippage_cost",
        "total_commission_cost", "rejected_signal_count", "rejected_signals",
    )
    return {key: result[key] for key in keys}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Deriv XAUUSD 15m JSON export")
    parser.add_argument("--equity", type=float, default=100_000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--max-holding-bars", type=int, default=96)
    parser.add_argument("--spread-pct", type=float, default=0.001)
    parser.add_argument("--slippage-pct", type=float, default=0.001)
    parser.add_argument("--commission-pct", type=float, default=0.0005)
    parser.add_argument("--json-out", default="xauusd_setup_ablation.json")
    args = parser.parse_args()

    history = load_deriv_gold_history(args.history)
    records = replay_market_states(history.bars, engine=XAUUSDMarketStateEngine())
    cost = CostModel(
        spread_pct=args.spread_pct,
        slippage_pct=args.slippage_pct,
        commission_pct=args.commission_pct,
    )
    buckets = sorted({
        (opportunity.setup, opportunity.side)
        for record in records for opportunity in record.opportunities
    })
    variants = [("baseline", None, None)]
    variants.extend(
        (f"exclude:{setup}:{side}", setup, side)
        for setup, side in buckets
    )

    output = {
        "schema_version": "xauusd-setup-ablation-v1",
        "research_only": True,
        "orders_created": False,
        "sample": {
            "bars": len(history.bars),
            "first_timestamp": history.bars[0].timestamp.isoformat(),
            "last_timestamp": history.bars[-1].timestamp.isoformat(),
            "provider": history.bars[-1].source,
        },
        "assumptions": {
            "initial_equity": args.equity,
            "risk_fraction": args.risk_fraction,
            "max_holding_bars": args.max_holding_bars,
            "cost_model": {
                "spread_pct": args.spread_pct,
                "slippage_pct": args.slippage_pct,
                "commission_pct": args.commission_pct,
            },
            "costs_are_broker_verified": False,
            "one_open_position_maximum": True,
            "stop_first_ohlc": True,
        },
        "variants": [],
        "warning": (
            "Same-sample diagnostic only. Excluding a bucket changes which later "
            "signals can enter the one-position portfolio. Results are not OOS "
            "validation and must not be used alone to select a live strategy."
        ),
    }

    print("XAUUSD SETUP ABLATION — RESEARCH ONLY")
    print(f"Bars: {len(history.bars)}; snapshots: {len(records)}")
    print("Configured costs are hypothetical and not Deriv-verified.")
    for label, excluded_setup, excluded_side in variants:
        filtered_records = records
        if excluded_setup is not None:
            filtered_records = tuple(
                replace(
                    record,
                    opportunities=tuple(
                        item for item in record.opportunities
                        if not (
                            item.setup == excluded_setup
                            and item.side == excluded_side
                        )
                    ),
                )
                for record in records
            )
        result = simulate_sequential_portfolio(
            history.bars,
            filtered_records,
            initial_equity=args.equity,
            risk_fraction=args.risk_fraction,
            cost=cost,
            max_holding_bars=args.max_holding_bars,
        )
        row = {
            "variant": label,
            "excluded_setup": excluded_setup,
            "excluded_side": excluded_side,
            "summary": _summary(result),
            "trades": result["trades"],
        }
        output["variants"].append(row)
        summary = row["summary"]
        print(
            f"{label}: trades={summary['trade_count']}, "
            f"return={summary['return_pct']:.3f}%, "
            f"max_dd={summary['max_drawdown_pct']:.3f}%, "
            f"PF={summary['profit_factor']}, "
            f"avg_net_R={summary['average_net_r']:.3f}"
        )

    baseline = output["variants"][0]["summary"]
    print("\nChange versus baseline (percentage points):")
    for row in output["variants"][1:]:
        summary = row["summary"]
        print(
            f"{row['variant']}: return {summary['return_pct'] - baseline['return_pct']:+.3f}, "
            f"drawdown {summary['max_drawdown_pct'] - baseline['max_drawdown_pct']:+.3f}, "
            f"PF {summary['profit_factor']} vs {baseline['profit_factor']}"
        )

    Path(args.json_out).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Report: {args.json_out}")
    print("No LLM calls, orders, broker actions, or paper-loop changes were made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
