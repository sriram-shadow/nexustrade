"""Run isolated XAUUSD 15m market-structure continuation research."""
from __future__ import annotations

import argparse
import csv
from dataclasses import fields

from nexustrade.backtest.gold_market_structure import run_market_structure_backtest
from nexustrade.backtest.gold_research import load_deriv_gold_history


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Deriv XAUUSD 15m JSON export")
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--risk-per-trade", type=float, default=0.005)
    parser.add_argument("--commission-pct", type=float, required=True)
    parser.add_argument("--spread-pct", type=float, required=True)
    parser.add_argument("--slippage-pct", type=float, required=True)
    parser.add_argument("--quantity-step", type=float, required=True)
    parser.add_argument("--minimum-quantity", type=float, required=True)
    parser.add_argument("--pivot-left", type=int, default=3)
    parser.add_argument("--pivot-right", type=int, default=3)
    parser.add_argument("--trades-csv", help="Optional path to write the complete trade ledger")
    args = parser.parse_args()

    history = load_deriv_gold_history(args.history)
    result = run_market_structure_backtest(
        history.bars,
        initial_capital=args.initial_capital,
        risk_per_trade=args.risk_per_trade,
        commission_pct=args.commission_pct,
        spread_pct=args.spread_pct,
        slippage_pct=args.slippage_pct,
        quantity_step=args.quantity_step,
        minimum_quantity=args.minimum_quantity,
        pivot_left=args.pivot_left,
        pivot_right=args.pivot_right,
    )
    print("XAUUSD 15m MARKET-STRUCTURE CONTINUATION — RESEARCH ONLY")
    print(f"Closed candles: {len(history.bars)}")
    print(f"Range: {history.bars[0].timestamp.isoformat()} -> {history.bars[-1].timestamp.isoformat()}")
    print(f"Provider: {history.bars[0].source}; single-price; volume unavailable")
    print(f"Unfilled gaps: {len(history.gaps)}")
    print("Assumptions (not verified broker costs):")
    print(f"  risk_per_trade={args.risk_per_trade:.4%}")
    print(f"  commission={args.commission_pct:.4%}; spread={args.spread_pct:.4%}; slippage={args.slippage_pct:.4%}")
    print(f"  quantity_step={args.quantity_step}; minimum_quantity={args.minimum_quantity}")
    print("Results:")
    print(f"  return={result.total_return:.4%}; max_drawdown={result.max_drawdown:.4%}")
    print(f"  trades={result.trade_count}; win_rate={result.win_rate:.2%}; profit_factor={result.profit_factor:.4g}")
    print(f"  long_trades={sum(t.side == 'long' for t in result.trades)}")
    print(f"  short_trades={sum(t.side == 'short' for t in result.trades)}")
    print("  exits=" + str({reason: sum(t.exit_reason == reason for t in result.trades)
                            for reason in sorted({t.exit_reason for t in result.trades})}))
    if args.trades_csv:
        ledger_fields = [field.name for field in fields(type(result.trades[0]))] if result.trades else [
            "side", "signal_timestamp", "entry_timestamp", "exit_timestamp",
            "entry_index", "exit_index", "raw_entry_price", "raw_exit_price",
            "entry_price", "exit_price", "stop_price", "quantity", "gross_pnl",
            "entry_fee", "exit_fee", "pnl", "risk_cash", "pnl_pct", "exit_reason",
        ]
        with open(args.trades_csv, "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=ledger_fields + ["r_multiple"])
            writer.writeheader()
            for trade in result.trades:
                row = {name: getattr(trade, name) for name in ledger_fields}
                row["signal_timestamp"] = trade.signal_timestamp.isoformat()
                row["entry_timestamp"] = trade.entry_timestamp.isoformat()
                row["exit_timestamp"] = trade.exit_timestamp.isoformat()
                row["r_multiple"] = trade.r_multiple
                writer.writerow(row)
        print(f"Trade ledger: {args.trades_csv}")
    print("No orders were created. Research only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
