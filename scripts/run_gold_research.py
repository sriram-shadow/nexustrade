"""Compare isolated XAUUSD 15m EMA trend/pullback research candidates."""
from __future__ import annotations

import argparse

from nexustrade.backtest.gold_research import load_deriv_gold_history, run_gold_research
from nexustrade.backtest.research import MarketCostProfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Path to the Deriv XAUUSD 15m JSON export")
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--commission-pct", type=float, required=True)
    parser.add_argument("--spread-pct", type=float, required=True)
    parser.add_argument("--slippage-pct", type=float, required=True)
    parser.add_argument("--quantity-step", type=float, required=True)
    parser.add_argument("--minimum-quantity", type=float, required=True)
    args = parser.parse_args()

    history = load_deriv_gold_history(args.history)
    profile = MarketCostProfile(
        market="precious_metals",
        commission_pct=args.commission_pct,
        spread_pct=args.spread_pct,
        slippage_pct=args.slippage_pct,
        quantity_step=args.quantity_step,
        minimum_quantity=args.minimum_quantity,
    )
    results = run_gold_research(
        history.bars, profile, initial_capital=args.initial_capital
    )

    print("XAUUSD 15m TREND/PULLBACK CANDIDATE COMPARISON — RESEARCH ONLY")
    print(f"Closed candles used: {len(history.bars)}")
    if history.excluded_final_bar_timestamp:
        print(f"Excluded final candle: {history.excluded_final_bar_timestamp.isoformat()}")
    print(f"Data range: {history.bars[0].timestamp.isoformat()} -> "
          f"{history.bars[-1].timestamp.isoformat()}")
    print(f"Provider: {history.bars[0].source}; price type: single-price; volume: unavailable")
    print(f"Unfilled gaps: {len(history.gaps)}")
    for gap in history.gaps:
        print(
            f"  {gap.previous_timestamp.isoformat()} -> {gap.next_timestamp.isoformat()}: "
            f"{gap.missing_bars} missing ({gap.classification})"
        )

    print("\nExplicit simulation assumptions (not verified broker costs):")
    print(f"  commission={args.commission_pct:.6%}")
    print(f"  spread={args.spread_pct:.6%}")
    print(f"  slippage={args.slippage_pct:.6%}")
    print(f"  quantity_step={args.quantity_step}; minimum_quantity={args.minimum_quantity}")
    print("\nResults:")
    for name, comparison in results.items():
        candidate = comparison.strategy
        benchmark = comparison.benchmark
        print(f"  {name}")
        print(f"    strategy_return={candidate.total_return:.4%}")
        print(f"    buy_and_hold_return={benchmark.total_return:.4%}")
        print(f"    excess_return={comparison.excess_return:.4%}")
        print(f"    max_drawdown={candidate.max_drawdown:.4%}")
        print(f"    trades={candidate.trade_count}; win_rate={candidate.win_rate:.2%}")
        print(f"    profit_factor={candidate.profit_factor:.4g}")

    print("\nNo orders were created. These short-sample results are not evidence of future returns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
