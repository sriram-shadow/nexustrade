# XAUUSD 15-minute strategy research

This is an isolated research workflow. It does not connect to a broker, create
orders, start the paper loop, or change the manual-approval gate.

## Input data

Use the exported JSON list from the Deriv API, for example
`gold_deriv_7d.json`. The loader accepts only:

- Symbol: `XAUUSD=X`
- Timeframe: `15m`
- Provider: `deriv`
- Single-price candles with `volume_available=false` and zero volume

The loader rejects mixed providers, malformed OHLC values, duplicate or
unordered timestamps, and timestamps not aligned to 15-minute intervals.
It reports missing intervals without filling or interpolating candles.
The final candle is excluded by default because the export does not contain
its capture time; set `exclude_last_bar=False` only when its closed status has
been independently confirmed.

Gap labels describe only the size of the gap (`short_session_gap` or
`extended_closure`). They do not assert an exchange schedule.

## Baseline strategies

Both strategies are long-only and evaluate completed history before the next
bar open:

1. `sma_20_50`: buy when the 20-bar close average is above the 50-bar average;
   sell when it falls below.
2. `donchian_20_10`: buy on a close above the previous 20-bar high; exit on a
   close below the previous 10-bar low.

Each candidate is compared with buy-and-hold using the same bars, initial
capital, next-open fills, commission, spread, slippage, quantity step, and
minimum quantity.

## Cost assumptions

The Deriv OHLC feed is single-price and does not provide bid/ask or traded
volume. Do not infer an actual spread, commission, contract size, or broker
lot from this file. Every research run must supply an explicit
`MarketCostProfile`. The simulator's quantity is an abstract XAU price unit,
not a Deriv contract or broker lot.

Example only (not verified Deriv trading costs):

```python
from nexustrade.backtest.gold_research import load_deriv_gold_history, run_gold_research
from nexustrade.backtest.research import MarketCostProfile

history = load_deriv_gold_history("gold_deriv_7d.json")
profile = MarketCostProfile(
    market="precious_metals",
    commission_pct=0.0,
    spread_pct=0.001,
    slippage_pct=0.001,
    quantity_step=0.001,
    minimum_quantity=0.001,
)
results = run_gold_research(history.bars, profile, initial_capital=100_000)

for name, comparison in results.items():
    print(
        name,
        "strategy_return=", comparison.strategy.total_return,
        "benchmark_return=", comparison.benchmark.total_return,
        "excess_return=", comparison.excess_return,
        "max_drawdown=", comparison.strategy.max_drawdown,
        "trades=", comparison.strategy.trade_count,
    )
```

Run the included command-line report from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_gold_research.py .\gold_deriv_7d.json --commission-pct 0 --spread-pct 0.001 --slippage-pct 0.001 --quantity-step 0.001 --minimum-quantity 0.001
```

All cost and quantity arguments are required so the program cannot silently
invent broker assumptions. The values shown above are illustrative sensitivity
inputs only.

The example cost values are sensitivity assumptions only. Run multiple cost
profiles before interpreting any result. The current seven-day sample is small
and must not be treated as evidence of durable profitability. A longer,
independent history and out-of-sample validation are required before considering
any paper-trading experiment.
