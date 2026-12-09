# XAUUSD trend and pullback research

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
its capture time.

## Primary strategy: EMA trend and pullback

`ema_trend_pullback` is the primary research candidate:

1. Aggregate only complete four-candle UTC hours from the 15-minute feed.
   Missing candles are never fabricated; incomplete hours are ignored.
2. Use the 1-hour EMA50 as the directional trend filter. Long entries are
   allowed only while the latest completed hourly close is above its EMA50.
3. On 15-minute candles, wait for price to pull back to/below EMA20 and then
   close back above EMA20.
4. Enter at the next 15-minute bar open through the research simulator.
5. Exit when the hourly trend turns down or a 15-minute close falls below EMA20.

This initial implementation is long-only because the current research
simulator does not model short positions. It uses no volume indicators because
the Deriv feed does not provide traded volume. It is a research hypothesis,
not a proven trading system.

The existing `sma_20_50_baseline` is retained only as a simple trend reference.
The Donchian breakout candidate has been removed from this Gold workflow.

## Separate experiment: ADX-gated EMA pullback

`ema_trend_pullback_adx` is a separate candidate and does not replace or modify
the original `ema_trend_pullback` control:

1. It uses the same complete-hour aggregation and 1-hour EMA50 directional
   filter as the original candidate.
2. It calculates Wilder's ADX(14) from completed hourly OHLC bars.
3. A new long entry is allowed only when hourly ADX is at least 20, the hourly
   EMA50 indicates an uptrend, and the unchanged 15-minute EMA20 reclaim occurs.
4. Exits are unchanged: hourly trend turns down or 15-minute close falls below
   EMA20. The filter does not delay or suppress an exit.
5. ADX measures strength, not direction; EMA50 remains the directional filter.

The ADX period and threshold are research hypotheses, not optimized settings.
Both candidates must be compared on identical data and cost assumptions. Keep
the original candidate's results unchanged, record the ADX candidate separately,
and do not promote either candidate based on the seven-day development sample.

## Costs and benchmark

Each candidate is compared with buy-and-hold using the same bars, initial
capital, next-open fills, commission, spread, slippage, quantity step, and
minimum quantity.

The Deriv OHLC feed is single-price and does not provide bid/ask or traded
volume. Do not infer actual spread, commission, contract size, or broker lot
from this file. Every run must supply an explicit `MarketCostProfile`.
The simulator's quantity is an abstract XAU price unit, not a Deriv contract
or broker lot. Example only (not verified broker costs):

```powershell
.\.venv\Scripts\python.exe scripts\run_gold_research.py .\gold_deriv_7d.json --commission-pct 0 --spread-pct 0.001 --slippage-pct 0.001 --quantity-step 0.001 --minimum-quantity 0.001
```

Percentage inputs are decimal fractions: `0.001` means 0.1%.

## Validation protocol: minimum three tests

Do not draw a conclusion from the current seven-day sample. Before judging
this strategy, complete at least these three separately recorded tests:

1. **Initial baseline:** run the fixed rules on the current sample. This is
   development evidence only, not out-of-sample proof.
2. **Independent historical period:** obtain a separate, non-overlapping
   period of at least 30 calendar days and run the unchanged rules and cost
   assumptions. Do not tune the rules using this period.
3. **Out-of-sample period:** obtain a further later, non-overlapping period
   that was not used for development or rule selection. Run the unchanged
   strategy and compare it with cost-matched buy-and-hold.

Record data range, candle count, gaps, assumptions, returns, excess return,
drawdown, trade count, win rate, and profit factor for every test. If a period
has too few trades, record it as inconclusive rather than treating a win as
validation. After these three tests, review results together; three runs are
a minimum validation gate, not a guarantee of profitability.

No orders are created by this workflow. It must remain separate from paper
execution until research review and explicit approval.
