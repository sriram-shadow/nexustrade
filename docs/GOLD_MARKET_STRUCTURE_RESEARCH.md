# XAUUSD market-structure continuation research

This experiment is separate from the EMA/SMA candidates. It is research-only:
it does not connect to a broker, create orders, start the paper loop, or alter
manual approval.

## Rules

- Timeframe: Deriv XAUUSD 15-minute OHLC candles.
- Swing points use a configurable left/right confirmation window (default 3
  bars on each side). A pivot is not known until all right-side confirmation
  bars have closed; the algorithm never uses an unconfirmed pivot.
- Bullish structure requires the latest two confirmed swing highs to form a
  higher high and the latest two confirmed swing lows to form a higher low.
- Bearish structure requires a lower high and a lower low.
- A long setup occurs only when a completed candle closes above the latest
  confirmed swing high while bullish structure is active. A short setup is the
  mirror image below the latest confirmed swing low in bearish structure.
- Signals are filled at the next 15-minute open. The initial protective stop is
  anchored to the latest confirmed opposite swing (latest swing low for longs,
  latest swing high for shorts).
- A stop crossed by a gap is filled at the bar open; otherwise the stop is
  filled at its level. An opposite confirmed structure exits the position at
  the next bar open. Any open position is closed at the final close.
- Position risk defaults to 0.5% of current equity, is capped at 2%, and
  notional is capped to unlevered equity. Quantity is rounded down to the
  supplied native step and must meet the supplied minimum.


## Trade ledger

Pass `--trades-csv .\\gold_market_structure_trades.csv` to the runner to
export one row per completed trade. The ledger records signal, entry and exit
timestamps; side and bar indices; raw and cost-adjusted prices; initial stop;
quantity; gross PnL; entry and exit fees; net PnL; initial cash risk; R multiple;
and exit reason. `pnl_pct` is retained for compatibility and is an R multiple,
not a percentage return. The CSV is for audit/research only.

## Important limitations

Deriv's feed is single-price and does not provide bid/ask or traded volume.
Spread, slippage, commission, quantity step and minimum quantity are explicit
research assumptions, not verified broker conditions. Quantity is an abstract
price-unit calculation until a broker contract specification is independently
verified. Do not interpret results as live executable Gold lot sizes.

The stop simulation uses completed OHLC bars, not tick data. If both stop and
an opposite structure event are possible on a bar, the stop takes priority.
No intrabar path is inferred. No leverage is used.

## Run

Use the validated Deriv export and explicitly supply assumptions. Percentage
inputs are decimal fractions: 0.001 = 0.1%, not 10%.

```powershell
.\.venv\Scripts\python.exe scripts\run_gold_market_structure.py .\gold_deriv_test2_clean.json --commission-pct 0 --spread-pct 0.001 --slippage-pct 0.001 --quantity-step 0.001 --minimum-quantity 0.001
```

The example costs are placeholders, not verified broker costs. Use only after
reviewing the instrument's actual contract and execution specifications.

## Research discipline

Keep the EMA and SMA results as historical controls. Do not tune pivot widths
or risk settings against the same test period and then report it as out of
sample. Record the exact rules, data range, assumptions, long/short trade
counts, return, drawdown, expectancy, profit factor and exit reasons. Evaluate
on separate, non-overlapping historical periods before drawing conclusions.
A profitable backtest is not evidence of future profitability.

No paper orders, live orders, or unattended execution are part of this work.
