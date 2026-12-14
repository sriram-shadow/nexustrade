# XAUUSD Opportunity Scanner (Stage A)

This is an independent, offline screening experiment. It uses only historical
XAUUSD 15-minute OHLC candles and makes **zero AI/API calls**. It does not call
NexusTrade agents, brokers, order execution, or the paper-trading loop.

## What it screens

For each candle, using only data available up to that candle, it checks:

- EMA20/EMA50 trend alignment and current price relative to EMA20.
- A trend pullback/retest or a close beyond the previous 20-candle range.
- RSI14 momentum bounds for the proposed direction.
- ATR14 volatility context.
- Timestamp continuity; a candidate immediately after a gap larger than 30
  minutes is skipped.
- Duplicate same-direction candidates within a configurable number of bars;
  the highest score is retained. When scores tie, a candle meeting both
  independent setup conditions (pullback and breakout) wins over one meeting
  only one. If evidence also ties, the earlier candidate is retained.

When a candle satisfies both pullback and breakout conditions, the scanner
classifies it as a `range_breakout` and awards only one setup bonus. The
primary setup bonus is never stacked.

The default score threshold is 60. The maximum score is now 75 because the
setup bonus is applied once. Scores are rule-based screening scores, not
calibrated probabilities, expected returns, or proof of a profitable edge.
The scanner does not produce entry, stop, target, position size, or trade orders.

## Run

From the repository root:

```powershell
.\.venv\Scripts\python.exe .\scripts\xauusd_opportunity_scanner.py .\gold_deriv_test2_clean.json --output .\gold_opportunity_scan.json
```

Optional controls:

```powershell
.\.venv\Scripts\python.exe .\scripts\xauusd_opportunity_scanner.py .\gold_deriv_test2_clean.json --min-score 70 --dedupe-bars 4
```

The JSON output includes candidate timestamps, direction, setup type, score,
reasons and indicator values. It explicitly marks every result as
`CANDIDATE_FOR_REVIEW`.

## Safeguards and limitations

- Prefix-only calculation: each candidate is scored from candles up to and
  including its own timestamp; future candles are never used.
- Requires chronological, unique timestamps and valid OHLC.
- Skips a candidate candle immediately following a data gap over 30 minutes.
- Same-direction signals close together are deduplicated.
- This is a first-pass heuristic, not a validated trading strategy. The score
  is not a probability. It may produce false positives or no candidates.
- No chart rendering, AI calls, account access, runtime, agents, broker,
  approvals, orders, or trading loop are involved.

Stage B (vision-model review) must remain a separate change and should consume
only candidates from this scanner after this screening logic has been tested.
