# XAUUSD Market-State and AI Decision Research Add-on

## Status and safety boundary

This is an isolated, research-only add-on under `nexustrade.research.xauusd`.
It is deliberately **not wired into `PaperTradingLoop`, the order path, the broker,
or the dashboard**. It does not fetch data, call an LLM, start a loop, or create
orders. The existing system can be integrated later after local tests and review.

The add-on is XAUUSD-specific. It consumes completed 15-minute `OHLCV` candles
using the canonical NexusTrade model.

## Architecture

1. **Data-quality validation** — checks symbol, timeframe, chronological order,
   duplicates, finite/consistent OHLC, and reports gaps. It never fills them.
2. **Market-state engine** — derives complete UTC-aligned 1H and 4H bars from
   15M inputs, then calculates confirmed swing structure, EMA20/EMA50, ATR,
   multi-timeframe direction, volatility regime, momentum, previous-day levels,
   Asia range and UTC session label.
3. **Opportunity detectors** — independent hypotheses:
   - 1H/4H-aligned 15M EMA20 pullback/reclaim;
   - previous-day high/low sweep and reclaim;
   - confirmed swing breakout followed by retest and continuation.
4. **Risk review** — deterministic stop placement, reward/risk and abstract
   quantity calculation. It is a research gate, not broker contract sizing.
5. **AI handoff contract** — `build_agent_context()` creates a JSON-ready
   evidence packet. `validate_agent_decision()` only accepts a detector-issued
   candidate that passed deterministic risk review. The AI cannot invent a
   setup, change its stop/target/quantity, or override a risk rejection.
6. **Prefix-only replay** — each market state uses only its historical candle
   prefix. The event report preserves raw detections and gross forward labels.
7. **Sequential portfolio replay** — simulates at most one abstract position
   at a time, rejects signals while the prior exit candle is still active,
   sizes from current simulated equity, applies adverse entry/exit costs, and
   exports a trade ledger and equity curve. Same-time candidates use stable
   detector priority: trend pullback, sweep/reclaim, breakout/retest.
8. **Cost sensitivity** — compares zero-cost diagnostic, configured-cost and
   double-cost stress scenarios. The scenario inputs are user assumptions, not
   verified Deriv account fees or executable bid/ask quotes.

## Sequential replay and cost assumptions

The CLI's cost values are decimal fractions:
- `--spread-pct 0.001` means a full quoted spread of 0.1%, split half at entry
  and half at exit.
- `--slippage-pct 0.001` means 0.1% adverse slippage on each side.
- `--commission-pct 0.0005` means 0.05% of notional on each side.

Defaults are illustrative sensitivity assumptions only. They are not claimed
to match Deriv, Biquote, or any specific account. Use zero values for the
zero-cost diagnostic; use verified account terms when available.

The simulator uses single-price OHLC. Stops and targets are triggered against
mid OHLC; fills are adjusted adversely by half-spread and slippage. Commission
is charged on entry and exit notional. If stop and target both touch in one
candle, stop is assumed first. A gap-through stop/target uses the worse of the
bar open and level. A position blocks new signals until its exit candle closes,
because OHLC cannot reveal the exact intrabar exit time.

Position size is an abstract price-unit quantity, not a broker lot or contract.
The simulator caps notional and applies the configured risk fraction to current
equity. It does not model margin, financing/swap, tick value, contract
multipliers, partial fills, latency, spread widening, or broker rejections.
The equity curve is a research simulation, not a brokerage statement.

## Data semantics and limitations

- Deriv XAUUSD history is single-price data; it does not provide executable
  bid/ask or reliable traded volume. The engine does not calculate VWAP and
  does not pretend zero volume is real volume.
- Only complete UTC 1H/4H aggregates are used. Incomplete buckets caused by
  normal Gold closures are omitted, not synthesized.
- OHLCV timestamps represent candle opens. Market-state and signal timestamps
  represent the corresponding candle close; the next candle opening at that
  close timestamp is the earliest eligible simulated entry.
- Swing points are confirmed only after configured right-side bars exist.
  Replay recalculates on each prefix to avoid future leakage.
- ATR, EMA, pivots, and setup thresholds are transparent hypotheses, not
  optimized parameters or evidence of a profitable edge.
- Confluence score is a rule-based descriptor, **not a calibrated probability**.
- The original event-level forward labels are gross, overlapping labels. They
  are not executed trades and must not be summed as a portfolio return.
- Sequential portfolio replay is still an OHLC approximation. It is not
  broker-verified and is not evidence of a durable edge.
- A 60-bar minimum is only a calculation floor. Longer history and independent
  out-of-sample periods are required.

## Running locally

Focused tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_research/test_xauusd_market_state.py tests/unit/test_research/test_xauusd_setups.py tests/unit/test_research/test_xauusd_portfolio.py -v
```

Run latest market state:

```powershell
.\.venv\Scripts\python.exe scripts/run_xauusd_market_state.py .\gold_deriv_test2_clean.json --json-out .\xauusd_market_state.json
```

Run full event replay plus sequential cost sensitivity:

```powershell
.\.venv\Scripts\python.exe scripts/run_xauusd_market_state.py .\gold_deriv_test2_clean.json --replay --json-out .\xauusd_market_state.json
```

Override hypothetical costs (example values only):

```powershell
.\.venv\Scripts\python.exe scripts/run_xauusd_market_state.py .\gold_deriv_test2_clean.json --replay --spread-pct 0.001 --slippage-pct 0.001 --commission-pct 0.0005 --json-out .\xauusd_market_state.json
```

The JSON `replay.sequential_portfolio_sensitivity.scenarios` contains a
trade ledger, equity curve and summary for each scenario. The runner uses the
strict Deriv Gold history loader and excludes the final candle by default.

## Planned integration contract

When integrated later, the runtime should:
1. Fetch 15M bars with the existing DataRouter and ensure the latest candle is
   complete and fresh.
2. Attach market-state evidence to the agent context.
3. Send independent opportunities and evidence to AI agents.
4. Permit explicit `no_trade` and require deterministic risk review.
5. Keep the existing paper-only execution engine and manual approval queue as
   the only route to paper order execution.

No LLM should override data-quality rejection, risk constraints, or manual
approval. This research add-on does not change the runtime or trading loop.
