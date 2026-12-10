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
   duplicates, finite/consistent OHLC, and reports gaps. It never fills gaps.
2. **Market-state engine** — derives complete UTC-aligned 1H and 4H candles
   from 15M inputs, then calculates confirmed swing structure, EMA20/EMA50,
   ATR, multi-timeframe direction, volatility regime, momentum, previous-day
   levels, Asia range and UTC session label.
3. **Opportunity detectors** — independent hypotheses:
   - 1H/4H-aligned 15M EMA20 pullback/reclaim;
   - previous-day high/low sweep and reclaim;
   - confirmed swing breakout followed by retest and continuation.
4. **Risk review** — deterministic stop placement, reward/risk and abstract
   quantity calculation. It is a research gate, not broker contract sizing.
5. **AI handoff contract** — `build_agent_context()` creates a JSON-ready
   evidence packet. `validate_agent_decision()` only accepts a detector-issued
   candidate that passed the deterministic risk gate. The AI cannot invent a
   setup, change its stop/target/quantity, or override a risk rejection. A
   no-trade decision is always an explicit valid option.
6. **Historical replay** — `replay_market_states` recalculates each state using
   only the historical prefix available at that candle. `build_replay_report`
   serializes each snapshot, each raw detector event, its deterministic risk
   review, and a forward outcome label. When stop and target are both touched
   in one OHLC bar, stop is assumed first.

## Data semantics and limitations

- Deriv XAUUSD history is single-price data; it does not provide executable
  bid/ask or reliable traded volume. The engine does not calculate VWAP and
  does not pretend zero volume is real volume.
- The engine uses UTC session buckets (Asia 00:00–06:59, London 07:00–12:59,
  New York 13:00–20:59, daily break 21:00 onward). These are coarse labels,
  not broker-specific session calendars.
- Only complete 1H/4H aggregates are used. Incomplete buckets caused by normal
  Gold closures are omitted, not synthesized.
- OHLCV timestamps represent candle opens. Market-state and signal timestamps
  are the corresponding 15-minute candle close; the next candle opening at
  that close timestamp is the earliest eligible simulated entry.
- Swing points are confirmed only after the configured right-side bars exist.
  The replay recalculates on each prefix to avoid future leakage.
- ATR, EMA, pivots, and setup thresholds are transparent hypotheses, not
  optimized parameters or evidence of a profitable edge.
- The confluence score is a rule-based descriptor, **not a calibrated
  probability of winning**.
- Quantity is expressed in abstract price units. It must not be sent to a
  broker until the broker's contract size, tick value, lot step, margin,
  spread, commission and financing rules are verified.
- OHLC replay cannot know the intrabar path. Conservative stop-first handling
  is used for ambiguous bars; real execution may differ.
- Forward outcome labels are gross and do not include spread, commission,
  slippage, swap/financing or broker-specific contract multipliers.
- Raw detector events are not deduplicated. A setup may be detected on
  successive snapshots; repeated events must not be treated as independent
  trades when calculating performance.
- The default forward-label holding window is 96 15-minute bars. This is a
  research convention, not a tuned or recommended holding period.
- A 60-bar minimum is only a basic calculation floor, not sufficient history
  to validate a strategy. Longer history and independent periods are required.

## Running locally

After fetching this feature branch and installing the project in its existing
virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_research/test_xauusd_market_state.py -v
.\.venv\Scripts\python.exe scripts/run_xauusd_market_state.py .\gold_deriv_test2_clean.json --json-out .\xauusd_market_state.json
```

For full chronological replay and an export containing all snapshots, detector
events, risk reviews, and forward labels:

```powershell
.\.venv\Scripts\python.exe scripts/run_xauusd_market_state.py .\gold_deriv_test2_clean.json --replay --json-out .\xauusd_market_state.json
```

The runner uses the existing strict Deriv Gold history loader and excludes the
last candle by default. The JSON `replay` section is present when `--replay`
is supplied. It contains snapshot summaries and event-level labels. The
`agent_context` section remains the latest snapshot only.

## Planned integration contract

When integrated later, the runtime should:
1. Fetch 15M bars with the existing DataRouter and ensure the latest candle is
   complete/fresh.
2. Call the engine and attach its agent payload to `MarketContext.factor_signals`
   or a dedicated typed market-state field.
3. Send independent opportunities and their evidence to the AI agents.
4. Permit explicit `no_trade` and require a deterministic risk review.
5. Keep the existing paper-only execution engine and manual approval queue as
   the only route to paper order execution.

No LLM should be allowed to override data-quality rejection, risk constraints,
or manual approval.
