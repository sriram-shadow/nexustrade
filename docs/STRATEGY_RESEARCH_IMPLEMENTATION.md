# Strategy Research and Validation Layer

This branch adds an isolated research layer on top of the existing NexusTrade
strategy parser and backtest package. It is deliberately not wired to automatic
order submission.

## Components

### Strategy candidates

`nexustrade.strategy.candidate` provides:

- A versioned, portable candidate record (schema version 1).
- Declarative rules compatible with the existing strategy condition types.
- A deterministic candidate ID.
- A JSON registry with atomic replacement writes.
- Explicit lifecycle transitions: draft, backtested, validated, rejected,
  paper_observation, retired.
- `to_strategy_definition()` to adapt a candidate to the existing YAML strategy
  engine without evaluating arbitrary Python or expressions.

The `validated` and `paper_observation` states are eligible for consideration
by a future human-approved paper workflow. Eligibility is not an order approval and does
not authorize execution. The lifecycle is an audit/research gate, not a broker
permission.

Example:

```python
from nexustrade.strategy.candidate import (
    CandidateRegistry, CandidateStatus, StrategyCandidate,
)

candidate = StrategyCandidate(
    name="RSI mean reversion",
    market="us_equity",
    symbols=("AAPL",),
    timeframe="1h",
    entry_rules=({"type": "indicator", "name": "rsi", "op": "<", "value": 30},),
    exit_rules=({"type": "indicator", "name": "rsi", "op": ">", "value": 60},),
)
registry = CandidateRegistry(".nexustrade/strategy_candidates.json")
registry.save(candidate)
registry.transition(candidate.candidate_id, CandidateStatus.BACKTESTED)
registry.transition(candidate.candidate_id, CandidateStatus.VALIDATED)
strategy_definition = registry.get(candidate.candidate_id).to_strategy_definition()
```

### Research backtest

`nexustrade.backtest.research` is a separate, deterministic research harness:

- Strategy callbacks see only bars through the previous completed bar.
- Orders fill at the next bar's open, with configurable commission, half-spread, and adverse
  slippage.
- Long-only, cash-funded simulation; no leverage or short selling.
- Chronological train/validation/test split (no shuffling).
- Walk-forward test windows with configurable step and embargo.
- Input validation rejects mixed symbols, duplicate/out-of-order timestamps,
  malformed OHLC, non-finite values and invalid cost assumptions.
- `MarketCostProfile` and market-specific backtest helpers support US equity,
  Indian equity, Forex and crypto using caller-supplied commission, spread,
  slippage, quantity increments and minimum quantity.
- Native quantity increments are applied by rounding affordable size down; an
  order is skipped if the resulting size is below the configured minimum.
- Market identity and quantity step are retained on research results.

The existing `BacktestEngine` remains unchanged for backward compatibility.
Use the research harness when you need next-open fills and chronological
out-of-sample folds. For explicit market assumptions, use
`run_market_backtest(data, strategy, profile)` or
`run_market_walk_forward(data, strategy, profile, train_size=..., test_size=...)`.
For example, create a `MarketCostProfile` with the selected market and
commission/spread/slippage fractions plus native quantity step and minimum.
These values must come from a separately verified source or conservative
documented research assumptions; this module does not fetch fee schedules.

### Benchmark comparison

`nexustrade.backtest.comparison` provides
`compare_market_strategy_to_buy_and_hold(data, strategy, profile)`.

- Runs the candidate and a buy-and-hold benchmark over the same bars.
- Applies the same initial capital, next-open fills, commission, spread,
  slippage, quantity increment and minimum quantity to both runs.
- Reports each `ResearchResult`, excess total return, and whether the candidate
  outperformed the benchmark.
- Does not label excess return as risk-adjusted alpha or a prediction of future
  performance.

## Important research limitations

This is a foundation, not a claim that a strategy is profitable or ready for
paper deployment. `MarketCostProfile` deliberately has no built-in fee, spread,
slippage, or lot-size defaults: the caller must supply and document assumptions
appropriate to the venue, instrument, data source, account tier and period.
Quantity increments are user-supplied simulation constraints, not verified
exchange metadata. Results are denominated in the input price series' currency;
no FX conversion is performed. The harness still does not model corporate
actions, borrow costs, financing, partial fills, market halts, market impact,
exchange calendars, taxes, minimum notional rules, or venue-specific fee tiers.
Do not interpret a profile as an official broker fee schedule.

Walk-forward evaluation here tests a fixed callback across chronological
windows; it does not automatically optimize parameters inside each training
fold. Parameter search, multiple-testing controls, bootstrap robustness and an
untouched final holdout remain future work. A buy-and-hold comparison is a
baseline check, not proof of strategy quality.

## TradingKit and external research

No TradingKit connector is added in this change. Before implementing one, verify
current official API/MCP documentation, account access, rate limits, licensing,
AI/data-use permissions and retention terms. If approved, the integration must
be optional and read-only. Imported ideas must become draft candidates and be
independently re-tested on NexusTrade data; third-party backtest scores are not
validation evidence by themselves.

## Safety boundary

- This layer never connects to a broker.
- It never places or approves an order.
- A validated candidate is not an approved trade.
- Existing paper-only configuration and manual approval remain authoritative.
- Keep `NEXUSTRADE_AUTOSTART_LOOP=0` during development and testing.
- Do not add live credentials or enable live brokerage while integrating this
  work.

## Local verification

Run the focused tests first:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_backtest/test_research.py tests/unit/test_backtest/test_research_comparison.py tests/unit/test_strategy/test_candidate.py -v
```

Then run the existing backtest/strategy suites and finally the full suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_backtest tests/unit/test_strategy -q
.\.venv\Scripts\python.exe -m pytest -q
```
