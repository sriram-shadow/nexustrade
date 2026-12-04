# Combined Strategy Research & Validation Roadmap

**Repository:** `sriram-shadow/nexustrade`  
**Base branch at planning time:** `feat/multi-market-data-provider-wiring`  
**Base commit:** `f183df8`  
**Planning branch:** `planning/combined-strategy-research`  
**Status:** Planning only. No production strategy-research implementation has been added by this document.

## 1. Objective

Extend NexusTrade with a reproducible strategy-research workflow inspired by the TradingKit / Claude Code workflow discussed by the project owner:

1. Use an external research platform such as TradingKit, when its current API/MCP access, free-tier limits, terms and data rights permit, to discover and explore strategy candidates.
2. Preserve each candidate as a portable, versioned strategy specification rather than trusting a platform's headline performance score.
3. Re-run candidates independently inside NexusTrade on locally selected historical datasets and realistic market-specific assumptions.
4. Use chronological out-of-sample and walk-forward validation to reject overfit candidates.
5. Make only independently validated candidates available to the existing NexusTrade AI analysis and paper-trading workflow.
6. Require explicit human approval for every paper order. Never enable live brokerage execution as part of this project.

The external platform is optional. NexusTrade must remain useful if TradingKit is unavailable, changes its API, charges for required features, or its terms do not permit the intended personal AI workflow.

## 2. Existing capabilities to audit and reuse

The repository already advertises and contains substantial strategy/backtesting foundations. Do not build duplicate subsystems before auditing the implementation.

- YAML strategy definition / DSL with entry and exit conditions.
- Backtesting engine and performance metrics.
- Multi-timeframe analysis and signal aggregation.
- Agent interfaces, agent registry and multi-agent debate.
- Risk engine, position sizing, pre-trade checks and circuit breakers.
- Paper broker and execution engine.
- Multi-market data-provider routing.
- Dashboard and configuration APIs.

The first implementation task must map the actual modules, public interfaces, tests, gaps and current behavior for each item. README feature claims are not proof that every feature is complete or safe.

## 3. Proposed architecture

```text
Research coordinator (Claude Code / FreeLLMAPI-assisted development)
                  |
          Strategy candidate sources
          /                     \
 TradingKit (optional)      Native strategy templates
          \                     /
           Portable candidate specification
                         |
             Candidate validation / linting
                         |
             NexusTrade independent backtester
                         |
         Costs + market constraints + benchmarks
                         |
          Chronological OOS / walk-forward tests
                         |
           Robustness and overfit assessment
                         |
              Human strategy promotion
                         |
          Validated strategy catalogue (read-only)
                         |
       Existing agents + debate + risk assessment
                         |
              Human order approval
                         |
                Paper broker only
```

The research subsystem must not call a live broker, submit orders, alter broker mode, or change the user's risk configuration. Strategy research and paper execution are separate capabilities with separate permissions.

## 4. Work packages and acceptance criteria

### WP0 — Baseline audit and safety inventory

**Tasks**
- Inspect the current strategy DSL, backtest modules, metrics, data models, data router, cache, paper broker, approval flow, dashboard and relevant tests.
- Trace one candidate from configuration through backtest and one paper order from proposal through explicit approval to simulated fill.
- Identify market-specific gaps rather than assuming all markets share identical trading rules.
- Record current test status and known limitations.

**Acceptance criteria**
- An audit matrix lists existing implementation, test coverage, gaps and reuse decision for every subsystem.
- No duplicate backtest engine is introduced if the existing engine can be extended safely.
- Paper-only mode and manual approval are demonstrated by tests, not merely by README wording.

### WP1 — Portable strategy candidate specification

Define a versioned, validated schema that can represent a candidate independently of its source.

Minimum fields:
- schema version, candidate ID, name, description and source (native, TradingKit, human-authored, etc.);
- market, instrument universe, venue/data source and timezone;
- timeframe and bar/session assumptions;
- indicators and parameters;
- entry, exit, stop, target and position-sizing rules;
- allowed order types and direction constraints;
- source strategy identifier / external run identifier, if applicable;
- code or DSL hash, creation time and provenance;
- explicit limitations and required data fields.

Use the existing strategy DSL where possible. Do not execute arbitrary Python or untrusted Pine Script supplied by an external service. Any importer must parse into an allow-listed, typed representation. Preserve the original source as inert metadata only where licensing permits.

**Acceptance criteria**
- Round-trip serialization and schema-version tests.
- Reject unknown operators, unsafe expressions, invalid symbols, missing timeframes and non-finite parameters.
- Candidate provenance and content hash are stable and auditable.

### WP2 — External research adapter (TradingKit optional)

**Tasks**
- Verify current official TradingKit documentation, API/MCP capabilities, authentication flow, pricing/usage limits, data licensing, retention rules and permission for personal AI-agent use before coding.
- Prefer an official supported API/MCP interface; do not scrape the website or reverse engineer private endpoints.
- Start read-only: retrieve candidate metadata and permitted result summaries.
- Map supported rules and metrics into the portable candidate specification.
- Keep credentials in local environment/secret storage, never YAML commits, source code, logs or chat.
- Add graceful disabled/unavailable behavior. Native research must work without TradingKit.

**Acceptance criteria**
- Mocked adapter tests cover success, auth failure, rate limiting, unsupported strategy syntax, missing fields and service outage.
- No external order or alert-to-broker action exists.
- A feature flag disables the connector by default until a user configures it.
- If terms or permissions are unclear, defer the connector and continue with native strategy candidates.

### WP3 — Independent backtest hardening

Audit and extend the existing engine rather than replacing it by default.

Required capabilities:
- chronological data handling and strict no-lookahead rules;
- signal generation at bar close and fill no earlier than the next realistically available event;
- explicit handling of missing bars, splits/dividends where relevant, trading calendars and timezone boundaries;
- long/short and instrument-specific constraints only when explicitly supported;
- configurable commission, exchange fees, spread, slippage and financing/funding assumptions;
- position sizing and portfolio constraints consistent with the paper risk engine;
- reproducible run configuration, dataset fingerprint, code version and random seed;
- benchmark comparison and complete trade/equity-curve output.

Market-specific assumptions must be explicit:
- US equities: corporate actions, sessions, partial coverage and quote venue limitations.
- Indian equities: NSE/BSE sessions, lot sizes and costs where applicable; no assumption that a delayed public endpoint is an executable feed.
- Forex: pair conventions, pip precision, sessions, spread and financing; a single-price Deriv tick is not a bid/ask quote.
- Crypto: exchange-specific market, fees, funding and continuous trading hours.

**Acceptance criteria**
- Deterministic fixture-based tests for fills, fees, slippage, stops, targets, gaps, timezones and portfolio accounting.
- Tests prove no future candle/indicator values leak into a decision.
- If the data does not support realistic execution assumptions, the result is labelled research-only or execution-ineligible.

### WP4 — Validation and anti-overfitting

Implement a validation protocol that separates exploration from final evaluation.

Recommended initial protocol:
1. Chronologically split data into development, validation and untouched test segments.
2. Use rolling or expanding walk-forward windows; never shuffle time-series bars.
3. Tune parameters only within development windows.
4. Evaluate frozen candidates on unseen windows.
5. Track the number of tried variants and selection process to expose multiple-testing bias.
6. Compare against simple baselines (buy-and-hold where meaningful, and a simple market/asset-specific benchmark).
7. Require a minimum trade count and report uncertainty; do not treat a small sample as proof.
8. Stress costs, spreads, slippage, parameter perturbations and different market regimes.
9. Keep a final holdout untouched until candidate selection rules are fixed.

Report at least:
- net return and benchmark-relative return;
- maximum drawdown and drawdown duration;
- Sharpe/Sortino with documented annualization;
- profit factor, expectancy, win rate and number of trades;
- exposure, turnover and average holding time;
- fee/slippage contribution;
- out-of-sample versus in-sample degradation;
- window-by-window walk-forward results and parameter stability.

Avoid a single opaque score. A candidate can be rejected for poor drawdown, instability, insufficient sample size or dependence on unrealistic fill assumptions even if total return is high.

**Acceptance criteria**
- Tests demonstrate chronological splits and no overlap/leakage.
- Walk-forward report includes every window, failed windows and the frozen parameters used.
- Promotion is blocked when mandatory validation criteria fail or data quality is inadequate.

### WP5 — Strategy catalogue and AI committee integration

- Store candidate specifications and validation reports as versioned research artifacts.
- Distinguish `draft`, `backtested`, `validated`, `rejected`, `paper-observation` and `retired` states.
- Only human-promoted, validated candidates may be selected for paper-trading evaluation.
- Give existing agents the candidate rules, validation evidence, data freshness and known limitations.
- Agents may explain suitability and debate; they cannot edit the validated candidate or change its parameters during an active run.
- Any parameter change creates a new candidate version and requires a fresh validation cycle.
- Preserve explanations and evidence for each decision.

**Acceptance criteria**
- Tests prevent unvalidated/rejected candidates from entering the paper workflow.
- Strategy changes are immutable/versioned and auditable.
- Agent output cannot bypass the risk engine or approval gate.

### WP6 — Manual approval and paper-only execution hardening

- Confirm proposal, approval, rejection, cancellation, expiry and duplicate-submission behavior.
- Require explicit approval for each order; no batch auto-approval.
- Enforce paper broker allow-list at runtime and fail closed if broker mode is ambiguous.
- Disable live broker adapters in the paper test configuration and CI.
- Add persistent audit events for proposal, approver action, risk result, order, simulated fill and cancellation.
- Ensure startup, restart, scheduler and background tasks cannot silently start an autonomous execution loop.
- Research jobs must never have access to broker credentials.

**Acceptance criteria**
- Negative tests prove no order is submitted without explicit approval.
- Negative tests prove a live broker cannot be selected in paper-only configuration.
- A restart cannot convert a pending approval into an approved order.
- Paper tests use deterministic fixtures and do not call external broker order endpoints.

### WP7 — Dashboard, observability and paper evaluation

Dashboard views:
- strategy candidate library and provenance;
- backtest runs and comparison;
- walk-forward windows and robustness;
- validated strategy catalogue;
- paper proposals awaiting approval;
- paper positions, fills, P&L and risk events;
- provider freshness and data-quality warnings.

Paper evaluation:
- Start in shadow/observation mode before allowing approved paper orders.
- Record every signal, skipped trade, proposal, user decision and simulated fill.
- Compare expected versus simulated prices and track assumptions.
- Evaluate across different market regimes and enough trades/time to be meaningful.
- No performance target is guaranteed; passing software tests is not proof of profitability.

**Acceptance criteria**
- Dashboard data comes from backend APIs and does not execute orders on page load.
- All key events are auditable and exportable.
- A paper-trading readiness report identifies remaining limitations before any extended run.

## 5. Delivery sequence

1. WP0 audit and baseline tests.
2. WP1 portable candidate schema and validation.
3. WP3 backtest correctness and reproducibility.
4. WP4 walk-forward and robustness reports.
5. WP2 TradingKit adapter only after terms/API review; keep optional.
6. WP5 strategy catalogue and AI committee integration.
7. WP6 approval and paper-only safety tests.
8. WP7 dashboard and extended paper evaluation.

This ordering intentionally prioritizes independent correctness over connecting an external platform quickly.

## 6. Separate artifacts and Git workflow

Keep this work isolated from the user's active development branch:
- Planning branch: `planning/combined-strategy-research`.
- Future implementation branch: `feature/strategy-research-validation` (create only after WP0 audit).
- Do not merge to the active branch automatically.
- Submit incremental pull requests with focused scope and tests.
- Preserve the active branch and existing user work.
- Store research reports and candidate specifications separately from source code; do not commit licensed market data, API keys, account information or external platform datasets.

## 7. Operational constraints and honest limits

- GitHub edits and pull requests can be prepared remotely, but Windows-specific tests, local FreeLLMAPI integration, real-time feed smoke tests and dashboard verification require the user's local environment.
- GitHub Actions can run only the workflows configured in the repository; no CI result should be claimed unless an actual run is observed.
- External platform access, API quotas and license permissions may require the user to create/configure an account.
- FreeLLMAPI token capacity does not guarantee model context size, coding quality, provider uptime or API quota.
- No broker account is assumed.
- No live order placement, live trading activation or automatic paper-trade approval is in scope.

## 8. Definition of done

NexusTrade is ready for controlled paper-trading evaluation only when:
- the existing full test suite and new safety/integration tests pass;
- data source, timestamp, freshness and price type are visible and validated;
- strategy candidates are versioned and reproducible;
- independent out-of-sample and walk-forward results are available;
- realistic market costs and limitations are included;
- only validated strategies can be promoted;
- the AI committee cannot bypass risk checks;
- every paper order requires explicit human approval;
- live broker execution is disabled and negatively tested;
- the user has locally verified the dashboard, backend, data feeds and paper workflow.

Passing this definition of done does not establish that a strategy is profitable or suitable for real-money trading.
