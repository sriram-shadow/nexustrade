# NexusTrade 2.0 — Integrated Autonomous Paper Evaluation

## 1. Architecture Summary

The integrated paper evaluation package (`src/nexustrade/integrated_paper/`) unifies:

1. **NexusTrade V2.3 Seven Independent Virtual Strategy Sleeves** (`src/nexustrade/virtual_sleeves/`):
   - `ibs_1d`, `connors_double7_1d`, `connors_pct_b_1d`, `connors_rsi2_1d`, `rayner_rsi10_1d`, `nt_supertrend_1d`, `nt_sma_crossover_1d`
   - Exact frozen V2.2.1 Configuration B1 capital allocation preserved untouched:
     `7 × $14,285.71 + $0.03 rounding reserve = $100,000.00`
   - Zero cross-strategy duplicate suppression, zero cross-sleeve borrowing, continuous MTM short-notional cap (`<= 100%`) with costed auto-trims, separate T-bill cash interest tracking.

2. **Intelligence-Led News Trading System** (`src/nexustrade/news_trading/`):
   - 8 multi-source discovery adapters, Schema v3 DST/IST-aligned SQLite store, outcome-aware causal analogues, point-in-time `MarketContextBuilder`, strict `ENTER_NOW` / `WAIT_FOR_CONFIRMATION` / `ABSTAIN` state machine, selective Four-AI Committee review bound by exact non-empty `evidence_snapshot_hash`, and post-event Brier forecast calibration.

3. **Unified Coordinator & Risk Layer** (`coordinator.py`, `risk.py`, `store.py`):
   - Explicit configurable `IntegratedCapitalPolicy` (default `ADDITIVE` conservative mode):
     - V2.3 sleeves: `$100,000.00` (`90.0%`)
     - News Trading: `$11,111.11` (`10.0%`)
     - Combined initial capital: `$111,111.11`
     - Optional `FIXED_CAP` mode available for fixed-capital allocations (`sum <= portfolio_initial_capital`).
   - Atomic SQLite WAL reservations (`BEGIN IMMEDIATE`) preventing concurrent overspending.
   - Atomic conditional proposal approval claims (`pending_approval -> approved`) preventing race conditions across concurrent manual approvals.
   - Portfolio-level risk coordinator enforcing gross/net exposure, instrument concentration, sector concentration, correlated cluster caps, empirical return correlation warnings, and news-vs-sleeve conflict visibility **without** suppressing legitimate independent strategy sleeves.
   - Startup crash recovery clearing interrupted `in_progress` cycles, expired reservations, and stale news queue items.

## 2. Mandatory Safety Invariants (Non-Overridable)

- `paper_only = True`
- `manual_approval_required = True`
- `live_execution_enabled = False`
- `cross_strategy_duplicate_suppression = False`
- `allow_cross_sleeve_borrowing = False`
- `news_committee_required = True`
- `allow_routine_strategy_committee = False` (AI committee is **never** invoked on routine strategy sleeve signals)
- Paused by default on initialization; explicit `confirm=True` required to resume.
- Kill switch cascades across Coordinator, V2.3, and News Trading simultaneously, cancels pending/open entry proposals, and releases active reservations.

## 3. Causal Historical Evaluation Results

Evaluated using real project data (strictly read-only):
- **V2.3 Seven Sleeves** (audited V2.2.1 B1, `1×` cost, 9-year multi-asset dataset, `$100,000.00`):
  - Final trading equity: `$193,709.45` (`+$93,709.45`, `+93.71%`, CAGR `+7.62%`)
  - Max drawdown: `14.67%` · Sharpe (`^IRX` rf): `0.632` · Sortino: `0.892` · Calmar: `0.501`
  - Profit factor: `1.288` · Expectancy: `+$13.37` · Trades: `7,007` (`64.88/mo`) · Win rate: `60.61%`
  - Total trading costs: `$50,449.59` · Separate T-bill cash yield: `+$14,054.60`
- **News Trading** (real `news_trading.sqlite3` Schema v3, `1,030` unique events, `972` reactions, `407` verified numeric EPS events, `2021-01-08` to `2026-12-31`, `$11,111.11` bucket, **strictly post-gap `ev_bar.open` entry** with overnight `immediate_return_pct` stripped, `0.12%` RT cost + `0.08%` RT slippage, business-day-expanded Sharpe/Sortino):
  - **5-day horizon:** `-$2,526.50` (`-22.74%`, CAGR `-4.30%`, Max DD `23.87%`, Sharpe `-0.672`, PF `0.772`, Expectancy `-$7.80`, WR `46.91%`, `324` trades, `4.60/mo`, costs `$581.79`, slippage `$387.83`).
  - **10-day horizon:** `-$1,668.30` (`-15.01%`, CAGR `-2.72%`, Max DD `23.24%`, Sharpe `-0.313`, PF `0.865`, Expectancy `-$5.28`, WR `49.68%`, `316` trades, `4.47/mo`, costs `$558.05`, slippage `$372.01`).
  - **Key scientific finding:** Before stripping `immediate_return_pct`, naive pre-close measurement falsely appeared positive (`+$6,220.05`). Removing the untradeable overnight gap reveals that naive deterministic EPS-surprise entries lose money — justifying the conservative `10%` cap, paused default, and mandatory intelligence-led priced-in/committee gate.
- **Committee Incremental Evaluation (`E`):** Not available historically (`available: false`). All `12` prior historical AI audit rows were invalidated (`6` unpack bug, `6` post-event leakage). No historical AI accuracy is fabricated; forward committee evaluation begins cleanly in paper mode.

## 4. Known Limitations

- Joint daily Sharpe/Sortino/Drawdown across V2.3 + News Trading requires overlapping daily bar histories recorded during live paper runs; the evaluation runner avoids fabricating synthetic joint daily returns for mismatched windows.
- `B_news_independent_*` approximates post-gap entry via `immediate_return_pct` stripping on daily bars; intraday bid-ask spreads and execution latency are modeled via fixed round-trip assumptions.
- Remote GitHub Actions job status cannot be inspected in environments without GitHub plugin (`gh`) authentication.

## 5. Operating Commands

```powershell
# Launch consolidated integrated paper dashboard (preserves V2.3 & News standalone UIs)
.\scripts\start_integrated_paper.ps1 -Port 8504

# Run reproducible causal evaluation against read-only News DB + V2.2.1 JSON
python scripts/run_integrated_eval.py `
  --news-db <path-to-news_trading.sqlite3> `
  --v221-json <path-to-v2_2_1_results.json> `
  --output .nexustrade/integrated_paper/eval_report.json
```
