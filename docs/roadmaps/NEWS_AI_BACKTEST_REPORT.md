# NexusTrade 2.0 — Standalone AI News Trading Historical Backtest Report

> **Scope:** Strictly standalone News Trading evaluation (`feat/news-ai-historical-backtest`
> branched from `feat/news-trading-system` @ `c006437`). Does **not** integrate with,
> modify, or combine capital/P&L with the V2.3 seven strategy sleeves.
>
> **Label:** *Retrospective causal AI replay* (current LLM model/prompt versions replayed
> over historical events with strict point-in-time data cutoffs; not a point-in-time
> historical model checkpoint backtest).

## 1. Architecture & Lookahead Protections

Reuses the real News Trading modules:
- `NewsTradingStore` (read-only against Schema v3 `news_trading.sqlite3`)
- `EventReactionAnalyzer` & `MarketContextBuilder` (strictly `<= as_of`)
- `mask_future_analogue_horizons()` in `src/nexustrade/news_trading/ai_backtest.py`
  (drops `event_bar_date >= target_local_date` and masks `ret_3d`/`ret_5d`/`ret_10d`/`ret_20d`
  until `5`/`8`/`15`/`30` calendar days have elapsed!)
- `AINewsIntelligenceEngine` + `NewsLLMBridge` (shared `LLMRouter`, zero keyword fallbacks)
- `evaluate_confirmation_transition()` for `WAIT_FOR_CONFIRMATION` theses
- `NewsCommitteeReviewer` + `AICommittee` (4 real roles: `market_analyst`,
  `independent_critic`, `risk_reviewer`, `decision_reviewer`)
- `NewsPortfolioSimulator`:
  - Session-aware entry strictly after `published_at + analysis_latency + committee_latency`
    (never fills post-open events at same-day open!).
  - Immediate SL / TP / gap-through / thesis-invalidation / max-hold exits.
  - Same-candle SL/TP ambiguity resolves conservatively to **stop-loss first**
    (`stop_loss_ambiguous_same_bar`).
  - Post-exit cooldown applies **ONLY to new entries** — never delays any exit.
  - Full standalone cash, short collateral, gross/sector/position caps, duplicate protection,
    spread, slippage, commissions, statutory taxes (India STT), FX, and short-borrow costs.

## 2. Real Data Coverage & Leakage Audit

- **Events DB:** `news_trading.sqlite3` (Schema v3) — `1,030` unique events across `22` symbols
  (`2021-01-08` to `2026-12-31`).
- **OHLCV bars:** `22/22` symbols fetched cleanly (`1,716` trading days, `6.58` calendar years).
- **Split:** Train/IS (`2021–2023`), Validation (`2024–2025`), Frozen OOS (`2026`).
- **Remaining limitations:**
  - Daily OHLCV bars only (no 1m/15m historical tick archive for intraday fill sequencing).
  - Earnings events lack full press-release text, guidance changes, cash-flow disclosures,
    and historical analyst consensus revisions at publication time.
  - Exact 2021–2025 historical LLM weights are unavailable (retrospective causal replay only).
  - `12` prior historical AI audit rows were already invalidated (`6` unpack bug, `6` leakage).

## 3. Standalone Backtest Results (`$100,000.00`, Realistic Costs)

### A. Deterministic EPS Surprise Baseline (Full 6.58 Years)

| Metric | With 3-day Cooldown | Without Cooldown |
|---|---:|---:|
| Starting capital | `$100,000.00` | `$100,000.00` |
| Ending capital | `$84,671.70` | `$84,671.70` |
| Net P&L / Return | `-$15,328.30` (`-15.33%`) | `-$15,328.30` (`-15.33%`) |
| CAGR | `-2.50%` | `-2.50%` |
| Win rate / Profit factor | `42.58%` / `0.834` | `42.58%` / `0.834` |
| Expectancy (avg win / loss) | `-$49.45` (`+$581.70` / `-$517.49`) | `-$49.45` |
| Max drawdown | `18.57%` | `18.57%` |
| Sharpe / Sortino / Calmar | `-0.468` / `-0.647` / `-0.134` | `-0.468` / `-0.647` / `-0.134` |
| Trades (freq) | `310` (`3.93/mo`, avg `7.39` bars) | `310` |
| Total costs (comm+tax / slip / borrow) | `$10,051.89` (`$6,941.46` / `$2,888.13` / `$222.31`) | `$10,051.89` |
| Capital / risk / dup / cooldown blocks | `6` / `11` / `0` / `0` | `6` / `11` / `0` / `0` |
| Ledger reconciliation diff | **`$0.00`** (`ok: true`) | **`$0.00`** |

**Chronological splits (deterministic baseline):**
- **Train/IS (2021–2023):** `155` trades, `-$11,957.58` (`-11.96%`), WR `38.71%`, PF `0.761`, DD `14.96%`, Sharpe `-0.728`
- **Validation (2024–2025):** `104` trades, `-$3,838.43` (`-3.84%`), WR `50.00%`, PF `0.877`, DD `8.26%`, Sharpe `-0.301`
- **OOS (2026):** `50` trades, `-$325.27` (`-0.33%`), WR `38.00%`, PF `0.981`, DD `6.36%`, Sharpe `-0.043`

**Exit reasons (immediate, zero cooldown delay):** `max_hold_exit: 160`, `stop_loss: 112`,
`take_profit: 24`, `gap_through_stop: 9`, `gap_through_take_profit: 5`.

### B. Live Retrospective Causal AI Replay (12 Stratified Verified-EPS Events)

Provider/model: `openai/gpt-oss-120b` via FreeLLMAPI (`http://127.0.0.1:31415/v1`).
Configured 4-agent committee roles:
- `market_analyst`: `openai/gpt-oss-120b`
- `independent_critic`: `openai/gemini-3.5-flash-lite`
- `risk_reviewer`: `openai/gpt-oss-20b`
- `decision_reviewer`: `openai/nemotron-3-nano-30b-reasoning`

Outcomes:
- **Valid structured `ABSTAIN` (2/12):**
  - `TCS.NS` (`2021-01-08`, `conf=0.15`, `4,347ms`) — abstained citing missing post-event reaction & guidance (det baseline: `+$282.53` missed profit).
  - `RELIANCE.NS` (`2022-05-06`, `conf=0.25`, `2,814ms`) — abstained citing missing post-event reaction & 7% prior 5d drift priced-in uncertainty (det baseline: `-$755.69` stop-loss avoided).
- **Malformed JSON failed closed to `ABSTAIN` (2/12):**
  - `LT.NS` (`2023-10-31`, `29,821ms`, det: `+$409.56`)
  - `TCS.NS` (`2025-07-10`, `2,729ms`, det: `-$588.07`)
- **Provider timeouts failed closed to `UNTESTABLE` (8/12):** `TimeoutError` after 33–189s.
- **Total on 4 AI-abstained events:** AI `$0.00` vs deterministic `-$651.67`.
- **Aligned 12-event deterministic sample:** `12` trades, `-$4,397.92` (`-4.40%`), WR `25.0%`, PF `0.185`, `6` stop-losses, `6` max-hold exits.
- **4-agent committee live invocations:** `0` (correctly skipped because zero events received `ENTER_NOW`). End-to-end 4-agent invocation, aggregation, and committee-on vs committee-off comparison are verified in `tests/integration/test_news_ai_backtest_e2e.py`.

## 4. Verification & Readiness Assessment

- **Unit + E2E tests:** `7 passed` (`test_ai_backtest.py` + `test_news_ai_backtest_e2e.py`, incl. mandatory cooldown + immediate SL/TP exit regression test).
- **Full News Trading unit suite:** `48 passed in 29.37s`.
- **Ruff:** `All checks passed!`.
- **Mypy:** `Success: no issues found in 199 source files`.
- **Paper-validation readiness:** **Not yet ready for autonomous profitability claims or V2.3 integration.** Infrastructure and safety gates are solid (`$0.00` reconciliation diff, zero leakage, immediate exits), but before standalone paper validation, address: (1) LLM timeout/reliability (`8/12` `TimeoutError`), (2) strict JSON-mode formatting (`2/4` non-JSON replies), and (3) richer press-release/guidance/intraday bar context so the AI has complete post-event evidence.

## 5. Reproduction Commands

```powershell
# Run standalone unit + E2E integration tests
$env:PYTHONPATH = "src"
pytest -p no:cacheprovider tests/unit/test_news_trading/test_ai_backtest.py tests/integration/test_news_ai_backtest_e2e.py -v

# Run standalone backtest & retrospective AI replay
python scripts/run_news_ai_backtest.py `
  --news-db <path-to-news_trading.sqlite3> `
  --output-dir .nexustrade/news_ai_backtest_v2 `
  --max-ai-events 18 `
  --cooldown-days 3
```

## 6. Corrected-Run Pass (`v2_exchange_local_multicategory`)

The first-run baseline above is preserved unchanged. This separate v2 pass fixes:
- **Exchange-local daily bar dates & true session UTC open/close timestamps:**
  - `exchange_local_date_of_bar()` recovers `Asia/Kolkata` / `America/New_York` trading dates even
    when a tz-aware bar's UTC timestamp falls on the previous calendar day
    (e.g., `2026-12-30T18:30:00+00:00` → `2026-12-31` for NSE).
  - `fetch_daily_bars_for_symbols()` stores true exchange session close UTC
    (`15:30 IST = 10:00 UTC` for NSE, DST-aware `16:00 ET` for US).
  - **Did the NSE date issue affect v1 results?** **No calendar-date shift occurred**
    (`entry_date_diffs = 0` across 310 trades; v1 `-$15,328.30` vs v2 `-$15,328.33`,
    `diff = $0.00` reconciliation on both) because `yf.download()` returns naive local dates;
    all `310` entry timestamps are now corrected from `00:00:00Z` to true exchange close UTC
    (e.g., `LT.NS`: `2022-05-13T10:00:00+00:00`).
- **Expanded AI event coverage:** `1/9` categories (`earnings`, 12 events) → **`9/9` categories**
  (`18` events sampled across `1,027` eligible events with mapped symbols):

| Category | Eligible | Replayed | ENTER_NOW | WAIT | Abstained | Untestable | Malformed JSON | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `central_bank` | 205 | 3 | 0 | 0 | 0 | 3 | 0 | 3 |
| `commodity_gold` | 31 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| `corporate_action` | 5 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| `earnings` | 498 | 2 | 0 | 0 | 1 | 1 | 0 | 1 |
| `general_market` | 174 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| `geopolitics` | 27 | 2 | 0 | 0 | 0 | 2 | 0 | 2 |
| `guidance` | 52 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| `macro_inflation` | 34 | 2 | 0 | 0 | 1 | 1 | 1 | 1 |
| `regulatory` | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| **Total** | **1,027** | **18** | **0** | **0** | **10** | **8** | **1** | **8** |

- **Replay auditability & cache isolation:** Added `exchange_local_event_date`,
  `latest_visible_bar_date`, `config_hash`, `ai_response_status`, per-role
  `committee_agent_statuses`, `earliest_eligible_entry_at`, `actual_entry_at`, and
  `actual_exit_at`. Upgraded cache keys to include `prompt_version` (`nt_causal_replay_v2`),
  `model_id`, and `config_hash` so stale decisions are never silently reused.
- **Offline 4-agent committee validation (`tests/integration/test_news_ai_backtest_e2e.py`):**
  Verified all 4 roles invoked (`fundamental_value`, `technical_analysis`, `momentum_trend`,
  `risk_challenge`), single-agent timeout recovery (3/4 valid), multi-agent failure fail-closed,
  conflicting verdict rejection, and committee latency included in `earliest_eligible_entry_at`.
- **v2 Validation results:** `11 passed in 4.15s` (new unit + E2E integration),
  `51 passed in 30.74s` (full News Trading unit suite), Ruff `All checks passed!`,
  Mypy `Success: no issues found in 199 source files`.
- **Remote CI:** `gh` CLI remains unauthenticated in this session, so remote GitHub Actions
  status cannot be read directly.

