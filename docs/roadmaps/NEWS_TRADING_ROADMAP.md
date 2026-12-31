# NexusTrade News Trading — Architecture & Operations Roadmap

> **Branch:** `feat/news-trading-system` (isolated from `main` and V2.3)  
> **Safety status:** Paper-only · Manual approval mandatory · Live execution disabled · Account initialized paused

---

## 1. Core Architectural Principle

NexusTrade News Trading is **NOT** a collection of fixed-rule news trading bots. It is an **intelligence-led, event-driven reasoning system** organized into five strictly separated responsibilities:

1. **A. News Discovery Bots (`ingestion.py`, `entities.py`)** — Monitor sources, normalize events, deduplicate across providers, map entities/sectors/second-order links, preserve raw & UTC timestamps with precision tags, estimate *non-directional* materiality, detect updates/corrections, track provider reliability, and enqueue material items. **Bots NEVER emit buy/sell decisions or execute trades.**
2. **B. Intelligent Event Understanding (`ai_intelligence.py`, `llm_bridge.py`)** — Routes events through NexusTrade's shared `LLMRouter` (`config/demo.yaml` + Windows DPAPI credentials). Reasons over event facts, assumptions, unknowns, causal drivers, second-order effects, competing explanations, earnings/macro/geopolitics specifics, and priced-in risk. Produces a structured `EventTradeThesis` (`ENTER_NOW | WAIT_FOR_CONFIRMATION | ABSTAIN`). **Never falls back to keyword directional rules when AI is unavailable.**
3. **C. Historical Event Analogues & Market Context (`analyzer.py`, `market_context.py`)** — Supplies strictly causal outcome-aware analogue distributions (`p10/p50/p90`, mean, hit rate across `15m/1h/1d/3d/5d/10d/20d` & `abnormal_5d`, continuation/reversal/priced-in rates) and point-in-time market context (gap, RVOL, VWAP when intraday bars exist, ATR(14), realized vol, benchmark/sector moves, spread proxy, competing events, and confirmation state).
4. **D. Four-AI Committee Review (`committee_adapter.py`)** — Reuses NexusTrade's existing staged `AICommittee` (`src/nexustrade/committee/engine.py`) selectively on actionable theses only (`ENTER_NOW` / `WAIT_FOR_CONFIRMATION`). Challenges the primary thesis with independent critics, tracks disagreements/risks/quorum, and outputs `APPROVE_FOR_MANUAL_REVIEW | REJECT | ABSTAIN | DEFERRED`.
5. **E. Supervised Paper Execution & Learning (`paper_engine.py`, `forecast_eval.py`)** — Consumes only committee-cleared theses with valid event-specific invalidation levels bounded by portfolio safety caps. Preserves mandatory manual approval, kill switch, idempotency (`event_id:thesis_id`), reconciliation, and append-only audit trail. Reconciles frozen decision-time theses against realized market moves via `ForecastEvaluationRecord` (Brier scores, reliability bins, magnitude error, `P10/P90` coverage, outcome buckets).

---

## 2. End-to-End Event Flow

```mermaid
flowchart LR
    A["Discovery Bots<br/>(Yahoo, RSS, GDELT,<br/>NSE/BSE, SEC 8-K, CB)"] --> B["Dedup, Revisions,<br/>Timestamp Gate &<br/>Materiality Score"]
    B --> C["SQLite Queue<br/>(pending_analysis)"]
    C --> D["Outcome-Aware Analogues<br/>& Market Context<br/>(Strictly Point-in-Time)"]
    D --> E["Tiered AI Analysis<br/>(LLMRouter + DPAPI)"]
    E -->|"429 / Cooldown / Timeout"| F["deferred_cooldown<br/>(Backoff; No Retry Storm)"]
    E --> G["Structured EventTradeThesis<br/>(ENTER_NOW / WAIT / ABSTAIN)"]
    G -->|"Actionable Only"| H["4-AI Staged Committee<br/>(Challenge & Quorum)"]
    G -->|"ABSTAIN"| L["Forecast Evaluator<br/>(Missed-Opp Tracking)"]
    H -->|"APPROVE_FOR_MANUAL_REVIEW"| I["Paper Proposal<br/>(Paused / Manual Approval)"]
    H -->|"REJECT / ABSTAIN / DEFERRED"| L
    I --> J["Simulated Fill<br/>(Explicit Operator Click)"]
    J --> L["Post-Event Forecast Eval<br/>(Brier & Calibration)"]
```

---

## 3. Data Sources, Expanded Universe & Timestamp Precision

- **Universe (`entities.py`, `ingestion.py`):** Expanded from 22 to **50+ tracked instruments** spanning liquid NSE/India equities (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `SBIN.NS`, `LT.NS`, `WIPRO.NS`, `AXISBANK.NS`, `KOTAKBANK.NS`, `BAJFINANCE.NS`, `BHARTIARTL.NS`, `ITC.NS`, `HCLTECH.NS`, `SUNPHARMA.NS`, `MARUTI.NS`, `TATAMOTORS.NS`, `NTPC.NS`, `TITAN.NS`), US liquid equities & sector ETFs (`SPY`, `QQQ`, `DIA`, `IWM`, `XLF`, `XLK`, `XLE`, `SMH`, `AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `META`, `JPM`, `BAC`, `GS`, `XOM`, `CVX`, `AVGO`, `TSLA`, `UNH`, `LLY`, `COST`, `WMT`), plus Gold/Silver/Crude Oil/FX/Rates (`GC=F`, `SI=F`, `CL=F`, `EURUSD=X`, `USDINR=X`, `^TNX`).
- **Adapters (all isolated so one failure never halts others):**
  - `YahooEarningsAdapter` (historical EPS releases + denominator quality validation)
  - `YahooNewsAdapter` (rolling recent headlines, minute-exact UTC)
  - `GoogleNewsRSSAdapter` (dated public RSS queries; preserves `raw_published_at`)
  - `GDELTAdapter` (DOC 2.0 public dataset; degrades cleanly on timeout)
  - `NSEAnnouncementsAdapter` & `BSEAnnouncementsAdapter` (India corporate filings; degrade cleanly on HTTP block/403)
  - `SECEdgarAdapter` (official US SEC Form 8-K filings with acceptance UTC timestamp)
  - `CentralBankRSSAdapter` (official Federal Reserve & RBI monetary press releases)
- **Timestamp precision policy (critical defect fixed):**
  - Google News RSS emits PST/PDT midnight date-only `pubDate`s (`07:00`/`08:00 UTC`). All `07:00:00`/`08:00:00 UTC` RSS items are now tagged `timestamp_quality="date_only_ambiguous"` and `timestamp_precision="date_only"`, preserving `raw_published_at` verbatim.
  - Intraday metrics (`15m`, `1h`, `vwap_delta_pct`) are **never** computed for `date_only` events or missing intraday bars.
  - Exchange-aware DST/IST session alignment (`classify_market_session`: `Asia/Kolkata` `15:30 IST`, `America/New_York` `16:00 ET` DST-aware) is now enforced in **both** `EventReactionAnalyzer` AND `NewsEventBacktester`.

---

## 4. Database Schema v2 (`nt_schema_migrations`)

All upgrades are idempotent and preserve 100% of existing events, reactions, assessments, AI audit rows, backtest runs, and paper state:

| Table | Purpose |
|---|---|
| `nt_schema_migrations` | Tracks applied migration version (`2`) and backfill summary |
| `nt_events` | Normalized events + `raw_published_at`, `timestamp_precision`, `materiality_score`, `source_reliability`, `revision_of_event_id` |
| `nt_event_revisions` | Append-only link between original events and updates/corrections |
| `nt_source_reliability` | Rolling per-source ok/degraded/unavailable telemetry & score |
| `nt_intraday_bars` | Forward event-window `1m/5m/15m` OHLCV archive keyed by `(symbol, timeframe, ts_utc)` |
| `nt_reactions` | Causal pre-event context + `15m/1h/1d/3d/5d/10d/20d` & abnormal returns |
| `nt_analysis_queue` | Non-blocking `pending_analysis` / `deferred_cooldown` queue with backoff |
| `nt_event_theses` | Structured `EventTradeThesis` + immutable decision-time `evidence_snapshot_json` |
| `nt_committee_reviews` | Four-AI individual opinions, disagreements, risks, recommendation |
| `nt_forecast_evals` | Realized vs predicted outcome reconciliation, Brier score, calibration |
| `nt_ai_audit` / `nt_paper_*` | Full prompt/output audit & supervised paper ledger (preserved) |

---

## 5. AI Routing & Cooldown Resilience

Uses NexusTrade's existing `config/demo.yaml` and `LLMRouter` via `NewsLLMBridge`:

| Tier | Component | Configured Model (`config/demo.yaml`) | Behavior on Failure / 429 |
|---|---|---|---|
| **Tier 0** | Deterministic triage | Python metadata only | Never emits directional calls |
| **Tier 1** | Fast event screening | `openai/gpt-oss-20b` (fallback `openai/gemini-3.5-flash-lite`) | Marks `deferred_cooldown`, backs off |
| **Tier 2** | Deep thesis generation | `openai/gpt-oss-120b` (deep channel / `openai/nemotron-3-nano-30b-reasoning`) | Marks `deferred_cooldown`, backs off |
| **Tier 3** | 4-AI staged committee | `AICommittee` (`market_analyst`, `independent_critic`, `risk_reviewer`, `decision_reviewer`) | Respects `Retry-After`, quorum, cooldown skip |

---

## 6. Research Status & Retired Strategies

- **`E7_long_s5_h20_time10p` is formally RETIRED.** Phase 2/3 validation proved E7 carried negative beta-adjusted abnormal return (`-0.863%`/trade, cluster `t = -2.14`, `p = 0.0433`, daily Newey-West HAC alpha `-2.90%/yr`) and trailed matched-utilization `50/50` index + T-bill cash by `-9.45 pp`.
- **No AI predictive accuracy is claimed yet.** The 6 historical parsed LLM probes in SQLite were invalidated for pre-Phase-1 post-event leakage. Future validation **must** proceed in two stages:
  1. **Stage A (Prediction quality):** Chronological walk-forward & frozen OOS evaluation of `EventTradeThesis` forecasts via `forecast_eval.py` (directional accuracy on abnormal returns, `MAE`, `P10/P90` coverage, Brier score, priced-in accuracy, false positives, missed opportunities).
  2. **Stage B (Execution realism):** Only after Stage A shows statistically significant, cluster-adjusted abnormal edge — replay with realistic AI latency, `1×/2×/4×` market-specific costs (`US 10 bps`, `India 41 bps`), and gap-through-stop fills.

---

## 7. Safety Controls

- `paper_only = True`, `manual_approval_required = True`, `live_execution_enabled = False`.
- Account initializes `paused = True`.
- `propose_from_thesis_and_review()` rejects any proposal lacking `APPROVE_FOR_MANUAL_REVIEW` from the committee, missing/invalid stop-loss, exceeding `max_position_pct` or `max_stop_distance_pct`, or duplicating `(event_id, thesis_id)`.
- Kill switch cancels all `pending_approval` and `open` orders and blocks new approvals/resumes until explicitly reset.
- `reconcile_account()` validates `free_cash + open_cost_basis == initial_capital + realized_pnl`.

---

## 8. Known Limitations

1. **Free intraday history depth:** Historical `1m/5m/15m` archives are unavailable for 2021–2025; `capture_intraday_window()` archives forward event windows starting now.
2. **External endpoint availability:** `gdelt_doc_v2`, NSE, and BSE public endpoints may timeout or rate-limit depending on host IP/headers; all degrade cleanly without blocking other sources.
3. **Snippet length on RSS:** Google News RSS supplies title + publisher only; primary-source adapters (`SEC 8-K`, `NSE`, `BSE`, `Fed/RBI`) and earnings metadata provide richer factual text where reachable.
4. **Live FreeLLMAPI dependency:** Local gateway (`127.0.0.1:31415`) requires the DPAPI credential and upstream provider quota; events safely queue as `deferred_cooldown` during cooldowns.
