# Multi-market opportunity scanner and multi-model trading committee

## What this build is intended to do

NexusTrade has two separate research stages:

1. **Opportunity scanner:** scan configured symbols and selected chart timeframes using closed OHLCV candles. The deterministic screen rejects weak or stale setups and ranks candidates.
2. **AI trading committee:** send only the strongest candidates to four independently configured AI analysts, a deterministic momentum baseline, and a separate review chair.

The scanner is not an order generator. It does not start the trading loop, call the risk engine, read a broker account, create signals in runtime state, queue orders, or call any order endpoint. A future paper trade must still pass the existing risk and manual-approval path.

## Current configured universe

The scanner reads symbols from `config/demo.yaml`, not from a hard-coded second watchlist:

- US equities: AAPL, MSFT, GOOGL, TSLA, NVDA
- India equities: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, ICICIBANK.NS
- FX: EURUSD=X, GBPUSD=X, USDJPY=X, AUDUSD=X
- International spot gold: XAUUSD=X
- MCX: intentionally empty until an exact active contract and a working MCX market-data provider are configured

Supported timeframes in this first scanner release are 15m, 1h and 4h. The scanner can check up to 20 configured symbols in one request. Provider failures are isolated per symbol/timeframe so one unavailable feed does not discard all other results.

Only closed candles are used. The latest closed candle must be no more than 24 hours old for 15m, 48 hours for 1h, or 96 hours for 4h. Scheduled overnight/weekend/session closures are not automatically treated as missing candles because this first version does not contain exchange calendars. Results explicitly disclose that limitation. Provider OHLC validation still applies.

The heuristic screen checks EMA20/EMA50 trend, RSI14, ATR14, pullback/retest and prior-20-candle breakout conditions. Its 0-100 score is a ranking heuristic, **not a probability** and not evidence of a profitable strategy.

The scanner screens the full selected universe, then sends only the top 1-3 candidates (default 2) to the AI committee. This caps LLM requests instead of sending every symbol to every model.

## Four independent AI analysts

The demo config now has four enabled persona agents with four distinct requested model IDs:

| Analyst role | Requested FreeLLMAPI model | Output cap |
|---|---|---:|
| Macro / market regime | `openai/llama-3.3-70b` | 512 |
| Risk / inversion | `openai/minimax-m3.1-flash` | 384 |
| Technical analysis | `openai/qwen3.8-27b` | 768 |
| Market structure | `openai/qwen3.6-27b` | 512 |

There is also a deterministic Python momentum baseline. It is not counted as an AI analyst. The review chair uses the shared fast-channel Qwen 3.8 model and is not counted as a fifth independent analyst.

Four additional analyst slots are configured but disabled as backups until qualification selects them:

| Backup role | Requested model |
|---|---|
| Volatility | `openai/qwen3.5-397b` |
| Liquidity / market quality | `openai/gemini-3.5-flash` |
| Macro context | `openai/mistralaimistral-large-4-1t-a52b` |
| Trade quality | `openai/nemotron-3-nano-30b-reasoning` |

This gives eight distinct configured model candidates: four active analyst slots and four disabled backups. The two-case screen tests all eight; after the deeper benchmark, the best four can be assigned to the active roles. Do not enable a backup merely because it responds.

These four are **qualification candidates**, not certified working models. Earlier basic connectivity tests are not sufficient proof of chart-analysis quality. In particular, the prior synthetic test had a MiniMax response-format failure, and Qwen 3.6 did not return the exact basic compliance string. The four-model committee must therefore be tested before its results are trusted.

The persona parser now requires a valid direction, numeric finite confidence in [0,1], and non-empty reasoning. A malformed response is explicitly marked as a failed analyst and cannot masquerade as a HOLD vote.

## Committee gate

For a candidate to be labelled `TRADE_SETUP`, all of the following must be true:

1. All four AI analysts returned valid structured opinions.
2. All four AI analysts agree on BUY or all four agree on SELL.
3. The deterministic momentum baseline agrees with that same direction.
4. The separate review chair returns the same direction and explicitly chooses `TRADE_SETUP`.

Any failed model, disagreement, unavailable review, HOLD, or malformed response results in `NO_TRADE`. This is intentionally conservative. The LLM confidence values are self-reported and are not calibrated probabilities.

The weighted-confidence aggregator is retained as a diagnostic summary. It is not described as a debate or as proof of consensus. The report lists every analyst opinion and distinguishes valid and failed agents.

## Dashboard and API

Start the backend and dashboard using the existing project commands. Open the Streamlit page **NexusTrade Opportunity Scanner**.

The page allows market, symbol, timeframe and candidate-limit selection. It supports both one-shot scans and a background monitor. The monitor defaults to a 15-minute interval, reviews at most one candidate per cycle by default, and runs independently of the trading loop. It continues if the dashboard page is closed, but it is process-local and stops when the backend restarts. The stop control cancels an in-progress research scan. Initialize the paper runtime first; initialization does not start the trading loop.

API endpoint:

- `POST /opportunities/scan-watchlist` — one-shot scan
- `POST /opportunities/monitor/start` — start continuous background scanning
- `POST /opportunities/monitor/stop` — cancel the background scanner
- `GET /opportunities/monitor/status` — inspect scan count and latest result
- Body example:

```json
{
  "symbols": ["XAUUSD=X", "AAPL", "EURUSD=X"],
  "timeframes": ["15m", "1h", "4h"],
  "max_candidates": 2
}
```

An empty symbols array means all symbols in the active configured watchlist. Symbols not in the configured watchlist are rejected.

## FreeLLMAPI candidate qualification

The eight candidate IDs and their expected `X-Routed-Via` identities are stored in `config/freellmapi_candidate_routes.json`. These are based on the earlier route observations; the live test must confirm them again. A requested model alias is not proof of the actual serving model. The Nemotron candidate previously routed to an Omni model alias; inspect the recorded route and response model before attributing results to the requested model name.

The benchmark sends numerical OHLCV only—no images. It records:

- HTTP status and response state (including rate limits and provider errors)
- actual `X-Routed-Via` and fallback-attempt headers
- response model identity
- provider token usage when supplied (`prompt_tokens`, `completion_tokens`, `total_tokens`)
- latency
- strict JSON/schema validity
- directional accuracy on BUY/SELL calls, trade participation and NO_TRADE rate
- valid stop/target geometry, reward/risk and directional confidence Brier score

No retries are made. Requests are sequential, with a delay between requests and models. Each completed case is checkpointed. The API key is read from the terminal environment and is not written to the result file.

### Stage 1: two-case qualification screen across all eight models

Use the local clean gold history file already created for this project:

```powershell
$env:NEXUS__LLM__FAST__API_KEY = Read-Host "Enter your FreeLLMAPI Static API Key"
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --case-count 2 --continue-after-error --output .nexustrade\model_qualification_screen.json
```

This is 16 individual requests in sequence at most (two per candidate). A provider failure stops that model's remaining cases but does not prevent the other candidates from being attempted. The output preserves route, response, token and latency details.

Two cases are only a connectivity/format/numerical smoke screen. They are **not enough to rank a model**. The runner marks completed two-case results `screened_insufficient_sample`, not ranking-eligible.

### Stage 2: deeper blind comparison for the best four

After inspecting Stage 1, select the four candidates that returned valid numerical JSON on the expected route. Example command (replace IDs with the four that actually pass):

```powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --models qwen3.8-27b,llama-3.3-70b,minimax-m3.1-flash,qwen3.6-27b --case-count 10 --continue-after-error --output .nexustrade\model_qualification_full.json
```

Only complete runs with the exact expected route and at least 10 cases are marked ranking-eligible. Ten cases are still a preliminary sample; this dataset has overlapping windows and is not independent out-of-sample proof. A later validation should use a genuinely separate time period and realistic spread, commission and slippage assumptions.

The script defaults to the local FreeLLMAPI gateway at `http://127.0.0.1:31415/v1`. Override with `FREELLMAPI_BASE_URL` if the local gateway address changes. Never put the API key in YAML, source code, command history or chat.

## Test commands

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_persona_agent_model_overrides.py tests\unit\test_benchmark_freellmapi_ohlcv.py tests\unit\test_watchlist_opportunity_committee.py -q
.\.venv\Scripts\python.exe -m pytest tests\ -q
```

## Qualification and safety status

This branch is a test-ready implementation, not a claim that the models are already reliable or that the strategy is profitable. The model qualification calls require the user's local FreeLLMAPI gateway and key; GitHub CI cannot reach a gateway bound to the user's `127.0.0.1`.

Keep the project paper-only. Do not enable live execution. A heuristic candidate, an AI committee agreement, a high model confidence, or a positive small-sample backtest is never permission to place a real-money order.
