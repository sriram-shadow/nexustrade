# Parametric XAUUSD model benchmark

This separate research-only tool compares six FreeLLMAPI model IDs on historical XAUUSD 15-minute OHLCV data. It sends numerical candles and deterministic indicators only. No charts or images are sent.

## Request budget and safety

- Exactly one sequential Chat Completions request per model, containing all ten cases: at most six requests.
- No retry loop. By default, stop after a 429, 5xx, or connection error.
- Each model response is checkpointed before moving to the next model.
- Actual route (X-Routed-Via), fallback attempts, response model, usage, latency, and errors are recorded.
- Gateway-side fallback may still occur. Different requested IDs do not prove independent quotas.
- Does not import or start NexusTrade agents, runtime, risk, brokers, paper loop, or order execution.

## Six requested candidate IDs

1. qwen3.8-27b
2. claude-opus-4-5
3. claude-sonnet-4-5
4. claude-haiku-4-5
5. gemini-3.5-flash
6. huggingface-gemma-4-31b-claude-opus-distill-v2

These are requested IDs, not a guarantee that each currently routes to the provider implied by its name. Actual routing is recorded.

## Data and blind-test method

Use the local clean Deriv XAUUSD 15m JSON file, preferably gold_deriv_test2_clean.json. The loader accepts a top-level candle array or an object containing candles, bars, data, results, or ohlcv. Each candle needs timestamp, open, high, low, close, and optional volume. Long and short field names are accepted. Epoch seconds, epoch milliseconds, and ISO timestamps are supported.

The script sorts candles, deduplicates timestamps, rejects malformed OHLC, and requires enough history. It chooses ten evenly spaced decision points based only on the number of candles, never on future price outcomes. Each model sees the same 64 candles ending at each decision timestamp, plus EMA20, EMA50, RSI14, ATR14, directional movement values, and ATR percentage.

The evaluator separately holds the next 16 available candles after each decision point. The future close classifies the outcome as UP, DOWN, or FLAT: more than +0.15%, less than -0.15%, or otherwise. Daily market closures mean the horizon is 16 available bars, not necessarily four uninterrupted clock hours. Verify the source file is cleaned and its last candle is closed before running.

This is a small exploratory benchmark, not independent out-of-sample proof and not a profitability claim. Ten observations are not enough to establish durable model skill.

## Configure and run (PowerShell)

From the repository root, enter the key into the terminal environment:

~~~powershell
$env:NEXUS__LLM__FAST__API_KEY = Read-Host "Enter your FreeLLMAPI Static API Key"
~~~

First inspect the exact request without using any quota:

~~~powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --dry-run
~~~

Then run the six-model benchmark:

~~~powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json
~~~

The API key is read from the environment and never written to the results file. Keep it in your terminal; do not paste it into chat or commit it.

Results are saved after each model to ohlcv_model_benchmark\results.json. Re-running skips models already checkpointed. Use --rescan only when intentionally spending quota again. If a provider returns 429/5xx, the default run stops. Use --rescan after the provider resets. The --continue-after-error option explicitly allows continuing after a failure.

## Score

- 50%: decision matches the evaluator's UP/DOWN/FLAT outcome.
- 25%: risk-level geometry; stop and target must be on the correct side of entry, with full credit for reward/risk at least 1.5. NO_TRADE receives full geometry credit only when stop and target are null.
- 15%: confidence Brier score against whether the chosen action was correct.
- 10%: valid decision and confidence output.

The evaluator records per-case outcomes, returns, future favourable/adverse excursions, route metadata, and component scores. It does not judge rationale quality with another model. Treat the ranking as a screening result only.

## Model response format validation

The request now explicitly requires one JSON object only, with no markdown or surrounding prose, and includes a concrete schema example. The parser validates exactly ten case objects, requires Q01-Q10 exactly once, checks the decision and confidence types, and enforces null stop/target values for NO_TRADE or numeric stop/target values for BUY/SELL. The original raw response remains stored in `response_text` if parsing fails, so format failures can be diagnosed without losing the model's answer. This improves format compliance and prevents incomplete or malformed responses from receiving a score; it does not retry or make additional API calls.


## Rerun selected models only

Use \`--models\` with exact IDs to restrict a run. For a targeted rerun, combine it with \`--rescan\`. The rescan replaces only the selected model's saved record and preserves all other model records in \`results.json\`.

Example PowerShell commands (run separately so each model is isolated):

\`\`\`powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --models qwen3.8-27b --rescan
\`\`\`

Then, only after reviewing the first result:

\`\`\`powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --models claude-opus-4-5 --rescan
\`\`\`

Do not add \`--continue-after-error\` for these runs. Each command makes at most one model request. Gateway-side routing may still perform its configured failover attempts; the result records the actual route and fallback metadata. The other four candidates are not selected or contacted.
