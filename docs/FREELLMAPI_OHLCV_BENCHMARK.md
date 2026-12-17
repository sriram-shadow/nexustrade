# Parametric XAUUSD model benchmark

Research-only comparison of FreeLLMAPI model IDs on historical XAUUSD 15-minute OHLCV data. Numerical candles and indicators only; no images.

## Request design and safety

- Sends **one case per API request**, sequentially; no parallel calls and no retries.
- Default is 10 cases; use \`--case-count 100\` (or more) for a larger screen.
- Each request contains one 64-candle history plus indicators.
- Checkpoints each case. Completed cases resume unless \`--rescan\` is supplied.
- The benchmark requires the exact same non-empty \`X-Routed-Via\` value on every case.
- If the route is missing or changes, the run stops immediately and is marked \`route_unknown\` or \`mixed_route\`; it is **not eligible for ranking**.
- This detects gateway fallback/routing changes; it does not force FreeLLMAPI to pin a route. Configure/pin the provider route in the gateway before running if possible.
- Historical schema-v2 results are preserved under \`legacy_results\`; they are not silently upgraded or ranked.
- Does not import or start NexusTrade runtime, agents, brokers, paper loop, or orders.

## Candidates and route selection

The six requested IDs remain: qwen3.8-27b, claude-opus-4-5, claude-sonnet-4-5, claude-haiku-4-5, gemini-3.5-flash, and huggingface-gemma-4-31b-claude-opus-distill-v2.

The requested ID is not proof of the serving model. The recorded \`X-Routed-Via\` value is the actual route identity used for eligibility. A stable route may still be an alias to a different model; inspect the recorded provider/model before attributing results to a branded model. Results are comparable only when the actual route is the same intended model/provider.

## Data and blind-test method

Use the local clean Deriv XAUUSD 15m JSON file, preferably \`gold_deriv_test2_clean.json\`. The loader accepts a top-level candle list or an object containing candles/bars/data/results/ohlcv. It sorts, deduplicates, validates OHLC, and supports epoch seconds/milliseconds and ISO timestamps. Verify the final source candle is closed.

Cases are evenly spaced based only on dataset length. Each case contains the same 64-candle lookback and EMA20, EMA50, RSI14, ATR14, directional movement and ATR% indicators. The evaluator separately holds the next 16 available bars; UP/DOWN/FLAT labels use a ±0.15% close-change threshold. Future data is never sent to the model.

## Scoring

- **Directional accuracy** = correct BUY/SELL decisions divided by all BUY/SELL decisions. NO_TRADE is excluded from this denominator.
- **Trade participation** = BUY/SELL decisions divided by all cases.
- **NO_TRADE count/rate**, directional trade count, correct/wrong counts, risk-level validity and directional confidence calibration are reported separately.
- There is no composite score. A tiny number of trades cannot look artificially strong without its sample size being visible.
- A model is ranking-eligible only when every requested case parsed and all cases used the explicitly verified expected route.

## Run (PowerShell)

Set the key in the terminal environment (do not paste it into chat):

\`\`\`powershell
$env:NEXUS__LLM__FAST__API_KEY = Read-Host "Enter your FreeLLMAPI Static API Key"
\`\`\`

Check prompt sizes without API calls:

\`\`\`powershell
.\\.venv\\Scripts\\python.exe .\\scripts\\benchmark_freellmapi_ohlcv.py .\\gold_deriv_test2_clean.json --dry-run
\`\`\`

Run a 100-case screen for one candidate:

\`\`\`powershell
.\\.venv\\Scripts\\python.exe .\\scripts\\benchmark_freellmapi_ohlcv.py .\\gold_deriv_test2_clean.json --models gemini-3.5-flash --case-count 100
\`\`\`

If interrupted or rate-limited, rerun the same command without \`--rescan\`; completed cases are skipped. Use \`--rescan\` only to intentionally reset that model's current-schema results and spend quota again. Old schema results remain preserved under \`legacy_results\`.

All results are exploratory historical diagnostics, not independent out-of-sample evidence or profitability claims. With a limited history, a 100-case sample will contain overlapping lookbacks/outcome windows and must not be treated as 100 independent observations.
