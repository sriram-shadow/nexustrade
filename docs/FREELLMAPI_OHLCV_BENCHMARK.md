# Parametric XAUUSD model benchmark

Research-only comparison of FreeLLMAPI model IDs on historical XAUUSD 15-minute OHLCV data. Numerical candles and indicators only; no images.

## Request design and safety

- Sends **one case per API request**, sequentially; no parallel calls and no retries.
- Default is 10 cases; use \`--case-count 100\` (or more) for a larger screen.
- Each request retains all 64 OHLCV bars and the same eight indicators, but encodes bars as compact positional rows `[open,high,low,close,volume]` instead of repeating JSON keys and per-bar timestamps. The case-level UTC timestamp remains; rows are chronological and market-closure gaps are omitted.
- Source numeric precision and volume values are preserved (including null volume); no bars or indicators are removed. The response cap is reduced to 256 tokens because the required output is one short JSON decision.
- Checkpoints each case. Re-running with the same normalized dataset and case count resumes only missing/unparsed cases.
- Each run is identified by a SHA-256 fingerprint of the normalized candle dataset plus the requested case count. Changing either starts a separate run and preserves the previous model record under `archived_runs`; it does not silently discard or mix completed results.
- `--rescan` explicitly archives the selected model's current run before starting over.
- Legacy case-count or dataset records are retained as archived runs rather than silently overwritten. Completed cases resume unless \`--rescan\` is supplied.
- The benchmark requires the exact same non-empty \`X-Routed-Via\` value on every case.
- If the route is missing or changes, the run stops immediately and is marked \`route_unknown\` or \`mixed_route\`; it is **not eligible for ranking**.
- This detects gateway fallback/routing changes; it does not force FreeLLMAPI to pin a route. Configure/pin the provider route in the gateway before running if possible.
- Historical schema-v2 results are preserved under \`legacy_results\`; they are not silently upgraded or ranked.
- Does not import or start NexusTrade runtime, agents, brokers, paper loop, or orders.

## Candidates and route selection

Prompt compression changes only the wire representation, not the 64-bar history, OHLCV fields, indicators, future horizon, labels, or scoring. Verify the actual input-token reduction from the provider's `usage.prompt_tokens` field; character count is only a rough size proxy.\n\nThe eight provisionally selected IDs are: qwen3.8-27b, qwen3.6-27b, qwen3.5-397b, gemini-3.5-flash, minimax-m3.1-flash, mistralaimistral-large-4-1t-a52b, llama-3.3-70b, and nemotron-3-nano-30b-reasoning. The shortlist is based on initial route/response checks only; benchmark performance has not yet been established.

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

Check compact prompt sizes without API calls (dry run sends zero API requests):

\`\`\`powershell
.\\.venv\\Scripts\\python.exe .\\scripts\\benchmark_freellmapi_ohlcv.py .\\gold_deriv_test2_clean.json --dry-run
\`\`\`

After pulling the updated branch, run the unit tests and dry run first. Then test one case and inspect `usage.prompt_tokens`; compare it with the earlier ~5,095-token request. Only continue if the prompt is materially smaller and the same route is verified.\n\nRun a 10-case initial screen for one candidate, pinning its observed route explicitly (repeat one model at a time):

\`\`\`powershell
.\\.venv\\Scripts\\python.exe .\\scripts\\benchmark_freellmapi_ohlcv.py .\\gold_deriv_test2_clean.json --models gemini-3.5-flash --case-count 100
\`\`\`

If interrupted or rate-limited, rerun the same command without \`--rescan\`; completed cases are skipped. Use \`--rescan\` only to intentionally reset that model's current-schema results and spend quota again. Old schema results remain preserved under \`legacy_results\`.

Repeat the command for each of the eight IDs, substituting the corresponding observed route listed above. Keep each invocation sequential; the checkpoint file resumes completed cases for that model/dataset/case-count combination. All results are exploratory historical diagnostics, not independent out-of-sample evidence or profitability claims. Even 10 evenly spaced cases can have overlapping lookbacks/outcome windows and must not be treated as independent observations.
