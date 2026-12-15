# Parametric XAUUSD model benchmark

Research-only comparison of FreeLLMAPI model IDs on historical XAUUSD 15-minute OHLCV data. Numerical candles and indicators only; no images.

## Request design and safety

- Sends **one case per API request**, not ten cases in one large prompt.
- Each request contains one 64-candle history plus indicators (typically several thousand characters rather than ~63,000).
- Ten requests per model, sequentially. No parallel calls and no retry loop.
- Checkpoints every case. An interrupted or rate-limited run resumes at the first uncompleted case unless `--rescan` is supplied.
- Records route/fallback metadata separately for every case.
- Stops after 429, 5xx, or connection failure by default.
- Gateway-side fallback may still occur. The requested model ID does not guarantee the actual serving model.
- Does not import or start NexusTrade runtime, agents, brokers, paper loop, or orders.

## Candidates and route selection

The six requested IDs remain: qwen3.8-27b, claude-opus-4-5, claude-sonnet-4-5, claude-haiku-4-5, gemini-3.5-flash, and huggingface-gemma-4-31b-claude-opus-distill-v2.

Use the existing Model Discovery Scanner checkpoint as the first filter: prefer IDs that previously returned a successful text response, then verify the actual route in this benchmark. The discovery scan proves only that a small text prompt responded; it does not prove OHLCV reasoning quality or that a branded alias reached the branded model. Claude aliases that route to OVH/Qwen/Groq are not evidence of Claude service.

## Data and blind-test method

Use the local clean Deriv XAUUSD 15m JSON file, preferably `gold_deriv_test2_clean.json`. The loader accepts a top-level candle list or an object containing candles/bars/data/results/ohlcv. It sorts, deduplicates, validates OHLC, and supports epoch seconds/milliseconds and ISO timestamps. Verify the final source candle is closed.

Ten decision points are evenly spaced based only on dataset length. Each case contains the same 64-candle lookback and EMA20, EMA50, RSI14, ATR14, directional movement and ATR% indicators. The evaluator separately holds the next 16 available bars; UP/DOWN/FLAT labels use a ±0.15% close-change threshold. Future data is never sent to the model.

## Run (PowerShell)

Set the key in the terminal environment (do not paste it into chat):
```powershell
$env:NEXUS__LLM__FAST__API_KEY = Read-Host "Enter your FreeLLMAPI Static API Key"
```

Check prompt sizes without API calls:
```powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --dry-run
```

Run only a selected candidate:
```powershell
.\.venv\Scripts\python.exe .\scripts\benchmark_freellmapi_ohlcv.py .\gold_deriv_test2_clean.json --models gemini-3.5-flash
```

If interrupted or rate-limited, rerun the same command without `--rescan`; completed cases are skipped and only missing cases are requested. Use `--rescan` only to intentionally discard that model's saved case results and spend quota again. Other model records are preserved.

## Scoring and interpretation

The original scoring weights remain: 50% action accuracy, 25% risk-level geometry, 15% confidence calibration, 10% valid output. Missing/invalid cases count as misses in the aggregate score. Per-case routes and raw responses are retained.

This is an exploratory ten-case screen, not independent out-of-sample evidence or a profitability claim. A model is eligible for ranking only when all ten cases parse successfully and the actual serving route is identified and acceptable.