# Parallel XAUUSD Vision Benchmark

This is a standalone research tool for comparing image-capable models through an
OpenAI-compatible API such as the local FreeLLMAPI gateway. It does not call
NexusTrade agents, brokers, order execution, or the paper-trading loop.

## Models and challenge set

The default benchmark runs three independent model workers concurrently:

- \`qwen2.5-vl-72b\`
- \`llama-3.2-90b-vision\`
- \`nemotron-3.5-super-vl\`

Each worker analyses the same five historical chart snapshots: 1, 3, 5, 8, and
10. Each image contains exactly 100 visible XAUUSD 15-minute candles ending at
the configured decision timestamp. No candles after that timestamp are placed
in the image or sent in the request.

The model IDs are gateway catalogue candidates. A successful API response is
counted only when the returned \`model\` field matches the requested model ID
(or a provider-prefixed form of it). A different returned model is saved as
\`model_mismatch\`, not counted as a valid prediction.

## Install

The script uses the project's existing \`httpx\` dependency and optional
Matplotlib for chart rendering:

\`\`\`powershell
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
\`\`\`

## Run from the repository root

Set the FreeLLMAPI key in the current PowerShell session. Do not put the key in
the command line or commit it:

\`\`\`powershell
$secureKey = Read-Host "Enter your FreeLLMAPI API key" -AsSecureString
$env:FREE_LLM_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
\`\`\`

Run the benchmark against the local exported candle file:

\`\`\`powershell
.\.venv\Scripts\python.exe .\scripts\run_parallel_vision_benchmark.py .\gold_deriv_test2_clean.json
\`\`\`

Defaults:

- API base: \`http://127.0.0.1:31415/v1\`
- Concurrent model workers: 3 (one worker per model)
- Five charts per model, processed sequentially within that model's worker
- One retry for a transient timeout, rate limit, or upstream 5xx response
- Request timeout: 75 seconds

To change concurrency or output location:

\`\`\`powershell
.\.venv\Scripts\python.exe .\scripts\run_parallel_vision_benchmark.py .\gold_deriv_test2_clean.json --workers 2 --output-dir .\vision_parallel_test
\`\`\`

A worker that finishes releases its executor slot; any additional models added
to the model list will be started from the queue automatically. With the
default three-model list and three workers, all three start together.

## Results and restart behaviour

The script writes:

- \`vision_parallel_test/charts/chart_XX.png\` — shared chart images
- \`vision_parallel_test/<model-id>/predictions.json\` — separate checkpointed
  results for each model
- \`vision_parallel_test/summary.json\` — final worker summary

Each successful result is written atomically immediately after the response.
Restarting the script skips successful predictions and retries failed charts.
A model mismatch is preserved and not treated as a valid prediction. Provider
errors are recorded per chart; one worker's failure does not stop the others.

The script does not silently switch a request to another model. It records the
actual returned model so fallback or routing mismatches cannot be mistaken for
the requested model's performance.

## Research limitations

This is a small exploratory image-reading benchmark, not proof of trading
edge. Five charts are not statistically meaningful. The models see rendered
candlestick images, not raw OHLC arrays, and their output is not evaluated
against future outcomes by this runner. Keep predictions blind until all
responses have been collected, then evaluate all models on the same future
windows with a consistent scoring method.

Concurrent requests may trigger provider rate limits. Reduce \`--workers\` to
1 or 2 if the gateway reports repeated cooldowns. No live or paper orders are
created by this script.
