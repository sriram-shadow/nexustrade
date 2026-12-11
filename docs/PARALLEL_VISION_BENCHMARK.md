# Parallel XAUUSD Vision Benchmark

This is a standalone research tool for comparing image-capable models through an
OpenAI-compatible API such as the local FreeLLMAPI gateway. It does not call
NexusTrade agents, brokers, order execution, or the paper-trading loop.

## Models and challenge set

The default pinned model remains `gemini-3.8-flash`. For gateway-managed
selection and failover, pass `--models auto`. FreeLLMAPI restricts image
requests to vision-capable routes in its active fallback chain. The retired
`llama-3.2-90b-vision` and currently unusable `nemotron-3.5-super-vl` routes
are not explicitly selected by this runner.

`qwen2.5-vl-72b` remains available as an explicitly selectable model. Auto
routing uses the FreeLLMAPI dashboard's active fallback chain; verify that its
enabled chain contains only models/routes you want to test for vision.

Each selected model analyses the same five historical chart snapshots: 1, 3,
5, 8, and 10. Each image contains exactly 100 visible XAUUSD 15-minute candles
ending at the configured decision timestamp. No candles after that timestamp
are placed in the image or sent in the request.

For a pinned model, the returned `model` must match the requested model ID
(or a provider-prefixed form). For `auto`, a different actual model is expected
and accepted. The runner records the response model, `X-Routed-Via` provider/model,
and `X-Fallback-Attempts` response header when supplied by FreeLLMAPI.

## Install

The script uses the project's existing `httpx` dependency and optional
Matplotlib for chart rendering:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
```

## Run from the repository root

Set the FreeLLMAPI key in the current PowerShell session. Do not put the key in
the command line or commit it:

```powershell
$secureKey = Read-Host "Enter your FreeLLMAPI API key" -AsSecureString
$env:FREE_LLM_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
```

Run the pinned Gemini benchmark:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_parallel_vision_benchmark.py .\gold_deriv_test2_clean.json
```

Run through FreeLLMAPI Auto instead:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_parallel_vision_benchmark.py .\gold_deriv_test2_clean.json --models auto --workers 1 --output-dir vision_auto_test
```

This submits one chart at a time. Auto may choose a different vision model for
each chart and may internally retry/fail over between routes. The runner logs
the route metadata returned by the gateway; it does not itself choose a
replacement model.

Defaults:

- API base: `http://127.0.0.1:31415/v1`
- One concurrent model worker (models run sequentially)
- Five charts per selected model, processed sequentially
- One retry for a transient timeout, rate limit, or upstream 5xx response
- Request timeout: 75 seconds

To include Qwen after its provider cooldown clears:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_parallel_vision_benchmark.py .\gold_deriv_test2_clean.json --models gemini-3.8-flash,qwen2.5-vl-72b --workers 1
```

You can select other model IDs with `--models`. Catalogue presence alone
does not guarantee that a provider route supports images. Increase
`--workers` only after confirming the selected routes can handle concurrent
requests.

## Results and restart behaviour

The script writes:

- `vision_parallel_test/charts/chart_XX.png` — shared chart images
- `vision_parallel_test/<model-id>/predictions.json` — separate checkpointed
  results for each model
- `vision_parallel_test/summary.json` — final worker summary

Each successful result is written atomically immediately after the response.
Restarting the script skips successful predictions and retries failed charts.
A pinned-model mismatch is preserved and not treated as a valid prediction.
Auto results are saved as successful when the gateway returns an actual model
or route. Provider errors are recorded per chart. Auto route telemetry is
captured in `actual_model`, `provider`, `routed_via`, and
`fallback_attempts`; availability of these fields depends on gateway headers.

## Research limitations

This is a small exploratory image-reading benchmark, not proof of trading
edge. Five charts are not statistically meaningful. The models see rendered
candlestick images, not raw OHLC arrays, and their output is not evaluated
against future outcomes by this runner. Keep predictions blind until all
responses have been collected, then evaluate all models on the same future
windows with a consistent scoring method.

A provider cooldown may last much longer than the script's single retry. Wait
for the provider's reset rather than repeatedly rerunning the benchmark. No
live or paper orders are created by this script.
