# FreeLLMAPI model discovery

This standalone utility checks which model IDs exposed by a local FreeLLMAPI
OpenAI-compatible gateway respond to a small request. It does not import or
start NexusTrade runtime, agents, broker, risk, or execution code.

## Safety and request policy

- Requests are sequential (one HTTP connection at a time).
- One attempt per model per stage; there are no retries.
- Results are atomically checkpointed after every model.
- Existing model/stage results are skipped on later runs unless `--rescan` is given.
- The initial text scan is capped at 50 new models by default. Use
  `--max-models 0` only when intentionally scanning the full ready catalogue.
- HTTP 429, 503, 404/410, timeouts, empty responses, and successful responses
  are recorded separately. A rate limit or service error is inconclusive, not
  proof that a model is incapable.
- A successful Auto-routed request proves the requested model ID responded
  through the gateway; `X-Routed-Via` is recorded to identify the actual
  serving route when the gateway provides it. Multiple model IDs routed to the
  same provider do not count as independent provider capacity.

## Configure

Use the same FreeLLMAPI Static API Key already configured for NexusTrade.
Do not paste the key into source files or commit it.

PowerShell:

```powershell
$env:NEXUS__LLM__FAST__API_KEY = "your-existing-key"
.\.venv\Scripts\python.exe scripts\discover_freellmapi_models.py
```

The script defaults to `http://127.0.0.1:31415/v1`. Override with
`--base-url` or `FREELLMAPI_BASE_URL` if needed.

## First pass: text smoke test

The script requests `/models?execution_status=ready`, deduplicates and sorts
the model IDs, then sends each selected model a tiny prompt asking for
`HELLO_OK`. It records response status, exact-match result, actual route,
fallback attempts, response model, HTTP status, latency, and a short response
or error excerpt.

Default: at most 50 new model IDs per invocation. Results are saved to
`vision_model_discovery/results.json`. Run it again to continue with the next
unseen IDs; previously tested model IDs are skipped.

To scan every currently ready model in one run:

```powershell
.\.venv\Scripts\python.exe scripts\discover_freellmapi_models.py --max-models 0
```

## Second pass: vision smoke test

Text success does not prove image support. Create a plain text file with one
candidate model ID per line (for example, `vision_candidates.txt`), then run:

```powershell
.\.venv\Scripts\python.exe scripts\discover_freellmapi_models.py --vision-models-file vision_candidates.txt
```

Each listed model receives one image request, separately from its text test.
The default image is a small public Wikimedia example image; override it with
`--image-url` if necessary. Vision results are saved in the same checkpoint
file and are also skipped on subsequent runs.

## Interpreting results

- `responded`: non-empty completion received.
- `exact_match`: response exactly matched the requested token.
- `rate_limited`: HTTP 429; inconclusive.
- `service_unavailable`: HTTP 5xx; inconclusive.
- `not_found_or_retired`: HTTP 404/410; model ID is not usable on this route.
- `empty_response`: HTTP success but no text content.
- `connection_error`: timeout or transport failure.

Count distinct provider routes from `routed_via`, not model IDs. If no route
header is present, provider independence remains unknown. Auto routing may
select the same provider for multiple models; this scan does not alter provider
configuration or pin a model to a provider.
