# Four-agent XAUUSD analysis test

This harness is analysis-only and uses synthetic OHLCV. It does not start the
trading loop, call the risk engine, broker, or order endpoints, or queue orders.

## Current agent design

The current demo configuration enables three LLM persona agents plus one
deterministic Python control:

| Agent | Responsibility | Execution |
|---|---|---|
| Warren Buffett persona | Macro/regime and patient trend assessment for gold | LLM |
| Charlie Munger persona | Inversion, trade failure modes and risk assessment | LLM |
| Technical Analyst | Price action and indicator confluence | LLM |
| Momentum Baseline | Simple moving-average momentum control | Deterministic Python |

The three personas are separate agents with different prompts and now have
separate initial model assignments in `config/demo.yaml`:

| Agent | Configured candidate model |
|---|---|
| Warren Buffett / macro regime | `openai/llama-3.3-70b` |
| Charlie Munger / risk inversion | `openai/minimax-m3.1-flash` |
| Technical Analyst | `openai/qwen3.8-27b` |
| Momentum Baseline | Deterministic Python; no LLM |

These are three different configured AI models plus one deterministic
baseline. The assignments passed the earlier basic HELLO_OK screen, but they
are not yet qualified for numerical chart accuracy. The harness disables
fallbacks for explicitly overridden agents so one model cannot silently
masquerade as another. The separate review chair currently uses the shared
fast-channel model (Qwen 3.8 27B).

## Per-agent model routing

The runtime now passes each enabled agent's existing `llm_override` config to
the LLM router. Example syntax (use only after a model has passed the
FreeLLMAPI route and numerical-chart qualification):

```yaml
agents:
  enabled:
    - name: warren_buffett
      source: ai_hedge_fund
      enabled: true
      llm_override:
        model: "openai/<gateway-model-id>"
        temperature: 0.2
    - name: charlie_munger
      source: ai_hedge_fund
      enabled: true
      llm_override:
        model: "openai/<different-gateway-model-id>"
        temperature: 0.2
    - name: technical_analyst
      source: ai_hedge_fund
      enabled: true
      llm_override:
        model: "openai/<third-gateway-model-id>"
        temperature: 0.1
```

The override is a LiteLLM parameter override. The configured fast channel's
gateway URL and API key remain in effect unless explicitly overridden. Do not
copy API keys into YAML or commit them.

Earlier discovery screening found these three candidates returned the exact
simple compliance response: Qwen 3.8 27B, Llama 3.3 70B and MiniMax M3.1 Flash.
That is only a basic connectivity/instruction-following screen; none should be
described as numerically qualified until it completes the OHLCV benchmark and
the actual upstream route is confirmed. The first Qwen chart benchmark was
interrupted by an upstream rate-limit/provider error after two cases.

## Data and review fixes

- Persona prompts now receive a flat indicator object for the most recently
  timestamped timeframe, matching the template contract.
- Buffett- and Munger-inspired roles are reframed for tradable gold prices;
  prompts prohibit unsupported historical-high and macro-catalyst claims.
- The synthetic chart computes SMA, EMA, RSI and ATR from the exact same
  64 OHLCV bars. The report uses those computed values rather than unrelated
  hand-entered indicators.
- The harness runs each initial agent sequentially to avoid a request burst.
- Persona parsing scans for complete nested JSON objects and preserves a
  bounded raw-response excerpt when parsing fails.
- The MiniMax risk analyst is instructed to return concise JSON and has a
  smaller output-token budget.
- A separate review request receives all four records, but failed or
  unparsable agents are explicitly marked as non-votes. The review status is
  `partial` whenever any agent fails; it cannot claim a valid four-agent
  consensus. The report lists aggregator inclusions and exclusions.
- The review chair receives the latest five OHLC candles so it can check
  specific price-action claims rather than relying only on indicator summaries.
- The review request currently uses the configured fast-channel model unless
  separately routed in a future change. It is a review stage, not evidence of
  four different model providers.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_persona_agent_model_overrides.py -q
.\.venv\Scripts\python.exe .\scripts\test_four_agent_synthetic_chart.py
```

A successful run must return all configured agents, parse every agent response,
and produce a valid structured review. This synthetic exercise is not evidence
of profitability and must not be used to enable live trading.
