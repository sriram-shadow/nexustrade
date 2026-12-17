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

The three personas are separate agents with different prompts, but they are
**not automatically separate models**. Without an override, each uses the
shared `llm.fast` model. This is intentional as a baseline, not the final
multi-model allocation.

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

Earlier discovery screening found three candidates that returned the exact
simple compliance response: Qwen 3.8 27B, Llama 3.3 70B and MiniMax M3.1 Flash.
That is only a basic connectivity/instruction-following screen; none should be
described as numerically qualified until it completes the OHLCV benchmark on
the expected upstream route. The first Qwen chart benchmark was interrupted
by an upstream rate-limit/provider error after two cases.

## Data and review fixes

- Persona prompts now receive a flat indicator object for the most recently
  timestamped timeframe, matching the template contract.
- Buffett- and Munger-inspired roles are reframed for tradable gold prices;
  prompts prohibit unsupported historical-high and macro-catalyst claims.
- The synthetic chart computes SMA, EMA, RSI and ATR from the exact same
  64 OHLCV bars. The report uses those computed values rather than unrelated
  hand-entered indicators.
- The harness runs each initial agent sequentially to avoid a request burst.
- A separate review request receives all four opinions, including opinions
  excluded by the configured confidence threshold. The report lists which
  signals the aggregator included and excluded.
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
