# Four-model XAUUSD committee

This note describes the current test harness. The broader multi-market scanner,
four-model committee and qualification workflow are documented in
docs/MULTI_MODEL_OPPORTUNITY_SYSTEM.md.

## Analyst allocation

The current demo configuration enables four distinct AI personas:

| Role | Requested model |
|---|---|
| Macro / market regime | openai/llama-3.3-70b |
| Risk / inversion | openai/minimax-m3.1-flash |
| Technical analysis | openai/qwen3.8-27b |
| Market structure | openai/qwen3.6-27b |

A deterministic Python momentum baseline is a fifth, non-AI control. The review
chair uses the shared fast-channel Qwen 3.8 model and is not counted as an
independent AI analyst.

These assignments are qualification candidates only. Previous basic HELLO_OK
responses do not prove numerical chart-analysis skill. MiniMax had a response
format failure in an earlier synthetic run, and Qwen 3.6 did not return the
exact basic compliance response. The full candidate qualification must pass
before any model is trusted.

## Parser and consensus safeguards

- Persona prompts receive flat indicators for the latest timestamped timeframe.
- Each persona can use a separate LLM model override.
- Explicitly overridden agents do not silently fall back to another model.
- The response parser requires direction, finite confidence in [0,1], and
  non-empty reasoning. Malformed responses are flagged and excluded from votes.
- A failed agent is not a HOLD vote and cannot be described as agreeing.
- The deterministic baseline is reported separately from the four AI analysts.
- The weighted-confidence aggregator is a diagnostic vote, not a debate.
- A separate review-chair request receives the opinions and chart evidence.
- The review chair is not a fifth independent model.

## Research-only safety

The synthetic chart test does not start the trading loop, call the risk engine,
call the broker, or create/queue orders. The multi-market opportunity scanner
also does not create orders. Existing paper-only and manual-approval protections
remain unchanged.

A valid four-model committee result is not evidence of profitability and is not
permission to enable live trading.

## Qualification

Use the eight-model two-case screen, then the deeper blind benchmark for the
best four. Follow the commands and limitations in
docs/MULTI_MODEL_OPPORTUNITY_SYSTEM.md.
