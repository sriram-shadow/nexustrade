"""Run the real four-agent analysis pipeline on a consistent synthetic XAUUSD chart.

Analysis-only: no market-data fetch, trading loop, risk engine, broker or order API.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

from nexustrade.agents.adapters.ai_hedge_fund import AIHedgeFundAgentGroup
from nexustrade.agents.aggregator import SignalAggregator
from nexustrade.agents.executor import AgentExecutor
from nexustrade.agents.prompt_loader import PromptLoader
from nexustrade.core.config import load_config
from nexustrade.core.models import MarketContext, OHLCV, PortfolioState, TechnicalIndicators
from nexustrade.llm.router import LLMRouter
from nexustrade.runtime.paper_loop import _MomentumBaselineAgent


def _ema(values: list[float], period: int) -> float:
    alpha = 2.0 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def _rsi(values: list[float], period: int = 14) -> float:
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    sample = changes[-period:]
    gains = mean([max(change, 0.0) for change in sample])
    losses = mean([max(-change, 0.0) for change in sample])
    if losses == 0:
        return 100.0 if gains else 50.0
    return 100.0 - (100.0 / (1.0 + gains / losses))


def build_synthetic_context() -> MarketContext:
    """Create 64 bullish-trend bars and calculate indicators from those bars."""
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    closes = [
        3600.0 + index * 0.45 + 4.0 * math.sin(index * 0.8)
        for index in range(64)
    ]
    # Finish with a modest three-bar dip and a small recovery, rather than
    # forcing five consecutive up-closes that create an extreme RSI reading.
    closes[-5:] = [closes[-6] + 0.4, closes[-6] - 0.1,
                   closes[-6] - 0.7, closes[-6] - 0.2, closes[-6] + 0.4]
    bars: list[OHLCV] = []
    for index, close in enumerate(closes):
        previous = closes[index - 1] if index else close - 0.8
        open_price = previous
        high = max(open_price, close) + 1.4
        low = min(open_price, close) - 1.4
        bars.append(OHLCV(
            timestamp=now - timedelta(minutes=15 * (len(closes) - index)),
            open=round(open_price, 4), high=round(high, 4),
            low=round(low, 4), close=round(close, 4),
            volume=1000.0 + index * 5, symbol="XAUUSD=X",
            timeframe="15m", source="synthetic_test",
            metadata={"synthetic": True},
        ))

    close_values = [float(bar.close) for bar in bars]
    sma20 = mean(close_values[-20:])
    sma50 = mean(close_values[-50:])
    ema9 = _ema(close_values, 9)
    ema21 = _ema(close_values, 21)
    rsi14 = _rsi(close_values, 14)
    true_ranges = []
    for index, bar in enumerate(bars):
        previous_close = close_values[index - 1] if index else float(bar.close)
        true_ranges.append(max(
            float(bar.high) - float(bar.low),
            abs(float(bar.high) - previous_close),
            abs(float(bar.low) - previous_close),
        ))
    atr14 = mean(true_ranges[-14:])
    indicators = TechnicalIndicators(
        symbol="XAUUSD=X", timeframe="15m", timestamp=bars[-1].timestamp,
        rsi=rsi14, sma_20=sma20, sma_50=sma50,
        ema_9=ema9, ema_21=ema21, atr=atr14,
        source="synthetic_test",
    )
    support = min(float(bar.low) for bar in bars[-20:])
    resistance = max(float(bar.high) for bar in bars[-20:])
    return MarketContext(
        symbol="XAUUSD=X", current_price=close_values[-1],
        ohlcv={"15m": bars}, technicals={"15m": indicators},
        news=[], fundamentals={}, sentiment_scores=[], factor_signals={},
        recent_signals=[], memory=[],
        portfolio=PortfolioState(
            cash=100_000.0, positions=[], total_value=100_000.0,
            daily_pnl=0.0, total_pnl=0.0, open_orders=[],
        ),
        config={
            "market": "precious_metals", "synthetic": True,
            "scenario": "bullish trend with shallow pullback",
            "support_reference": support, "resistance_reference": resistance,
        },
    )


def signal_to_dict(signal: Any) -> dict[str, Any]:
    reasoning = str(signal.reasoning)
    return {
        "agent": signal.agent_name, "agent_type": signal.agent_type,
        "direction": signal.direction.value, "confidence": signal.confidence,
        "reasoning": reasoning, "metadata": signal.metadata,
        "error_or_mock": (
            "Error during analysis" in reasoning
            or "mock response" in reasoning.lower()
            or "Failed to parse" in reasoning
            or "No JSON found" in reasoning
        ),
    }


def _parse_review(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("Review model did not return a JSON object")
    result = json.loads(match.group())
    if result.get("direction") not in {
        "strong_buy", "buy", "hold", "sell", "strong_sell"
    }:
        raise ValueError("Review JSON has an invalid direction")
    return result


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/demo.yaml")
    parser.add_argument("--output", default=".nexustrade/four_agent_synthetic_test.json")
    args = parser.parse_args()

    config = load_config(args.config)
    router = LLMRouter(config.llm)
    # Keep the model qualification honest: no silent fallback to another model.
    router._fallbacks = []
    entries = [entry for entry in config.agents.enabled if entry.enabled]
    enabled_names = [entry.name for entry in entries]
    per_agent_overrides = {
        entry.name: entry.llm_override
        for entry in entries if entry.llm_override
    }
    personas = AIHedgeFundAgentGroup(PromptLoader(), router).create_agents(
        enabled_names=enabled_names, agent_overrides=per_agent_overrides,
    )
    agents = [*personas, _MomentumBaselineAgent()]
    context = build_synthetic_context()

    # One at a time avoids burst rate limits. Runtime remains configured separately.
    signals = await AgentExecutor(mode="sequential").execute(agents, context)
    composite = SignalAggregator(
        mode=config.agents.aggregation_mode,
        min_confidence=config.agents.min_confidence,
    ).aggregate(signals, context.symbol)

    # Explicit review stage: the reviewer receives every opinion, including
    # signals below the aggregator's confidence threshold.
    opinions = [signal_to_dict(signal) for signal in signals]
    chart_facts = {
        "symbol": context.symbol,
        "timeframe": "15m",
        "last_close": context.current_price,
        "indicators": context.technicals["15m"].to_dict(),
        "last_five_ohlc": [
            {
                "open": bar.open, "high": bar.high,
                "low": bar.low, "close": bar.close,
            }
            for bar in context.ohlcv["15m"][-5:]
        ],
        "support": context.config["support_reference"],
        "resistance": context.config["resistance_reference"],
    }
    failed_agents = [item["agent"] for item in opinions if item["error_or_mock"]]
    valid_agents = [item["agent"] for item in opinions if not item["error_or_mock"]]
    expected_ai = [
        entry.name for entry in config.agents.enabled
        if entry.enabled and entry.source == "ai_hedge_fund"
    ]
    failed_ai = [name for name in failed_agents if name in expected_ai]
    valid_ai = [name for name in valid_agents if name in expected_ai]
    baseline_failed = "momentum_baseline" in failed_agents
    review_prompt = (
        "You are the independent review chair for an XAUUSD trading committee. "
        "Review every valid initial opinion against the supplied chart facts. "
        "Challenge unsupported statements, identify disagreements, and do not "
        "treat confidence as proof. A failed or unparsable agent is NOT a vote "
        "and must never be described as agreeing with the others. State exactly "
        "which agents supplied valid opinions and which failed. If fewer than "
        "four AI analysts are valid, or the deterministic baseline failed, "
        "explicitly call the review partial. "
        "If evidence is insufficient, choose hold.\\n"
        f"VALID AGENTS: {json.dumps(valid_agents)}\\n"
        f"FAILED AGENTS (not votes): {json.dumps(failed_agents)}\\n"
        f"CHART FACTS: {json.dumps(chart_facts, default=str)}\\n"
        f"INITIAL OPINIONS: {json.dumps(opinions, default=str)}\\n"
        'Return only JSON: {"direction":"strong_buy|buy|hold|sell|strong_sell",'
        '"confidence":0.0,"agreement":"...","dissent":"...",'
        '"unsupported_claims":[],"final_reasoning":"..."}'
    )
    review: dict[str, Any]
    try:
        review_text = await router.complete(
            messages=[{"role": "user", "content": review_prompt}],
            channel="fast", allow_fallback=False,
        )
        review = _parse_review(str(review_text))
        review["status"] = (
            "accepted" if len(valid_ai) == 4 and not failed_agents else "partial"
        )
        review["valid_agents"] = valid_agents
        review["failed_agents"] = failed_agents
        review["valid_ai_analysts"] = valid_ai
        review["failed_ai_analysts"] = failed_ai
        review["baseline_failed"] = baseline_failed
        review["consensus_valid"] = len(valid_ai) == 4 and not failed_agents
    except Exception as exc:
        review = {"status": "unavailable", "error": str(exc)}

    chart = {
        "symbol": context.symbol, "timeframe": "15m",
        "bars": len(context.ohlcv["15m"]), "last_close": context.current_price,
        "rsi14": context.technicals["15m"].rsi,
        "ema9": context.technicals["15m"].ema_9,
        "ema21": context.technicals["15m"].ema_21,
        "sma20": context.technicals["15m"].sma_20,
        "sma50": context.technicals["15m"].sma_50,
        "atr14": context.technicals["15m"].atr,
        "support_reference": context.config["support_reference"],
        "resistance_reference": context.config["resistance_reference"],
        "indicator_source": "calculated from the same 64 synthetic OHLCV bars",
    }
    used_names = {signal.agent_name for signal in signals}
    included = [
        signal.agent_name for signal in signals
        if signal.confidence >= config.agents.min_confidence
    ]
    report = {
        "test_type": "synthetic_chart_analysis_with_review",
        "synthetic": True,
        "scenario": "XAUUSD bullish trend with shallow pullback",
        "chart": chart,
        "configured_fast_model": config.llm.fast.model,
        "configured_fast_provider": config.llm.fast.provider,
        "per_agent_model_overrides": per_agent_overrides,
        "agent_model_assignment_note": (
            "An empty override means that agent uses the shared fast-channel model."
        ),
        "review_model": config.llm.fast.model,
        "fallbacks_disabled_for_test": True,
        "test_execution_mode": "sequential",
        "configured_runtime_execution_mode": config.agents.execution_mode,
        "aggregation_mode": config.agents.aggregation_mode,
        "minimum_confidence": config.agents.min_confidence,
        "agents_expected": [agent.name for agent in agents],
        "agents_returned": sorted(used_names),
        "agent_signals": opinions,
        "aggregator_included_agents": included,
        "aggregator_excluded_agents": [
            signal.agent_name for signal in signals
            if signal.confidence < config.agents.min_confidence
        ],
        "aggregator_decision": {
            "direction": composite.direction.value,
            "confidence": composite.confidence,
            "reasoning": composite.reasoning,
        },
        "valid_agent_count": len(valid_agents),
        "failed_agent_count": len(failed_agents),
        "ai_analysts_expected": expected_ai,
        "valid_ai_analyst_count": len(valid_ai),
        "failed_ai_analysts": failed_ai,
        "baseline_failed": baseline_failed,
        "review_stage": review,
        "safety": {
            "paper_broker_called": False, "order_api_called": False,
            "trading_loop_started": False, "risk_engine_called": False,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))

    expected = set(report["agents_expected"])
    if expected != used_names:
        print(f"WARNING: missing agents: {sorted(expected - used_names)}")
        return 2
    if any(item["error_or_mock"] for item in opinions):
        print("WARNING: at least one agent returned an error, parse failure, or mock.")
        return 3
    if review.get("status") != "accepted":
        print("WARNING: review stage did not return a valid structured review.")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
