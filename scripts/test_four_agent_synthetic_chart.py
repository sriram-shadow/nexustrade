"""Run the configured four-agent pipeline on a synthetic XAUUSD chart.

This is an analysis-only harness: it calls the same PersonaAgent, deterministic
momentum baseline, AgentExecutor, and SignalAggregator used by PaperTradingLoop.
It never calls tick_once(), the risk engine, or any broker/order API.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nexustrade.agents.adapters.ai_hedge_fund import AIHedgeFundAgentGroup
from nexustrade.agents.aggregator import SignalAggregator
from nexustrade.agents.executor import AgentExecutor
from nexustrade.agents.prompt_loader import PromptLoader
from nexustrade.core.config import load_config
from nexustrade.core.models import (
    MarketContext,
    OHLCV,
    PortfolioState,
    TechnicalIndicators,
)
from nexustrade.llm.router import LLMRouter
from nexustrade.runtime.paper_loop import _MomentumBaselineAgent


def build_synthetic_context() -> MarketContext:
    """Create a reproducible 64-bar bullish trend/pullback example."""
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    closes = [3610.0 + i * 1.02 for i in range(60)]
    closes.extend([3674.0, 3676.0, 3678.0, 3680.0])
    bars: list[OHLCV] = []
    for index, close in enumerate(closes):
        timestamp = now - timedelta(minutes=15 * (len(closes) - index))
        previous = closes[index - 1] if index else close - 1.0
        open_price = previous
        high = max(open_price, close) + 2.0
        low = min(open_price, close) - 2.0
        bars.append(
            OHLCV(
                timestamp=timestamp,
                open=round(open_price, 2),
                high=round(high, 2),
                low=round(low, 2),
                close=round(close, 2),
                volume=1000.0 + index * 5,
                symbol="XAUUSD=X",
                timeframe="15m",
                source="synthetic_test",
                metadata={"synthetic": True},
            )
        )

    current_price = closes[-1]
    indicators = TechnicalIndicators(
        symbol="XAUUSD=X",
        timeframe="15m",
        timestamp=bars[-1].timestamp,
        rsi=58.0,
        sma_20=3675.0,
        sma_50=3660.0,
        ema_9=3678.0,
        ema_21=3672.0,
        atr=8.0,
        adx=24.0,
        source="synthetic_test",
    )
    return MarketContext(
        symbol="XAUUSD=X",
        current_price=current_price,
        ohlcv={"15m": bars},
        technicals={"15m": indicators},
        news=[],
        fundamentals={},
        sentiment_scores=[],
        factor_signals={},
        recent_signals=[],
        memory=[],
        portfolio=PortfolioState(
            cash=100_000.0,
            positions=[],
            total_value=100_000.0,
            daily_pnl=0.0,
            total_pnl=0.0,
            open_orders=[],
        ),
        config={
            "market": "precious_metals",
            "synthetic": True,
            "scenario": "bullish trend with shallow pullback",
        },
    )


def signal_to_dict(signal: Any) -> dict[str, Any]:
    return {
        "agent": signal.agent_name,
        "agent_type": signal.agent_type,
        "direction": signal.direction.value,
        "confidence": signal.confidence,
        "reasoning": signal.reasoning,
        "metadata": signal.metadata,
        "error_or_mock": (
            "Error during analysis" in signal.reasoning
            or "mock response" in signal.reasoning.lower()
            or "Failed to parse" in signal.reasoning
            or "No JSON found" in signal.reasoning
        ),
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/demo.yaml")
    parser.add_argument(
        "--output",
        default=".nexustrade/four_agent_synthetic_test.json",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    router = LLMRouter(config.llm)
    # For this controlled qualification run, do not silently switch to a
    # fallback model if the configured Qwen primary fails.
    router._fallbacks = []
    enabled_names = [entry.name for entry in config.agents.enabled if entry.enabled]
    personas = AIHedgeFundAgentGroup(PromptLoader(), router).create_agents(
        enabled_names=enabled_names
    )
    agents = [*personas, _MomentumBaselineAgent()]
    context = build_synthetic_context()

    # Run model-backed agents sequentially to avoid a burst of simultaneous
    # gateway requests during qualification. Production remains parallel.
    signals = await AgentExecutor(mode="sequential").execute(agents, context)
    composite = SignalAggregator(
        mode=config.agents.aggregation_mode,
        min_confidence=config.agents.min_confidence,
    ).aggregate(signals, context.symbol)

    report = {
        "test_type": "synthetic_chart_analysis_only",
        "synthetic": True,
        "scenario": "XAUUSD bullish trend with shallow pullback",
        "chart": {
            "symbol": context.symbol,
            "timeframe": "15m",
            "bars": len(context.ohlcv["15m"]),
            "last_close": context.current_price,
            "rsi14": 58.0,
            "ema9": 3678.0,
            "ema21": 3672.0,
            "sma20": 3675.0,
            "sma50": 3660.0,
            "atr14": 8.0,
            "adx14": 24.0,
            "support_reference": 3672.0,
            "resistance_reference": 3695.0,
        },
        "configured_fast_model": config.llm.fast.model,
        "configured_fast_provider": config.llm.fast.provider,
        "fallbacks_disabled_for_test": True,
        "test_execution_mode": "sequential",
        "configured_runtime_execution_mode": config.agents.execution_mode,
        "aggregation_mode": config.agents.aggregation_mode,
        "minimum_confidence": config.agents.min_confidence,
        "agents_expected": [agent.name for agent in agents],
        "agents_returned": [signal.agent_name for signal in signals],
        "agent_signals": [signal_to_dict(signal) for signal in signals],
        "final_decision": {
            "direction": composite.direction.value,
            "confidence": composite.confidence,
            "reasoning": composite.reasoning,
        },
        "safety": {
            "paper_broker_called": False,
            "order_api_called": False,
            "trading_loop_started": False,
            "risk_engine_called": False,
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))

    expected = set(report["agents_expected"])
    returned = set(report["agents_returned"])
    if expected != returned:
        print(
            f"WARNING: expected agents missing: {sorted(expected - returned)}"
        )
        return 2
    if any(item["error_or_mock"] for item in report["agent_signals"]):
        print("WARNING: at least one agent returned an error, parse failure, or mock.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
