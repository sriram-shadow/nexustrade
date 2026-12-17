from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace

from nexustrade.agents.adapters.ai_hedge_fund import (
    AIHedgeFundAgentGroup,
    PersonaAgent,
)


class _PromptLoader:
    def __init__(self):
        self.variables = None

    def render_agent_prompt(self, agent_name, **variables):
        self.variables = variables
        return "test prompt"


class _Router:
    def __init__(self):
        self.kwargs = None

    async def complete(self, **kwargs):
        self.kwargs = kwargs
        return '{"direction":"buy","confidence":0.7,"reasoning":"test"}'


class _Indicator:
    timestamp = datetime.now(UTC)

    def to_dict(self):
        return {"rsi": 58.0, "sma_20": 3675.0}


class _Bar:
    def to_dict(self):
        return {"close": 3680.0}


def _context():
    return SimpleNamespace(
        symbol="XAUUSD=X",
        current_price=3680.0,
        technicals={"15m": _Indicator()},
        ohlcv={"15m": [_Bar()]},
        news=[],
        fundamentals={},
    )


def test_persona_flattens_selected_timeframe_and_uses_agent_model_override():
    loader = _PromptLoader()
    router = _Router()
    overrides = {"model": "openai/test-model", "temperature": 0.2}
    agent = PersonaAgent(
        "technical_analyst", loader, router, llm_overrides=overrides
    )

    signal = asyncio.run(agent.analyze(_context()))

    assert signal.direction.value == "buy"
    assert loader.variables["technicals"]["rsi"] == 58.0
    assert loader.variables["technicals"]["sma_20"] == 3675.0
    assert loader.variables["technicals"]["timeframe"] == "15m"
    assert "15m" not in loader.variables["technicals"]
    assert router.kwargs["agent_overrides"] == overrides
    assert router.kwargs["allow_fallback"] is False
    assert signal.metadata["configured_model"] == "openai/test-model"


def test_agent_group_applies_per_agent_override():
    loader = _PromptLoader()
    router = _Router()
    overrides = {"technical_analyst": {"model": "openai/test-model"}}

    agents = AIHedgeFundAgentGroup(loader, router).create_agents(
        enabled_names=["technical_analyst"],
        agent_overrides=overrides,
    )

    assert len(agents) == 1
    assert agents[0]._llm_overrides == overrides["technical_analyst"]
