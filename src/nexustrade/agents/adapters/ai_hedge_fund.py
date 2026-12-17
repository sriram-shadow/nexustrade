"""AI Hedge Fund persona agent adapter.

Each persona has a role-specific prompt and may use an independently configured
LLM model through AgentEntry.llm_override.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from nexustrade.agents.prompt_loader import PromptLoader
from nexustrade.core.interfaces import AgentInterface
from nexustrade.core.models import AgentSignal, MarketContext, SignalDirection

logger = logging.getLogger(__name__)


def _parse_signal_response(text: str, agent_name: str) -> AgentSignal:
    """Parse an LLM JSON response into an AgentSignal."""
    cleaned = re.sub(r"```(?:json)?\\s*", "", text).strip().rstrip("`")
    data = None
    decoder = json.JSONDecoder()
    # Models sometimes prepend prose or wrap JSON in markdown. Scan for the
    # first complete object; unlike a flat regex this supports nested JSON.
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            data = candidate
            break
    if not isinstance(data, dict):
        logger.warning(
            "Could not parse JSON from %s response (length=%d)",
            agent_name, len(text),
        )
        return AgentSignal(
            direction=SignalDirection.HOLD, confidence=0.1,
            reasoning=f"Failed to parse LLM response: {text[:1000]}",
            agent_name=agent_name, agent_type="persona",
            metadata={
                "parse_error": True,
                "raw_response_length": len(text),
                "raw_response_excerpt": text[:1000],
            },
        )

    direction_map = {
        "strong_buy": SignalDirection.STRONG_BUY, "buy": SignalDirection.BUY,
        "hold": SignalDirection.HOLD, "sell": SignalDirection.SELL,
        "strong_sell": SignalDirection.STRONG_SELL, "bullish": SignalDirection.BUY,
        "bearish": SignalDirection.SELL,
    }
    direction = direction_map.get(str(data.get("direction", "hold")).lower().strip(),
                                  SignalDirection.HOLD)
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5
    return AgentSignal(
        direction=direction, confidence=confidence,
        reasoning=str(data.get("reasoning", data.get("analysis", ""))),
        agent_name=agent_name, agent_type="persona",
        metadata=data.get("metadata", {}),
    )


class PersonaAgent(AgentInterface):
    """LLM persona with an optional per-agent LiteLLM parameter override."""

    def __init__(self, agent_name: str, prompt_loader: PromptLoader,
                 llm_router: Any, llm_overrides: dict[str, Any] | None = None) -> None:
        self._agent_name = agent_name
        self._prompt_loader = prompt_loader
        self._llm_router = llm_router
        self._llm_overrides = dict(llm_overrides or {})

    @property
    def name(self) -> str:
        return self._agent_name

    @property
    def agent_type(self) -> str:
        return "persona"

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "requires_vision": False, "requires_gpu": False,
            "llm_channel": "fast",
            "supported_markets": ["us_equity", "crypto", "forex",
                                  "india_equity", "precious_metals"],
            "model_override_configured": bool(self._llm_overrides),
        }

    async def analyze(self, context: MarketContext) -> AgentSignal:
        """Render the most recent timeframe's flat indicators and call its model."""
        try:
            selected_tf = None
            selected_indicators: dict[str, Any] = {}
            if context.technicals:
                # Indicator dictionaries are normally keyed by timeframe;
                # select the most recently timestamped set and flatten it for
                # legacy templates that read technicals.rsi / technicals.sma_20.
                selected_tf, indicator_obj = max(
                    context.technicals.items(),
                    key=lambda item: str(getattr(item[1], "timestamp", "")),
                )
                selected_indicators = (
                    indicator_obj.to_dict()
                    if hasattr(indicator_obj, "to_dict")
                    else dict(indicator_obj)
                )
                selected_indicators["timeframe"] = selected_tf

            ohlcv_dict = {
                tf: [bar.to_dict() if hasattr(bar, "to_dict") else str(bar)
                     for bar in bars]
                for tf, bars in context.ohlcv.items()
            }
            news_list = [
                item.to_dict() if hasattr(item, "to_dict") else str(item)
                for item in context.news
            ]
            prompt = self._prompt_loader.render_agent_prompt(
                self._agent_name, symbol=context.symbol,
                current_price=context.current_price,
                technicals=selected_indicators, fundamentals=context.fundamentals,
                news=news_list, ohlcv=ohlcv_dict,
            )
            response = await self._llm_router.complete(
                messages=[{"role": "user", "content": prompt}],
                channel="fast",
                agent_overrides=self._llm_overrides or None,
                # A model-specific agent must not silently become another model.
                allow_fallback=not bool(self._llm_overrides),
            )
            text = (response.get("content", response.get("text", str(response)))
                    if isinstance(response, dict) else str(response))
            signal = _parse_signal_response(str(text), self._agent_name)
            get_channel_config = getattr(self._llm_router, "get_channel_config", None)
            channel_config = get_channel_config("fast") if get_channel_config else None
            configured_model = self._llm_overrides.get(
                "model", getattr(channel_config, "model", None)
            )
            signal.metadata = {
                **(signal.metadata or {}),
                "configured_model": configured_model,
                "model_override_active": bool(self._llm_overrides),
                "fallback_allowed": not bool(self._llm_overrides),
            }
            return signal
        except Exception as exc:
            logger.exception("Error in %s analyze", self._agent_name)
            return AgentSignal(
                direction=SignalDirection.HOLD, confidence=0.1,
                reasoning=f"Error during analysis: {exc}",
                agent_name=self._agent_name, agent_type="persona",
            )


class AIHedgeFundAgentGroup:
    """Factory for configured persona agents."""

    AGENTS = [
        "warren_buffett", "charlie_munger", "technical_analyst", "ben_graham",
        "peter_lynch", "cathie_wood", "stanley_druckenmiller", "ray_dalio",
        "george_soros", "carl_icahn", "bill_ackman", "david_tepper",
        "joel_greenblatt", "seth_klarman", "michael_burry", "howard_marks",
        "jim_simons", "aswath_damodaran",
    ]

    def __init__(self, prompt_loader: PromptLoader, llm_router: Any) -> None:
        self._prompt_loader = prompt_loader
        self._llm_router = llm_router

    def create_agents(
        self, enabled_names: list[str] | None = None,
        agent_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> list[PersonaAgent]:
        """Create enabled personas and apply their optional LLM overrides."""
        names = enabled_names if enabled_names is not None else self.AGENTS
        overrides = agent_overrides or {}
        return [
            PersonaAgent(name, self._prompt_loader, self._llm_router,
                         llm_overrides=overrides.get(name))
            for name in names if name in self.AGENTS
        ]
