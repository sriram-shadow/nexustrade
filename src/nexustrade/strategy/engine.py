"""Strategy evaluation engine.

Evaluates entry/exit conditions against MarketContext and agent signals.
Supports hot-reload of strategy YAML files.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from nexustrade.core.interfaces import StrategyInterface
from nexustrade.core.models import AgentSignal, MarketContext, Position
from nexustrade.strategy.base import BaseStrategy, StrategyAction, StrategyState
from nexustrade.strategy.conditions import evaluate_condition
from nexustrade.strategy.parser import StrategyDefinition, parse_strategy
from nexustrade.strategy.registry import StrategyRegistry

logger = logging.getLogger(__name__)


class YAMLStrategy(StrategyInterface):
    """Strategy driven by YAML rule definitions.

    Evaluates entry and exit conditions defined in YAML against
    current market context and agent signals.
    """

    def __init__(self, definition: StrategyDefinition) -> None:
        self._definition = definition
        self._rules = definition.rules

    @property
    def name(self) -> str:
        return self._definition.name

    def evaluate_entry(
        self,
        context: MarketContext,
        signals: list[AgentSignal],
    ) -> bool:
        """Check if entry conditions are met for any rule.

        All conditions in a rule must be true (AND logic).
        Any rule being true triggers entry (OR across rules).
        """
        for rule in self._rules:
            if rule.symbols and context.symbol not in rule.symbols:
                continue

            if self._evaluate_conditions(rule.entry_conditions, context, signals):
                logger.info(
                    "Entry triggered for %s by rule '%s'",
                    context.symbol, rule.name,
                )
                return True

        return False

    def evaluate_exit(
        self,
        context: MarketContext,
        signals: list[AgentSignal],
        position: Position,
    ) -> bool:
        """Check if exit conditions are met for any rule."""
        for rule in self._rules:
            if rule.symbols and context.symbol not in rule.symbols:
                continue

            if self._evaluate_conditions(rule.exit_conditions, context, signals):
                logger.info(
                    "Exit triggered for %s by rule '%s'",
                    context.symbol, rule.name,
                )
                return True

        return False

    def _evaluate_conditions(
        self,
        conditions: list[dict[str, Any]],
        context: MarketContext,
        signals: list[AgentSignal],
    ) -> bool:
        """Evaluate all conditions (AND logic)."""
        if not conditions:
            return False
        return all(
            evaluate_condition(c, context, signals)
            for c in conditions
        )


class StrategyEngine:
    """Manages strategy loading, hot-reload, evaluation, and per-strategy/symbol state."""

    def __init__(self, registry: StrategyRegistry | None = None) -> None:
        self._registry = registry or StrategyRegistry.default()
        self._strategies: dict[str, YAMLStrategy | BaseStrategy] = {}
        self._file_mtimes: dict[str, float] = {}
        # Keep signal state keyed by (strategy_name, normalized_symbol) so
        # multi-instrument evaluation never leaks active position state across symbols.
        self._states: dict[tuple[str, str], StrategyState] = {}

    def reset_state(
        self, name: str | None = None, symbol: str | None = None
    ) -> None:
        """Reset cached signal state across strategies and/or symbols."""
        norm_symbol = symbol.strip().upper() if symbol is not None else None
        if name is None and norm_symbol is None:
            self._states.clear()
            return
        if name is not None and norm_symbol is not None:
            self._states.pop((name, norm_symbol), None)
            return
        keys_to_remove = [
            key
            for key in self._states
            if (name is None or key[0] == name)
            and (norm_symbol is None or key[1] == norm_symbol)
        ]
        for key in keys_to_remove:
            self._states.pop(key, None)

    def _build_strategy(self, definition: StrategyDefinition) -> YAMLStrategy | BaseStrategy:
        if definition.strategy_type:
            return self._registry.create_from_definition(definition)
        return YAMLStrategy(definition)

    def load_strategy(self, yaml_path: str | Path) -> YAMLStrategy | BaseStrategy:
        """Load a strategy (declarative rules or built-in strategy_type) from YAML."""
        path = Path(yaml_path)
        definition = parse_strategy(path)
        strategy = self._build_strategy(definition)
        self._strategies[definition.name] = strategy
        self.reset_state(definition.name)
        self._file_mtimes[definition.name] = os.path.getmtime(path)
        logger.info("Loaded strategy: %s", definition.name)
        return strategy

    def load_from_definition(
        self, definition: StrategyDefinition
    ) -> YAMLStrategy | BaseStrategy:
        """Load a strategy from a pre-parsed definition."""
        strategy = self._build_strategy(definition)
        self._strategies[definition.name] = strategy
        self.reset_state(definition.name)
        return strategy

    def register_strategy(self, strategy: YAMLStrategy | BaseStrategy) -> None:
        """Register an already-constructed strategy instance."""
        self._strategies[strategy.name] = strategy
        self.reset_state(strategy.name)

    def get_strategy(self, name: str) -> YAMLStrategy | BaseStrategy | None:
        return self._strategies.get(name)

    def evaluate_all(
        self,
        context: MarketContext,
        signals: list[AgentSignal],
    ) -> dict[str, bool]:
        """Evaluate all loaded strategies for entry.

        Built-in strategies retain their state across calls so a continuing setup
        does not repeatedly emit entry signals. State is reset when a strategy is
        reloaded/re-registered or explicitly through :meth:`reset_state`.
        """
        out: dict[str, bool] = {}
        for name, strategy in self._strategies.items():
            if isinstance(strategy, BaseStrategy):
                bars = context.ohlcv.get(strategy.config.primary_timeframe, [])
                if not bars:
                    out[name] = False
                    continue
                htf_bars = (
                    context.ohlcv.get(strategy.config.higher_timeframe, [])
                    if strategy.config.higher_timeframe
                    else None
                )
                raw_symbol = (context.symbol or (bars[-1].symbol if bars else "")).strip().upper()
                state = self._states.setdefault((name, raw_symbol), StrategyState())
                market_hint = None
                if isinstance(context.config, dict):
                    raw_market = context.config.get("market")
                    if isinstance(raw_market, str) and raw_market.strip():
                        market_hint = raw_market.strip()
                sig = strategy.evaluate_bar(
                    bars,
                    higher_timeframe_bars=htf_bars,
                    state=state,
                    market=market_hint,
                )
                out[name] = sig.action in {
                    StrategyAction.ENTRY_LONG,
                    StrategyAction.ENTRY_SHORT,
                }
            else:
                out[name] = strategy.evaluate_entry(context, signals)
        return out

    @property
    def strategy_names(self) -> list[str]:
        return list(self._strategies.keys())
