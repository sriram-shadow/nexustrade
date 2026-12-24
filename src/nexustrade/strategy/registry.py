"""Registry mapping strategy types and YAML configs to Strategy instances."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nexustrade.strategy.base import BaseStrategy, StrategyConfig
from nexustrade.strategy.parser import StrategyDefinition, parse_strategy, parse_strategy_from_dict
from nexustrade.strategy.strategies_breakout import (
    BreakoutStrategy,
    OpeningRangeStrategy,
    PullbackStrategy,
    SupportResistanceStrategy,
    VolumeBreakoutStrategy,
)
from nexustrade.strategy.strategies_reversion import (
    MeanReversionStrategy,
    RSIStrategy,
    VWAPStrategy,
)
from nexustrade.strategy.strategies_trend import (
    EMACrossoverStrategy,
    MACDCrossoverStrategy,
    SMACrossoverStrategy,
    SupertrendStrategy,
    TrendFollowingStrategy,
)


def _builtin_classes() -> dict[str, type[BaseStrategy]]:
    classes: tuple[type[BaseStrategy], ...] = (
        EMACrossoverStrategy,
        SMACrossoverStrategy,
        VWAPStrategy,
        RSIStrategy,
        MACDCrossoverStrategy,
        SupertrendStrategy,
        BreakoutStrategy,
        PullbackStrategy,
        OpeningRangeStrategy,
        SupportResistanceStrategy,
        VolumeBreakoutStrategy,
        TrendFollowingStrategy,
        MeanReversionStrategy,
    )
    return {cls.strategy_type: cls for cls in classes}


class StrategyRegistry:
    """Factory and registry for built-in and custom :class:`BaseStrategy` types."""

    def __init__(self, initial: Mapping[str, type[BaseStrategy]] | None = None) -> None:
        self._strategies: dict[str, type[BaseStrategy]] = dict(initial or {})

    @classmethod
    def default(cls) -> StrategyRegistry:
        """Return a registry populated with all 13 Phase 4 strategies."""
        return cls(_builtin_classes())

    def register(self, strategy_type: str, strategy_cls: type[BaseStrategy]) -> None:
        key = strategy_type.strip().lower()
        if not key:
            raise ValueError("strategy_type must not be empty")
        if not issubclass(strategy_cls, BaseStrategy):
            raise TypeError(f"{strategy_cls!r} must subclass BaseStrategy")
        self._strategies[key] = strategy_cls

    def list_types(self) -> list[str]:
        return sorted(self._strategies.keys())

    def get_class(self, strategy_type: str) -> type[BaseStrategy]:
        key = strategy_type.strip().lower()
        if key not in self._strategies:
            available = ", ".join(self.list_types())
            raise KeyError(
                f"Unknown strategy_type {strategy_type!r}. Available: [{available}]"
            )
        return self._strategies[key]

    def create(
        self,
        strategy_type: str,
        config: StrategyConfig | None = None,
        **param_overrides: Any,
    ) -> BaseStrategy:
        cls = self.get_class(strategy_type)
        if config is None:
            merged_defaults = cls.default_params()
            merged_defaults.update(param_overrides)
            cfg = StrategyConfig(name=cls.strategy_type, params=merged_defaults)
            return cls(cfg)
        return cls(config, **param_overrides)

    def create_from_definition(
        self,
        definition: StrategyDefinition,
        **param_overrides: Any,
    ) -> BaseStrategy:
        """Instantiate a built-in :class:`BaseStrategy` from a parsed YAML definition."""
        if not definition.strategy_type:
            raise ValueError(
                f"StrategyDefinition {definition.name!r} has no strategy_type"
            )
        merged_params: dict[str, Any] = {}
        merged_params.update(definition.defaults)
        merged_params.update(definition.params)
        merged_params.update(param_overrides)

        config = StrategyConfig(
            name=definition.name,
            strategy_id=definition.strategy_id,
            version=definition.version,
            description=definition.description,
            markets=list(definition.markets)
            if definition.markets
            else ["us_equity", "india_equity", "forex", "precious_metals", "crypto"],
            symbols=list(definition.symbols),
            primary_timeframe=definition.timeframe,
            higher_timeframe=definition.higher_timeframe,
            allow_long=definition.allow_long,
            allow_short=definition.allow_short,
            params=merged_params,
            metadata=dict(definition.metadata),
        )
        return self.create(definition.strategy_type, config=config)

    def from_yaml(
        self,
        source: str | Path | dict[str, Any],
        **param_overrides: Any,
    ) -> BaseStrategy:
        """Load and construct a configured strategy from a YAML path or dict."""
        if isinstance(source, dict):
            definition = parse_strategy_from_dict(source)
        else:
            definition = parse_strategy(source)
        return self.create_from_definition(definition, **param_overrides)
