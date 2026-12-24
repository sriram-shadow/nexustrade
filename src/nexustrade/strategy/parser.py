"""YAML strategy definition parser.

Parses strategy YAML files that define entry/exit conditions
using agent signals, technical indicators, and price rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class StrategyCondition(BaseModel):
    """A single condition in a strategy rule."""
    type: str  # "indicator", "agent", "price", "signal_count", "composite"
    name: str = ""
    op: str = ""
    value: float | None = None
    direction: str = ""
    timeframe: str = "1d"
    field: str = ""
    min_count: int = 0
    min_confidence: float = 0.0
    logic: str = "and"  # for composite
    conditions: list[dict[str, Any]] = []


class StrategyRule(BaseModel):
    """A strategy rule with entry and exit conditions."""
    name: str
    description: str = ""
    entry_conditions: list[dict[str, Any]]
    exit_conditions: list[dict[str, Any]]
    symbols: list[str] = []
    timeframes: list[str] = []
    agents: list[str] = []
    risk_overrides: dict[str, Any] = {}


class StrategyDefinition(BaseModel):
    """Complete strategy definition from YAML (rule-based or parameterized built-in)."""

    name: str
    version: str = "1.0"
    description: str = ""
    strategy_id: str = ""
    strategy_type: str | None = None
    markets: list[str] = []
    symbols: list[str] = []
    timeframe: str = "1d"
    higher_timeframe: str | None = None
    allow_long: bool = True
    allow_short: bool = True
    params: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    rules: list[StrategyRule] = []
    defaults: dict[str, Any] = {}


def _validate_raw_definition(raw: Any, source: str | Path = "<dict>") -> dict[str, Any]:
    if not raw or not isinstance(raw, dict):
        raise ValueError(f"Empty or invalid strategy definition: {source}")

    if "name" not in raw or not str(raw["name"]).strip():
        raise ValueError("Strategy must have a 'name' field")

    has_rules = bool(raw.get("rules"))
    has_type = bool(raw.get("strategy_type"))
    if not has_rules and not has_type:
        raise ValueError("Strategy must define either 'strategy_type' or at least one rule")
    return raw


def parse_strategy(yaml_path: str | Path) -> StrategyDefinition:
    """Parse a YAML strategy definition file.

    Args:
        yaml_path: Path to strategy YAML file

    Returns:
        Validated StrategyDefinition

    Raises:
        FileNotFoundError: If YAML file doesn't exist
        ValueError: If strategy is invalid
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Strategy file not found: {path}")

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw:
        raise ValueError(f"Empty strategy file: {path}")

    return StrategyDefinition(**_validate_raw_definition(raw, path))


def parse_strategy_from_dict(data: dict[str, Any]) -> StrategyDefinition:
    """Parse a strategy from a dict (for testing)."""
    return StrategyDefinition(**_validate_raw_definition(data))
