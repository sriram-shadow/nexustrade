"""Versioned, portable strategy candidate specifications and lifecycle.

This module stores strategy *descriptions*, never executable Python or eval-able
expressions. Candidates are research artifacts and are not execution permissions.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class CandidateStatus(StrEnum):
    DRAFT = "draft"
    BACKTESTED = "backtested"
    VALIDATED = "validated"
    REJECTED = "rejected"
    PAPER_OBSERVATION = "paper_observation"
    RETIRED = "retired"


_ALLOWED_MARKETS = {"us_equity", "india_equity", "forex", "crypto"}
_ALLOWED_TIMEFRAMES = {"1m", "5m", "15m", "30m", "1h", "4h", "1d"}
_ALLOWED_RULE_TYPES = {"indicator", "agent", "price", "signal_count", "composite"}
_ALLOWED_OPERATORS = {">", "<", ">=", "<=", "==", "!="}


@dataclass(frozen=True)
class StrategyCandidate:
    """Portable strategy metadata and declarative rules (schema version 1)."""

    name: str
    market: str
    symbols: tuple[str, ...]
    timeframe: str
    entry_rules: tuple[dict[str, Any], ...]
    exit_rules: tuple[dict[str, Any], ...]
    description: str = ""
    version: int = 1
    candidate_id: str = ""
    status: CandidateStatus = CandidateStatus.DRAFT
    source: str = "native"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            object.__setattr__(self, "status", CandidateStatus(self.status))
        if self.version != 1:
            raise ValueError("Unsupported strategy candidate schema version")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Candidate name is required")
        if self.market not in _ALLOWED_MARKETS:
            raise ValueError(f"Unsupported market: {self.market}")
        if self.timeframe not in _ALLOWED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {self.timeframe}")
        if not self.symbols or any(
            not isinstance(symbol, str) or not symbol.strip() for symbol in self.symbols
        ):
            raise ValueError("At least one non-empty string symbol is required")
        if not self.entry_rules or not self.exit_rules:
            raise ValueError("Entry and exit rules are both required")
        for rule in (*self.entry_rules, *self.exit_rules):
            _validate_rule(rule)
        computed_id = self._calculate_id()
        if self.candidate_id and self.candidate_id != computed_id:
            raise ValueError("Candidate ID does not match its strategy definition")
        if not self.candidate_id:
            object.__setattr__(self, "candidate_id", computed_id)

    def _calculate_id(self) -> str:
        # Lifecycle status is deliberately excluded: promotion must not change identity.
        data = asdict(self)
        data.pop("candidate_id", None)
        data.pop("status", None)
        canonical = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def _assert_identity(self) -> None:
        if self.candidate_id != self._calculate_id():
            raise ValueError(
                "Candidate definition changed after creation; create a new candidate version"
            )

    def to_strategy_definition(self) -> Any:
        """Convert this candidate into the existing YAML strategy model.

        Import is local to avoid a module cycle. The returned definition can be
        loaded by StrategyEngine.load_from_definition; this does not enable
        trading or bypass the candidate lifecycle.
        """
        self._assert_identity()
        from nexustrade.strategy.parser import parse_strategy_from_dict

        return parse_strategy_from_dict({
            "name": self.name,
            "version": str(self.version),
            "description": self.description,
            "rules": [{
                "name": self.name,
                "description": self.description,
                "entry_conditions": list(self.entry_rules),
                "exit_conditions": list(self.exit_rules),
                "symbols": list(self.symbols),
                "timeframes": [self.timeframe],
            }],
        })

    def to_dict(self, *, include_id: bool = True) -> dict[str, Any]:
        self._assert_identity()
        data = asdict(self)
        data["status"] = self.status.value
        data["symbols"] = list(self.symbols)
        data["entry_rules"] = list(self.entry_rules)
        data["exit_rules"] = list(self.exit_rules)
        if not include_id:
            data.pop("candidate_id", None)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StrategyCandidate":
        data = dict(raw)
        data["symbols"] = tuple(data["symbols"])
        data["entry_rules"] = tuple(data["entry_rules"])
        data["exit_rules"] = tuple(data["exit_rules"])
        data["status"] = CandidateStatus(data.get("status", "draft"))
        return cls(**data)


def _validate_rule(rule: dict[str, Any], depth: int = 0) -> None:
    if not isinstance(rule, dict):
        raise ValueError("Strategy rules must be objects")
    if depth > 8:
        raise ValueError("Strategy rule nesting exceeds the maximum depth")
    kind = rule.get("type")
    if kind not in _ALLOWED_RULE_TYPES:
        raise ValueError(f"Unsupported rule type: {kind!r}")
    if kind in {"indicator", "price"}:
        if rule.get("op", ">") not in _ALLOWED_OPERATORS:
            raise ValueError("Unsupported rule comparison operator")
        if kind == "indicator" and not isinstance(rule.get("name"), str):
            raise ValueError("Indicator rules require a name")
        if kind == "price" and not isinstance(rule.get("field"), str):
            raise ValueError("Price rules require a field")
        if "value" in rule and isinstance(rule["value"], (int, float)):
            import math
            if not math.isfinite(float(rule["value"])):
                raise ValueError("Rule values must be finite")
    elif kind == "agent":
        if not isinstance(rule.get("name"), str) or rule.get("direction") not in {
            "buy", "strong_buy", "sell", "strong_sell", "hold"
        }:
            raise ValueError("Agent rules require a name and supported direction")
        confidence = float(rule.get("min_confidence", 0.0))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Agent min_confidence must be between 0 and 1")
    elif kind == "signal_count":
        if rule.get("direction", "buy") not in {"buy", "sell"}:
            raise ValueError("signal_count direction must be buy or sell")
        if int(rule.get("min_count", 1)) < 1:
            raise ValueError("signal_count min_count must be positive")
    elif kind == "composite":
        if rule.get("logic", "and") not in {"and", "or"}:
            raise ValueError("Composite logic must be and/or")
        children = rule.get("conditions")
        if not isinstance(children, list) or not children:
            raise ValueError("Composite rules require a non-empty conditions list")
        for child in children:
            if not isinstance(child, dict):
                raise ValueError("Composite conditions must be objects")
            _validate_rule(child, depth + 1)


_ALLOWED_TRANSITIONS = {
    CandidateStatus.DRAFT: {CandidateStatus.BACKTESTED, CandidateStatus.REJECTED},
    CandidateStatus.BACKTESTED: {CandidateStatus.VALIDATED, CandidateStatus.REJECTED},
    CandidateStatus.VALIDATED: {CandidateStatus.PAPER_OBSERVATION, CandidateStatus.REJECTED},
    CandidateStatus.PAPER_OBSERVATION: {CandidateStatus.RETIRED, CandidateStatus.REJECTED},
    CandidateStatus.REJECTED: {CandidateStatus.DRAFT, CandidateStatus.RETIRED},
    CandidateStatus.RETIRED: set(),
}


class CandidateRegistry:
    """Small JSON-backed registry with atomic writes and explicit promotion."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def list(self) -> list[StrategyCandidate]:
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported candidate registry schema")
        return [StrategyCandidate.from_dict(item) for item in payload.get("candidates", [])]

    def get(self, candidate_id: str) -> StrategyCandidate:
        for candidate in self.list():
            if candidate.candidate_id == candidate_id:
                return candidate
        raise KeyError(candidate_id)

    def save(self, candidate: StrategyCandidate) -> None:
        items = {item.candidate_id: item for item in self.list()}
        existing = items.get(candidate.candidate_id)
        if existing is None and candidate.status != CandidateStatus.DRAFT:
            raise ValueError("New candidates must start in draft status")
        if existing is not None and candidate.status != existing.status:
            raise ValueError("Use transition() to change candidate lifecycle status")
        # Serialization also verifies that nested rule/metadata content has not
        # been mutated since the candidate ID was calculated.
        candidate.to_dict()
        items[candidate.candidate_id] = candidate
        self._write(items.values())

    def transition(self, candidate_id: str, status: CandidateStatus) -> StrategyCandidate:
        current = self.get(candidate_id)
        if status not in _ALLOWED_TRANSITIONS[current.status]:
            raise ValueError(f"Invalid candidate transition: {current.status} -> {status}")
        updated = StrategyCandidate(
            **{**current.to_dict(), "status": status.value,
               "symbols": tuple(current.symbols),
               "entry_rules": tuple(current.entry_rules),
               "exit_rules": tuple(current.exit_rules)}
        )
        items = {item.candidate_id: item for item in self.list()}
        items[updated.candidate_id] = updated
        self._write(items.values())
        return updated

    def execution_eligible(self, candidate_id: str) -> bool:
        """Only validated candidates can be considered by a human-approved paper flow."""
        return self.get(candidate_id).status in {
            CandidateStatus.VALIDATED, CandidateStatus.PAPER_OBSERVATION
        }

    def _write(self, candidates: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "candidates": [
                item.to_dict() for item in sorted(candidates, key=lambda x: x.candidate_id)
            ],
        }
        fd, temporary = tempfile.mkstemp(
            prefix=self.path.name, suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
