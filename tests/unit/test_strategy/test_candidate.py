import pytest

from nexustrade.strategy.candidate import (
    CandidateRegistry,
    CandidateStatus,
    StrategyCandidate,
)

pytestmark = pytest.mark.unit


def candidate():
    return StrategyCandidate(
        name="RSI mean reversion",
        market="us_equity",
        symbols=("AAPL",),
        timeframe="1h",
        entry_rules=({"type": "indicator", "name": "rsi", "op": "<", "value": 30},),
        exit_rules=({"type": "indicator", "name": "rsi", "op": ">", "value": 60},),
    )


def test_candidate_id_is_deterministic_and_rules_are_declarative():
    first = candidate()
    second = candidate()
    assert first.candidate_id == second.candidate_id
    assert first.status == CandidateStatus.DRAFT


def test_candidate_rejects_unknown_market_and_unsafe_rule_types():
    with pytest.raises(ValueError):
        StrategyCandidate(
            name="bad", market="unknown", symbols=("A",), timeframe="1h",
            entry_rules=({"type": "python", "code": "exec('x')"},),
            exit_rules=({"type": "agent", "name": "a", "direction": "buy"},),
        )


def test_registry_lifecycle_requires_validation_before_eligibility(tmp_path):
    registry = CandidateRegistry(tmp_path / "candidates.json")
    item = candidate()
    registry.save(item)
    assert not registry.execution_eligible(item.candidate_id)
    registry.transition(item.candidate_id, CandidateStatus.BACKTESTED)
    registry.transition(item.candidate_id, CandidateStatus.VALIDATED)
    assert registry.execution_eligible(item.candidate_id)
    registry.transition(item.candidate_id, CandidateStatus.PAPER_OBSERVATION)
    assert registry.execution_eligible(item.candidate_id)


def test_registry_rejects_lifecycle_bypass_and_status_edits(tmp_path):
    registry = CandidateRegistry(tmp_path / "candidates.json")
    draft = candidate()
    validated = StrategyCandidate(**{**draft.to_dict(), "status": "validated"})

    with pytest.raises(ValueError, match="draft status"):
        registry.save(validated)

    registry.save(draft)
    with pytest.raises(ValueError, match="transition"):
        registry.save(validated)


def test_candidate_detects_mutated_nested_rules():
    item = candidate()
    item.entry_rules[0]["value"] = 25

    with pytest.raises(ValueError, match="changed after creation"):
        item.to_dict()


def test_registry_persists_and_reloads_candidate(tmp_path):
    path = tmp_path / "registry" / "candidates.json"
    registry = CandidateRegistry(path)
    item = candidate()
    registry.save(item)
    loaded = CandidateRegistry(path).get(item.candidate_id)
    assert loaded.name == item.name
    assert loaded.symbols == ("AAPL",)


def test_candidate_rejects_non_finite_rule_values():
    with pytest.raises(ValueError):
        StrategyCandidate(
            name="bad", market="forex", symbols=("EUR/USD",), timeframe="15m",
            entry_rules=({"type": "indicator", "name": "rsi", "op": "<", "value": float("nan")},),
            exit_rules=({"type": "agent", "name": "risk", "direction": "sell"},),
        )


def test_candidate_converts_to_existing_strategy_definition():
    definition = candidate().to_strategy_definition()
    assert definition.name == "RSI mean reversion"
    assert definition.rules[0].symbols == ["AAPL"]
    assert definition.rules[0].timeframes == ["1h"]
    assert definition.rules[0].entry_conditions[0]["name"] == "rsi"
