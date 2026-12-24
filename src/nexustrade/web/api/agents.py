"""Agents endpoints — registered agents and reasoning traces."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from nexustrade.runtime.state import get_runtime_state

router = APIRouter()


class CommitteeBenchmarkRequest(BaseModel):
    profile_name: str = "configured_four_agent"
    repeats_per_case: int = Field(default=1, ge=1, le=5)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)


def _evaluation_store() -> Any:
    from nexustrade.committee import EvaluationStore

    return EvaluationStore(Path(".nexustrade") / "committee_evaluations.sqlite3")


@router.get("/committee/evaluations")
async def list_committee_evaluations(limit: int = 20) -> list[dict[str, Any]]:
    """List persisted committee benchmark reports for cross-model comparison."""
    store = _evaluation_store()
    reports = store.list_reports(limit=max(1, min(limit, 100)))
    return [r.model_dump(mode="json") for r in reports]


@router.post("/committee/benchmark")
async def run_committee_benchmark(
    payload: CommitteeBenchmarkRequest,
) -> dict[str, Any]:
    """Run the four-agent committee across standardized historical cases (advisory only)."""
    from nexustrade.committee import (
        CommitteeConfig,
        CommitteeEvaluator,
        build_standard_historical_cases,
    )
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before running committee benchmark.",
        )

    cfg = CommitteeConfig(
        min_confidence=payload.min_confidence,
        timeout_seconds=payload.timeout_seconds,
    )
    evaluator = CommitteeEvaluator(store=_evaluation_store())
    cases = build_standard_historical_cases()
    report = await evaluator.evaluate_profile(
        profile_name=payload.profile_name,
        llm_router=loop.llm_router,
        cases=cases,
        config=cfg,
        repeats_per_case=payload.repeats_per_case,
    )
    return report.model_dump(mode="json")


@router.get("")
async def list_agents() -> list[dict[str, Any]]:
    state = get_runtime_state()
    return list(state.agents)


@router.get("/reasoning")
async def list_reasoning(
    limit: int = 200, symbol: str | None = None, agent: str | None = None
) -> list[dict[str, Any]]:
    """Return recent agent reasoning traces, optionally filtered."""
    state = get_runtime_state()
    items = list(state.signals)
    if symbol:
        s = symbol.upper()
        items = [t for t in items if t.symbol.upper() == s]
    if agent:
        a = agent.lower()
        items = [t for t in items if t.agent_name.lower() == a]
    return [asdict(t) for t in items[-limit:]]


@router.get("/composites")
async def list_composites(limit: int = 100, symbol: str | None = None) -> list[dict[str, Any]]:
    state = get_runtime_state()
    items = list(state.composite_signals)
    if symbol:
        s = symbol.upper()
        items = [t for t in items if t.symbol.upper() == s]
    return [asdict(t) for t in items[-limit:]]
