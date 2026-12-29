"""Agents endpoints — registered agents and reasoning traces."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.runtime.state import get_runtime_state
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


class CommitteeBenchmarkRequest(BaseModel):
    profile_name: str = "configured_four_agent"
    data_source: Literal["historical_store", "synthetic_archetype"] = "historical_store"
    symbols: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=list)
    repeats_per_case: int = Field(default=1, ge=1, le=5)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)


def _evaluation_store() -> Any:
    from nexustrade.committee import EvaluationStore

    return EvaluationStore(Path(".nexustrade") / "committee_evaluations.sqlite3")


def _historical_store() -> Any:
    from nexustrade.data.historical import HistoricalBarStore

    return HistoricalBarStore(Path(".nexustrade") / "historical_bars.sqlite3")


@router.get("/committee/evaluations")
async def list_committee_evaluations(
    limit: int = 20,
    data_origin: Literal["real_historical", "synthetic_archetype", "mixed"] | None = None,
) -> list[dict[str, Any]]:
    """List persisted committee benchmark reports for cross-model comparison."""
    store = _evaluation_store()
    reports = store.list_reports(limit=max(1, min(limit, 100)), data_origin=data_origin)
    return [r.model_dump(mode="json") for r in reports]


@router.post("/committee/benchmark")
async def run_committee_benchmark(
    payload: CommitteeBenchmarkRequest,
) -> dict[str, Any]:
    """Run the four-agent committee across historical store data or explicit synthetic archetypes."""
    from nexustrade.committee import (
        CommitteeConfig,
        CommitteeEvaluator,
        HistoricalDataUnavailableError,
        build_historical_cases_from_store,
        build_synthetic_benchmark_cases,
    )
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is None:
        raise HTTPException(
            503,
            "Paper runtime is not initialized. Initialize it before running committee benchmark.",
        )

    if payload.data_source == "historical_store":
        try:
            cases = build_historical_cases_from_store(
                _historical_store(),
                symbols=payload.symbols or None,
                timeframes=payload.timeframes or None,
            )
        except HistoricalDataUnavailableError as exc:
            raise HTTPException(404, str(exc)) from exc
    else:
        cases = build_synthetic_benchmark_cases()

    from nexustrade.core.config import resolve_committee_config

    base_cfg = resolve_committee_config(getattr(loop, "config", None))
    cfg = base_cfg.model_copy(
        update={
            "min_confidence": payload.min_confidence,
            "timeout_seconds": payload.timeout_seconds,
        }
    )
    evaluator = CommitteeEvaluator(store=_evaluation_store())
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
