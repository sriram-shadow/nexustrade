"""REST API endpoints for Phase 11 Robustness & Out-of-Sample Testing."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.core.models import OHLCV
from nexustrade.evaluation.models import (
    EvaluationCostConfig,
    RankingCriteria,
    StrategySpec,
)
from nexustrade.robustness import (
    CostStressConfig,
    ParameterSensitivityConfig,
    RobustnessConfig,
    RobustnessReport,
    RobustnessStore,
    RobustnessTester,
    RobustnessVerdict,
    StatisticalDiagnostics,
    WalkForwardConfig,
)
from nexustrade.web.api.evaluations import (
    OHLCVBarPayload,
    _fetch_historical_bars,
    _resolve_date_bounds,
    _to_ohlcv_list,
)
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


def _robustness_store() -> RobustnessStore:
    return RobustnessStore(Path(".nexustrade") / "robustness_reports.sqlite3")


class _BaseRobustnessRequest(BaseModel):
    strategy: StrategySpec
    symbol: str = "AAPL"
    timeframe: str = "1d"
    market: str | None = None
    days: int = Field(default=365, gt=0, le=3650)
    start_date: datetime | None = None
    end_date: datetime | None = None
    bars: list[OHLCVBarPayload] | None = None
    higher_timeframe_bars: list[OHLCVBarPayload] | None = None
    cost_config: EvaluationCostConfig = Field(default_factory=EvaluationCostConfig)
    ranking_criteria: RankingCriteria = Field(default_factory=RankingCriteria)


class RobustnessEvaluateRequest(_BaseRobustnessRequest):
    robustness_config: RobustnessConfig = Field(default_factory=RobustnessConfig)


class WalkForwardRequest(_BaseRobustnessRequest):
    walk_forward_config: WalkForwardConfig = Field(default_factory=WalkForwardConfig)


class ParameterSensitivityRequest(_BaseRobustnessRequest):
    parameter_sensitivity_config: ParameterSensitivityConfig


class CostStressRequest(_BaseRobustnessRequest):
    cost_stress_config: CostStressConfig | None = None


class RobustnessCompareRequest(BaseModel):
    report_ids: list[str] = Field(min_length=1)


async def _load_request_bars(
    payload: _BaseRobustnessRequest,
) -> tuple[list[OHLCV], list[OHLCV] | None, datetime | None, datetime | None, str, str]:
    sym = payload.symbol.strip().upper()
    tf = payload.timeframe.strip()
    start_dt, end_dt = _resolve_date_bounds(
        payload.start_date,
        payload.end_date,
        payload.days,
        has_supplied_bars=payload.bars is not None,
    )
    if payload.bars is not None:
        bars = _to_ohlcv_list(payload.bars, symbol=sym, timeframe=tf)
    else:
        assert start_dt is not None and end_dt is not None
        bars = await _fetch_historical_bars(sym, tf, start_dt, end_dt)
    if not bars:
        raise HTTPException(404, f"No historical OHLCV bars available for {sym} ({tf})")

    htf_bars: list[OHLCV] | None = None
    if payload.higher_timeframe_bars is not None and payload.strategy.higher_timeframe:
        htf_bars = _to_ohlcv_list(
            payload.higher_timeframe_bars,
            symbol=sym,
            timeframe=payload.strategy.higher_timeframe,
        )
    return bars, htf_bars, start_dt, end_dt, sym, tf


@router.post("/evaluate")
async def evaluate_robustness(payload: RobustnessEvaluateRequest) -> dict[str, Any]:
    """Run full chronological IS/OOS, optional WF/sensitivity, cost-stress & diagnostics."""
    bars, htf_bars, start_dt, end_dt, _, tf = await _load_request_bars(payload)
    tester = RobustnessTester(store=_robustness_store())
    try:
        report = tester.evaluate(
            payload.strategy,
            bars,
            market=payload.market,
            timeframe=tf,
            higher_timeframe_bars=htf_bars,
            start_date=start_dt,
            end_date=end_dt,
            cost_config=payload.cost_config,
            robustness_config=payload.robustness_config,
            persist=True,
        )
        return report.model_dump(mode="json")
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/walk-forward")
async def run_walk_forward_endpoint(payload: WalkForwardRequest) -> dict[str, Any]:
    """Run chronological rolling or expanding walk-forward validation and persist."""
    bars, htf_bars, start_dt, end_dt, sym, tf = await _load_request_bars(payload)
    store = _robustness_store()
    tester = RobustnessTester(store=store)
    try:
        wf = tester.run_walk_forward(
            payload.strategy,
            bars,
            market=payload.market,
            timeframe=tf,
            higher_timeframe_bars=htf_bars,
            start_date=start_dt,
            end_date=end_dt,
            walk_forward_config=payload.walk_forward_config,
            cost_config=payload.cost_config,
            ranking_criteria=payload.ranking_criteria,
        )
        verdict = (
            RobustnessVerdict.INSUFFICIENT_DATA
            if wf.completed_windows < 2
            else (
                RobustnessVerdict.ROBUST
                if wf.window_consistency_label == "consistent"
                else (
                    RobustnessVerdict.MODERATE
                    if wf.window_consistency_label == "mixed"
                    else RobustnessVerdict.FRAGILE
                )
            )
        )
        report = RobustnessReport(
            report_id=f"rob_{uuid.uuid4().hex[:14]}",
            created_at=datetime.now(UTC),
            strategy_name=payload.strategy.name or payload.strategy.strategy_type or "strategy",
            strategy_type=payload.strategy.strategy_type or "yaml_rules",
            strategy_id=f"wf:{payload.strategy.name or payload.strategy.strategy_type or (
                'strategy'
            )}",
            strategy_config=payload.strategy.model_dump(mode="json"),
            symbol=sym,
            market=payload.market,
            timeframe=tf,
            higher_timeframe=payload.strategy.higher_timeframe,
            start_date=wf.windows[0].train_start if wf.windows else bars[0].timestamp.isoformat(),
            end_date=wf.windows[-1].test_end if wf.windows else bars[-1].timestamp.isoformat(),
            dataset_fingerprint=wf.windows[0].train_fingerprint if wf.windows else "",
            cost_config=payload.cost_config,
            robustness_config=RobustnessConfig(
                walk_forward=payload.walk_forward_config,
                ranking_criteria=payload.ranking_criteria,
            ),
            walk_forward=wf,
            statistical_diagnostics=StatisticalDiagnostics(
                total_trades=wf.total_oos_trades,
                sample_size_sufficient=wf.completed_windows >= 2 and wf.total_oos_trades >= 20,
                window_consistency_ratio=wf.profitable_window_ratio,
                window_return_std_pct=wf.window_return_std_pct,
                overfitting_risk="indeterminate",
                statistical_conclusion_note="Standalone walk-forward validation report.",
            ),
            verdict=verdict,
            verdict_reasons=[f"Walk-forward consistency: {wf.window_consistency_label}"],
            warnings=list(wf.warnings),
            paper_only=True,
            auto_activate=False,
        )
        store.save_report(report)
        return report.model_dump(mode="json")
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/parameter-sensitivity")
async def run_parameter_sensitivity_endpoint(
    payload: ParameterSensitivityRequest,
) -> dict[str, Any]:
    """Run deterministic parameter-grid stability analysis and persist."""
    bars, htf_bars, start_dt, end_dt, sym, tf = await _load_request_bars(payload)
    store = _robustness_store()
    tester = RobustnessTester(store=store)
    try:
        ps = tester.run_parameter_sensitivity(
            payload.strategy,
            bars,
            payload.parameter_sensitivity_config,
            evaluated_on="full_sample",
            market=payload.market,
            timeframe=tf,
            higher_timeframe_bars=htf_bars,
            start_date=start_dt,
            end_date=end_dt,
            cost_config=payload.cost_config,
            ranking_criteria=payload.ranking_criteria,
        )
        verdict = (
            RobustnessVerdict.INSUFFICIENT_DATA
            if ps.stability_label == "insufficient_data"
            else (
                RobustnessVerdict.ROBUST
                if ps.stability_label == "stable"
                else (
                    RobustnessVerdict.MODERATE
                    if ps.stability_label == "moderate"
                    else RobustnessVerdict.FRAGILE
                )
            )
        )
        report = RobustnessReport(
            report_id=f"rob_{uuid.uuid4().hex[:14]}",
            created_at=datetime.now(UTC),
            strategy_name=payload.strategy.name or payload.strategy.strategy_type or "strategy",
            strategy_type=payload.strategy.strategy_type or "yaml_rules",
            strategy_id=f"ps:{payload.strategy.name or payload.strategy.strategy_type or (
                'strategy'
            )}",
            strategy_config=payload.strategy.model_dump(mode="json"),
            symbol=sym,
            market=payload.market,
            timeframe=tf,
            higher_timeframe=payload.strategy.higher_timeframe,
            start_date=ps.start_date,
            end_date=ps.end_date,
            dataset_fingerprint=ps.dataset_fingerprint,
            cost_config=payload.cost_config,
            robustness_config=RobustnessConfig(
                parameter_sensitivity=payload.parameter_sensitivity_config,
                ranking_criteria=payload.ranking_criteria,
            ),
            parameter_sensitivity=ps,
            statistical_diagnostics=StatisticalDiagnostics(
                parameter_sensitivity_label=ps.stability_label,
                selection_bias_warnings=[
                    f"Evaluated {ps.total_combinations} parameter combinations."
                ]
                if ps.total_combinations > 1
                else [],
                overfitting_risk="high" if ps.stability_label == "fragile" else "indeterminate",
                statistical_conclusion_note="Standalone parameter sensitivity report.",
            ),
            verdict=verdict,
            verdict_reasons=[f"Parameter stability: {ps.stability_label}"],
            warnings=list(ps.warnings),
            paper_only=True,
            auto_activate=False,
        )
        store.save_report(report)
        return report.model_dump(mode="json")
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/cost-stress")
async def run_cost_stress_endpoint(payload: CostStressRequest) -> dict[str, Any]:
    """Run commission, spread, and slippage stress test and persist."""
    bars, htf_bars, start_dt, end_dt, sym, tf = await _load_request_bars(payload)
    store = _robustness_store()
    tester = RobustnessTester(store=store)
    try:
        cs = tester.run_cost_stress(
            payload.strategy,
            bars,
            market=payload.market,
            timeframe=tf,
            higher_timeframe_bars=htf_bars,
            start_date=start_dt,
            end_date=end_dt,
            base_cost_config=payload.cost_config,
            cost_stress_config=payload.cost_stress_config,
            ranking_criteria=payload.ranking_criteria,
        )
        base_trades = cs.scenarios[0].metrics.total_trades if cs.scenarios else 0
        verdict = (
            RobustnessVerdict.INSUFFICIENT_DATA
            if base_trades == 0
            else (
                RobustnessVerdict.FRAGILE
                if (cs.break_even_breached or cs.scenarios[0].profitable is False)
                else RobustnessVerdict.ROBUST
            )
        )
        report = RobustnessReport(
            report_id=f"rob_{uuid.uuid4().hex[:14]}",
            created_at=datetime.now(UTC),
            strategy_name=payload.strategy.name or payload.strategy.strategy_type or "strategy",
            strategy_type=payload.strategy.strategy_type or "yaml_rules",
            strategy_id=f"cs:{payload.strategy.name or payload.strategy.strategy_type or (
                'strategy'
            )}",
            strategy_config=payload.strategy.model_dump(mode="json"),
            symbol=sym,
            market=payload.market,
            timeframe=tf,
            higher_timeframe=payload.strategy.higher_timeframe,
            start_date=cs.start_date,
            end_date=cs.end_date,
            dataset_fingerprint=cs.dataset_fingerprint,
            cost_config=payload.cost_config,
            robustness_config=RobustnessConfig(
                cost_stress=payload.cost_stress_config,
                ranking_criteria=payload.ranking_criteria,
            ),
            cost_stress=cs,
            statistical_diagnostics=StatisticalDiagnostics(
                total_trades=base_trades,
                sample_size_sufficient=base_trades >= 20,
                overfitting_risk="high" if cs.break_even_breached else "indeterminate",
                statistical_conclusion_note="Standalone transaction-cost stress test report.",
            ),
            verdict=verdict,
            verdict_reasons=[
                f"Break-even breached at '{cs.first_unprofitable_scenario}'"
                if cs.break_even_breached
                else "Maintained baseline profitability classification across scenarios"
            ],
            warnings=list(cs.warnings),
            paper_only=True,
            auto_activate=False,
        )
        store.save_report(report)
        return report.model_dump(mode="json")
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/compare")
async def compare_robustness_reports(payload: RobustnessCompareRequest) -> dict[str, Any]:
    """Compare stored Phase 11 robustness reports side by side and persist comparison."""
    store = _robustness_store()
    reports: list[RobustnessReport] = []
    missing: list[str] = []
    for rid in payload.report_ids:
        rec = store.load_report(rid)
        if rec is None:
            missing.append(rid)
        else:
            reports.append(rec)
    if missing:
        raise HTTPException(404, f"Robustness report(s) not found: {', '.join(missing)}")

    comp = RobustnessTester(store=store).compare_reports(reports, persist=True)
    return comp.model_dump(mode="json")


@router.get("")
async def list_robustness_reports(
    strategy_type: str | None = None,
    symbol: str | None = None,
    timeframe: str | None = None,
    market: str | None = None,
    verdict: RobustnessVerdict | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List persisted robustness evaluation reports."""
    reports = _robustness_store().list_reports(
        strategy_type=strategy_type,
        symbol=symbol,
        timeframe=timeframe,
        market=market,
        verdict=verdict,
        limit=limit,
    )
    return [r.model_dump(mode="json") for r in reports]


@router.get("/comparisons")
async def list_robustness_comparisons(limit: int = 50) -> list[dict[str, Any]]:
    """List persisted robustness comparison reports."""
    comps = _robustness_store().list_comparisons(limit=limit)
    return [c.model_dump(mode="json") for c in comps]


@router.get("/comparisons/{comparison_id}")
async def get_robustness_comparison(comparison_id: str) -> dict[str, Any]:
    """Fetch one persisted robustness comparison report by ID."""
    comp = _robustness_store().load_comparison(comparison_id)
    if comp is None:
        raise HTTPException(404, f"Robustness comparison {comparison_id!r} not found")
    return comp.model_dump(mode="json")


@router.get("/{report_id}")
async def get_robustness_report(report_id: str) -> dict[str, Any]:
    """Fetch one persisted robustness report by ID."""
    report = _robustness_store().load_report(report_id)
    if report is None:
        raise HTTPException(404, f"Robustness report {report_id!r} not found")
    return report.model_dump(mode="json")
