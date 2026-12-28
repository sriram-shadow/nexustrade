"""REST API endpoints for Phase 10 Strategy Evaluation & Comparison."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from nexustrade.core.models import OHLCV
from nexustrade.evaluation import (
    EvaluationCostConfig,
    EvaluationStore,
    RankingCriteria,
    StrategyEvaluationEngine,
    StrategySpec,
)
from nexustrade.web.auth import require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])


def _evaluation_store() -> EvaluationStore:
    return EvaluationStore(Path(".nexustrade") / "strategy_evaluations.sqlite3")


class OHLCVBarPayload(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = Field(ge=0.0)
    symbol: str | None = None
    timeframe: str | None = None
    source: str = "supplied"


class EvaluationRunRequest(BaseModel):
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


class EvaluationCompareRequest(BaseModel):
    strategies: list[StrategySpec]
    instruments: list[str] = Field(default_factory=lambda: ["AAPL"])
    timeframes: list[str] = Field(default_factory=lambda: ["1d"])
    market: str | None = None
    days: int = Field(default=365, gt=0, le=3650)
    start_date: datetime | None = None
    end_date: datetime | None = None
    datasets: dict[str, list[OHLCVBarPayload]] | None = None
    higher_timeframe_datasets: dict[str, list[OHLCVBarPayload]] | None = None
    cost_config: EvaluationCostConfig = Field(default_factory=EvaluationCostConfig)
    ranking_criteria: RankingCriteria = Field(default_factory=RankingCriteria)


def _to_ohlcv_list(
    items: list[OHLCVBarPayload],
    *,
    symbol: str,
    timeframe: str,
) -> list[OHLCV]:
    out: list[OHLCV] = []
    for item in items:
        ts = item.timestamp
        if ts.tzinfo is None or ts.utcoffset() is None:
            ts = ts.replace(tzinfo=UTC)
        else:
            ts = ts.astimezone(UTC)
        out.append(
            OHLCV(
                timestamp=ts,
                open=float(item.open),
                high=float(item.high),
                low=float(item.low),
                close=float(item.close),
                volume=float(item.volume),
                symbol=(item.symbol or symbol).strip().upper(),
                timeframe=(item.timeframe or timeframe).strip(),
                source=item.source,
            )
        )
    return out


async def _fetch_historical_bars(
    symbol: str,
    timeframe: str,
    start_date: datetime,
    end_date: datetime,
) -> list[OHLCV]:
    from nexustrade.runtime.paper_loop import get_running_loop

    loop = get_running_loop()
    if loop is not None and getattr(loop, "data_provider", None) is not None:
        bars = await loop.data_provider.get_ohlcv(symbol, timeframe, start_date, end_date)
        return list(bars or [])

    from nexustrade.data.adapters.yahoo import YahooFinanceAdapter

    provider = YahooFinanceAdapter({})
    bars = await provider.get_ohlcv(symbol, timeframe, start_date, end_date)
    return list(bars or [])


def _resolve_date_bounds(
    start_date: datetime | None,
    end_date: datetime | None,
    days: int,
    has_supplied_bars: bool,
) -> tuple[datetime | None, datetime | None]:
    if has_supplied_bars and start_date is None and end_date is None:
        return None, None
    eff_end = end_date or datetime.now(UTC)
    eff_start = start_date or (eff_end - timedelta(days=days))
    return eff_start, eff_end


@router.post("/run")
async def run_strategy_evaluation(payload: EvaluationRunRequest) -> dict[str, Any]:
    """Evaluate a single strategy on identical historical data and persist results."""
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

    engine = StrategyEvaluationEngine(store=_evaluation_store())
    try:
        record = engine.evaluate_single(
            payload.strategy,
            bars,
            market=payload.market,
            timeframe=tf,
            higher_timeframe_bars=htf_bars,
            start_date=start_dt,
            end_date=end_dt,
            cost_config=payload.cost_config,
            ranking_criteria=payload.ranking_criteria,
            persist=True,
        )
        return record.model_dump(mode="json")
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/compare")
async def compare_strategies(payload: EvaluationCompareRequest) -> dict[str, Any]:
    """Compare multiple strategies across identical datasets, costs, and ranking criteria."""
    start_dt, end_dt = _resolve_date_bounds(
        payload.start_date,
        payload.end_date,
        payload.days,
        has_supplied_bars=payload.datasets is not None,
    )

    datasets_map: dict[tuple[str, str], list[OHLCV]] = {}
    if payload.datasets:
        for key, raw_bars in payload.datasets.items():
            if "|" in key:
                sym_part, tf_part = key.split("|", 1)
            else:
                sym_part = key
                tf_part = payload.timeframes[0] if payload.timeframes else "1d"
            sym = sym_part.strip().upper()
            tf = tf_part.strip()
            datasets_map[(sym, tf)] = _to_ohlcv_list(raw_bars, symbol=sym, timeframe=tf)
    else:
        assert start_dt is not None and end_dt is not None
        for raw_sym in payload.instruments:
            sym = raw_sym.strip().upper()
            for raw_tf in payload.timeframes:
                tf = raw_tf.strip()
                fetched = await _fetch_historical_bars(sym, tf, start_dt, end_dt)
                if not fetched:
                    raise HTTPException(
                        404, f"No historical OHLCV bars available for {sym} ({tf})"
                    )
                datasets_map[(sym, tf)] = fetched

    htf_map: dict[tuple[str, str], list[OHLCV]] | None = None
    if payload.higher_timeframe_datasets:
        htf_map = {}
        for key, raw_bars in payload.higher_timeframe_datasets.items():
            if "|" not in key:
                raise HTTPException(
                    400,
                    f"higher_timeframe_datasets key {key!r} must use 'SYMBOL|TIMEFRAME' format",
                )
            sym_part, tf_part = key.split("|", 1)
            sym = sym_part.strip().upper()
            tf = tf_part.strip()
            htf_map[(sym, tf)] = _to_ohlcv_list(raw_bars, symbol=sym, timeframe=tf)

    engine = StrategyEvaluationEngine(store=_evaluation_store())
    try:
        report = engine.compare(
            payload.strategies,
            datasets_map,
            higher_timeframe_datasets=htf_map,
            market=payload.market,
            start_date=start_dt,
            end_date=end_dt,
            cost_config=payload.cost_config,
            ranking_criteria=payload.ranking_criteria,
            persist=True,
        )
        return report.model_dump(mode="json")
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("")
async def list_evaluations(
    strategy_type: str | None = None,
    symbol: str | None = None,
    timeframe: str | None = None,
    market: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List persisted individual strategy evaluations."""
    records = _evaluation_store().list_evaluations(
        strategy_type=strategy_type,
        symbol=symbol,
        timeframe=timeframe,
        market=market,
        limit=limit,
    )
    return [r.model_dump(mode="json") for r in records]


@router.get("/comparisons")
async def list_comparisons(limit: int = 50) -> list[dict[str, Any]]:
    """List persisted multi-strategy comparison reports."""
    reports = _evaluation_store().list_comparisons(limit=limit)
    return [r.model_dump(mode="json") for r in reports]


@router.get("/comparisons/{comparison_id}")
async def get_comparison(comparison_id: str) -> dict[str, Any]:
    """Retrieve one persisted multi-strategy comparison report."""
    report = _evaluation_store().load_comparison(comparison_id)
    if report is None:
        raise HTTPException(404, f"Comparison {comparison_id!r} not found")
    return report.model_dump(mode="json")


@router.get("/{evaluation_id}")
async def get_evaluation(evaluation_id: str) -> dict[str, Any]:
    """Retrieve one persisted individual strategy evaluation."""
    record = _evaluation_store().load_evaluation(evaluation_id)
    if record is None:
        raise HTTPException(404, f"Evaluation {evaluation_id!r} not found")
    return record.model_dump(mode="json")
