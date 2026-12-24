"""Repeatable historical evaluation & SQLite comparison store for Phase 7 AI Committee."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from nexustrade.committee.engine import AICommittee, build_evidence_packet
from nexustrade.committee.models import (
    AgentCallStatus,
    CommitteeConfig,
    CommitteeDecision,
    CommitteeEvidencePacket,
    CommitteeVerdict,
    ProviderHealthSnapshot,
)
from nexustrade.committee.tracker import ProviderReliabilityTracker
from nexustrade.context import MarketContextAnalyzer
from nexustrade.core.models import OHLCV


class EvaluationCase(BaseModel):
    """One reproducible historical case evaluated identically across models/providers."""

    case_id: str
    label: str
    symbol: str
    market: str
    expected_regime_hint: str = ""
    evidence: CommitteeEvidencePacket


class CaseRunRecord(BaseModel):
    """Recorded committee decision & repeatability metrics for one historical case."""

    case_id: str
    label: str
    symbol: str
    verdict: CommitteeVerdict
    confidence: float
    disagreement_detected: bool
    valid_agent_count: int
    failed_agent_count: int
    decisions: list[CommitteeDecision] = Field(default_factory=list)
    verdict_consistent_across_repeats: bool = True


class ModelEvaluationSummary(BaseModel):
    """Aggregated telemetry per evaluated (provider, model, agent) on identical cases."""

    provider_key: str
    agent_names: list[str] = Field(default_factory=list)
    calls: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    timeouts: int = 0
    malformed_outputs: int = 0
    cooldown_triggers: int = 0
    recoveries: int = 0
    avg_latency_ms: float | None = None
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    usage_reported_calls: int = 0
    verdict_counts: dict[str, int] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    """Persistable, exportable benchmark report for a committee profile."""

    evaluation_id: str
    profile_name: str
    created_at: datetime
    repeats_per_case: int = 1
    case_count: int
    consistent_case_rate: float
    disagreement_rate: float
    verdict_distribution: dict[str, int] = Field(default_factory=dict)
    cases: list[CaseRunRecord] = Field(default_factory=list)
    model_summaries: dict[str, ModelEvaluationSummary] = Field(default_factory=dict)
    provider_health: dict[str, ProviderHealthSnapshot] = Field(default_factory=dict)
    advisory_only: bool = True
    risk_engine_final_veto: bool = True


def _synth_bars(
    closes: list[float],
    *,
    symbol: str,
    timeframe: str,
    as_of: datetime,
    spread: float = 0.4,
) -> list[OHLCV]:
    step = {
        "15m": timedelta(minutes=15),
        "1h": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }[timeframe]
    start = as_of - step * (len(closes) + 1)
    bars: list[OHLCV] = []
    for idx, cl in enumerate(closes):
        prev = closes[idx - 1] if idx > 0 else cl
        bars.append(
            OHLCV(
                symbol=symbol,
                timestamp=start + idx * step,
                open=prev,
                high=max(prev, cl) + spread,
                low=max(0.01, min(prev, cl) - spread),
                close=cl,
                volume=10_000.0,
                timeframe=timeframe,
                source="historical_eval",
            )
        )
    return bars


def build_standard_historical_cases(
    *,
    as_of: datetime | None = None,
    analyzer: MarketContextAnalyzer | None = None,
) -> list[EvaluationCase]:
    """Create five standard non-overlapping historical evaluation archetypes."""
    ref = as_of.astimezone(UTC) if as_of is not None else datetime(2025, 4, 15, 12, 0, tzinfo=UTC)
    ctx_analyzer = analyzer or MarketContextAnalyzer()

    # 1. Bullish uptrend
    bull_1d = _synth_bars([100.0 + i * 1.2 for i in range(45)], symbol="AAPL", timeframe="1d", as_of=ref)
    bull_1h = _synth_bars([140.0 + i * 0.4 for i in range(45)], symbol="AAPL", timeframe="1h", as_of=ref)

    # 2. Bearish downtrend
    bear_1d = _synth_bars([220.0 - i * 1.3 for i in range(45)], symbol="MSFT", timeframe="1d", as_of=ref)
    bear_1h = _synth_bars([170.0 - i * 0.5 for i in range(45)], symbol="MSFT", timeframe="1h", as_of=ref)

    # 3. Sideways ranging cycle
    cycle = [100.0, 100.7, 101.1, 100.7, 100.0, 99.3, 98.9, 99.3]
    side_1d = _synth_bars([cycle[i % len(cycle)] for i in range(48)], symbol="EURUSD=X", timeframe="1d", as_of=ref)

    # 4. Conflicting timeframes (1d bullish vs 1h bearish)
    conf_1d = _synth_bars([100.0 + i * 1.2 for i in range(45)], symbol="INFY.NS", timeframe="1d", as_of=ref)
    conf_1h = _synth_bars([160.0 - i * 0.6 for i in range(45)], symbol="INFY.NS", timeframe="1h", as_of=ref)

    # 5. Insufficient data (only 4 bars, fails closed min_candles check)
    short_1d = _synth_bars([100.0, 101.0, 102.0, 101.5], symbol="XAUUSD", timeframe="1d", as_of=ref)

    specs: list[tuple[str, str, str, str, dict[str, list[OHLCV]], dict[str, Any]]] = [
        ("case_bullish", "bullish", "AAPL", "us_equity", {"1h": bull_1h, "1d": bull_1d}, {"pe_ratio": 24.5}),
        ("case_bearish", "bearish", "MSFT", "us_equity", {"1h": bear_1h, "1d": bear_1d}, {"pe_ratio": 36.0}),
        ("case_sideways", "sideways", "EURUSD=X", "forex", {"1d": side_1d}, {}),
        ("case_conflicting", "conflicting_timeframes", "INFY.NS", "india_equity", {"1h": conf_1h, "1d": conf_1d}, {}),
        ("case_insufficient", "insufficient_data", "XAUUSD", "precious_metals", {"1d": short_1d}, {}),
    ]

    cases: list[EvaluationCase] = []
    for cid, label, sym, mkt, bars_map, fund in specs:
        pkt = build_evidence_packet(
            case_id=cid,
            symbol=sym,
            market=mkt,
            bars_by_timeframe=bars_map,
            fundamentals=fund,
            as_of=ref,
            min_candles=20,
            context_analyzer=ctx_analyzer,
        )
        cases.append(
            EvaluationCase(
                case_id=cid,
                label=label,
                symbol=sym,
                market=mkt,
                expected_regime_hint=label,
                evidence=pkt,
            )
        )
    return cases


class EvaluationStore:
    """SQLite persistence store for comparing committee runs across identical cases."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS committee_evaluations (
                        evaluation_id TEXT PRIMARY KEY,
                        profile_name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        case_count INTEGER NOT NULL,
                        consistent_case_rate REAL NOT NULL,
                        report_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save(self, report: EvaluationReport) -> None:
        payload = report.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO committee_evaluations (
                        evaluation_id, profile_name, created_at,
                        case_count, consistent_case_rate, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.evaluation_id,
                        report.profile_name,
                        report.created_at.isoformat(),
                        report.case_count,
                        report.consistent_case_rate,
                        payload,
                    ),
                )
        finally:
            conn.close()

    def load(self, evaluation_id: str) -> EvaluationReport | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT report_json FROM committee_evaluations WHERE evaluation_id = ?",
                (evaluation_id,),
            ).fetchone()
            if row is None:
                return None
            return EvaluationReport.model_validate_json(row[0])
        finally:
            conn.close()

    def list_reports(self, limit: int = 50) -> list[EvaluationReport]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT report_json FROM committee_evaluations
                ORDER BY created_at DESC LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
            return [EvaluationReport.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()


class CommitteeEvaluator:
    """Runs identical historical cases across one or more four-agent profiles."""

    def __init__(
        self,
        *,
        store: EvaluationStore | None = None,
    ) -> None:
        self._store = store

    async def evaluate_profile(
        self,
        *,
        profile_name: str,
        llm_router: Any,
        cases: Sequence[EvaluationCase],
        config: CommitteeConfig | None = None,
        repeats_per_case: int = 1,
        tracker: ProviderReliabilityTracker | None = None,
    ) -> EvaluationReport:
        if repeats_per_case < 1:
            raise ValueError("repeats_per_case must be >= 1")
        cfg = config or CommitteeConfig()
        rel_tracker = tracker or ProviderReliabilityTracker(
            cooldown_threshold=cfg.cooldown_threshold,
            cooldown_seconds=cfg.cooldown_seconds,
        )
        committee = AICommittee(llm_router, config=cfg, tracker=rel_tracker)

        case_records: list[CaseRunRecord] = []
        verdict_counts: Counter[str] = Counter()
        disagree_count = 0
        consistent_cases = 0

        raw_model_stats: dict[str, dict[str, Any]] = {}

        for case in cases:
            decisions: list[CommitteeDecision] = []
            for _ in range(repeats_per_case):
                decision = await committee.evaluate(case.evidence)
                decisions.append(decision)
                for op in decision.opinions:
                    pk = ProviderReliabilityTracker.key_for(op.provider, op.model)
                    st = raw_model_stats.setdefault(
                        pk,
                        {
                            "agents": set(),
                            "calls": 0,
                            "successes": 0,
                            "failures": 0,
                            "rate_limits": 0,
                            "timeouts": 0,
                            "malformed_outputs": 0,
                            "recoveries": 0,
                            "latencies": [],
                            "in_tokens": 0,
                            "out_tokens": 0,
                            "usage_calls": 0,
                            "verdicts": Counter(),
                        },
                    )
                    st["agents"].add(op.agent_name)
                    st["calls"] += 1
                    if op.status == AgentCallStatus.SUCCEEDED:
                        st["successes"] += 1
                        if op.verdict is not None:
                            st["verdicts"][op.verdict.value] += 1
                        if op.recovered_from_cooldown:
                            st["recoveries"] += 1
                    elif op.status != AgentCallStatus.COOLDOWN_SKIPPED:
                        st["failures"] += 1
                        if op.status == AgentCallStatus.RATE_LIMITED:
                            st["rate_limits"] += 1
                        elif op.status == AgentCallStatus.TIMEOUT:
                            st["timeouts"] += 1
                        elif op.status == AgentCallStatus.MALFORMED_OUTPUT:
                            st["malformed_outputs"] += 1
                    if op.latency_ms > 0.0:
                        st["latencies"].append(op.latency_ms)
                    if op.token_usage.usage_available:
                        st["usage_calls"] += 1
                        if op.token_usage.input_tokens is not None:
                            st["in_tokens"] += op.token_usage.input_tokens
                        if op.token_usage.output_tokens is not None:
                            st["out_tokens"] += op.token_usage.output_tokens

            first = decisions[0]
            all_verdicts = {d.verdict for d in decisions}
            consistent = len(all_verdicts) == 1
            if consistent:
                consistent_cases += 1
            if first.disagreement_detected:
                disagree_count += 1
            verdict_counts[first.verdict.value] += 1

            case_records.append(
                CaseRunRecord(
                    case_id=case.case_id,
                    label=case.label,
                    symbol=case.symbol,
                    verdict=first.verdict,
                    confidence=first.confidence,
                    disagreement_detected=first.disagreement_detected,
                    valid_agent_count=first.valid_agent_count,
                    failed_agent_count=first.failed_agent_count,
                    decisions=decisions,
                    verdict_consistent_across_repeats=consistent,
                )
            )

        health = rel_tracker.snapshots()
        model_summaries: dict[str, ModelEvaluationSummary] = {}
        for pk, st in sorted(raw_model_stats.items()):
            h = health.get(pk)
            usage_calls = st["usage_calls"]
            lats = st["latencies"]
            model_summaries[pk] = ModelEvaluationSummary(
                provider_key=pk,
                agent_names=sorted(st["agents"]),
                calls=st["calls"],
                successes=st["successes"],
                failures=st["failures"],
                rate_limits=st["rate_limits"],
                timeouts=st["timeouts"],
                malformed_outputs=st["malformed_outputs"],
                cooldown_triggers=h.cooldown_triggers if h else 0,
                recoveries=h.recoveries if h else st["recoveries"],
                avg_latency_ms=round(sum(lats) / len(lats), 2) if lats else None,
                total_input_tokens=st["in_tokens"] if usage_calls > 0 else None,
                total_output_tokens=st["out_tokens"] if usage_calls > 0 else None,
                usage_reported_calls=usage_calls,
                verdict_counts=dict(st["verdicts"]),
            )

        total_cases = len(case_records)
        report = EvaluationReport(
            evaluation_id=uuid.uuid4().hex[:16],
            profile_name=profile_name,
            created_at=datetime.now(UTC),
            repeats_per_case=repeats_per_case,
            case_count=total_cases,
            consistent_case_rate=round(consistent_cases / total_cases, 4) if total_cases else 1.0,
            disagreement_rate=round(disagree_count / total_cases, 4) if total_cases else 0.0,
            verdict_distribution=dict(verdict_counts),
            cases=case_records,
            model_summaries=model_summaries,
            provider_health=health,
            advisory_only=True,
            risk_engine_final_veto=True,
        )
        if self._store is not None:
            self._store.save(report)
        return report

    @staticmethod
    def export_report_json(report: EvaluationReport, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return out_path
