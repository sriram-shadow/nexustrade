"""Repeatable historical & synthetic evaluation and SQLite store for Phase 7 AI Committee."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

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
from nexustrade.data.historical import HistoricalBarStore
from nexustrade.strategy.base import timeframe_duration


class HistoricalDataUnavailableError(ValueError):
    """Raised when no real historical market data satisfies benchmark criteria."""


class EvaluationCase(BaseModel):
    """One reproducible benchmark case evaluated identically across models/providers."""

    case_id: str
    label: str
    symbol: str
    market: str
    data_origin: Literal["real_historical", "synthetic_archetype"]
    timeframes: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    expected_regime_hint: str = ""
    evidence: CommitteeEvidencePacket


class CaseRunRecord(BaseModel):
    """Recorded committee decision & repeatability metrics for one benchmark case."""

    case_id: str
    label: str
    symbol: str
    data_origin: Literal["real_historical", "synthetic_archetype"]
    verdict: CommitteeVerdict
    confidence: float
    confidence_note: str = (
        "Model-reported/self-assessed confidence; not calibrated against ground-truth outcomes."
    )
    disagreement_detected: bool
    valid_agent_count: int
    failed_agent_count: int
    decisions: list[CommitteeDecision] = Field(default_factory=list)
    verdict_consistent_across_repeats: bool = True


class ModelEvaluationSummary(BaseModel):
    """Aggregated telemetry per evaluated (provider, model) on identical cases."""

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
    """
    Persistable, exportable benchmark report (synthetic archetypes kept separate from real data).
    """

    evaluation_id: str
    profile_name: str
    created_at: datetime
    data_origin: Literal["real_historical", "synthetic_archetype", "mixed"]
    evidence_fingerprint: str
    available_symbols: list[str] = Field(default_factory=list)
    available_timeframes: list[str] = Field(default_factory=list)
    historical_sources: list[str] = Field(default_factory=list)
    repeats_per_case: int = 1
    case_count: int
    consistent_case_rate: float
    disagreement_rate: float
    verdict_distribution: dict[str, int] = Field(default_factory=dict)
    cases: list[CaseRunRecord] = Field(default_factory=list)
    model_summaries: dict[str, ModelEvaluationSummary] = Field(default_factory=dict)
    provider_health: dict[str, ProviderHealthSnapshot] = Field(default_factory=dict)
    confidence_note: str = (
        "All agent confidence values are model-reported/self-assessed, not calibrated "
        "probabilities."
    )
    evaluation_scope_note: str = (
        "Consistent_case_rate and disagreement_rate measure repeatability and inter-agent "
        "consensus only; "
        "predictive accuracy requires verified forward outcomes and is NOT claimed here."
    )
    advisory_only: bool = True
    risk_engine_final_veto: bool = True


class ProfileComparisonReport(BaseModel):
    """Side-by-side comparison of multiple provider/model profiles on identical cases."""

    comparison_id: str
    created_at: datetime
    data_origin: Literal["real_historical", "synthetic_archetype", "mixed"]
    evidence_fingerprint: str
    available_symbols: list[str] = Field(default_factory=list)
    available_timeframes: list[str] = Field(default_factory=list)
    profiles: dict[str, EvaluationReport] = Field(default_factory=dict)
    case_verdicts_by_profile: dict[str, dict[str, CommitteeVerdict]] = Field(
        default_factory=dict
    )
    unanimous_profile_agreement_rate: float = 0.0
    evaluation_scope_note: str = (
        "Comparison contrasts profile verdicts, repeatability, latency, and reported token "
        "consumption "
        "on identical closed evidence; it does not rank trading profitability without forward "
        "outcomes."
    )


def _infer_market(symbol: str) -> str:
    up = symbol.strip().upper()
    if up.endswith((".NS", ".BO")):
        return "india_equity"
    if up in {"XAUUSD", "XAUUSD=X", "XAGUSD", "XAGUSD=X"}:
        return "precious_metals"
    if "=" in up or "/" in up:
        return "forex"
    return "us_equity"


def _compute_evidence_fingerprint(cases: Sequence[EvaluationCase]) -> str:
    payload = [
        {
            "case_id": c.case_id,
            "data_origin": c.data_origin,
            "evidence": c.evidence.model_dump(mode="json"),
        }
        for c in cases
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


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
                source="synthetic_archetype",
            )
        )
    return bars


def build_synthetic_benchmark_cases(
    *,
    as_of: datetime | None = None,
    analyzer: MarketContextAnalyzer | None = None,
) -> list[EvaluationCase]:
    """Create five synthetic unit-test archetypes (explicitly NOT real market data)."""
    ref = as_of.astimezone(UTC) if as_of is not None else datetime(2025, 4, 15, 12, 0, tzinfo=UTC)
    ctx_analyzer = analyzer or MarketContextAnalyzer()

    bull_1d = _synth_bars(
        [100.0 + i * 1.2 for i in range(45)], symbol="AAPL", timeframe="1d", as_of=ref
    )
    bull_1h = _synth_bars(
        [140.0 + i * 0.4 for i in range(45)], symbol="AAPL", timeframe="1h", as_of=ref
    )
    bear_1d = _synth_bars(
        [220.0 - i * 1.3 for i in range(45)], symbol="MSFT", timeframe="1d", as_of=ref
    )
    bear_1h = _synth_bars([170.0 - i * 0.5 for i in range(45)], symbol=(
        "MSFT"
    ), timeframe="1h", as_of=ref)

    cycle = [100.0, 100.7, 101.1, 100.7, 100.0, 99.3, 98.9, 99.3]
    side_1d = _synth_bars(
        [cycle[i % len(cycle)] for i in range(48)], symbol="EURUSD=X", timeframe="1d", as_of=ref
    )

    conf_1d = _synth_bars(
        [100.0 + i * 1.2 for i in range(45)], symbol="INFY.NS", timeframe="1d", as_of=ref
    )
    conf_1h = _synth_bars([160.0 - i * 0.6 for i in range(45)], symbol=(
        "INFY.NS"
    ), timeframe="1h", as_of=ref)

    short_1d = _synth_bars([100.0, 101.0, 102.0, 101.5], symbol="XAUUSD", timeframe="1d", as_of=ref)

    specs: list[tuple[str, str, str, str, dict[str, list[OHLCV]], dict[str, Any]]] = [
        (
            "synth_bullish",
            "bullish",
            "AAPL",
            "us_equity",
            {"1h": bull_1h, "1d": bull_1d},
            {"pe_ratio": 24.5},
        ),
        (
            "synth_bearish",
            "bearish",
            "MSFT",
            "us_equity",
            {"1h": bear_1h, "1d": bear_1d},
            {"pe_ratio": 36.0},
        ),
        ("synth_sideways", "sideways", "EURUSD=X", "forex", {"1d": side_1d}, {}),
        (
            "synth_conflicting",
            "conflicting_timeframes",
            "INFY.NS",
            "india_equity",
            {"1h": conf_1h, "1d": conf_1d},
            {},
        ),
        (
            "synth_insufficient",
            "insufficient_data",
            "XAUUSD",
            "precious_metals",
            {"1d": short_1d},
            {},
        ),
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
                data_origin="synthetic_archetype",
                timeframes=sorted(bars_map.keys()),
                sources=["synthetic_archetype"],
                expected_regime_hint=label,
                evidence=pkt,
            )
        )
    return cases


def build_standard_historical_cases(
    *,
    as_of: datetime | None = None,
    analyzer: MarketContextAnalyzer | None = None,
) -> list[EvaluationCase]:
    """Deprecated alias for :func:`build_synthetic_benchmark_cases`.

    Returns explicitly labeled synthetic archetypes, not real historical bars.
    """
    warnings.warn(
        "build_standard_historical_cases returns synthetic archetypes; use "
        "build_synthetic_benchmark_cases or build_historical_cases_from_store instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_synthetic_benchmark_cases(as_of=as_of, analyzer=analyzer)


def build_historical_cases_from_store(
    store: HistoricalBarStore,
    *,
    symbols: Sequence[str] | None = None,
    timeframes: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    source: str | None = None,
    min_candles: int = 20,
    window_bars: int = 80,
    fundamentals_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    market_by_symbol: Mapping[str, str] | None = None,
    max_cases: int = 20,
) -> list[EvaluationCase]:
    """Build real historical benchmark cases strictly from Phase 2 :class:`HistoricalBarStore`.

    Never synthesizes OHLCV bars or fabricates fundamentals. Raises
    :class:`HistoricalDataUnavailableError` when qualifying real bars do not exist.
    """
    if start is not None and (start.tzinfo is None or start.utcoffset() is None):
        raise ValueError("start must be timezone-aware")
    if end is not None and (end.tzinfo is None or end.utcoffset() is None):
        raise ValueError("end must be timezone-aware")

    inventory = store.list_available_series()
    if not inventory:
        raise HistoricalDataUnavailableError(
            "No historical OHLCV bars exist in HistoricalBarStore; cannot run real historical "
            "benchmark."
        )

    sym_filter = {s.strip().upper() for s in symbols} if symbols else None
    tf_filter = set(timeframes) if timeframes else None

    by_symbol: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in inventory:
        sym = str(row["symbol"])
        tf = str(row["timeframe"])
        src = str(row["source"])
        if sym_filter is not None and sym.upper() not in sym_filter:
            continue
        if tf_filter is not None and tf not in tf_filter:
            continue
        if source is not None and src != source:
            continue
        bar_count_obj = row["bar_count"]
        bar_count = int(bar_count_obj) if isinstance(bar_count_obj, (int, float, str)) else 0
        if bar_count < min_candles:
            continue
        by_symbol[sym].append(row)

    if not by_symbol:
        raise HistoricalDataUnavailableError(
            "No stored historical series meet symbol/timeframe/min_candles criteria "
            f"(min_candles={min_candles})."
        )

    cases: list[EvaluationCase] = []
    for sym in sorted(by_symbol.keys()):
        if len(cases) >= max_cases:
            break
        entries = by_symbol[sym]
        bars_by_tf: dict[str, list[OHLCV]] = {}
        sources_used: set[str] = set()
        tf_closes: list[datetime] = []

        # Pick deterministic highest-count source per timeframe so series never mix providers
        per_tf: dict[str, list[dict[str, object]]] = defaultdict(list)
        for ent in entries:
            per_tf[str(ent["timeframe"])].append(ent)

        for tf, opts in sorted(per_tf.items()):
            best = max(
                opts,
                key=lambda o: (
                    int(o["bar_count"]) if isinstance(o["bar_count"], (int, float, str)) else 0,
                    str(o["source"]),
                ),
            )
            best_start = best["start"]
            best_end = best["end"]
            if not isinstance(best_start, datetime) or not isinstance(best_end, datetime):
                continue
            q_start = max(start, best_start) if start is not None else best_start
            q_end = min(end, best_end) if end is not None else best_end
            if q_start > q_end:
                continue
            loaded = store.load(sym, tf, q_start, q_end, source=str(best["source"]))
            if len(loaded) < min_candles:
                continue
            sliced = loaded[-window_bars:] if window_bars > 0 else loaded
            bars_by_tf[tf] = sliced
            sources_used.add(str(best["source"]))
            tf_closes.append(sliced[-1].timestamp + timeframe_duration(tf))

        if not bars_by_tf:
            continue

        as_of = max(tf_closes)
        # Allow historical replay dates cleanly by relaxing wall-clock staleness relative to as_of
        max_span_secs = max(
            int((as_of - seq[0].timestamp).total_seconds()) + 86_400
            for seq in bars_by_tf.values()
        )
        hist_analyzer = MarketContextAnalyzer(
            config=MarketContextAnalyzer().config.model_copy(
                update={
                    "min_candles": min(min_candles, 30),
                    "max_stale_age_seconds": {tf: max_span_secs for tf in bars_by_tf},
                }
            )
        )
        mkt = (market_by_symbol or {}).get(sym) or _infer_market(sym)
        fund = (fundamentals_by_symbol or {}).get(sym, {})
        cid = f"hist_{sym}_{as_of.strftime('%Y%m%dT%H%M%SZ')}"

        pkt = build_evidence_packet(
            case_id=cid,
            symbol=sym,
            market=mkt,
            bars_by_timeframe=bars_by_tf,
            fundamentals=fund,
            as_of=as_of,
            min_candles=min_candles,
            context_analyzer=hist_analyzer,
        )
        cases.append(
            EvaluationCase(
                case_id=cid,
                label=f"historical:{sym}",
                symbol=sym,
                market=mkt,
                data_origin="real_historical",
                timeframes=sorted(bars_by_tf.keys()),
                sources=sorted(sources_used),
                evidence=pkt,
            )
        )

    if not cases:
        raise HistoricalDataUnavailableError(
            "Stored historical ranges contained insufficient bars after filtering."
        )
    return cases


class EvaluationStore:
    """SQLite persistence store keeping real-historical and synthetic reports distinct."""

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
                        data_origin TEXT NOT NULL DEFAULT 'real_historical',
                        created_at TEXT NOT NULL,
                        case_count INTEGER NOT NULL,
                        consistent_case_rate REAL NOT NULL,
                        report_json TEXT NOT NULL
                    )
                    """
                )
                cols = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(committee_evaluations)").fetchall()
                }
                if "data_origin" not in cols:
                    conn.execute(
                        "ALTER TABLE committee_evaluations ADD COLUMN data_origin TEXT NOT NULL "
                        "DEFAULT 'real_historical'"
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
                        evaluation_id, profile_name, data_origin, created_at,
                        case_count, consistent_case_rate, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.evaluation_id,
                        report.profile_name,
                        report.data_origin,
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

    def list_reports(
        self,
        limit: int = 50,
        *,
        data_origin: Literal["real_historical", "synthetic_archetype", "mixed"] | None = None,
    ) -> list[EvaluationReport]:
        conn = self._connect()
        try:
            if data_origin is not None:
                rows = conn.execute(
                    """
                    SELECT report_json FROM committee_evaluations
                    WHERE data_origin = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (data_origin, max(1, limit)),
                ).fetchall()
            else:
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
    """Runs identical cases across one or more four-agent profiles."""

    def __init__(self, *, store: EvaluationStore | None = None) -> None:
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
        if not cases:
            raise ValueError("Evaluation requires at least one EvaluationCase")

        cfg = config or CommitteeConfig()
        rel_tracker = tracker or ProviderReliabilityTracker(
            cooldown_threshold=cfg.cooldown_threshold,
            cooldown_seconds=cfg.cooldown_seconds,
        )
        committee = AICommittee(llm_router, config=cfg, tracker=rel_tracker)

        origins = {c.data_origin for c in cases}
        if len(origins) == 1:
            data_origin: Literal["real_historical", "synthetic_archetype", "mixed"] = next(
                iter(origins)
            )
        else:
            data_origin = "mixed"

        fingerprint = _compute_evidence_fingerprint(cases)
        available_symbols = sorted({c.symbol for c in cases})
        available_timeframes = sorted(
            {
                tf
                for c in cases
                for tf in (c.timeframes or list(c.evidence.timeframe_candles.keys()))
            }
        )
        historical_sources = sorted({src for c in cases for src in c.sources})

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
                    data_origin=case.data_origin,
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
            data_origin=data_origin,
            evidence_fingerprint=fingerprint,
            available_symbols=available_symbols,
            available_timeframes=available_timeframes,
            historical_sources=historical_sources,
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

    async def compare_profiles(
        self,
        *,
        profiles: Mapping[str, tuple[Any, CommitteeConfig]],
        cases: Sequence[EvaluationCase],
        repeats_per_case: int = 1,
    ) -> ProfileComparisonReport:
        """Evaluate multiple provider/model profiles on identical closed evidence cases."""
        if not profiles:
            raise ValueError("compare_profiles requires at least one profile")
        if not cases:
            raise ValueError("compare_profiles requires at least one EvaluationCase")

        reports: dict[str, EvaluationReport] = {}
        case_verdicts: dict[str, dict[str, CommitteeVerdict]] = defaultdict(dict)
        for name, (router, cfg) in profiles.items():
            rep = await self.evaluate_profile(
                profile_name=name,
                llm_router=router,
                cases=cases,
                config=cfg,
                repeats_per_case=repeats_per_case,
            )
            reports[name] = rep
            for c_rec in rep.cases:
                case_verdicts[c_rec.case_id][name] = c_rec.verdict

        first_rep = next(iter(reports.values()))
        fingerprints = {r.evidence_fingerprint for r in reports.values()}
        assert len(fingerprints) == 1

        unanimous = sum(
            1 for vmap in case_verdicts.values() if len(set(vmap.values())) == 1
        )
        rate = round(unanimous / len(cases), 4) if cases else 0.0

        return ProfileComparisonReport(
            comparison_id=uuid.uuid4().hex[:16],
            created_at=datetime.now(UTC),
            data_origin=first_rep.data_origin,
            evidence_fingerprint=first_rep.evidence_fingerprint,
            available_symbols=first_rep.available_symbols,
            available_timeframes=first_rep.available_timeframes,
            profiles=reports,
            case_verdicts_by_profile=dict(case_verdicts),
            unanimous_profile_agreement_rate=rate,
        )

    @staticmethod
    def export_report_json(report: EvaluationReport, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return out_path
