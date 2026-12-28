"""Regression & E2E tests for Core Integration Review Corrections.

Covers:
1. Authoritative paper-engine initialization order, idempotency, conflict
   detection, provisional pre-runtime promotion, concurrency, and persistence.
2. Explicit AI committee failure policy (timeout, malformed, partial failure,
   unavailable/exception, disagreement, opposition, and explicit strategy-only).
3. Saved Strategy Lab configurations flowing through StrategyRegistry into
   OpportunityScanner, TradeSetupValidator, and RealisticPaperTradingEngine
   with immutable version/parameter attribution.
4. Full E2E integrated workflow through PENDING_APPROVAL and restart recovery.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.committee import (
    AgentCallStatus,
    AgentOpinion,
    CommitteeConfig,
    CommitteeDecision,
    CommitteeRole,
    CommitteeVerdict,
)
from nexustrade.core.config import (
    AgentConfig,
    BrokerEntry,
    ExecutionConfig,
    LLMConfig,
    LLMProviderConfig,
    MarketConfig,
    NexusTradeConfig,
)
from nexustrade.core.models import OHLCV, Quote
from nexustrade.paper_trading import (
    PaperCostModel,
    PaperEngineConfigConflictError,
    PaperOrderStatus,
    PaperTradingStore,
    RealisticPaperTradingEngine,
    get_shared_paper_engine,
    initialize_shared_paper_engine,
    is_shared_paper_engine_provisional,
    reset_shared_paper_engine,
)
from nexustrade.risk.portfolio_risk import PortfolioRiskConfig, RiskDecisionStore
from nexustrade.runtime import paper_loop as paper_loop_mod
from nexustrade.runtime.paper_loop import PaperTradingLoop
from nexustrade.runtime.pipeline import IntelligencePipeline
from nexustrade.scanner import OpportunityScanner, ScannerConfig, WatchlistItem
from nexustrade.scanner.models import MarketTrend, OpportunityCandidate, ScoreBreakdown
from nexustrade.strategy import (
    StrategyConfigStore,
    StrategyRegistry,
    compute_config_version,
    load_saved_strategies,
)
from nexustrade.trade_validation import SetupValidationConfig, SetupValidationStore
from nexustrade.web.api import strategies as strategies_api
from nexustrade.web.app import app


def _loop_config(
    *,
    initial_cash: float = 100_000.0,
    commission_pct: float = 0.0005,
    slippage_pct: float = 0.001,
    database_path: str | None = None,
    shortable_markets: list[str] | None = None,
    max_position_pct: float = 0.10,
    max_open_positions: int = 5,
) -> NexusTradeConfig:
    bcfg: dict[str, Any] = {
        "initial_cash": initial_cash,
        "commission_pct": commission_pct,
        "slippage_pct": slippage_pct,
        "shortable_markets": list(shortable_markets or []),
    }
    if database_path is not None:
        bcfg["database_path"] = database_path
    cfg = NexusTradeConfig(
        llm=LLMConfig(
            mode="local",
            fast=LLMProviderConfig(provider="ollama", model="test-model"),
            deep=LLMProviderConfig(provider="ollama", model="test-model"),
        ),
        agents=AgentConfig(enabled=[]),
        execution=ExecutionConfig(
            mode="python",
            brokers=[BrokerEntry(name="paper", enabled=True, markets=["us_equity"], config=bcfg)],
        ),
        markets={"us_equity": MarketConfig(symbols=["AAPL"])},
    )
    cfg.risk.max_position_pct = max_position_pct
    cfg.risk.circuit_breaker.max_open_positions = max_open_positions
    return cfg


def _make_bars(
    symbol: str = "AAPL",
    timeframe: str = "1d",
    closes: list[float] | None = None,
    *,
    as_of: datetime | None = None,
) -> list[OHLCV]:
    if closes is None:
        closes = [100.0 - 0.1 * i for i in range(40)] + [96.0 + 1.2 * i for i in range(1, 30)]
    end_open = (as_of or datetime.now(UTC)).replace(hour=0, minute=0, second=0, microsecond=0)
    step = timedelta(days=1) if timeframe == "1d" else timedelta(hours=1)
    start = end_open - step * (len(closes) + 1)
    bars: list[OHLCV] = []
    prev = closes[0]
    for i, c in enumerate(closes):
        o = prev
        h = max(o, c) + 0.8
        lo = min(o, c) - 0.8
        bars.append(
            OHLCV(
                timestamp=start + step * i,
                open=round(o, 4),
                high=round(h, 4),
                low=round(lo, 4),
                close=round(c, 4),
                volume=150_000.0 + i * 1_000.0,
                symbol=symbol,
                timeframe=timeframe,
                source="test_feed",
            )
        )
        prev = c
    return bars


def _valid_json_opinion(verdict: str = "BUY", confidence: float = 0.8) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "confidence": confidence,
            "supporting_evidence": ["Closed trend and momentum align."],
            "risks": ["Volatility expansion risk."],
            "invalidation_conditions": ["Close below structural swing low."],
            "reasoning": f"Independent review returns {verdict}.",
        }
    )


class _ScriptedLLM:
    """Deterministic LLM router returning scripted per-call outputs or exceptions."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls = 0
        self._lock = threading.Lock()

    async def complete_with_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self.calls += 1
            idx = self.calls
        return await self._handler(idx, args, kwargs)


def _make_fixed_candidate(
    bars: list[OHLCV],
    *,
    symbol: str = "AAPL",
    market: str = "us_equity",
    timeframe: str = "1d",
    direction: str = "long",
    strategy_name: str = "test_ema",
    config_id: str | None = "sc_test_1",
    config_version: str | None = "ver_abc123",
    params_snapshot: dict[str, Any] | None = None,
) -> OpportunityCandidate:
    last = bars[-1]
    entry = float(last.close)
    sl = round(entry - 4.0, 4) if direction == "long" else round(entry + 4.0, 4)
    tp = round(entry + 10.0, 4) if direction == "long" else round(entry - 10.0, 4)
    return OpportunityCandidate(
        candidate_id=f"cand_{symbol}_{direction}",
        dedup_key=f"{symbol}:{timeframe}:{direction}:{config_id or strategy_name}:{last.timestamp.isoformat()}",
        symbol=symbol,
        market=market,
        timeframe=timeframe,
        direction=direction,  # type: ignore[arg-type]
        market_trend=MarketTrend.BULLISH if direction == "long" else MarketTrend.BEARISH,
        strategy_id=config_id or strategy_name,
        strategy_name=strategy_name,
        strategy_version="ver_abc123",
        strategy_config_id=config_id,
        strategy_config_version=config_version,
        strategy_params_snapshot=dict(params_snapshot or {"fast_period": 5, "slow_period": 12}),
        signal_timestamp=last.timestamp,
        closed_at=last.timestamp + timedelta(days=1),
        entry_price=entry,
        entry_zone=(entry - 0.2, entry + 0.2),
        stop_loss_price=sl,
        targets=(tp,),
        reward_risk_ratio=2.5,
        invalidation_price=sl,
        score=80.0,
        score_breakdown=ScoreBreakdown(
            trend_alignment=25.0,
            indicator_confirmation=20.0,
            setup_clarity=15.0,
            volatility_suitability=12.0,
            mtf_agreement=8.0,
            total_score=80.0,
        ),
        reasons=("Deterministic test candidate",),
    )


class _SingleCandidateScanner:
    def __init__(self, cand: OpportunityCandidate) -> None:
        self._cand = cand

    def scan_bars(self, *args: Any, **kwargs: Any) -> Any:
        from nexustrade.scanner.models import ScanResult

        now = datetime.now(UTC)
        return ScanResult(
            generated_at=now,
            as_of=kwargs.get("as_of") or now,
            watchlist_size=1,
            instruments_scanned=1,
            evaluations_run=1,
            candidates=[self._cand],
        )


def _make_engine(
    tmp_path: Path,
    *,
    initial_cash: float = 100_000.0,
    max_open_positions: int = 5,
    max_position_pct: float = 0.50,
    risk_per_trade_pct: float = 0.02,
) -> RealisticPaperTradingEngine:
    return RealisticPaperTradingEngine(
        initial_cash=initial_cash,
        cost_model=PaperCostModel(
            commission_pct=0.0005,
            exchange_fee_pct=0.0,
            tax_pct=0.0,
            spread_pct=0.0,
            slippage_pct=0.0005,
        ),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=max_open_positions,
        ),
        store=PaperTradingStore(tmp_path / "paper.sqlite3"),
        validation_store=SetupValidationStore(tmp_path / "validations.sqlite3"),
        decision_store=RiskDecisionStore(tmp_path / "risk_decisions.sqlite3"),
    )


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(paper_loop_mod, "_LOOP", None)
    reset_shared_paper_engine()
    yield
    reset_shared_paper_engine()


# ----------------------------------------------------------------------
# Finding 1: Authoritative Paper-Engine Initialization Safety
# ----------------------------------------------------------------------


def test_pre_runtime_api_read_does_not_lock_runtime_into_defaults(tmp_path: Path) -> None:
    client = TestClient(app)
    r = client.get("/portfolio")
    assert r.status_code == 200
    assert is_shared_paper_engine_provisional() is True
    assert r.json()["cash"] == pytest.approx(100_000.0)

    # Runtime now boots with custom cash, costs, shortable markets, and risk config.
    cfg = _loop_config(
        initial_cash=250_000.0,
        commission_pct=0.0012,
        slippage_pct=0.002,
        shortable_markets=["us_equity"],
        max_position_pct=0.15,
    )
    loop = PaperTradingLoop(cfg, config_path="runtime-init.yaml")
    assert is_shared_paper_engine_provisional() is False
    assert loop.paper_engine is get_shared_paper_engine()
    assert loop.paper_engine.get_portfolio_state().cash == pytest.approx(250_000.0)
    assert loop.paper_engine.cost_model.commission_pct == pytest.approx(0.0012)
    assert loop.paper_engine.cost_model.slippage_pct == pytest.approx(0.002)
    assert "us_equity" in loop.paper_engine._shortable_markets
    assert loop.paper_engine.risk_manager.config.max_position_pct == pytest.approx(0.15)
    assert client.get("/portfolio").json()["cash"] == pytest.approx(250_000.0)


def test_repeated_init_idempotent_and_conflict_raises(tmp_path: Path) -> None:
    db_path = tmp_path / "acct.sqlite3"
    cm = PaperCostModel(commission_pct=0.001, slippage_pct=0.002)
    rc = PortfolioRiskConfig(max_position_pct=0.12, max_symbol_exposure_pct=0.15)
    eng1 = initialize_shared_paper_engine(
        database_path=db_path,
        initial_cash=150_000.0,
        cost_model=cm,
        risk_config=rc,
        shortable_markets=["us_equity"],
    )
    eng2 = initialize_shared_paper_engine(
        database_path=db_path,
        initial_cash=150_000.0,
        cost_model=cm,
        risk_config=rc,
        shortable_markets=["us_equity"],
    )
    assert eng2 is eng1

    # Conflicting initial_cash raises explicitly
    with pytest.raises(PaperEngineConfigConflictError, match="initial_cash"):
        initialize_shared_paper_engine(database_path=db_path, initial_cash=50_000.0)

    # Conflicting cost_model raises explicitly
    with pytest.raises(PaperEngineConfigConflictError, match="cost_model"):
        initialize_shared_paper_engine(
            database_path=db_path,
            initial_cash=150_000.0,
            cost_model=PaperCostModel(commission_pct=0.005, slippage_pct=0.002),
        )

    # Conflicting shortable_markets raises explicitly
    with pytest.raises(PaperEngineConfigConflictError, match="shortable_markets"):
        initialize_shared_paper_engine(
            database_path=db_path,
            initial_cash=150_000.0,
            cost_model=cm,
            risk_config=rc,
            shortable_markets=[],
        )

    # Conflicting database_path raises explicitly
    with pytest.raises(PaperEngineConfigConflictError, match="database_path"):
        initialize_shared_paper_engine(
            database_path=tmp_path / "other.sqlite3",
            initial_cash=150_000.0,
        )


def test_persisted_account_recovery_and_conflict_preserves_state(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.sqlite3"
    eng = initialize_shared_paper_engine(database_path=db_path, initial_cash=200_000.0)
    order = eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=10.0,
        reference_price=100.0,
        stop_loss=95.0,
    )
    assert order.status == PaperOrderStatus.PENDING_APPROVAL

    # Simulate restart
    reset_shared_paper_engine()

    # Conflicting initial_cash against persisted account MUST fail without altering disk
    with pytest.raises(PaperEngineConfigConflictError, match="Persisted paper account"):
        initialize_shared_paper_engine(database_path=db_path, initial_cash=50_000.0)

    # Matching config recovers exact persisted state and order
    recovered = initialize_shared_paper_engine(database_path=db_path, initial_cash=200_000.0)
    assert recovered.get_portfolio_state().cash == pytest.approx(200_000.0)
    assert recovered.get_order(order.order_id) is not None


def test_pre_runtime_order_prevents_silent_replacement(tmp_path: Path) -> None:
    client = TestClient(app)
    r = client.post(
        "/paper-trading/orders",
        json={"symbol": "AAPL", "side": "buy", "quantity": 5, "reference_price": 100.0, "stop_loss": 95.0},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "pending_approval"

    # Attempting to boot runtime with conflicting cash MUST NOT discard the queued order
    with pytest.raises(PaperEngineConfigConflictError):
        initialize_shared_paper_engine(initial_cash=250_000.0)
    assert len(get_shared_paper_engine().list_orders()) == 1


def test_concurrent_initialization_returns_single_engine(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.sqlite3"
    results: list[RealisticPaperTradingEngine] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(6)

    def _worker() -> None:
        try:
            barrier.wait()
            eng = initialize_shared_paper_engine(database_path=db_path, initial_cash=175_000.0)
            results.append(eng)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(results) == 6
    assert len({id(e) for e in results}) == 1


# ----------------------------------------------------------------------
# Finding 2: Explicit AI Committee Failure Policy
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_committee_failure_modes_block_staging_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars = _make_bars("AAPL", "1d")
    as_of = bars[-1].timestamp + timedelta(days=1, minutes=5)
    cand = _make_fixed_candidate(bars)
    cost = {"commission_pct": 0.0005, "spread_pct": 0.0002, "slippage_pct": 0.0005}

    # 1. Router missing -> committee_unavailable
    eng1 = _make_engine(tmp_path / "c1")
    p1 = IntelligencePipeline(
        paper_engine=eng1,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=None,
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )
    r1 = await p1.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r1.staged_pending_orders == 0
    assert r1.outcomes[0].committee_status == "committee_unavailable"
    assert r1.outcomes[0].outcome == "blocked_committee_unavailable"
    assert eng1.list_orders() == []

    # 2. AICommittee.evaluate raises -> committee_unavailable (NO fallback!)
    async def _raise_eval(self: Any, evidence: Any) -> Any:
        raise RuntimeError("Committee service crashed")

    monkeypatch.setattr("nexustrade.runtime.pipeline.AICommittee.evaluate", _raise_eval)
    eng2 = _make_engine(tmp_path / "c2")
    p2 = IntelligencePipeline(
        paper_engine=eng2,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=_ScriptedLLM(lambda i, a, k: None),
    )
    r2 = await p2.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r2.staged_pending_orders == 0
    assert r2.outcomes[0].committee_status == "committee_unavailable"
    assert "crashed" in (r2.outcomes[0].committee_error or "")
    monkeypatch.undo()

    # 3. All agents time out -> committee_insufficient_data (NO pending order)
    async def _all_timeout(idx: int, args: Any, kwargs: Any) -> Any:
        raise TimeoutError("provider timed out")

    eng3 = _make_engine(tmp_path / "c3")
    p3 = IntelligencePipeline(
        paper_engine=eng3,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=_ScriptedLLM(_all_timeout),
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )
    r3 = await p3.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r3.staged_pending_orders == 0
    assert r3.outcomes[0].committee_status == "committee_insufficient_data"
    assert r3.outcomes[0].committee_failed_agents == 4
    assert len(r3.outcomes[0].committee_agent_details) == 4
    assert eng3.list_orders() == []

    # 4. Malformed JSON output (1 malformed + 3 BUY) -> committee_malformed_output
    async def _one_malformed(idx: int, args: Any, kwargs: Any) -> Any:
        if idx == 1:
            return {"content": "NOT JSON {{{", "provider": "p", "model": "m"}
        return {"content": _valid_json_opinion("BUY", 0.85), "provider": "p", "model": "m"}

    eng4 = _make_engine(tmp_path / "c4")
    p4 = IntelligencePipeline(
        paper_engine=eng4,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=_ScriptedLLM(_one_malformed),
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )
    r4 = await p4.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r4.staged_pending_orders == 0
    assert r4.outcomes[0].committee_status == "committee_malformed_output"
    assert len(r4.outcomes[0].committee_malformed_agents) == 1
    assert eng4.list_orders() == []

    # 5. Partial failure (3 BUY + 1 timeout) -> committee_partial_failure
    async def _one_timeout(idx: int, args: Any, kwargs: Any) -> Any:
        if idx == 2:
            raise TimeoutError("single agent timeout")
        return {"content": _valid_json_opinion("BUY", 0.85), "provider": "p", "model": "m"}

    eng5 = _make_engine(tmp_path / "c5")
    p5 = IntelligencePipeline(
        paper_engine=eng5,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=_ScriptedLLM(_one_timeout),
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )
    r5 = await p5.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r5.staged_pending_orders == 0
    assert r5.outcomes[0].committee_status == "committee_partial_failure"
    assert r5.outcomes[0].committee_failed_agents == 1
    assert eng5.list_orders() == []

    # 6. Disagreement (2 BUY vs 2 SELL) -> committee_disagreed
    async def _split_votes(idx: int, args: Any, kwargs: Any) -> Any:
        v = "BUY" if idx <= 2 else "SELL"
        return {"content": _valid_json_opinion(v, 0.8), "provider": "p", "model": "m"}

    eng6 = _make_engine(tmp_path / "c6")
    p6 = IntelligencePipeline(
        paper_engine=eng6,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=_ScriptedLLM(_split_votes),
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )
    r6 = await p6.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r6.staged_pending_orders == 0
    assert r6.outcomes[0].committee_status == "committee_disagreed"
    assert r6.outcomes[0].committee_disagreement_detected is True
    assert eng6.list_orders() == []

    # 7. Unanimous opposition (4 SELL on LONG) -> committee_opposed
    async def _all_sell(idx: int, args: Any, kwargs: Any) -> Any:
        return {"content": _valid_json_opinion("SELL", 0.85), "provider": "p", "model": "m"}

    eng7 = _make_engine(tmp_path / "c7")
    p7 = IntelligencePipeline(
        paper_engine=eng7,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=_ScriptedLLM(_all_sell),
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )
    r7 = await p7.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        cost_profile=cost,
        as_of=as_of,
    )
    assert r7.staged_pending_orders == 0
    assert r7.outcomes[0].committee_status == "committee_opposed"
    assert eng7.list_orders() == []


@pytest.mark.asyncio
async def test_explicit_strategy_only_mode_and_contradictory_flags(tmp_path: Path) -> None:
    bars = _make_bars("AAPL", "1d")
    as_of = bars[-1].timestamp + timedelta(days=1, minutes=5)
    cand = _make_fixed_candidate(bars)
    cost = {"commission_pct": 0.0005, "spread_pct": 0.0002, "slippage_pct": 0.0005}

    eng = _make_engine(tmp_path)
    pipeline = IntelligencePipeline(
        paper_engine=eng,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
        llm_router=None,
    )

    with pytest.raises(ValueError, match="Contradictory"):
        await pipeline.run_on_bars(
            {("AAPL", "1d"): bars},
            watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
            committee_policy="require_committee",
            run_committee=False,
            cost_profile=cost,
            as_of=as_of,
        )

    res = await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        committee_policy="strategy_only",
        cost_profile=cost,
        as_of=as_of,
    )
    assert res.execution_mode == "strategy_only"
    assert res.committee_policy == "strategy_only"
    assert any("strategy_only" in w for w in res.warnings)
    assert res.staged_pending_orders == 1
    out = res.outcomes[0]
    assert out.committee_status == "strategy_only_explicit"
    order = eng.get_order(out.order_id or "")
    assert order is not None
    assert order.status == PaperOrderStatus.PENDING_APPROVAL
    assert order.metadata["strategy_only_explicit"] is True
    assert any(ev.event_type == "pipeline_run" and ev.metadata.get("execution_mode") == "strategy_only" for ev in eng._audit)


# ----------------------------------------------------------------------
# Finding 3: Saved Strategy Lab Configs -> Actual Execution & Attribution
# ----------------------------------------------------------------------


def test_saved_strategy_params_change_execution_and_disabled_skipped(tmp_path: Path) -> None:
    store = StrategyConfigStore(tmp_path / "strats.sqlite3")
    now = datetime.now(UTC).isoformat()

    # Construct series where short EMA(3)/EMA(6) crosses up on the final bar,
    # whereas slow EMA(15)/EMA(40) has NOT crossed up yet.
    closes = [120.0 - 0.5 * i for i in range(45)] + [97.0, 97.2, 97.5, 98.0, 102.0]
    bars = _make_bars("AAPL", "1d", closes)
    as_of = bars[-1].timestamp + timedelta(days=1, minutes=5)

    store.save(
        {
            "config_id": "sc_fast",
            "name": "fast_ema_cfg",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "allow_long": True,
            "allow_short": False,
            "markets": ["us_equity"],
            "symbols": ["AAPL"],
            "params": {"fast_period": 3, "slow_period": 6},
            "enabled": True,
            "updated_at": now,
        }
    )
    store.save(
        {
            "config_id": "sc_slow",
            "name": "slow_ema_cfg",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "allow_long": True,
            "allow_short": False,
            "markets": ["us_equity"],
            "symbols": ["AAPL"],
            "params": {"fast_period": 15, "slow_period": 40},
            "enabled": True,
            "updated_at": now,
        }
    )
    store.save(
        {
            "config_id": "sc_bad",
            "name": "invalid_ema_cfg",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "params": {"fast_period": 20, "slow_period": 10},  # invalid: fast >= slow
            "enabled": True,
            "updated_at": now,
        }
    )

    loaded = load_saved_strategies(store)
    assert len(loaded.strategies) == 2
    assert len(loaded.invalid_configs) == 1
    assert loaded.invalid_configs[0]["config_id"] == "sc_bad"

    # Scan with fast vs slow strategy explicitly demonstrates parameter sensitivity
    sc_fast = OpportunityScanner(
        config=ScannerConfig(timeframes=["1d"], min_quality_score=0.0, min_candles=20),
        custom_strategies=[s for s in loaded.strategies if s.strategy_id == "sc_fast"],
    )
    res_fast = sc_fast.scan_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        as_of=as_of,
    )
    sc_slow = OpportunityScanner(
        config=ScannerConfig(timeframes=["1d"], min_quality_score=0.0, min_candles=20),
        custom_strategies=[s for s in loaded.strategies if s.strategy_id == "sc_slow"],
    )
    res_slow = sc_slow.scan_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        as_of=as_of,
    )
    assert len(res_fast.candidates) == 1
    assert res_fast.candidates[0].strategy_config_id == "sc_fast"
    assert res_fast.candidates[0].strategy_params_snapshot["fast_period"] == 3
    assert res_fast.candidates[0].strategy_params_snapshot["slow_period"] == 6
    assert len(res_slow.candidates) == 0


@pytest.mark.asyncio
async def test_all_disabled_configs_never_fall_back_to_defaults(tmp_path: Path) -> None:
    store = StrategyConfigStore(tmp_path / "strats.sqlite3")
    store.save(
        {
            "config_id": "sc_disabled",
            "name": "disabled_ema",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "params": {"fast_period": 3, "slow_period": 6},
            "enabled": False,
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    eng = _make_engine(tmp_path)
    pipeline = IntelligencePipeline(paper_engine=eng, strategy_config_store=store)
    bars = _make_bars("AAPL", "1d")
    res = await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        committee_policy="strategy_only",
        as_of=bars[-1].timestamp + timedelta(days=1),
    )
    assert res.strategy_source == "saved_configs"
    assert res.active_strategy_config_ids == []
    assert res.disabled_strategy_config_ids == ["sc_disabled"]
    assert res.candidates_found == 0
    assert res.staged_pending_orders == 0
    assert any("refusing to fall back" in w.lower() for w in res.warnings)


# ----------------------------------------------------------------------
# Section 4: Complete End-to-End Integrated Workflow & Restart Recovery
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_saved_strategy_to_pending_approval_and_restart_recovery(
    tmp_path: Path,
) -> None:
    # 1. Save an enabled strategy config (ema_crossover fast=3, slow=6) and one disabled config
    store = StrategyConfigStore(tmp_path / "strategy_configs.sqlite3")
    now = datetime.now(UTC).isoformat()
    closes = [120.0 - 0.5 * i for i in range(45)] + [97.0, 97.2, 97.5, 98.0, 102.0]
    bars = _make_bars("AAPL", "1d", closes)
    as_of = bars[-1].timestamp + timedelta(days=1, minutes=5)
    cost = {"commission_pct": 0.0005, "spread_pct": 0.0002, "slippage_pct": 0.0005}

    saved = store.save(
        {
            "config_id": "sc_e2e_ema",
            "name": "e2e_ema_3_6",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "allow_long": True,
            "allow_short": False,
            "markets": ["us_equity"],
            "symbols": ["AAPL"],
            "params": {"fast_period": 3, "slow_period": 6},
            "enabled": True,
            "updated_at": now,
        }
    )
    orig_version = saved["config_version"]

    store.save(
        {
            "config_id": "sc_e2e_off",
            "name": "e2e_disabled",
            "strategy_type": "sma_crossover",
            "timeframe": "1d",
            "params": {"fast_period": 3, "slow_period": 6},
            "enabled": False,
            "updated_at": now,
        }
    )

    # 2. Initialize authoritative engine
    db_path = tmp_path / "paper_trading.sqlite3"
    val_store = SetupValidationStore(tmp_path / "validations.sqlite3")
    dec_store = RiskDecisionStore(tmp_path / "risk_decisions.sqlite3")
    eng = initialize_shared_paper_engine(
        database_path=db_path,
        initial_cash=100_000.0,
        validation_store=val_store,
        decision_store=dec_store,
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.01,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
    )

    async def _all_buy(idx: int, args: Any, kwargs: Any) -> Any:
        return {"content": _valid_json_opinion("BUY", 0.9), "provider": "stub", "model": "m1"}

    pipeline = IntelligencePipeline(
        paper_engine=eng,
        strategy_config_store=store,
        llm_router=_ScriptedLLM(_all_buy),
        committee_config=CommitteeConfig(max_retries=0, retry_backoff_seconds=0.0),
    )

    scan_cfg = ScannerConfig(timeframes=["1d"], min_quality_score=0.0, min_candles=20)
    res1 = await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        scanner_config=scan_cfg,
        committee_policy="require_committee",
        cost_profile=cost,
        as_of=as_of,
    )
    assert res1.execution_mode == "committee_confirmed"
    assert res1.strategy_source == "saved_configs"
    assert res1.active_strategy_config_ids == ["sc_e2e_ema"]
    assert res1.disabled_strategy_config_ids == ["sc_e2e_off"]
    assert res1.candidates_found == 1
    assert res1.staged_pending_orders == 1

    out = res1.outcomes[0]
    assert out.committee_status == "committee_confirmed"
    assert out.strategy_config_id == "sc_e2e_ema"
    assert out.strategy_config_version == orig_version
    assert out.strategy_params_snapshot["fast_period"] == 3
    assert out.order_status == "pending_approval"
    assert eng.list_executions() == []  # ZERO auto-execution!

    plan = val_store.load(out.plan_id or "")
    assert plan is not None
    assert plan.strategy_config_id == "sc_e2e_ema"
    assert plan.strategy_config_version == orig_version
    assert plan.strategy_params_snapshot["fast_period"] == 3

    # 3. Duplicate run creates ZERO duplicate pending orders
    await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        scanner_config=scan_cfg,
        committee_policy="require_committee",
        cost_profile=cost,
        as_of=as_of,
    )
    assert len(eng.list_orders(status=PaperOrderStatus.PENDING_APPROVAL)) == 1

    # 4. Editing saved config creates a new version and NEVER mutates the existing trade plan or order
    updated = store.save(
        {
            "config_id": "sc_e2e_ema",
            "name": "e2e_ema_3_6",
            "strategy_type": "ema_crossover",
            "timeframe": "1d",
            "allow_long": True,
            "allow_short": False,
            "markets": ["us_equity"],
            "symbols": ["AAPL"],
            "params": {"fast_period": 8, "slow_period": 21},
            "enabled": True,
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    assert updated["config_version"] != orig_version
    plan_after_edit = val_store.load(out.plan_id or "")
    assert plan_after_edit is not None
    assert plan_after_edit.strategy_config_version == orig_version
    assert plan_after_edit.strategy_params_snapshot["fast_period"] == 3

    # 5. Restart recovery preserves account, pending order, attribution, and audit history
    reset_shared_paper_engine()
    recovered = initialize_shared_paper_engine(
        database_path=db_path,
        initial_cash=100_000.0,
        validation_store=val_store,
        decision_store=dec_store,
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.01,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
    )
    rec_order = recovered.get_order(out.order_id or "")
    assert rec_order is not None
    assert rec_order.status == PaperOrderStatus.PENDING_APPROVAL
    assert rec_order.metadata["strategy_config_id"] == "sc_e2e_ema"
    assert rec_order.metadata["strategy_config_version"] == orig_version
    assert rec_order.metadata["strategy_params_snapshot"]["fast_period"] == 3
    assert any(ev.event_type == "pipeline_run" for ev in recovered._audit)


@pytest.mark.asyncio
async def test_risk_rejection_prevents_pending_order(tmp_path: Path) -> None:
    bars = _make_bars("AAPL", "1d")
    as_of = bars[-1].timestamp + timedelta(days=1, minutes=5)
    cand = _make_fixed_candidate(bars)
    cost = {"commission_pct": 0.0005, "spread_pct": 0.0002, "slippage_pct": 0.0005}

    # Pass Phase 8 setup validation, then trip the deterministic Phase 9 circuit breaker
    # so the risk engine explicitly vetoes staging a pending order.
    eng = _make_engine(tmp_path, initial_cash=100_000.0, max_open_positions=1)
    eng.risk_manager.circuit_breaker._trigger("Daily loss limit breached (regression test)")
    pipeline = IntelligencePipeline(
        paper_engine=eng,
        scanner=_SingleCandidateScanner(cand),  # type: ignore[arg-type]
    )
    res = await pipeline.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        committee_policy="strategy_only",
        cost_profile=cost,
        as_of=as_of,
    )
    assert res.staged_pending_orders == 0
    assert res.outcomes[0].outcome == "rejected_by_risk"
    assert eng.list_orders(status=PaperOrderStatus.PENDING_APPROVAL) == []


def test_persisted_audit_and_idempotency_prevent_provisional_replacement(tmp_path: Path) -> None:
    """Any persisted audit event, idempotency key, or balance change blocks engine replacement."""
    from nexustrade.paper_trading.models import PaperAuditEvent
    from nexustrade.paper_trading.singleton import set_shared_paper_engine

    # Case A: persisted audit event alone
    db_a = tmp_path / "audit_only.sqlite3"
    store_a = PaperTradingStore(db_a)
    store_a.save_audit(
        PaperAuditEvent(
            event_id="ev_persist_1",
            event_type="manual_note",
            detail="Existing persisted audit trail",
            timestamp=datetime.now(UTC),
        )
    )
    assert store_a.has_persisted_activity() is True
    eng_a = RealisticPaperTradingEngine(initial_cash=100_000.0, store=store_a)
    set_shared_paper_engine(eng_a, database_path=db_a, provisional=True)
    with pytest.raises(PaperEngineConfigConflictError, match="initial_cash"):
        initialize_shared_paper_engine(database_path=db_a, initial_cash=250_000.0)
    reset_shared_paper_engine()

    # Case B: persisted idempotency key alone
    db_b = tmp_path / "idem_only.sqlite3"
    store_b = PaperTradingStore(db_b)
    assert store_b.register_idempotency_key("submit:plan:123", "po_old_1") is True
    assert store_b.has_persisted_activity() is True
    eng_b = RealisticPaperTradingEngine(initial_cash=100_000.0, store=store_b)
    set_shared_paper_engine(eng_b, database_path=db_b, provisional=True)
    with pytest.raises(PaperEngineConfigConflictError, match="initial_cash"):
        initialize_shared_paper_engine(database_path=db_b, initial_cash=250_000.0)
    reset_shared_paper_engine()

    # Case C: balance change alone inside paper_account
    db_c = tmp_path / "bal_only.sqlite3"
    store_c = PaperTradingStore(db_c)
    store_c.save_account({"initial_cash": 100_000.0, "cash": 99_500.0})
    assert store_c.has_persisted_activity() is True
    eng_c = RealisticPaperTradingEngine(initial_cash=100_000.0, store=store_c)
    set_shared_paper_engine(eng_c, database_path=db_c, provisional=True)
    with pytest.raises(PaperEngineConfigConflictError, match="initial_cash"):
        initialize_shared_paper_engine(database_path=db_c, initial_cash=250_000.0)


def test_run_pipeline_api_committee_policy_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify legacy run_committee and new committee_policy API contract."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    recorded_calls: list[dict[str, Any]] = []

    async def _fake_pipeline(**kwargs: Any) -> Any:
        from nexustrade.runtime.pipeline import PipelineRunResult

        recorded_calls.append(kwargs)
        eff = kwargs["committee_policy"]
        if eff is None:
            eff = "strategy_only" if kwargs["run_committee"] is False else "require_committee"
        elif kwargs["run_committee"] is not None:
            if (eff == "require_committee" and not kwargs["run_committee"]) or (
                eff == "strategy_only" and kwargs["run_committee"]
            ):
                raise ValueError("Contradictory options")
        return PipelineRunResult(
            as_of=datetime.now(UTC),
            execution_mode="strategy_only" if eff == "strategy_only" else "committee_confirmed",
            committee_policy=eff,
            symbols_scanned=0,
            candidates_found=0,
            rejected_by_scanner=0,
            validated_plans=0,
            staged_pending_orders=0,
            blocked_or_rejected=0,
        )

    fake_loop = SimpleNamespace(
        config=_loop_config(),
        run_strategy_pipeline=_fake_pipeline,
    )
    monkeypatch.setattr(paper_loop_mod, "_LOOP", fake_loop)
    client = TestClient(app)

    # 1. Omitted both -> safe default require_committee
    r_default = client.post("/opportunities/run-pipeline", json={})
    assert r_default.status_code == 200
    assert r_default.json()["committee_policy"] == "require_committee"

    # 2. Legacy client sending run_committee=false -> succeeds as strategy_only!
    r_legacy = client.post("/opportunities/run-pipeline", json={"run_committee": False})
    assert r_legacy.status_code == 200
    assert r_legacy.json()["committee_policy"] == "strategy_only"

    # 3. Legacy client sending run_committee=true -> require_committee
    r_legacy_true = client.post("/opportunities/run-pipeline", json={"run_committee": True})
    assert r_legacy_true.status_code == 200
    assert r_legacy_true.json()["committee_policy"] == "require_committee"

    # 4. New committee_policy=strategy_only
    r_new = client.post("/opportunities/run-pipeline", json={"committee_policy": "strategy_only"})
    assert r_new.status_code == 200
    assert r_new.json()["committee_policy"] == "strategy_only"

    # 5. Contradictory requests rejected cleanly with HTTP 400
    r_bad1 = client.post(
        "/opportunities/run-pipeline",
        json={"committee_policy": "require_committee", "run_committee": False},
    )
    assert r_bad1.status_code == 400
    r_bad2 = client.post(
        "/opportunities/run-pipeline",
        json={"committee_policy": "strategy_only", "run_committee": True},
    )
    assert r_bad2.status_code == 400

