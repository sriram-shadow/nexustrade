"""Phase 15 — Complete End-to-End Integration Validation for NexusTrade 2.0.

Exercises real Phase 1–14 components end-to-end using deterministic market-data
fixtures and mocked external network edges (no paid APIs, no live trading).
"""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.committee import (
    AICommittee,
    AgentCallStatus,
    CommitteeConfig,
    CommitteeVerdict,
    build_evidence_packet,
)
from nexustrade.context import MarketContextAnalyzer
from nexustrade.core.config import DataConfig, ProviderReliabilityConfig
from nexustrade.core.exceptions import DataProviderError
from nexustrade.core.models import OHLCV, Quote
from nexustrade.data.cache import DataCache
from nexustrade.data.router import DataRouter
from nexustrade.evaluation import (
    EvaluationCostConfig,
    EvaluationStore,
    StrategyEvaluationEngine,
    StrategySpec,
)
from nexustrade.indicators import IndicatorEngine, IndicatorSpec
from nexustrade.paper_trading import (
    PaperCostModel,
    PaperOrderStatus,
    PaperTargetLeg,
    PaperTradingStore,
    RealisticPaperTradingEngine,
)
from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.risk.portfolio_risk import (
    MarketConstraints,
    PortfolioRiskConfig,
    PortfolioRiskManager,
    RiskDecisionStore,
    RiskVerdict,
)
from nexustrade.scanner import OpportunityScanner, ScannerConfig, WatchlistItem
from nexustrade.trade_validation import (
    SetupValidationConfig,
    SetupValidationStatus,
    SetupValidationStore,
    TradeSetupValidator,
)
from nexustrade.web.app import app
from nexustrade.web.trading_helpers import (
    build_candlestick_option,
    classify_quote_freshness,
    compute_indicator_frame,
)


def _deterministic_uptrend_bars(
    symbol: str = "AAPL",
    timeframe: str = "1d",
    count: int = 90,
    source: str = "yahoo",
    end_dt: datetime | None = None,
) -> list[OHLCV]:
    """Build deterministic trending closed OHLCV bars for repeatable integration tests."""
    end = end_dt or datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    step = timedelta(days=1) if timeframe == "1d" else timedelta(hours=1)
    start = end - step * count
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(count):
        # Gentle dip then sustained breakout uptrend with clean swing structure
        if i < 20:
            delta = 0.25 if i % 2 == 0 else -0.15
        elif 20 <= i < 28:
            delta = -0.35
        else:
            delta = 0.55 if i % 4 != 0 else -0.25
        open_px = round(px, 4)
        close_px = round(max(10.0, open_px + delta), 4)
        high_px = round(max(open_px, close_px) + 0.65, 4)
        low_px = round(min(open_px, close_px) - 0.55, 4)
        px = close_px
        bars.append(
            OHLCV(
                timestamp=start + step * i,
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=100_000.0 + i * 500.0,
                symbol=symbol,
                timeframe=timeframe,
                source=source,
            )
        )
    return bars


class _StubProvider:
    def __init__(
        self,
        name: str,
        bars_map: dict[tuple[str, str], list[OHLCV]] | None = None,
        quotes: dict[str, Quote] | None = None,
        *,
        supported_markets: list[str] | None = None,
        delay_seconds: float = 0.0,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.supported_markets = supported_markets or ["us_equity", "india_equity", "precious_metals"]
        self.supports_quotes = True
        self._bars_map = bars_map or {}
        self._quotes = quotes or {}
        self._delay = delay_seconds
        self._error = error

    async def health_check(self) -> bool:
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error:
            raise self._error
        return True

    async def get_ohlcv(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> list[OHLCV]:
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error:
            raise self._error
        return [
            b
            for b in self._bars_map.get((symbol.upper(), timeframe), [])
            if start <= b.timestamp <= end
        ]

    async def get_quote(self, symbol: str) -> Quote:
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error:
            raise self._error
        q = self._quotes.get(symbol.upper())
        if q is None:
            raise LookupError(f"No quote for {symbol}")
        return q


class _StubLLMRouter:
    def __init__(self, mode: str = "consensus_buy") -> None:
        self._mode = mode

    async def complete_with_metadata(
        self,
        messages: list[dict[str, str]],
        channel: str = "fast",
        agent_overrides: dict[str, Any] | None = None,
        allow_fallback: bool = False,
        provider: str | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._mode == "all_fail":
            raise TimeoutError("LLM upstream timeout")
        if self._mode == "malformed":
            content = "NOT VALID JSON AT ALL"
        else:
            content = json.dumps(
                {
                    "verdict": "BUY",
                    "confidence": 0.72,
                    "reasoning": "Uptrend structure and momentum aligned.",
                    "supporting_evidence": ["Higher highs and higher lows"],
                    "risks": ["Pullback risk near resistance"],
                    "invalidation_conditions": ["Close below recent swing low"],
                }
            )
        return SimpleNamespace(
            content=content,
            provider=provider or "openai",
            model=str((agent_overrides or {}).get("model") or "stub-model"),
            channel=channel,
            latency_ms=12.5,
            input_tokens=120,
            output_tokens=60,
            total_tokens=180,
            usage_available=True,
            used_fallback=False,
        )


def _fresh_quote(symbol: str, last: float, *, bid: float | None = None, ask: float | None = None, source: str = "yahoo") -> Quote:
    return Quote(
        symbol=symbol,
        bid=bid if bid is not None else round(last - 0.05, 4),
        ask=ask if ask is not None else round(last + 0.05, 4),
        last=last,
        volume=250_000.0,
        timestamp=datetime.now(UTC),
        source=source,
    )


# ----------------------------------------------------------------------
# Scenarios 1–7: Full Lifecycle End-to-End Pipeline
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_lifecycle_data_to_trade_exit_and_recovery(tmp_path: Path) -> None:
    """Validate Scenarios 1–7 continuously across real Phase 2–14 modules."""
    as_of = datetime.now(UTC).replace(hour=23, minute=59, second=0, microsecond=0)
    bars = _deterministic_uptrend_bars("AAPL", "1d", count=90, source="yahoo", end_dt=as_of)
    last_close = bars[-1].close
    start_dt = bars[0].timestamp - timedelta(days=1)

    # 1. DataRouter -> validated OHLCV + source provenance
    data_cfg = DataConfig(
        routing={"us_equity": ["yahoo"]},
        provider_reliability=ProviderReliabilityConfig(
            quote_max_age_seconds=60.0,
            failure_threshold=2,
            cooldown_seconds=30.0,
            request_timeout_seconds=5.0,
        ),
    )
    data_router = DataRouter.from_config(data_cfg)
    data_router.register_provider(
        _StubProvider(
            "yahoo",
            bars_map={("AAPL", "1d"): bars},
            quotes={"AAPL": _fresh_quote("AAPL", last_close)},
        )
    )
    fetched_bars = await data_router.get_ohlcv("AAPL", "1d", start_dt, as_of)
    assert len(fetched_bars) == 90
    assert all(b.source == "yahoo" for b in fetched_bars)

    # Indicators (Phase 3) + Market Context (Phase 6) + Scanner (Phase 5)
    ind_result = IndicatorEngine().compute(
        fetched_bars,
        [IndicatorSpec("sma", {"period": 20}), IndicatorSpec("ema", {"period": 21}), IndicatorSpec("rsi", {"period": 14})],
    )
    assert ind_result.latest("sma_20") is not None
    assert ind_result.latest("rsi") is not None

    ctx_analyzer = MarketContextAnalyzer()
    sym_ctx, ctx_rejs = ctx_analyzer.analyze_symbol(
        {"1d": fetched_bars}, symbol="AAPL", market="us_equity", as_of=as_of
    )
    assert sym_ctx is not None
    assert ctx_rejs == []

    scanner = OpportunityScanner(config=ScannerConfig(timeframes=["1d"], min_quality_score=0.0))
    scan = scanner.scan_bars(
        {("AAPL", "1d"): fetched_bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        as_of=as_of,
    )
    assert scan.instruments_scanned == 1

    # 2. Four-Agent AI Committee (Phase 7) + Validated Trade Plan (Phase 8)
    committee = AICommittee(
        _StubLLMRouter("consensus_buy"),  # type: ignore[arg-type]
        config=CommitteeConfig(timeout_seconds=5.0, min_valid_agents=3, min_confidence=0.5),
    )
    evidence = build_evidence_packet(
        case_id="e2e_aapl_1",
        symbol="AAPL",
        market="us_equity",
        bars_by_timeframe={"1d": fetched_bars},
        market_context=sym_ctx,
        as_of=as_of,
    )
    comm_decision = await committee.evaluate(evidence)
    assert comm_decision.verdict == CommitteeVerdict.BUY
    assert comm_decision.valid_agent_count == 4
    assert comm_decision.failed_agent_count == 0

    val_store = SetupValidationStore(tmp_path / "validations.sqlite3")
    dec_store = RiskDecisionStore(tmp_path / "risk_decisions.sqlite3")
    paper_store = PaperTradingStore(tmp_path / "paper.sqlite3")

    stop_px = round(last_close - 5.0, 2)
    tp1_px = round(last_close + 6.0, 2)
    tp2_px = round(last_close + 12.0, 2)

    validator = TradeSetupValidator(
        config=SetupValidationConfig(max_stale_age_seconds={"1d": 86400 * 30}),
        context_analyzer=ctx_analyzer,
        store=val_store,
    )
    plan = validator.validate(
        {
            "symbol": "AAPL",
            "market": "us_equity",
            "direction": "LONG",
            "timeframe": "1d",
            "strategy_name": "ema_crossover",
            "entry_price": last_close,
            "stop_loss_price": stop_px,
            "targets": [tp1_px, tp2_px],
        },
        fetched_bars,
        market_context=sym_ctx,
        committee_decision=comm_decision,
        cost_profile={
            "commission_pct": 0.0005,
            "spread_pct": 0.0004,
            "slippage_pct": 0.0005,
        },
        portfolio_value=100_000.0,
        risk_per_trade_pct=0.01,
        as_of=as_of,
    )
    assert plan.status == SetupValidationStatus.VALID
    assert val_store.load(plan.plan_id) is not None

    # 3. Deterministic Risk Engine approval & F&O contradiction rejection (Phase 9)
    risk_cfg = PortfolioRiskConfig(
        risk_per_trade_pct=0.01,
        max_position_pct=0.35,
        max_symbol_exposure_pct=0.35,
        max_portfolio_risk_pct=0.05,
        max_total_exposure_pct=0.80,
        max_open_positions=5,
    )
    paper_eng = RealisticPaperTradingEngine(
        initial_cash=100_000.0,
        cost_model=PaperCostModel(
            commission_pct=0.0005,
            exchange_fee_pct=0.0001,
            tax_pct=0.0001,
            spread_pct=0.0004,
            slippage_pct=0.0005,
            latency_ms=25.0,
        ),
        risk_config=risk_cfg,
        store=paper_store,
        validation_store=val_store,
        decision_store=dec_store,
        india_rules=IndiaRiskRules({"lot_sizes": {"NIFTY": 50}}),
    )

    # Negative check: F&O bypass MUST be rejected
    with pytest.raises(ValueError, match="india_fno"):
        paper_eng.submit_order_for_approval(
            symbol="NIFTY",
            side="buy",
            market="india_fno",
            reference_price=22_000.0,
            stop_loss=21_900.0,
            is_fno=False,
        )

    # 4. Submit plan-backed order -> strictly PENDING_APPROVAL (zero fills!)
    order = paper_eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100.0,
        plan_id=plan.plan_id,
        client_order_id="e2e-cid-001",
    )
    assert order.status == PaperOrderStatus.PENDING_APPROVAL
    assert order.paper_only is True
    assert order.manual_approval_required is True
    assert paper_eng.list_executions() == []
    assert paper_eng.list_positions() == []

    # Duplicate client_order_id returns identical pending order (no duplicate!)
    dup_order = paper_eng.submit_order_for_approval(
        symbol="AAPL",
        side="buy",
        quantity=100.0,
        plan_id=plan.plan_id,
        client_order_id="e2e-cid-001",
    )
    assert dup_order.order_id == order.order_id

    # 5. Restart engine BEFORE approval -> pending approval survives intact!
    restarted_before = RealisticPaperTradingEngine(
        initial_cash=100_000.0,
        cost_model=paper_eng.cost_model,
        risk_config=risk_cfg,
        store=paper_store,
        validation_store=val_store,
        decision_store=dec_store,
    )
    recovered_pending = restarted_before.get_order(order.order_id)
    assert recovered_pending is not None
    assert recovered_pending.status == PaperOrderStatus.PENDING_APPROVAL

    # Manual approval with fresh quote (bid/ask + slippage) -> filled & reconciled!
    entry_q = _fresh_quote("AAPL", last_close, bid=last_close - 0.05, ask=last_close + 0.05)
    approved_ord, exec_fill = restarted_before.approve_and_execute(
        order.order_id, quote=entry_q, idempotency_key="e2e-approve-001"
    )
    assert approved_ord.status == PaperOrderStatus.FILLED
    assert exec_fill is not None
    assert exec_fill.fill_price == pytest.approx((last_close + 0.05) * 1.0005)
    assert len(restarted_before.list_positions()) == 1
    assert restarted_before.reconcile_portfolio().reconciled is True

    # Reuse of approval ID / idempotency key cannot create duplicate execution
    _, dup_exec = restarted_before.approve_and_execute(
        order.order_id, quote=entry_q, idempotency_key="e2e-approve-001"
    )
    assert dup_exec is None
    assert len(restarted_before.list_executions()) == 1

    # 6. Restart WITH open position -> hit TP1 (partial exit) then stop-loss even with circuit breaker active!
    restarted_mid = RealisticPaperTradingEngine(
        initial_cash=100_000.0,
        cost_model=paper_eng.cost_model,
        risk_config=risk_cfg,
        store=paper_store,
        validation_store=val_store,
        decision_store=dec_store,
    )
    assert len(restarted_mid.list_positions()) == 1
    assert restarted_mid.reconcile_portfolio().reconciled is True

    # TP1 partial exit
    tp1_execs = restarted_mid.process_quote("AAPL", _fresh_quote("AAPL", tp1_px + 0.1))
    assert len(tp1_execs) == 1
    assert tp1_execs[0].is_partial is True
    assert len(restarted_mid.list_positions()) == 1

    # Trip circuit breaker -> protective stop-loss exit MUST still execute!
    restarted_mid.risk_manager.circuit_breaker._trigger("Simulated halt")
    sl_execs = restarted_mid.process_quote("AAPL", _fresh_quote("AAPL", stop_px - 0.1))
    assert len(sl_execs) == 1
    assert restarted_mid.list_positions() == []
    assert len(restarted_mid.list_closed_trades()) == 2
    assert restarted_mid.reconcile_portfolio().reconciled is True

    # 7. Strategy Evaluation persistence check (Phase 10)
    eval_store = EvaluationStore(tmp_path / "evals.sqlite3")
    eval_eng = StrategyEvaluationEngine(store=eval_store)
    report = eval_eng.evaluate_single(
        StrategySpec(strategy_type="ema_crossover", params={"fast_period": 5, "slow_period": 15}),
        fetched_bars,
        market="us_equity",
        timeframe="1d",
        cost_config=EvaluationCostConfig(initial_capital=100_000.0, commission_pct=0.0005, slippage_pct=0.0005),
    )
    assert eval_store.load_evaluation(report.evaluation_id) is not None

    # Dashboard helper compatibility with real bars & quote freshness
    df_ind = compute_indicator_frame(fetched_bars, overlays=["SMA 20", "EMA 21"], oscillators=["RSI 14"])
    opt = build_candlestick_option(df_ind, symbol="AAPL", timeframe="1d", overlays=["SMA 20"])
    assert opt["dataset"]["source"] is df_ind
    assert classify_quote_freshness(entry_q.to_dict())[0] == "live"


# ----------------------------------------------------------------------
# Scenario 8: Provider Failure -> Fallback Visibility & Fail-Closed
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_failure_fallback_and_total_outage() -> None:
    now_bar = _deterministic_uptrend_bars("AAPL", "1d", count=5, source="backup_feed")
    router = DataRouter(
        request_timeout_seconds=0.05,
        provider_failure_threshold=1,
        provider_cooldown_seconds=30.0,
        cache=DataCache(enabled=True, ttl_seconds={"ohlcv_1d": 3600}),
    )
    router.register_provider(_StubProvider("primary_down", delay_seconds=1.0))
    router.register_provider(
        _StubProvider(
            "backup_feed",
            bars_map={("AAPL", "1d"): now_bar},
            quotes={"AAPL": _fresh_quote("AAPL", 110.0, source="backup_feed")},
        )
    )
    router.configure_routing({"us_equity": ["primary_down", "backup_feed"]})

    q = await router.get_quote("AAPL")
    assert q.source == "backup_feed"
    assert router.fallback_events[-1]["primary_provider"] == "primary_down"
    assert router.fallback_events[-1]["served_by"] == "backup_feed"

    # Total outage MUST raise DataProviderError — never fabricate quotes!
    outage_router = DataRouter(request_timeout_seconds=0.05)
    outage_router.register_provider(_StubProvider("dead_p", error=ConnectionError("offline")))
    outage_router.configure_routing({"us_equity": ["dead_p"]})
    with pytest.raises(DataProviderError):
        await outage_router.get_quote("AAPL")


# ----------------------------------------------------------------------
# Scenario 9: LLM Failures Never Fabricate Recommendations
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected_status", [("all_fail", AgentCallStatus.TIMEOUT), ("malformed", AgentCallStatus.MALFORMED_OUTPUT)])
async def test_llm_failure_and_malformed_output_do_not_fabricate_buy_sell(
    mode: str, expected_status: AgentCallStatus
) -> None:
    bars = _deterministic_uptrend_bars("AAPL", "1d", count=60)
    sym_ctx, _ = MarketContextAnalyzer().analyze_symbol({"1d": bars}, symbol="AAPL", market="us_equity")
    evidence = build_evidence_packet(
        case_id=f"fail_{mode}",
        symbol="AAPL",
        market="us_equity",
        bars_by_timeframe={"1d": bars},
        market_context=sym_ctx,
    )
    committee = AICommittee(
        _StubLLMRouter(mode),  # type: ignore[arg-type]
        config=CommitteeConfig(timeout_seconds=1.0, max_retries=0, min_valid_agents=3),
    )
    decision = await committee.evaluate(evidence)
    assert decision.verdict == CommitteeVerdict.INSUFFICIENT_DATA
    assert decision.failed_agent_count == 4
    allowed = (
        {AgentCallStatus.TIMEOUT, AgentCallStatus.COOLDOWN_SKIPPED}
        if mode == "all_fail"
        else {expected_status}
    )
    assert all(op.status in allowed for op in decision.opinions)


# ----------------------------------------------------------------------
# Scenario 10: Auth Enforcement, Caller-Quote Rejection & Concurrency
# ----------------------------------------------------------------------


def test_api_auth_and_caller_quote_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEXUSTRADE_API_TOKEN", raising=False)
    monkeypatch.delenv("NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL", raising=False)
    client = TestClient(app)

    # Public health/readiness reachable; protected endpoints return 401
    assert client.get("/").status_code == 200
    assert client.get("/runtime/readiness").status_code == 200
    assert client.get("/paper-trading/portfolio").status_code == 401
    assert client.get("/orders").status_code == 401
    assert client.get("/signals").status_code == 401
    assert client.get("/markets/AAPL/quote").status_code == 401
    assert client.get("/backtest").status_code == 401

    monkeypatch.setenv("NEXUSTRADE_API_TOKEN", "e2e-token-999")
    headers = {"Authorization": "Bearer e2e-token-999"}
    assert client.get("/paper-trading/portfolio", headers=headers).status_code == 200
    # Caller-supplied quote on /process-quote rejected with 422 even when authenticated
    r_fake = client.post(
        "/paper-trading/process-quote",
        headers=headers,
        json={"quote": {"symbol": "AAPL", "last": 1.0, "source": "fake"}},
    )
    assert r_fake.status_code == 422


def test_concurrent_manual_approvals_execute_at_most_once(tmp_path: Path) -> None:
    eng = RealisticPaperTradingEngine(
        initial_cash=100_000.0,
        store=PaperTradingStore(tmp_path / "conc.sqlite3"),
        risk_config=PortfolioRiskConfig(
            risk_per_trade_pct=0.02,
            max_position_pct=0.50,
            max_symbol_exposure_pct=0.50,
            max_portfolio_risk_pct=0.10,
            max_total_exposure_pct=0.80,
            max_open_positions=5,
        ),
    )
    order = eng.submit_order_for_approval(
        symbol="AAPL", side="buy", quantity=50, reference_price=100.0, stop_loss=95.0
    )
    q = _fresh_quote("AAPL", 100.0)
    successes: list[Any] = []
    errors: list[Exception] = []

    def _approve() -> None:
        try:
            _, ex = eng.approve_and_execute(order.order_id, quote=q)
            if ex is not None:
                successes.append(ex)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_approve) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(successes) == 1
    assert len(errors) == 4
    assert len(eng.list_executions()) == 1
    assert eng.list_positions()[0].quantity == pytest.approx(50.0)
    assert eng.reconcile_portfolio().reconciled is True
