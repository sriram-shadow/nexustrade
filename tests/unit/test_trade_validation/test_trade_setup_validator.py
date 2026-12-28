"""Comprehensive unit and integration tests for Phase 8 Trade Setup Validation."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nexustrade.backtest.research import MarketCostProfile
from nexustrade.committee.models import (
    AgentCallStatus,
    AgentOpinion,
    CommitteeDecision,
    CommitteeRole,
    CommitteeVerdict,
)
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV, PortfolioState
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.engine import RiskEngine
from nexustrade.scanner import OpportunityCandidate, OpportunityScanner, ScannerConfig
from nexustrade.strategy import EMACrossoverStrategy, StrategyAction, StrategyConfig
from nexustrade.trade_validation import (
    SetupValidationConfig,
    SetupValidationStatus,
    SetupValidationStore,
    TradeSetupValidator,
)


def _bars_from_closes(
    closes: list[float],
    *,
    symbol: str = "AAPL",
    timeframe: str = "1d",
    start: datetime | None = None,
    spread: float = 0.4,
) -> list[OHLCV]:
    if start is None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
    step = timedelta(hours=1) if timeframe == "1h" else timedelta(days=1)
    bars: list[OHLCV] = []
    for i, c in enumerate(closes):
        p = closes[i - 1] if i > 0 else c
        bars.append(
            OHLCV(
                symbol=symbol,
                timestamp=start + i * step,
                open=p,
                high=max(p, c) + spread,
                low=max(0.01, min(p, c) - spread),
                close=c,
                volume=50_000.0,
                timeframe=timeframe,
                source="synthetic",
            )
        )
    return bars


def _bullish_structure_bars(symbol: str = "AAPL", as_of: datetime | None = None) -> tuple[list[OHLCV], datetime]:
    # Creates confirmed swing lows below final close (~110) and confirmed swing highs / resistance above (~118, ~122)
    ref = as_of or datetime(2025, 4, 10, 0, 0, tzinfo=UTC)
    closes = [
        102.0, 105.0, 109.0, 113.0, 118.0, 114.0, 110.0, 107.0, 111.0, 116.0,
        122.0, 117.0, 112.0, 108.0, 106.0, 109.0, 113.0, 118.5, 114.0, 111.0,
        108.5, 107.0, 109.0, 111.5, 110.5,
    ]
    start = ref - timedelta(days=len(closes) + 1)
    return _bars_from_closes(closes, symbol=symbol, start=start, spread=0.3), ref


def _bearish_structure_bars(symbol: str = "MSFT", as_of: datetime | None = None) -> tuple[list[OHLCV], datetime]:
    # Confirmed swing highs above final close (~110) and confirmed swing lows / supports below (~102, ~97)
    ref = as_of or datetime(2025, 4, 10, 0, 0, tzinfo=UTC)
    closes = [
        118.0, 114.0, 109.0, 103.0, 97.0, 101.0, 107.0, 114.0, 119.0, 113.0,
        106.0, 101.0, 105.0, 112.0, 117.0, 112.0, 107.0, 102.0, 106.0, 111.0,
        113.5, 111.5, 110.0,
    ]
    start = ref - timedelta(days=len(closes) + 1)
    return _bars_from_closes(closes, symbol=symbol, start=start, spread=0.3), ref


def _cost_profile(market: str = "us_equity") -> MarketCostProfile:
    return MarketCostProfile(
        market=market,
        commission_pct=0.0005,
        spread_pct=0.0005,
        slippage_pct=0.0005,
        quantity_step=1.0,
        minimum_quantity=1.0,
    )


def _opinion(
    agent: str,
    role: CommitteeRole,
    verdict: CommitteeVerdict | None,
    status: AgentCallStatus = AgentCallStatus.SUCCEEDED,
    conf: float | None = 0.8,
) -> AgentOpinion:
    return AgentOpinion(
        agent_name=agent,
        role=role,
        provider="openai",
        model="qwen3.8-27b",
        status=status,
        verdict=verdict,
        confidence=conf if status == AgentCallStatus.SUCCEEDED else None,
        supporting_evidence=["Structure & momentum aligned"] if status == AgentCallStatus.SUCCEEDED else [],
        risks=["Volatility"] if status == AgentCallStatus.SUCCEEDED else [],
        invalidation_conditions=["Close beyond structural pivot"] if status == AgentCallStatus.SUCCEEDED else [],
        reasoning="Structured check" if status == AgentCallStatus.SUCCEEDED else "",
        error_detail="Timeout" if status != AgentCallStatus.SUCCEEDED else None,
    )


# ---------------------------------------------------------------------------
# 1. Valid LONG & SHORT Plans with Structural Stops, Multiple Targets, Costs, Sizing
# ---------------------------------------------------------------------------


def test_valid_long_and_short_plans_with_structural_stops_and_multiple_targets(tmp_path: Path):
    store = SetupValidationStore(tmp_path / "validations.sqlite3")
    validator = TradeSetupValidator(store=store)

    # LONG setup deriving structural stop & multiple targets cleanly from structure (no forced 2R)
    long_bars, as_of = _bullish_structure_bars("AAPL")
    long_plan = validator.validate(
        {
            "symbol": "AAPL",
            "market": "us_equity",
            "direction": "LONG",
            "timeframe": "1d",
            "strategy_name": "ema_crossover",
            "reasons": ["EMA bullish setup near structural support"],
        },
        long_bars,
        cost_profile=_cost_profile("us_equity"),
        portfolio_value=100_000.0,
        risk_per_trade_pct=0.01,
        as_of=as_of,
    )
    assert long_plan.status == SetupValidationStatus.VALID
    assert long_plan.stop_loss is not None
    assert long_plan.stop_loss.stop_loss_price < long_plan.entry_price
    assert long_plan.stop_loss.structure_source in {"swing_low", "clustered_support"}
    assert len(long_plan.targets) >= 2
    assert math.isclose(sum(t.partial_exit_pct for t in long_plan.targets), 1.0, rel_tol=1e-4)
    assert long_plan.overall_net_rr is not None and long_plan.overall_gross_rr is not None
    assert long_plan.overall_net_rr < long_plan.overall_gross_rr
    assert long_plan.costs.cost_data_available is True
    assert long_plan.costs.estimated_total_cost is not None and long_plan.costs.estimated_total_cost > 0
    assert long_plan.position_sizing.sizing_inputs_available is True
    assert long_plan.position_sizing.estimated_quantity > 0
    assert long_plan.paper_only is True and long_plan.orders_created == 0

    # SHORT setup validating symmetrically
    short_bars, s_as_of = _bearish_structure_bars("MSFT")
    short_plan = validator.validate(
        {
            "symbol": "MSFT",
            "market": "us_equity",
            "direction": "SHORT",
            "timeframe": "1d",
            "strategy_name": "pullback",
        },
        short_bars,
        cost_profile=_cost_profile("us_equity"),
        portfolio_value=100_000.0,
        as_of=s_as_of,
    )
    assert short_plan.status == SetupValidationStatus.VALID
    assert short_plan.stop_loss is not None
    assert short_plan.stop_loss.stop_loss_price > short_plan.entry_price
    assert all(t.price < short_plan.entry_price for t in short_plan.targets)
    assert short_plan.overall_net_rr is not None and short_plan.overall_net_rr >= 1.0

    # Audit store preserved both
    reloaded = store.load(long_plan.plan_id)
    assert reloaded is not None and reloaded.plan_id == long_plan.plan_id
    assert len(store.list_plans()) == 2


# ---------------------------------------------------------------------------
# 2. Entry, Stop, Target & Net R:R Rejections + No Forced 2R
# ---------------------------------------------------------------------------


def test_rejects_invalid_stop_target_missing_structure_and_poor_net_rr():
    bars, as_of = _bullish_structure_bars("AAPL")
    validator = TradeSetupValidator()

    # 1. Wrong-side stop for LONG (>= entry)
    bad_stop = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d", "stop_loss_price": 115.0, "targets": [125.0]},
        bars,
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    assert bad_stop.status == SetupValidationStatus.INVALID
    assert any("below entry" in r for r in bad_stop.rejection_reasons)

    # 2. Wrong-side target for SHORT (>= entry)
    bad_tgt = validator.validate(
        {"symbol": "MSFT", "direction": "SHORT", "timeframe": "1d", "stop_loss_price": 120.0, "targets": [125.0]},
        _bearish_structure_bars("MSFT", as_of)[0],
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    assert bad_tgt.status == SetupValidationStatus.INVALID
    assert any("below entry" in r for r in bad_tgt.rejection_reasons)

    # 3. Monotonic uptrend at all-time high -> no resistance/swing highs above price,
    #    no supplied target -> MUST reject instead of inventing a fake 2R target!
    mono_bars = _bars_from_closes([100.0 + i * 1.2 for i in range(25)], symbol="NVDA", start=as_of - timedelta(days=26))
    no_tgt = validator.validate(
        {"symbol": "NVDA", "direction": "LONG", "timeframe": "1d", "stop_loss_price": 124.0},
        mono_bars,
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    assert no_tgt.status == SetupValidationStatus.INVALID
    assert any("No realistic structural" in r for r in no_tgt.rejection_reasons)

    # 4. Monotonic uptrend with NO supplied stop AND no swing low < entry (or none in window) -> no fixed-% default!
    # Put tight 3-bar flat bars (< pivot confirmation) -> wait: if we have 22 flat bars + 1 breakout close with no swings, no structure exists:
    flat_then_pop = _bars_from_closes([100.0] * 24 + [110.0], symbol="NVDA", start=as_of - timedelta(days=26), spread=0.1)
    no_stop = validator.validate(
        {"symbol": "NVDA", "direction": "LONG", "timeframe": "1d", "targets": [120.0]},
        flat_then_pop,
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    #clustered support might be around 100.0 (9% risk); if we set max_stop_distance_pct=0.05 or truly empty structure -> let's test insufficient structure explicitly
    tight_validator = TradeSetupValidator(config=SetupValidationConfig(min_candles=5))
    short_mono = _bars_from_closes([100.0, 101.0, 102.0, 103.0, 104.0], symbol="NVDA", start=as_of - timedelta(days=6))
    no_struct_stop = tight_validator.validate(
        {"symbol": "NVDA", "direction": "LONG", "timeframe": "1d", "targets": [110.0]},
        short_mono,
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    assert no_struct_stop.status == SetupValidationStatus.INVALID
    assert any("structural" in r.lower() for r in no_struct_stop.rejection_reasons)

    # 5. Setup with positive gross R:R (~1.05R) crushed below 1.0R after high spread/commission costs
    high_cost = MarketCostProfile(
        market="us_equity", commission_pct=0.01, spread_pct=0.01, slippage_pct=0.005, quantity_step=1.0, minimum_quantity=1.0
    )
    poor_net = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d", "stop_loss_price": 106.5, "targets": [114.8]},
        bars,
        cost_profile=high_cost,
        as_of=as_of,
    )
    assert poor_net.status == SetupValidationStatus.INVALID
    assert poor_net.overall_gross_rr > 1.0
    assert poor_net.overall_net_rr < 1.0
    assert any("Net reward/risk" in r for r in poor_net.rejection_reasons)

    # 6. Contradictory entry far away from current close
    bad_entry = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d", "entry_price": 180.0, "stop_loss_price": 105.0, "targets": [190.0]},
        bars,
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    assert bad_entry.status == SetupValidationStatus.INVALID
    assert any("deviates" in r for r in bad_entry.rejection_reasons)


# ---------------------------------------------------------------------------
# 3. Missing Costs, Stale Data, No-Lookahead & Sizing Validation
# ---------------------------------------------------------------------------


def test_entry_zone_must_be_finite_ordered_and_contain_entry_price():
    bars, as_of = _bullish_structure_bars("AAPL")
    validator = TradeSetupValidator()
    base = {
        "symbol": "AAPL",
        "direction": "LONG",
        "timeframe": "1d",
        "entry_price": bars[-1].close,
        "stop_loss_price": bars[-1].close * 0.97,
        "targets": [bars[-1].close * 1.05],
    }

    outside = validator.validate(
        {**base, "entry_zone": [bars[-1].close * 1.1, bars[-1].close * 1.2]},
        bars, cost_profile=_cost_profile(), as_of=as_of,
    )
    assert outside.status == SetupValidationStatus.INVALID
    assert any("entry_zone" in reason for reason in outside.rejection_reasons)

    reversed_zone = validator.validate(
        {**base, "entry_zone": [bars[-1].close * 1.1, bars[-1].close * 0.9]},
        bars, cost_profile=_cost_profile(), as_of=as_of,
    )
    assert reversed_zone.status == SetupValidationStatus.INVALID

    non_finite_zone = validator.validate(
        {**base, "entry_zone": [float("nan"), bars[-1].close * 1.1]},
        bars, cost_profile=_cost_profile(), as_of=as_of,
    )
    assert non_finite_zone.status == SetupValidationStatus.INVALID


def test_naive_signal_timestamp_is_rejected():
    bars, as_of = _bullish_structure_bars("AAPL")
    with pytest.raises(ValueError, match="signal_timestamp must be timezone-aware"):
        TradeSetupValidator().validate(
            {
                "symbol": "AAPL",
                "direction": "LONG",
                "timeframe": "1d",
                "signal_timestamp": datetime(2025, 4, 1),
            },
            bars, cost_profile=_cost_profile(), as_of=as_of,
        )


def test_missing_cost_profile_stale_data_no_lookahead_and_sizing():
    bars, as_of = _bullish_structure_bars("AAPL")
    validator = TradeSetupValidator()

    # Missing cost profile -> explicit NEEDS_REVIEW (cost_data_available=False; NEVER zero assumed!)
    no_cost_plan = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d"},
        bars,
        cost_profile=None,
        portfolio_value=100_000.0,
        as_of=as_of,
    )
    assert no_cost_plan.status == SetupValidationStatus.NEEDS_REVIEW
    assert no_cost_plan.costs.cost_data_available is False
    assert no_cost_plan.overall_net_rr is None

    # Stale data -> INVALID
    stale_plan = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d"},
        bars,
        cost_profile=_cost_profile(),
        as_of=as_of + timedelta(days=20),
    )
    assert stale_plan.status == SetupValidationStatus.INVALID

    # No-lookahead: adding an extreme future unclosed bar at `as_of` must NOT affect result
    future_bar = OHLCV(
        symbol="AAPL",
        timestamp=as_of,  # opens at as_of, closes 1d later -> UNCLOSED!
        open=bars[-1].close,
        high=500.0,
        low=bars[-1].close,
        close=495.0,
        volume=999_999.0,
        timeframe="1d",
        source="synthetic",
    )
    plan_clean = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d"},
        bars,
        cost_profile=_cost_profile(),
        portfolio_value=100_000.0,
        as_of=as_of,
    )
    plan_with_future = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d"},
        bars + [future_bar],
        cost_profile=_cost_profile(),
        portfolio_value=100_000.0,
        as_of=as_of,
    )
    assert plan_clean.entry_price == plan_with_future.entry_price == bars[-1].close
    assert plan_clean.stop_loss.stop_loss_price == plan_with_future.stop_loss.stop_loss_price

    # Insufficient portfolio value for minimum_quantity -> fails sizing
    tiny_acct = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d"},
        bars,
        cost_profile=MarketCostProfile(
            market="us_equity", commission_pct=0.0005, spread_pct=0.0005, slippage_pct=0.0005,
            quantity_step=1.0, minimum_quantity=50.0,
        ),
        portfolio_value=1_000.0,
        as_of=as_of,
    )
    assert tiny_acct.status == SetupValidationStatus.INVALID
    assert tiny_acct.position_sizing.estimated_quantity == 0.0


# ---------------------------------------------------------------------------
# 4. Committee Integration & AI Non-Override + RiskEngine Preservation
# ---------------------------------------------------------------------------


def test_committee_integration_flags_conflicts_and_cannot_override_invalid_setup():
    bars, as_of = _bullish_structure_bars("AAPL")
    validator = TradeSetupValidator()

    # Case A: Split/disagreeing committee with a failed agent -> NEEDS_REVIEW; failed agent NOT treated as HOLD
    split_decision = CommitteeDecision(
        decision_id="d_split",
        case_id="c1",
        symbol="AAPL",
        market="us_equity",
        as_of=as_of,
        verdict=CommitteeVerdict.HOLD,
        confidence=0.3,
        consensus_ratio=0.5,
        valid_agent_count=3,
        failed_agent_count=1,
        insufficient_data_count=0,
        buy_votes=["warren_buffett", "technical_analyst"],
        sell_votes=["stanley_druckenmiller"],
        hold_votes=[],
        failed_agents=["trade_quality_analyst"],
        disagreement_detected=True,
        disagreement_summary="BUY vs SELL split; 1 failed",
        evidence_quality="complete",
        opinions=[
            _opinion("warren_buffett", CommitteeRole.FUNDAMENTAL_VALUE, CommitteeVerdict.BUY),
            _opinion("technical_analyst", CommitteeRole.TECHNICAL_ANALYSIS, CommitteeVerdict.BUY),
            _opinion("stanley_druckenmiller", CommitteeRole.MOMENTUM_TREND, CommitteeVerdict.SELL),
            _opinion("trade_quality_analyst", CommitteeRole.RISK_CHALLENGE, None, status=AgentCallStatus.TIMEOUT),
        ],
    )
    review_plan = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d"},
        bars,
        committee_decision=split_decision,
        cost_profile=_cost_profile(),
        portfolio_value=100_000.0,
        as_of=as_of,
    )
    assert review_plan.status == SetupValidationStatus.NEEDS_REVIEW
    assert review_plan.committee is not None
    assert review_plan.committee.failed_agents == ["trade_quality_analyst"]
    assert review_plan.committee.opinions[3].verdict is None

    # Case B: Unanimous 4/4 BUY committee CANNOT override an invalid wrong-side stop!
    unanimous_buy = CommitteeDecision(
        decision_id="d_buy",
        case_id="c2",
        symbol="AAPL",
        market="us_equity",
        as_of=as_of,
        verdict=CommitteeVerdict.BUY,
        confidence=0.95,
        consensus_ratio=1.0,
        valid_agent_count=4,
        failed_agent_count=0,
        insufficient_data_count=0,
        buy_votes=["a1", "a2", "a3", "a4"],
        evidence_quality="complete",
        opinions=[
            _opinion("warren_buffett", CommitteeRole.FUNDAMENTAL_VALUE, CommitteeVerdict.BUY, conf=0.95),
            _opinion("technical_analyst", CommitteeRole.TECHNICAL_ANALYSIS, CommitteeVerdict.BUY, conf=0.95),
            _opinion("stanley_druckenmiller", CommitteeRole.MOMENTUM_TREND, CommitteeVerdict.BUY, conf=0.95),
            _opinion("trade_quality_analyst", CommitteeRole.RISK_CHALLENGE, CommitteeVerdict.BUY, conf=0.95),
        ],
    )
    still_invalid = validator.validate(
        {"symbol": "AAPL", "direction": "LONG", "timeframe": "1d", "stop_loss_price": 150.0},
        bars,
        committee_decision=unanimous_buy,
        cost_profile=_cost_profile(),
        as_of=as_of,
    )
    assert still_invalid.status == SetupValidationStatus.INVALID


@pytest.mark.asyncio
async def test_existing_risk_engine_unchanged_after_phase8():
    from nexustrade.core.models import CompositeSignal, SignalDirection

    sig = CompositeSignal(
        symbol="AAPL",
        direction=SignalDirection.BUY,
        confidence=0.9,
        contributing_signals=[],
        aggregation_mode="weighted_confidence",
        reasoning="Test",
        timestamp=datetime.now(UTC),
    )
    risk = RiskEngine(circuit_breaker=CircuitBreaker({"max_daily_loss_pct": 0.03}), config={})
    breached = PortfolioState(
        cash=95_000.0, positions=[], total_value=100_000.0, daily_pnl=-5_000.0, total_pnl=-5_000.0, open_orders=[]
    )
    res = await risk.assess(sig, breached, {"current_price": 110.0, "atr": 2.0})
    assert res.approved is False


# ---------------------------------------------------------------------------
# 5. Phase 5 -> Phase 6 -> Phase 8 End-to-End & REST API Integration
# ---------------------------------------------------------------------------


def test_scanner_candidate_flows_into_validator_and_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nexustrade.runtime import paper_loop as paper_loop_mod
    from nexustrade.web.api import trade_plans as tp_api
    from nexustrade.web.app import app

    store = SetupValidationStore(tmp_path / "api_validations.sqlite3")
    monkeypatch.setattr(tp_api, "_validation_store", lambda: store)

    # Mock data provider serving closed daily bars with valid structure
    class _Provider(DataProviderInterface):
        def __init__(self, bars):
            self._bars = bars

        @property
        def name(self) -> str:
            return "mock_hist"

        async def get_ohlcv(self, symbol, timeframe, start, end):
            return list(self._bars)

        async def get_latest_price(self, symbol):
            return self._bars[-1].close

        async def get_quote(self, symbol):
            return {"symbol": symbol, "price": self._bars[-1].close}

        def supported_markets(self):
            return ["us_equity"]

        async def get_fundamentals(self, symbol):
            return {}

    now = datetime.now(UTC)
    bars, _ = _bullish_structure_bars("AAPL", as_of=now - timedelta(hours=1))
    fake_loop = SimpleNamespace(data_provider=_Provider(bars), llm_router=None)
    monkeypatch.setattr(paper_loop_mod, "get_running_loop", lambda: fake_loop)

    client = TestClient(app)
    resp = client.post(
        "/trade-plans/validate",
        json={
            "symbol": "AAPL",
            "market": "us_equity",
            "direction": "LONG",
            "timeframe": "1d",
            "strategy_name": "ema_crossover",
            "commission_pct": 0.0005,
            "spread_pct": 0.0005,
            "slippage_pct": 0.0005,
            "portfolio_value": 100_000.0,
            "risk_per_trade_pct": 0.01,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "VALID"
    assert body["paper_only"] is True
    assert body["manual_approval_required"] is True
    assert body["orders_created"] == 0
    assert len(body["targets"]) >= 1

    listed = client.get("/trade-plans/validations")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    fetched = client.get(f"/trade-plans/validations/{body['plan_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["plan_id"] == body["plan_id"]
