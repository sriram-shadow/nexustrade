"""Orchestrator multi-step workflows, fallback, malformed JSON, confirmation, and cancellation tests."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from nexustrade.command_center import (
    CommandCenterConfig,
    CommandCenterOrchestrator,
    CommandCenterStore,
    TaskStatus,
    build_default_tool_registry,
)
from nexustrade.core.models import OHLCV
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.paper_trading import PaperTradingStore, RealisticPaperTradingEngine
from nexustrade.runtime.state import get_runtime_state


def _make_bars(symbol: str = "RELIANCE.NS", count: int = 120) -> list[OHLCV]:
    base = datetime(2025, 1, 1, tzinfo=UTC)
    bars: list[OHLCV] = []
    price = 100.0
    for i in range(count):
        # Deterministic trend + oscillation so crossover strategies produce real trades.
        delta = math.sin(i / 6.0) * 1.8 + 0.15
        o = price
        c = max(10.0, price + delta)
        h = max(o, c) + 1.0
        l = max(5.0, min(o, c) - 1.0)
        bars.append(
            OHLCV(
                timestamp=base + timedelta(days=i),
                open=round(o, 2),
                high=round(h, 2),
                low=round(l, 2),
                close=round(c, 2),
                volume=100_000.0,
                symbol=symbol,
                timeframe="1d",
                source="test_fixture",
            )
        )
        price = c
    return bars


class _FakeLLMRouter:
    """Deterministic stub returning scripted responses or errors per call."""

    def __init__(self, script: list[str | Exception]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def complete_with_metadata(
        self,
        messages: list[dict[str, str]],
        channel: str = "fast",
        agent_overrides: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        provider: str | None = None,
        **kwargs: Any,
    ) -> LLMCompletionResult:
        model = str((agent_overrides or {}).get("model") or "mock-model")
        self.calls.append({"channel": channel, "provider": provider, "model": model})
        if not self._script:
            raise RuntimeError("No scripted LLM response left")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMCompletionResult(
            content=item,
            provider=provider or "openai",
            model=model,
            channel=channel,
            latency_ms=12.5,
        )


@pytest.fixture()
def isolated_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("NEXUSTRADE_STATE_DIR", str(tmp_path))
    state = get_runtime_state()
    state.kill_switch_engaged = False
    state.is_paused = False
    yield tmp_path
    state.kill_switch_engaged = False
    state.is_paused = False


def _make_orch(
    tmp_path: Path,
    script: list[str | Exception],
    *,
    config: CommandCenterConfig | None = None,
    paper_engine: Any = None,
    bars: list[OHLCV] | None = None,
) -> tuple[CommandCenterOrchestrator, _FakeLLMRouter]:
    cfg = config or CommandCenterConfig(
        db_path=str(tmp_path / "cc.sqlite3"),
        max_retries=0,
        timeout_seconds=5.0,
    )
    store = CommandCenterStore(cfg.db_path)
    reg = build_default_tool_registry(store=store, max_concurrency=1)
    router = _FakeLLMRouter(script)

    async def _loader(symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCV]:
        return list(bars if bars is not None else _make_bars(symbol))

    orch = CommandCenterOrchestrator(
        llm_router=router,  # type: ignore[arg-type]
        registry=reg,
        store=store,
        config=cfg,
        paper_engine=paper_engine,
        bars_loader=_loader,
    )
    return orch, router


@pytest.mark.asyncio
async def test_multistep_strategy_discovery_and_comparison_workflow(isolated_dir: Path) -> None:
    script = [
        json.dumps({"action": "call_tool", "tool_name": "list_compatible_strategies", "arguments": {"market": "india_equity", "timeframe": "1d"}, "rationale": "Find built-in strategies for NSE."}),
        json.dumps({"action": "call_tool", "tool_name": "compare_strategies", "arguments": {"strategies": [{"strategy_type": "ema_crossover"}, {"strategy_type": "sma_crossover"}], "symbol": "RELIANCE.NS", "timeframe": "1d", "market": "india_equity", "days": 120}, "rationale": "Compare candidates on identical historical bars."}),
        json.dumps({"action": "final", "answer": "Compared EMA and SMA crossover on RELIANCE.NS using identical bars and costs.", "measured_facts": ["Two built-in strategies evaluated on identical historical slice."], "suggestions": ["Run robustness/OOS validation before paper testing."], "limitations": ["Short sample period."], "unavailable_data": ["Out-of-sample walk-forward report not yet run."]}),
    ]
    orch, router = _make_orch(isolated_dir, script)
    task = orch.create_task(objective="Find and compare built-in strategies for RELIANCE.NS", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.COMPLETED
    assert done.tool_calls_used == 2
    assert done.backtests_used == 1
    assert done.result is not None
    assert "list_compatible_strategies" in done.result.tools_succeeded
    assert "compare_strategies" in done.result.tools_succeeded
    assert done.result.paper_only is True
    assert done.result.live_execution_possible is False
    assert all(c["model"] == "openai/gpt-oss-120b" for c in router.calls)
    assert len(orch.store.list_audit(task_id=task.task_id)) == 2


@pytest.mark.asyncio
async def test_model_timeout_and_malformed_json_use_fallback(isolated_dir: Path) -> None:
    script = [
        TimeoutError("primary timed out"),
        json.dumps({"action": "final", "answer": "Fallback handled request cleanly."}),
    ]
    orch, router = _make_orch(isolated_dir, script)
    task = orch.create_task(objective="Check status", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.COMPLETED
    assert done.result is not None
    assert done.result.fallback_used is True
    assert router.calls[0]["model"] == "openai/gpt-oss-120b"
    assert router.calls[1]["model"] == "openai/gpt-oss-20b"

    # Malformed JSON on primary -> fallback succeeds.
    script2 = ["not valid json {{{", json.dumps({"action": "final", "answer": "Recovered via fallback."})]
    orch2, router2 = _make_orch(isolated_dir, script2)
    t2 = orch2.create_task(objective="Check health", actor="test")
    d2 = await orch2.run_message(t2.task_id, actor="test")
    assert d2.status == TaskStatus.COMPLETED
    assert d2.result is not None and d2.result.fallback_used is True
    assert len(router2.calls) == 2

    # All models fail -> FAILED, never claims success.
    orch3, _ = _make_orch(isolated_dir, ["bad json", "still bad", RuntimeError("fallback 429")])
    t3 = orch3.create_task(objective="Fail cleanly", actor="test")
    d3 = await orch3.run_message(t3.task_id, actor="test")
    assert d3.status == TaskStatus.FAILED
    assert d3.error is not None


@pytest.mark.asyncio
async def test_partial_completion_when_tool_denied_or_fails(isolated_dir: Path) -> None:
    script = [
        json.dumps({"action": "call_tool", "tool_name": "get_system_health", "arguments": {}, "rationale": "Check health"}),
        json.dumps({"action": "call_tool", "tool_name": "execute_shell", "arguments": {}, "rationale": "Attempt forbidden op"}),
        json.dumps({"action": "final", "answer": "Health succeeded; shell execution was denied by policy."}),
    ]
    orch, _ = _make_orch(isolated_dir, script)
    task = orch.create_task(objective="Health plus forbidden shell", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.PARTIAL
    assert done.result is not None
    assert "get_system_health" in done.result.tools_succeeded
    assert "execute_shell" in done.result.tools_failed


@pytest.mark.asyncio
async def test_confirmation_lifecycle_config_change_and_replay_protection(isolated_dir: Path) -> None:
    # Even if LLM emits call_tool directly on CONFIG_CHANGE, orchestrator gates it!
    script = [
        json.dumps({
            "action": "call_tool",
            "tool_name": "apply_strategy_config",
            "arguments": {
                "name": "Confirmed EMA",
                "strategy_type": "ema_crossover",
                "timeframe": "1d",
                "markets": ["us_equity"],
                "symbols": ["AAPL"],
                "params": {},
            },
            "rationale": "Save requested EMA config.",
        })
    ]
    orch, _ = _make_orch(isolated_dir, script)
    task = orch.create_task(objective="Save EMA config", actor="test")
    paused = await orch.run_message(task.task_id, actor="test")

    assert paused.status == TaskStatus.AWAITING_CONFIRMATION
    assert len(paused.pending_confirmations) == 1
    cid = paused.pending_confirmations[0].confirmation_id

    # Confirm executes once.
    action, completed = await orch.confirm_action(task.task_id, cid, approved=True, actor="test")
    assert action.status == "executed"
    assert completed.status == TaskStatus.COMPLETED

    # Replay must fail.
    with pytest.raises(RuntimeError, match="already"):
        await orch.confirm_action(task.task_id, cid, approved=True, actor="test")

    # Reject flow cancels without executing.
    orch2, _ = _make_orch(isolated_dir, script)
    t2 = orch2.create_task(objective="Propose EMA config", actor="test")
    p2 = await orch2.run_message(t2.task_id, actor="test")
    c2 = p2.pending_confirmations[0].confirmation_id
    act2, done2 = await orch2.confirm_action(t2.task_id, c2, approved=False, actor="test")
    assert act2.status == "rejected"
    assert done2.status == TaskStatus.CANCELLED


@pytest.mark.asyncio
async def test_max_tool_call_limit_and_cancellation(isolated_dir: Path) -> None:
    cfg = CommandCenterConfig(
        db_path=str(isolated_dir / "cc.sqlite3"),
        max_tool_calls=2,
        max_steps=6,
        max_retries=0,
    )
    script = [
        json.dumps({"action": "call_tool", "tool_name": "get_system_health", "arguments": {}}),
        json.dumps({"action": "call_tool", "tool_name": "get_system_health", "arguments": {}}),
        json.dumps({"action": "call_tool", "tool_name": "get_system_health", "arguments": {}}),
    ]
    orch, _ = _make_orch(isolated_dir, script, config=cfg)
    task = orch.create_task(objective="Loop tool calls", actor="test")
    done = await orch.run_message(task.task_id, actor="test")
    assert done.status == TaskStatus.PARTIAL
    assert done.tool_calls_used == 2
    assert "maximum allowed tool-call" in (done.result.answer.lower() if done.result else "")

    t_cancel = orch.create_task(objective="Cancel me", actor="test")
    cancelled = orch.cancel_task(t_cancel.task_id, actor="test")
    assert cancelled.status == TaskStatus.CANCELLED
    with pytest.raises(RuntimeError, match="cancelled"):
        await orch.run_message(t_cancel.task_id, actor="test")


@pytest.mark.asyncio
async def test_paper_order_proposal_through_orchestrator_never_fills(isolated_dir: Path) -> None:
    from types import SimpleNamespace
    from nexustrade.core.config import RiskConfig
    from nexustrade.core.models import PortfolioState
    from nexustrade.trade_validation import SetupValidationStatus, SetupValidationStore, ValidatedTradePlan
    from nexustrade.trade_validation.models import ProfitTarget, StructuralStopPlan

    now = datetime.now(UTC)
    SetupValidationStore(isolated_dir / "trade_validations.sqlite3").save(
        ValidatedTradePlan(
            plan_id="plan_orch_ok",
            validated_at=now,
            as_of=now,
            symbol="AAPL",
            market="us_equity",
            direction="LONG",
            timeframe="1d",
            status=SetupValidationStatus.VALID,
            entry_price=150.0,
            stop_loss=StructuralStopPlan(
                stop_loss_price=140.0,
                structure_anchor=141.0,
                structure_source="swing_low",
                distance=10.0,
                risk_pct=6.67,
                explanation="Below recent swing low",
            ),
            targets=[
                ProfitTarget(label="TP1", price=175.0, gross_reward=25.0, gross_rr=2.5, net_rr=2.4, source="test")
            ],
            overall_gross_rr=2.5,
            overall_net_rr=2.4,
            data_provenance=["test"],
        )
    )

    class _ReadyLoop:
        config = SimpleNamespace(risk=RiskConfig(max_position_pct=0.20, max_portfolio_risk=0.25))
        risk_engine = SimpleNamespace(circuit_breaker=None)

        async def _portfolio_snapshot(self) -> PortfolioState:
            return PortfolioState(
                cash=100_000.0, positions=[], total_value=100_000.0,
                daily_pnl=0.0, total_pnl=0.0, open_orders=[],
            )

    from nexustrade.risk.portfolio_risk import RiskDecisionStore
    paper_engine = RealisticPaperTradingEngine(
        store=PaperTradingStore(isolated_dir / "paper.sqlite3"),
        initial_cash=100_000.0,
        validation_store=SetupValidationStore(isolated_dir / "trade_validations.sqlite3"),
        decision_store=RiskDecisionStore(isolated_dir / "risk_decisions.sqlite3"),
    )
    script = [
        json.dumps({
            "action": "propose_confirmation",
            "tool_name": "prepare_paper_order_proposal",
            "arguments": {
                "symbol": "AAPL",
                "side": "buy",
                "quantity": 2.0,
                "market": "us_equity",
                "reference_price": 150.0,
                "stop_loss": 140.0,
                "plan_id": "plan_orch_ok",
            },
            "summary": "Queue 2 AAPL buy paper order for manual approval",
            "rationale": "User requested paper setup ticket.",
        })
    ]
    orch, _ = _make_orch(isolated_dir, script, paper_engine=paper_engine)
    orch._runtime_loop = _ReadyLoop()
    t = orch.create_task(objective="Prepare AAPL paper order", actor="test")
    paused = await orch.run_message(t.task_id, actor="test")
    assert paused.status == TaskStatus.AWAITING_CONFIRMATION
    assert len(paper_engine.list_orders()) == 0

    cid = paused.pending_confirmations[0].confirmation_id
    act, done = await orch.confirm_action(t.task_id, cid, approved=True, actor="test")
    assert act.status == "executed"
    assert done.status == TaskStatus.COMPLETED
    assert len(paper_engine.list_orders()) == 1
    assert paper_engine.list_orders()[0].status.value == "pending_approval"
    assert len(paper_engine.list_executions()) == 0
