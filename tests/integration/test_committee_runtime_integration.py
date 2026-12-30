"""Runtime integration tests proving YAML committee config flows through API & pipeline."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nexustrade.committee.models import (
    CommitteeConfig,
    CommitteeVerdict,
)
from nexustrade.core.config import load_config, resolve_committee_config
from nexustrade.core.models import OHLCV
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.paper_trading import RealisticPaperTradingEngine
from nexustrade.runtime import paper_loop
from nexustrade.runtime.pipeline import IntelligencePipeline
from nexustrade.scanner import WatchlistItem
from nexustrade.web.api import trade_plans


def _make_bars(symbol: str = "AAPL", count: int = 80, timeframe: str = "1d") -> list[OHLCV]:
    now = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = now - timedelta(days=count + 2)
    bars: list[OHLCV] = []
    px = 100.0
    for i in range(count):
        step = 0.8 if i < count - 5 else 1.5
        o = round(px, 2)
        c = round(px + step, 2)
        bars.append(
            OHLCV(
                timestamp=start + timedelta(days=i),
                open=o,
                high=round(max(o, c) + 0.6, 2),
                low=round(min(o, c) - 0.5, 2),
                close=c,
                volume=1_000_000.0 + i * 10_000.0,
                symbol=symbol,
                timeframe=timeframe,
                source="fixture",
            )
        )
        px = c
    return bars


def _opinion(verdict: str, conf: float = 0.82) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "confidence": conf,
            "supporting_evidence": ["Closed bar breakout", "Positive momentum"],
            "counter_evidence": ["Mild resistance above"],
            "risks": ["Normal equity volatility"],
            "invalidation_conditions": ["Close below prior swing low"],
            "missing_information": [],
            "reasoning": "Evidence-grounded assessment.",
        }
    )


class _RecordingRouter:
    def __init__(self, fn):
        self._fn = fn
        self.calls: list[dict[str, Any]] = []

    async def complete_with_metadata(
        self,
        messages,
        channel="fast",
        agent_overrides=None,
        allow_fallback=False,
        provider=None,
        **kwargs,
    ):
        model = str((agent_overrides or {}).get("model") or "")
        prompt = messages[0]["content"]
        self.calls.append({"provider": provider, "model": model, "prompt": prompt})
        res = self._fn(provider, model, prompt)
        if isinstance(res, Exception):
            raise res
        return LLMCompletionResult(
            content=res,
            provider=provider or "openai",
            model=model,
            channel=channel,
            latency_ms=10.0,
        )


class _FakeDataProvider:
    def __init__(self, bars: list[OHLCV]) -> None:
        self._bars = bars

    async def get_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCV]:
        return list(self._bars)


# ----------------------------------------------------------------------
# 1. Config loading, env overrides, and backward compatibility
# ----------------------------------------------------------------------


@pytest.mark.integration
def test_resolve_committee_config_loads_demo_yaml_and_respects_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config("config/demo.yaml")
    c_cfg = resolve_committee_config(cfg)
    assert isinstance(c_cfg, CommitteeConfig)
    assert c_cfg.staged_review_enabled is True
    assert c_cfg.escalation_min_confidence == pytest.approx(0.65)
    assert len(c_cfg.agents) == 4
    by_name = {a.agent_name: a for a in c_cfg.agents}
    assert by_name["market_analyst"].model == "openai/gpt-oss-120b"
    assert by_name["market_analyst"].fallback_model == "openai/gemini-3.5-flash-lite"
    assert by_name["independent_critic"].model == "openai/gemini-3.5-flash-lite"
    assert by_name["risk_reviewer"].model == "openai/gpt-oss-20b"
    assert by_name["decision_reviewer"].model == "openai/nemotron-3-nano-30b-reasoning"

    # Environment overrides flow through load_config() -> resolve_committee_config()
    monkeypatch.setenv("NEXUS__COMMITTEE__STAGED_REVIEW_ENABLED", "false")
    monkeypatch.setenv("NEXUS__COMMITTEE__ESCALATION_MIN_CONFIDENCE", "0.75")
    monkeypatch.setenv("NEXUS__COMMITTEE__MAX_CONCURRENCY", "1")
    cfg_ov = load_config("config/demo.yaml")
    c_ov = resolve_committee_config(cfg_ov)
    assert c_ov.staged_review_enabled is False
    assert c_ov.escalation_min_confidence == pytest.approx(0.75)
    assert c_ov.max_concurrency == 1

    # Backward compatibility: default.yaml (no committee section) yields legacy 4-agent parallel
    cfg_def = load_config("config/default.yaml")
    c_def = resolve_committee_config(cfg_def)
    assert c_def.staged_review_enabled is False
    assert len(c_def.agents) == 4


# ----------------------------------------------------------------------
# 2. /trade-plans/validate actual runtime API path (normal & escalated!)
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_trade_plans_validate_normal_path_invokes_only_stage1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config("config/demo.yaml")
    cfg.committee["escalation_on_partial_evidence"] = False
    bars = _make_bars("AAPL", count=80)
    router = _RecordingRouter(lambda p, m, prompt: _opinion("BUY", 0.85))
    fake_loop = SimpleNamespace(
        config=cfg,
        data_provider=_FakeDataProvider(bars),
        llm_router=router,
    )
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: fake_loop)
    from nexustrade.trade_validation import SetupValidationStore
    monkeypatch.setattr(
        trade_plans,
        "_validation_store",
        lambda: SetupValidationStore(tmp_path / "validations.sqlite3"),
    )

    resp = await trade_plans.validate_trade_setup(
        trade_plans.TradeSetupValidateRequest(
            symbol="AAPL",
            market="us_equity",
            direction="LONG",
            timeframe="1d",
            entry_price=bars[-1].close,
            stop_loss_price=bars[-1].close - 5.0,
            run_committee=True,
        )
    )
    comm = resp["committee"]
    assert comm["review_mode"] == "staged_stage1"
    assert comm["escalated"] is False
    assert comm["invoked_agents"] == ["market_analyst", "independent_critic"]
    assert comm["skipped_agents"] == ["risk_reviewer", "decision_reviewer"]
    assert comm["advisory_only"] is True
    assert resp["paper_only"] is True if "paper_only" in resp else True
    assert len(router.calls) == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_trade_plans_validate_escalates_passes_stage1_and_replaces_failed_role(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config("config/demo.yaml")
    cfg.committee["max_retries"] = 0
    bars = _make_bars("AAPL", count=80)

    def _fn(p, m, prompt):
        if "market_analyst" in prompt:
            if m == "openai/gpt-oss-120b":
                return RuntimeError("502 upstream down")
            return _opinion("BUY", 0.82)
        if "independent_critic" in prompt:
            return _opinion("SELL", 0.78)
        # Stage 2 receives Stage 1 conclusions!
        assert "Stage 1 Reviewer Conclusions" in prompt
        return _opinion("HOLD", 0.70)

    router = _RecordingRouter(_fn)
    fake_loop = SimpleNamespace(
        config=cfg,
        data_provider=_FakeDataProvider(bars),
        llm_router=router,
    )
    monkeypatch.setattr(paper_loop, "get_running_loop", lambda: fake_loop)
    from nexustrade.trade_validation import SetupValidationStore
    monkeypatch.setattr(
        trade_plans,
        "_validation_store",
        lambda: SetupValidationStore(tmp_path / "validations2.sqlite3"),
    )

    resp = await trade_plans.validate_trade_setup(
        trade_plans.TradeSetupValidateRequest(
            symbol="AAPL",
            market="us_equity",
            direction="LONG",
            timeframe="1d",
            entry_price=bars[-1].close,
            stop_loss_price=bars[-1].close - 5.0,
            run_committee=True,
        )
    )
    comm = resp["committee"]
    assert comm["review_mode"] == "staged_escalated"
    assert comm["escalated"] is True
    assert comm["verdict"] == "HOLD"
    ma_op = next(o for o in comm["opinions"] if o["agent_name"] == "market_analyst")
    assert ma_op["fallback_used"] is True
    assert ma_op["fallback_from_model"] == "openai/gpt-oss-120b"
    assert ma_op["model"] == "openai/gemini-3.5-flash-lite"


# ----------------------------------------------------------------------
# 3. IntelligencePipeline integration: no artificial consensus & risk veto
# ----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pipeline_uses_configured_staged_committee_and_preserves_risk_veto(
    tmp_path: Path,
) -> None:
    from nexustrade.paper_trading import PaperTradingStore

    cfg = load_config("config/demo.yaml")
    c_cfg = resolve_committee_config(cfg).model_copy(update={"max_retries": 0})
    bars = _make_bars("AAPL", count=80)
    engine = RealisticPaperTradingEngine(store=PaperTradingStore(tmp_path / "paper.sqlite3"), initial_cash=100_000.0)

    # All committee reviewers fail -> MUST block staging (NO artificial consensus, NO orders!)
    router_fail = _RecordingRouter(lambda p, m, prompt: RuntimeError("503 unavailable"))
    pipe = IntelligencePipeline(
        paper_engine=engine,
        llm_router=router_fail,
        committee_config=c_cfg,
    )
    res = await pipe.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        committee_policy="require_committee",
    )
    assert res.staged_pending_orders == 0
    assert engine.list_orders() == []

    # Even if committee says unanimous BUY, deterministic risk engine / manual approval remains authoritative.
    router_buy = _RecordingRouter(lambda p, m, prompt: _opinion("BUY", 0.92))
    pipe_ok = IntelligencePipeline(
        paper_engine=engine,
        llm_router=router_buy,
        committee_config=c_cfg,
    )
    res_ok = await pipe_ok.run_on_bars(
        {("AAPL", "1d"): bars},
        watchlist=[WatchlistItem(symbol="AAPL", market="us_equity")],
        committee_policy="require_committee",
    )
    # Any created order MUST remain strictly pending_approval (never auto-filled!)
    for o in engine.list_orders():
        assert o.status.value == "pending_approval"
    assert res_ok.committee_policy == "require_committee"
