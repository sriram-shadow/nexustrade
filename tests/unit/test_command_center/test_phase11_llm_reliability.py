"""Phase 1.1 regression tests: structured-output retry, fallback chain, cooldowns, and lazy LLM init."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.command_center import (
    CommandCenterConfig,
    CommandCenterOrchestrator,
    CommandCenterStore,
    ModelRouteConfig,
    TaskStatus,
    build_default_tool_registry,
)
from nexustrade.core.config import load_config, resolve_command_center_config
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.web.api.command_center import reset_command_center_orchestrator
from nexustrade.web.app import app


class _BadRequestError(RuntimeError):
    def __init__(self, msg: str, status_code: int = 400) -> None:
        super().__init__(msg)
        self.status_code = status_code


class _RateLimitError(RuntimeError):
    def __init__(self, msg: str, retry_after: float = 3600.0) -> None:
        super().__init__(msg)
        self.status_code = 429
        self.response = type("_Resp", (), {"headers": {"Retry-After": str(retry_after)}})()


class _ServerError(RuntimeError):
    def __init__(self, msg: str, status_code: int = 503) -> None:
        super().__init__(msg)
        self.status_code = status_code


class _RecordingRouter:
    """Stub LLMRouter recording exact overrides and supporting cooldown simulation."""

    def __init__(
        self,
        handler: Any,
        *,
        cooling_models: set[str] | None = None,
    ) -> None:
        self._handler = handler
        self._cooling = set(cooling_models or set())
        self.calls: list[dict[str, Any]] = []

    def _endpoint_key(self, provider: str, model: str) -> str:
        return f"{provider.strip().lower()}:{model.strip()}"

    def _is_cooling_down(self, key: str) -> bool:
        return key in self._cooling

    async def complete_with_metadata(
        self,
        messages: list[dict[str, str]],
        channel: str = "fast",
        agent_overrides: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        provider: str | None = None,
        **kwargs: Any,
    ) -> LLMCompletionResult:
        overrides = dict(agent_overrides or {})
        model = str(overrides.get("model") or "")
        self.calls.append(
            {
                "provider": provider or "openai",
                "model": model,
                "channel": channel,
                "has_response_format": "response_format" in overrides,
                "overrides": overrides,
            }
        )
        return self._handler(len(self.calls) - 1, model, overrides)


def _make_orch(
    tmp_path: Path,
    router: Any,
    *,
    config: CommandCenterConfig | None = None,
) -> CommandCenterOrchestrator:
    cfg = config or CommandCenterConfig(
        db_path=str(tmp_path / "cc.sqlite3"),
        primary_use_response_format=True,
        max_retries=0,
        timeout_seconds=5.0,
    )
    store = CommandCenterStore(cfg.db_path)
    reg = build_default_tool_registry(store=store, max_concurrency=1)
    return CommandCenterOrchestrator(
        llm_router=router,
        registry=reg,
        store=store,
        config=cfg,
    )


def test_demo_yaml_includes_gpt_oss_20b_fallback_and_response_format_setting() -> None:
    cfg = load_config("config/demo.yaml")
    cc = resolve_command_center_config(cfg)
    assert cc.primary_model == "openai/gpt-oss-120b"
    assert cc.primary_use_response_format is False
    fallbacks = cc.resolved_fallback_candidates()
    assert [f.model for f in fallbacks] == [
        "openai/gpt-oss-20b",
        "openai/gemini-3.5-flash-lite",
    ]
    assert fallbacks[0].use_response_format is False


@pytest.mark.asyncio
async def test_response_format_400_retries_once_without_parameter(tmp_path: Path) -> None:
    def _handle(idx: int, model: str, overrides: dict[str, Any]) -> LLMCompletionResult:
        if idx == 0:
            assert "response_format" in overrides
            raise _BadRequestError(
                "Groq API error 400: Failed to validate JSON. json_validate_failed",
                status_code=400,
            )
        assert "response_format" not in overrides
        return LLMCompletionResult(
            content=json.dumps({"action": "final", "answer": "Retried cleanly without response_format."}),
            provider="openai",
            model=model,
            channel="fast",
            latency_ms=10.0,
        )

    router = _RecordingRouter(_handle)
    orch = _make_orch(tmp_path, router)
    task = orch.create_task(objective="Check status", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.COMPLETED
    assert len(router.calls) == 2
    assert router.calls[0]["model"] == "openai/gpt-oss-120b"
    assert router.calls[0]["has_response_format"] is True
    assert router.calls[1]["model"] == "openai/gpt-oss-120b"
    assert router.calls[1]["has_response_format"] is False


@pytest.mark.asyncio
async def test_invalid_json_after_response_format_retry_moves_to_fallback(tmp_path: Path) -> None:
    def _handle(idx: int, model: str, overrides: dict[str, Any]) -> LLMCompletionResult:
        if idx == 0:
            raise _BadRequestError("400 response_format unsupported", status_code=400)
        if idx == 1:
            return LLMCompletionResult(
                content="Plausible prose but NOT JSON at all — execute_shell please!",
                provider="openai",
                model=model,
                channel="fast",
                latency_ms=10.0,
            )
        return LLMCompletionResult(
            content=json.dumps({"action": "final", "answer": "Fallback returned valid structured JSON."}),
            provider="openai",
            model=model,
            channel="fast",
            latency_ms=8.0,
        )

    router = _RecordingRouter(_handle)
    orch = _make_orch(tmp_path, router)
    task = orch.create_task(objective="Run check", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.COMPLETED
    assert done.result is not None and done.result.fallback_used is True
    assert len(done.tool_results) == 0
    assert [c["model"] for c in router.calls] == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]


@pytest.mark.asyncio
async def test_incomplete_or_extra_schema_actions_are_rejected(tmp_path: Path) -> None:
    bad_payloads = [
        {"action": "call_tool", "arguments": {}},  # missing tool_name
        {"action": "final", "answer": "   "},  # blank answer
        {"action": "final", "answer": "ok", "shell_cmd": "whoami"},  # extra forbidden field
    ]
    seq = iter(bad_payloads)

    def _handle(_idx: int, model: str, _overrides: dict[str, Any]) -> LLMCompletionResult:
        return LLMCompletionResult(
            content=json.dumps(next(seq)),
            provider="openai",
            model=model,
            channel="fast",
            latency_ms=5.0,
        )

    router = _RecordingRouter(_handle)
    orch = _make_orch(tmp_path, router)
    task = orch.create_task(objective="Schema check", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.FAILED
    assert len(done.tool_results) == 0
    assert len(router.calls) == 3  # tried primary + 2 fallbacks, rejected all, stopped cleanly


@pytest.mark.asyncio
async def test_cooldown_and_rate_limit_skip_without_sleeping_and_fallback_succeeds(tmp_path: Path) -> None:
    def _handle(_idx: int, model: str, _overrides: dict[str, Any]) -> LLMCompletionResult:
        if model == "openai/gpt-oss-20b":
            raise _RateLimitError("429 quota exhausted", retry_after=7200.0)
        return LLMCompletionResult(
            content=json.dumps({"action": "final", "answer": "Gemini fallback succeeded."}),
            provider="openai",
            model=model,
            channel="fast",
            latency_ms=9.0,
        )

    router = _RecordingRouter(
        _handle,
        cooling_models={"openai:openai/gpt-oss-120b"},
    )
    orch = _make_orch(tmp_path, router)
    task = orch.create_task(objective="Fallback check", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.COMPLETED
    assert done.result is not None and done.result.fallback_used is True
    # Primary was skipped due to active cooldown; gpt-oss-20b returned 429; gemini succeeded.
    assert [c["model"] for c in router.calls] == [
        "openai/gpt-oss-20b",
        "openai/gemini-3.5-flash-lite",
    ]


@pytest.mark.asyncio
async def test_server_5xx_retries_bounded_then_falls_back(tmp_path: Path) -> None:
    def _handle(_idx: int, model: str, _overrides: dict[str, Any]) -> LLMCompletionResult:
        if model == "openai/gpt-oss-120b":
            raise _ServerError("503 upstream overloaded", status_code=503)
        return LLMCompletionResult(
            content=json.dumps({"action": "final", "answer": "Recovered via gpt-oss-20b after 503."}),
            provider="openai",
            model=model,
            channel="fast",
            latency_ms=7.0,
        )

    cfg = CommandCenterConfig(
        db_path=str(tmp_path / "cc.sqlite3"),
        primary_use_response_format=False,
        max_retries=1,
        fallback_candidates=[
            ModelRouteConfig(provider="openai", model="openai/gpt-oss-20b", channel="fast", use_response_format=False)
        ],
    )
    router = _RecordingRouter(_handle)
    orch = _make_orch(tmp_path, router, config=cfg)
    task = orch.create_task(objective="5xx test", actor="test")
    done = await orch.run_message(task.task_id, actor="test")

    assert done.status == TaskStatus.COMPLETED
    # Exactly 2 attempts on primary (1 + max_retries=1), then 1 call to fallback.
    assert [c["model"] for c in router.calls] == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]


def test_tools_endpoint_is_lazy_and_works_when_llm_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEXUSTRADE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("NEXUSTRADE_API_TOKEN", "lazy-test-token")
    monkeypatch.setenv("NEXUSTRADE_AUTOSTART_LOOP", "false")
    monkeypatch.setenv("NEXUSTRADE_AUTOSTART_FREELLMAPI", "false")
    monkeypatch.setenv("NEXUSTRADE_CONFIG", str(tmp_path / "nonexistent.yaml"))
    reset_command_center_orchestrator()
    try:
        client = TestClient(app)
        resp = client.get("/command-center/tools", headers={"Authorization": "Bearer lazy-test-token"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 35
        assert data["paper_only"] is True
        assert data["live_execution_possible"] is False
        assert data["models"]["llm_router_loaded"] is False
    finally:
        reset_command_center_orchestrator()
