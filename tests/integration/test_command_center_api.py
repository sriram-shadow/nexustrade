"""API authentication, endpoint contract, and config wiring tests for AI Command Center."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nexustrade.command_center import TaskStatus
from nexustrade.core.config import load_config, resolve_command_center_config
from nexustrade.llm.router import LLMCompletionResult
from nexustrade.web.api.command_center import (
    get_command_center_orchestrator,
    reset_command_center_orchestrator,
)
from nexustrade.web.app import app


class _StubRouter:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def complete_with_metadata(
        self,
        messages: list[dict[str, str]],
        channel: str = "fast",
        agent_overrides: dict[str, Any] | None = None,
        allow_fallback: bool = True,
        provider: str | None = None,
        **kwargs: Any,
    ) -> LLMCompletionResult:
        content = self._responses.pop(0)
        return LLMCompletionResult(
            content=content,
            provider=provider or "openai",
            model=str((agent_overrides or {}).get("model") or "openai/gpt-oss-120b"),
            channel=channel,
            latency_ms=8.0,
        )


@pytest.fixture()
def cc_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("NEXUSTRADE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("NEXUSTRADE_AUTOSTART_LOOP", "false")
    monkeypatch.setenv("NEXUSTRADE_AUTOSTART_FREELLMAPI", "false")
    reset_command_center_orchestrator()
    yield tmp_path
    reset_command_center_orchestrator()


def test_demo_yaml_command_center_config_loads() -> None:
    cfg = load_config("config/demo.yaml")
    cc = resolve_command_center_config(cfg)
    assert cc.enabled is True
    assert cc.primary_model == "openai/gpt-oss-120b"
    assert cc.fallback_model == "openai/gemini-3.5-flash-lite"
    assert cc.lightweight_model == "openai/gpt-oss-20b"
    assert cc.complex_model == "openai/nemotron-3-nano-30b-reasoning"
    assert cc.max_concurrency == 1


def test_command_center_endpoints_fail_closed_without_auth(
    cc_api_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEXUSTRADE_API_TOKEN", raising=False)
    monkeypatch.delenv("NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL", raising=False)
    client = TestClient(app)

    assert client.get("/command-center/tools").status_code == 401
    assert client.get("/command-center/tasks").status_code == 401
    assert client.post("/command-center/tasks", json={"objective": "hi"}).status_code == 401
    assert client.get("/command-center/audit").status_code == 401


def test_command_center_api_end_to_end_readonly_and_audit(
    cc_api_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEXUSTRADE_API_TOKEN", "cc-test-token-123")
    monkeypatch.delenv("NEXUSTRADE_ALLOW_UNAUTHENTICATED_LOCAL", raising=False)
    headers = {"Authorization": "Bearer cc-test-token-123"}

    orch = get_command_center_orchestrator()
    orch.set_llm_router(
        _StubRouter([  # type: ignore[arg-type]
            json.dumps({"action": "call_tool", "tool_name": "get_system_health", "arguments": {}, "rationale": "Read health"}),
            json.dumps({"action": "final", "answer": "System is read-only safe.", "measured_facts": ["paper_only=True"]}),
        ])
    )

    client = TestClient(app)

    tools_resp = client.get("/command-center/tools", headers=headers)
    assert tools_resp.status_code == 200
    tools_json = tools_resp.json()
    assert tools_json["paper_only"] is True
    assert tools_json["live_execution_possible"] is False
    names = {t["name"] for t in tools_json["tools"]}
    assert "get_system_health" in names
    assert "execute_live_order" in names
    # Verify execute_live_order is explicitly PROHIBITED.
    live_tool = next(t for t in tools_json["tools"] if t["name"] == "execute_live_order")
    assert live_tool["permission"] == "prohibited"

    create_resp = client.post(
        "/command-center/tasks",
        headers=headers,
        json={"objective": "Report system health", "run_immediately": True},
    )
    assert create_resp.status_code == 200
    task = create_resp.json()
    assert task["status"] == TaskStatus.COMPLETED.value
    task_id = task["task_id"]

    res_resp = client.get(f"/command-center/tasks/{task_id}/result", headers=headers)
    assert res_resp.status_code == 200
    assert res_resp.json()["result"]["answer"] == "System is read-only safe."

    audit_resp = client.get(f"/command-center/tasks/{task_id}/audit", headers=headers)
    assert audit_resp.status_code == 200
    audits = audit_resp.json()
    assert len(audits) == 1
    assert audits[0]["tool_name"] == "get_system_health"
    assert audits[0]["actor"].startswith("api_token:")

    # Task history & cancellation endpoint check.
    hist = client.get("/command-center/tasks", headers=headers)
    assert hist.status_code == 200
    assert any(t["task_id"] == task_id for t in hist.json())
