"""Authenticated FastAPI endpoints for NexusTrade 2.0 AI Command Center.

Security guarantees:
- Router-level ``require_api_auth`` on every endpoint.
- Actor identity resolved server-side via ``get_authenticated_identity`` (never from request body).
- Zero unrestricted tool-execution endpoint; only explicitly registered tools run inside
  bounded orchestrator tasks, with explicit confirmation endpoints for config/paper proposals.
- Never starts the trading loop, never submits live orders, never exposes secrets.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from nexustrade.command_center import (
    CommandCenterConfig,
    CommandCenterOrchestrator,
    CommandCenterStore,
    TaskStatus,
    build_default_tool_registry,
    default_command_center_db_path,
)
from nexustrade.core.config import load_config, resolve_command_center_config
from nexustrade.runtime.paper_loop import get_running_loop
from nexustrade.web.auth import get_authenticated_identity, require_api_auth

router = APIRouter(dependencies=[Depends(require_api_auth)])

_ORCHESTRATOR_SINGLETON: CommandCenterOrchestrator | None = None
_ORCHESTRATOR_DB_PATH: str | None = None


def reset_command_center_orchestrator() -> None:
    """Clear the cached process-local orchestrator (for tests or config reload)."""
    global _ORCHESTRATOR_SINGLETON, _ORCHESTRATOR_DB_PATH
    _ORCHESTRATOR_SINGLETON = None
    _ORCHESTRATOR_DB_PATH = None


def _build_lazy_llm_router(cfg_path: str, timeout_seconds: float) -> Any | None:
    """Construct LLMRouter lazily only when a task actually requires model inference."""
    try:
        from nexustrade.llm.router import LLMRouter

        loop = get_running_loop()
        if loop is not None and getattr(loop, "llm_router", None) is not None:
            return loop.llm_router
        app_cfg = getattr(loop, "config", None) if loop is not None else load_config(cfg_path)
        if app_cfg is None:
            return None
        return LLMRouter(
            app_cfg.llm,
            request_timeout_seconds=timeout_seconds,
        )
    except Exception:
        return None


def get_command_center_orchestrator() -> CommandCenterOrchestrator:
    """Build or return the Command Center orchestrator without eager LLMRouter/LiteLLM init."""
    global _ORCHESTRATOR_SINGLETON, _ORCHESTRATOR_DB_PATH
    expected_db = str(default_command_center_db_path())
    loop = get_running_loop()

    if _ORCHESTRATOR_SINGLETON is not None and _ORCHESTRATOR_DB_PATH == expected_db:
        # Refresh live LLM router / loop reference if runtime initialized after first call.
        if loop is not None:
            _ORCHESTRATOR_SINGLETON._runtime_loop = loop
            if getattr(loop, "llm_router", None) is not None:
                _ORCHESTRATOR_SINGLETON.set_llm_router(loop.llm_router)
            if getattr(loop, "paper_engine", None) is not None:
                _ORCHESTRATOR_SINGLETON._paper_engine = loop.paper_engine
        return _ORCHESTRATOR_SINGLETON

    cfg_path = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")
    app_cfg = getattr(loop, "config", None) if loop is not None else None
    if app_cfg is None:
        try:
            app_cfg = load_config(cfg_path)
        except Exception:
            app_cfg = None

    cc_cfg: CommandCenterConfig = resolve_command_center_config(app_cfg)
    existing_router = getattr(loop, "llm_router", None) if loop is not None else None

    store = CommandCenterStore(cc_cfg.db_path or expected_db)
    registry = build_default_tool_registry(
        store=store,
        max_concurrency=cc_cfg.max_concurrency,
    )
    _ORCHESTRATOR_SINGLETON = CommandCenterOrchestrator(
        llm_router=existing_router,
        llm_router_factory=lambda: _build_lazy_llm_router(cfg_path, cc_cfg.timeout_seconds),
        registry=registry,
        store=store,
        config=cc_cfg,
        runtime_loop=loop,
        paper_engine=getattr(loop, "paper_engine", None) if loop is not None else None,
    )
    _ORCHESTRATOR_DB_PATH = str(store.db_path)
    return _ORCHESTRATOR_SINGLETON


class CreateTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=2000)
    run_immediately: bool = False
    mode: Literal["primary", "lightweight", "complex"] = "primary"


class SendMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
    mode: Literal["primary", "lightweight", "complex"] = "primary"


class ConfirmActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool


@router.get("/tools")
async def list_tools() -> dict[str, Any]:
    """List explicitly registered tools, schemas, and permission categories."""
    orch = get_command_center_orchestrator()
    tools = [t.model_dump(mode="json") for t in orch.registry.list_tools()]
    return {
        "count": len(tools),
        "tools": tools,
        "paper_only": True,
        "manual_approval_required": True,
        "live_execution_possible": False,
        "models": {
            "primary": orch.config.primary_model,
            "fallback": orch.config.fallback_model,
            "lightweight": orch.config.lightweight_model,
            "complex": orch.config.complex_model,
            "fallback_candidates": [
                c.model_dump(mode="json") for c in orch.config.resolved_fallback_candidates()
            ],
            "primary_use_response_format": orch.config.primary_use_response_format,
            "llm_router_loaded": orch.has_llm_router_loaded,
        },
        "limits": {
            "max_steps": orch.config.max_steps,
            "max_tool_calls": orch.config.max_tool_calls,
            "max_backtests_per_task": orch.config.max_backtests_per_task,
            "max_concurrency": orch.config.max_concurrency,
            "timeout_seconds": orch.config.timeout_seconds,
            "tool_timeout_seconds": orch.config.tool_timeout_seconds,
        },
    }


@router.post("/tasks")
async def create_task(
    payload: CreateTaskRequest,
    actor: str = Depends(get_authenticated_identity),
) -> dict[str, Any]:
    """Create a Command Center task and optionally execute the first turn."""
    orch = get_command_center_orchestrator()
    if not orch.config.enabled:
        raise HTTPException(503, "AI Command Center is disabled by configuration.")
    try:
        task = orch.create_task(objective=payload.objective, actor=actor)
        if payload.run_immediately:
            task = await orch.run_message(task.task_id, actor=actor, mode=payload.mode)
        return task.model_dump(mode="json")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _require_task_owner(task: Any, actor: str) -> None:
    """Enforce server-verified actor ownership on task-scoped endpoints (M2)."""
    if getattr(task, "actor", None) != actor:
        raise HTTPException(
            403,
            "Access denied: authenticated actor does not own this Command Center task.",
        )


@router.get("/tasks")
async def list_tasks(
    status: TaskStatus | None = None,
    limit: int = 50,
    actor: str = Depends(get_authenticated_identity),
) -> list[dict[str, Any]]:
    """Retrieve Command Center task execution history scoped to the authenticated actor."""
    orch = get_command_center_orchestrator()
    tasks = orch.list_tasks(status=status, limit=max(1, min(limit, 200)))
    return [t.model_dump(mode="json") for t in tasks if t.actor == actor]


@router.get("/tasks/{task_id}")
async def get_task(
    task_id: str,
    actor: str = Depends(get_authenticated_identity),
) -> dict[str, Any]:
    """Retrieve full task status, steps, confirmations, and tool executions."""
    orch = get_command_center_orchestrator()
    task = orch.get_task(task_id)
    if task is None:
        raise HTTPException(404, f"Command Center task {task_id!r} not found.")
    _require_task_owner(task, actor)
    return task.model_dump(mode="json")


@router.get("/tasks/{task_id}/result")
async def get_task_result(
    task_id: str,
    actor: str = Depends(get_authenticated_identity),
) -> dict[str, Any]:
    """Retrieve structured final result separating measured facts from suggestions."""
    orch = get_command_center_orchestrator()
    task = orch.get_task(task_id)
    if task is None:
        raise HTTPException(404, f"Command Center task {task_id!r} not found.")
    _require_task_owner(task, actor)
    return {
        "task_id": task.task_id,
        "status": task.status.value,
        "result": task.result.model_dump(mode="json") if task.result else None,
        "pending_confirmations": [
            c.model_dump(mode="json")
            for c in task.pending_confirmations
            if c.status == "pending"
        ],
        "error": task.error,
        "paper_only": True,
        "manual_approval_required": True,
        "live_execution_possible": False,
    }


@router.post("/tasks/{task_id}/messages")
async def send_task_message(
    task_id: str,
    payload: SendMessageRequest,
    actor: str = Depends(get_authenticated_identity),
) -> dict[str, Any]:
    """Send a user message to an existing Command Center task and run one bounded turn."""
    orch = get_command_center_orchestrator()
    if not orch.config.enabled:
        raise HTTPException(503, "AI Command Center is disabled by configuration.")
    existing = orch.get_task(task_id)
    if existing is None:
        raise HTTPException(404, f"Command Center task {task_id!r} not found.")
    _require_task_owner(existing, actor)
    try:
        task = await orch.run_message(
            task_id,
            payload.message,
            actor=actor,
            mode=payload.mode,
        )
        return task.model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(
    task_id: str,
    actor: str = Depends(get_authenticated_identity),
) -> dict[str, Any]:
    """Cancel a running or awaiting-confirmation Command Center task."""
    orch = get_command_center_orchestrator()
    existing = orch.get_task(task_id)
    if existing is None:
        raise HTTPException(404, f"Command Center task {task_id!r} not found.")
    _require_task_owner(existing, actor)
    try:
        task = orch.cancel_task(task_id, actor=actor)
        return task.model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/tasks/{task_id}/confirmations/{confirmation_id}")
async def confirm_proposed_action(
    task_id: str,
    confirmation_id: str,
    payload: ConfirmActionRequest,
    actor: str = Depends(get_authenticated_identity),
) -> dict[str, Any]:
    """Explicitly confirm or reject a proposed config change or paper-order proposal."""
    orch = get_command_center_orchestrator()
    existing = orch.get_task(task_id)
    if existing is None:
        raise HTTPException(404, f"Command Center task {task_id!r} not found.")
    _require_task_owner(existing, actor)
    try:
        action, task = await orch.confirm_action(
            task_id,
            confirmation_id,
            approved=payload.approved,
            actor=actor,
        )
        return {
            "confirmation": action.model_dump(mode="json"),
            "task": task.model_dump(mode="json"),
        }
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/tasks/{task_id}/audit")
async def get_task_audit(
    task_id: str,
    limit: int = 200,
    actor: str = Depends(get_authenticated_identity),
) -> list[dict[str, Any]]:
    """Retrieve redacted tool execution audit records for one task."""
    orch = get_command_center_orchestrator()
    task = orch.get_task(task_id)
    if task is None:
        raise HTTPException(404, f"Command Center task {task_id!r} not found.")
    _require_task_owner(task, actor)
    return [
        r.model_dump(mode="json")
        for r in orch.store.list_audit(task_id=task_id, limit=max(1, min(limit, 500)))
    ]


@router.get("/audit")
async def list_audit_records(
    limit: int = 100,
    actor: str = Depends(get_authenticated_identity),
) -> list[dict[str, Any]]:
    """Retrieve recent redacted Command Center tool audit records for the authenticated actor."""
    orch = get_command_center_orchestrator()
    return [
        r.model_dump(mode="json")
        for r in orch.store.list_audit(limit=max(1, min(limit, 500)))
        if r.actor == actor
    ]
