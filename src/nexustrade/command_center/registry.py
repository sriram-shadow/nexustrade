"""Controlled allowlist tool registry with typed schemas, permissions, and audit."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ValidationError

from nexustrade.command_center.models import (
    CommandCenterConfig,
    ToolAuditRecord,
    ToolDescriptor,
    ToolExecutionResult,
    ToolExecutionStatus,
    ToolPermission,
    canonical_args_hash,
    redact_secrets,
)
from nexustrade.command_center.store import CommandCenterStore
from nexustrade.runtime.state import get_runtime_state

logger = logging.getLogger(__name__)


@dataclass
class ToolContext:
    """Trusted server-side execution context injected into every tool handler."""

    task_id: str
    actor: str
    config: CommandCenterConfig
    confirmed: bool = False
    confirmation_id: str | None = None
    expected_args_hash: str | None = None
    backtests_used: int = 0
    cancel_check: Callable[[], bool] | None = None
    runtime_loop: Any | None = None
    paper_engine: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


ToolHandler = Callable[[BaseModel, ToolContext], Awaitable[BaseModel | dict[str, Any]]]


def make_tool_handler[InputT: BaseModel](
    input_model: type[InputT],
    handler: Callable[[InputT, ToolContext], Awaitable[BaseModel | dict[str, Any]]],
) -> ToolHandler:
    """Adapt a strongly typed handler into the registry's validated BaseModel entrypoint."""

    async def _dispatch(args: BaseModel, ctx: ToolContext) -> BaseModel | dict[str, Any]:
        if not isinstance(args, input_model):
            raise TypeError(f"Expected {input_model.__name__}, got {type(args).__name__}.")
        return await handler(args, ctx)

    return _dispatch


@dataclass(frozen=True)
class RegisteredTool:
    """Explicitly registered, typed, permission-classified application tool."""

    name: str
    category: str
    description: str
    permission: ToolPermission
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: ToolHandler
    timeout_seconds: float = 30.0
    requires_confirmation: bool = False
    summarizer: Callable[[dict[str, Any]], str] | None = None

    def descriptor(self) -> ToolDescriptor:
        return ToolDescriptor(
            name=self.name,
            category=self.category,
            description=self.description,
            permission=self.permission,
            requires_confirmation=self.requires_confirmation
            or self.permission in {ToolPermission.CONFIG_CHANGE, ToolPermission.PAPER_ACTION},
            timeout_seconds=self.timeout_seconds,
            input_schema=self.input_model.model_json_schema(),
            output_schema=self.output_model.model_json_schema(),
        )


def _record_runtime_audit(record: ToolAuditRecord) -> None:
    try:
        level = (
            "info"
            if record.status == ToolExecutionStatus.SUCCEEDED
            else ("warn" if record.status in {
                ToolExecutionStatus.DENIED,
                ToolExecutionStatus.AWAITING_CONFIRMATION,
                ToolExecutionStatus.VALIDATION_ERROR,
                ToolExecutionStatus.CANCELLED,
            } else "error")
        )
        get_runtime_state().record_audit(
            "command_center",
            level,
            f"Tool {record.tool_name}: {record.status.value}",
            metadata={
                "audit_id": record.audit_id,
                "task_id": record.task_id,
                "actor": record.actor,
                "permission": record.permission.value,
                "confirmation_status": record.confirmation_status,
                "duration_ms": round(record.duration_ms, 2),
            },
        )
    except Exception:
        logger.debug("Unable to mirror tool audit record to RuntimeState", exc_info=True)


class ToolRegistry:
    """Central allowlist registry enforcing permissions, validation, timeouts, and auditing."""

    def __init__(
        self,
        *,
        store: CommandCenterStore | None = None,
        max_concurrency: int = 1,
    ) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._store = store
        self._semaphore = asyncio.Semaphore(max(1, min(int(max_concurrency), 2)))

    @property
    def store(self) -> CommandCenterStore | None:
        return self._store

    def register(self, tool: RegisteredTool) -> None:
        key = tool.name.strip()
        if not key:
            raise ValueError("Tool name must not be empty")
        if key in self._tools:
            raise ValueError(f"Tool {key!r} is already registered")
        if tool.permission in {ToolPermission.CONFIG_CHANGE, ToolPermission.PAPER_ACTION}:
            if not tool.requires_confirmation:
                # Enforce confirmation structurally regardless of caller flags.
                tool = RegisteredTool(
                    name=tool.name,
                    category=tool.category,
                    description=tool.description,
                    permission=tool.permission,
                    input_model=tool.input_model,
                    output_model=tool.output_model,
                    handler=tool.handler,
                    timeout_seconds=tool.timeout_seconds,
                    requires_confirmation=True,
                    summarizer=tool.summarizer,
                )
        self._tools[key] = tool

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name.strip())

    def list_tools(self) -> list[ToolDescriptor]:
        return [self._tools[k].descriptor() for k in sorted(self._tools.keys())]

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def validate_arguments(
        self, tool_name: str, raw_arguments: dict[str, Any]
    ) -> tuple[RegisteredTool, BaseModel]:
        """Validate tool existence, permission eligibility, and strict typed arguments."""
        tool = self.get(tool_name)
        if tool is None:
            raise PermissionError(
                f"Tool {tool_name!r} is not in the explicit Command Center allowlist."
            )
        if tool.permission == ToolPermission.PROHIBITED:
            raise PermissionError(f"Tool {tool_name!r} is explicitly prohibited by policy.")
        if not isinstance(raw_arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        parsed = tool.input_model.model_validate(raw_arguments)
        return tool, parsed

    def _emit_audit(
        self,
        *,
        context: ToolContext,
        tool_name: str,
        raw_arguments: dict[str, Any],
        permission: ToolPermission,
        confirmation_status: str,
        started_at: datetime,
        completed_at: datetime,
        duration_ms: float,
        status: ToolExecutionStatus,
        summary: str = "",
        error: str | None = None,
    ) -> None:
        rec = ToolAuditRecord(
            audit_id=f"cca_{uuid.uuid4().hex[:12]}",
            task_id=context.task_id,
            actor=context.actor,
            tool_name=tool_name,
            arguments_redacted=redact_secrets(
                raw_arguments if isinstance(raw_arguments, dict) else {"raw": str(raw_arguments)}
            ),
            permission=permission,
            confirmation_status=confirmation_status,  # type: ignore[arg-type]
            confirmation_id=context.confirmation_id,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=round(duration_ms, 2),
            status=status,
            result_summary=redact_secrets(summary),
            error=redact_secrets(error) if error else None,
        )
        if self._store is not None:
            self._store.record_audit(rec)
        _record_runtime_audit(rec)

    async def execute(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any] | None,
        context: ToolContext,
    ) -> ToolExecutionResult:
        """
        Execute one registered tool with full permission, validation, timeout, and audit checks.
        """
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        args = raw_arguments if isinstance(raw_arguments, dict) else {}

        def _finish(
            *,
            category: str,
            permission: ToolPermission,
            status: ToolExecutionStatus,
            confirmation_status: str,
            data: dict[str, Any] | None = None,
            summary: str = "",
            error: str | None = None,
        ) -> ToolExecutionResult:
            completed_at = datetime.now(UTC)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            safe_error = redact_secrets(error) if error else None
            safe_summary = redact_secrets(summary)
            safe_data = redact_secrets(data) if data is not None else None
            self._emit_audit(
                context=context,
                tool_name=tool_name,
                raw_arguments=args,
                permission=permission,
                confirmation_status=confirmation_status,
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=elapsed_ms,
                status=status,
                summary=safe_summary,
                error=safe_error,
            )
            return ToolExecutionResult(
                tool_name=tool_name,
                category=category,
                permission=permission,
                status=status,
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=round(elapsed_ms, 2),
                confirmation_status=confirmation_status,  # type: ignore[arg-type]
                data=safe_data,
                summary=safe_summary,
                error=safe_error,
            )

        tool = self.get(tool_name)
        if tool is None:
            return _finish(
                category="security",
                permission=ToolPermission.PROHIBITED,
                status=ToolExecutionStatus.DENIED,
                confirmation_status="denied",
                error=(
                    f"Tool {tool_name!r} is not registered in the Command Center allowlist. "
                    "Arbitrary code, shell, SQL, filesystem, HTTP, and live-order operations are "
                    "forbidden."
                ),
            )

        if tool.permission == ToolPermission.PROHIBITED:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.DENIED,
                confirmation_status="denied",
                error=f"Tool {tool.name!r} is explicitly prohibited by safety policy.",
            )

        if context.cancel_check is not None and context.cancel_check():
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.CANCELLED,
                confirmation_status="not_required",
                error="Task cancelled before tool execution.",
            )

        if raw_arguments is not None and not isinstance(raw_arguments, dict):
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.VALIDATION_ERROR,
                confirmation_status="not_required",
                error="Tool arguments must be a JSON object.",
            )

        try:
            validated_input = tool.input_model.model_validate(args)
        except ValidationError as exc:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.VALIDATION_ERROR,
                confirmation_status="not_required",
                error=f"Invalid arguments for {tool.name}: {exc.errors()[:5]}",
            )

        needs_confirm = tool.requires_confirmation or tool.permission in {
            ToolPermission.CONFIG_CHANGE,
            ToolPermission.PAPER_ACTION,
        }
        confirmation_status = "not_required"
        if needs_confirm:
            if not context.confirmed or not context.confirmation_id:
                return _finish(
                    category=tool.category,
                    permission=tool.permission,
                    status=ToolExecutionStatus.AWAITING_CONFIRMATION,
                    confirmation_status="pending",
                    summary=f"Explicit user confirmation required before executing {tool.name}.",
                )
            if context.expected_args_hash is not None:
                actual_hash = canonical_args_hash(validated_input.model_dump(mode="json"))
                if actual_hash != context.expected_args_hash:
                    return _finish(
                        category=tool.category,
                        permission=tool.permission,
                        status=ToolExecutionStatus.DENIED,
                        confirmation_status="denied",
                        error="Confirmed argument hash mismatch; execution denied.",
                    )
            confirmation_status = "confirmed"

        # Hard backend kill-switch gate for paper-trading actions.
        if tool.permission == ToolPermission.PAPER_ACTION:
            if get_runtime_state().kill_switch_engaged:
                return _finish(
                    category=tool.category,
                    permission=tool.permission,
                    status=ToolExecutionStatus.DENIED,
                    confirmation_status=confirmation_status,
                    error="Kill switch is engaged; paper-trading actions are blocked.",
                )

        eff_timeout = min(float(tool.timeout_seconds), float(context.config.tool_timeout_seconds))
        try:
            async with self._semaphore:
                raw_output = await asyncio.wait_for(
                    tool.handler(validated_input, context),
                    timeout=eff_timeout,
                )
        except TimeoutError:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.TIMEOUT,
                confirmation_status=confirmation_status,
                error=f"Tool {tool.name} timed out after {eff_timeout:.1f}s.",
            )
        except asyncio.CancelledError:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.CANCELLED,
                confirmation_status=confirmation_status,
                error=f"Tool {tool.name} was cancelled.",
            )
        except PermissionError as exc:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.DENIED,
                confirmation_status=confirmation_status,
                error=str(exc),
            )
        except Exception as exc:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.FAILED,
                confirmation_status=confirmation_status,
                error=f"{type(exc).__name__}: {exc}",
            )

        try:
            out_obj = (
                raw_output
                if isinstance(raw_output, tool.output_model)
                else tool.output_model.model_validate(raw_output)
            )
            out_data = out_obj.model_dump(mode="json")
        except ValidationError as exc:
            return _finish(
                category=tool.category,
                permission=tool.permission,
                status=ToolExecutionStatus.FAILED,
                confirmation_status=confirmation_status,
                error=f"Tool {tool.name} returned invalid output schema: {exc.errors()[:3]}",
            )

        summary = (
            tool.summarizer(out_data)
            if tool.summarizer is not None
            else f"{tool.name} completed successfully."
        )
        return _finish(
            category=tool.category,
            permission=tool.permission,
            status=ToolExecutionStatus.SUCCEEDED,
            confirmation_status=confirmation_status,
            data=out_data,
            summary=summary,
        )
