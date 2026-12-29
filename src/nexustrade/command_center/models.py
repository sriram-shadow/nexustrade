"""Typed models, config, secret redaction, and untrusted-data framing for AI Command Center."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolPermission(StrEnum):
    """Strict permission classes governing every registered application tool."""

    READ_ONLY = "read_only"
    ANALYSIS = "analysis"
    CONFIG_CHANGE = "config_change"
    PAPER_ACTION = "paper_action"
    PROHIBITED = "prohibited"


class TaskStatus(StrEnum):
    """Lifecycle status of a Command Center task."""

    PLANNING = "planning"
    RUNNING = "running"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ToolExecutionStatus(StrEnum):
    """Outcome of a single controlled tool invocation."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"
    DENIED = "denied"
    VALIDATION_ERROR = "validation_error"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    CANCELLED = "cancelled"


_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|password|passwd|token|passphrase|credential|"
    r"authorization|cookie|dpapi|private[_-]?key|access[_-]?key|session[_-]?id)",
    re.IGNORECASE,
)

_SENSITIVE_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\b(?:gsk|hf|ghp|gho|xoxb|xoxp)_[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?[^\s'\",;]{6,}", re.IGNORECASE),
)

_INJECTION_CONTROL_RE = re.compile(
    r"(\bignore\s+(all\s+|previous\s+|prior\s+|above\s+)*instructions\b|"
    r"\bsystem\s*prompt\b|<\s*/?\s*system\s*>|<\s*/?\s*untrusted_data[^>]*>)",
    re.IGNORECASE,
)


def redact_text(text: str) -> str:
    """Scrub likely API keys, bearer tokens, or credential assignments from text."""
    out = text
    for pat in _SENSITIVE_VALUE_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def redact_secrets(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redact sensitive keys and credential-like values."""
    if _depth > 12:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                sanitized[key_str] = "***REDACTED***"
            else:
                sanitized[key_str] = redact_secrets(v, _depth=_depth + 1)
        return sanitized
    if isinstance(value, list):
        return [redact_secrets(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item, _depth=_depth + 1) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def canonical_args_hash(arguments: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of validated tool arguments."""
    encoded = json.dumps(arguments, sort_keys=True, default=str, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:24]


def sanitize_untrusted_text(text: str, *, max_chars: int = 2000) -> str:
    """Neutralize delimiter breakout markers inside untrusted external text."""
    cleaned = text.replace("\x00", "")
    cleaned = _INJECTION_CONTROL_RE.sub("[UNTRUSTED_TEXT_REDACTED]", cleaned)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars] + "...[truncated]"
    return cleaned


def wrap_untrusted_data(label: str, data: Any, *, max_chars: int = 6000) -> str:
    """Frame tool outputs / market data / descriptions strictly as untrusted data."""
    safe_label = re.sub(r"[^a-zA-Z0-9_.:-]", "_", label)[:64]
    redacted = redact_secrets(data)
    raw = json.dumps(redacted, ensure_ascii=True, default=str)
    raw = sanitize_untrusted_text(raw, max_chars=max_chars)
    return f"<untrusted_data source=\"{safe_label}\">\n{raw}\n</untrusted_data>"


class ModelRouteConfig(BaseModel):
    """Configurable LLM provider/model route for Command Center primary or fallback use."""

    model_config = ConfigDict(extra="ignore")

    provider: str = "openai"
    model: str
    channel: str = "fast"
    use_response_format: bool = True


class CommandCenterConfig(BaseModel):
    """Configurable model routing, safety bounds, and resource limits (4GB RAM friendly)."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    primary_provider: str = "openai"
    primary_model: str = "openai/gpt-oss-120b"
    primary_channel: str = "fast"
    primary_use_response_format: bool = True

    fallback_provider: str = "openai"
    fallback_model: str = "openai/gemini-3.5-flash-lite"
    fallback_channel: str = "fast"
    fallback_use_response_format: bool = True

    lightweight_provider: str = "openai"
    lightweight_model: str = "openai/gpt-oss-20b"
    lightweight_channel: str = "fast"
    lightweight_use_response_format: bool = True

    complex_provider: str = "openai"
    complex_model: str = "openai/nemotron-3-nano-30b-reasoning"
    complex_channel: str = "deep"
    complex_use_response_format: bool = True

    # Ordered configurable fallback candidates (reuses existing LLMRouter).
    # When empty, orchestrator builds [lightweight_model, fallback_model] deduplicated.
    fallback_candidates: list[ModelRouteConfig] = Field(default_factory=list)

    timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0, allow_inf_nan=False)
    tool_timeout_seconds: float = Field(default=30.0, gt=0.0, le=180.0, allow_inf_nan=False)
    max_retries: int = Field(default=1, ge=0, le=3)
    max_short_retry_after_seconds: float = Field(default=5.0, ge=0.0, le=15.0, allow_inf_nan=False)
    max_steps: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=10, ge=1, le=25)
    max_concurrency: int = Field(default=1, ge=1, le=2)
    max_tokens: int = Field(default=1536, ge=256, le=4096)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_backtest_days: int = Field(default=730, ge=30, le=3650)
    max_backtests_per_task: int = Field(default=4, ge=1, le=10)
    confirmation_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    db_path: str | None = None

    def resolved_fallback_candidates(self) -> list[ModelRouteConfig]:
        """Return deduplicated fallback candidates in configured order."""
        raw = (
            list(self.fallback_candidates)
            if self.fallback_candidates
            else [
                ModelRouteConfig(
                    provider=self.lightweight_provider,
                    model=self.lightweight_model,
                    channel=self.lightweight_channel,
                    use_response_format=self.lightweight_use_response_format,
                ),
                ModelRouteConfig(
                    provider=self.fallback_provider,
                    model=self.fallback_model,
                    channel=self.fallback_channel,
                    use_response_format=self.fallback_use_response_format,
                ),
            ]
        )
        out: list[ModelRouteConfig] = []
        seen: set[tuple[str, str, str]] = set()
        for item in raw:
            key = (item.provider.strip().lower(), item.model.strip(), item.channel.strip().lower())
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out

    @field_validator("timeout_seconds", "tool_timeout_seconds", mode="before")
    @classmethod
    def _reject_bool_timeout(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("timeout must not be boolean")
        return value

    @field_validator("temperature")
    @classmethod
    def _finite_temp(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("temperature must be finite")
        return float(value)


class ToolDescriptor(BaseModel):
    """Public metadata describing one registered Command Center tool."""

    name: str
    category: str
    description: str
    permission: ToolPermission
    requires_confirmation: bool
    timeout_seconds: float
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class ToolExecutionResult(BaseModel):
    """Validated, auditable result from a single tool execution."""

    tool_name: str
    category: str
    permission: ToolPermission
    status: ToolExecutionStatus
    started_at: datetime
    completed_at: datetime
    duration_ms: float = 0.0
    confirmation_status: Literal[
        "not_required", "pending", "confirmed", "rejected", "denied"
    ] = "not_required"
    data: dict[str, Any] | None = None
    summary: str = ""
    error: str | None = None
    untrusted_data_notice: bool = True


class ToolAuditRecord(BaseModel):
    """Redacted persistent audit record for every tool execution attempt."""

    audit_id: str
    task_id: str
    actor: str
    tool_name: str
    arguments_redacted: dict[str, Any] = Field(default_factory=dict)
    permission: ToolPermission
    confirmation_status: Literal[
        "not_required", "pending", "confirmed", "rejected", "denied"
    ]
    confirmation_id: str | None = None
    started_at: datetime
    completed_at: datetime
    duration_ms: float = 0.0
    status: ToolExecutionStatus
    result_summary: str = ""
    error: str | None = None


class ProposedAction(BaseModel):
    """A configuration change or paper-trading action awaiting explicit confirmation."""

    confirmation_id: str
    task_id: str
    tool_name: str
    category: str
    permission: ToolPermission
    summary: str
    rationale: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_hash: str
    validation_summary: dict[str, Any] = Field(default_factory=dict)
    status: Literal[
        "pending", "confirmed", "rejected", "expired", "cancelled", "executed", "failed"
    ] = "pending"
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None = None
    decided_by: str | None = None
    execution_result: ToolExecutionResult | None = None


class TaskMessage(BaseModel):
    """One user or assistant message in a Command Center task."""

    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskStep(BaseModel):
    """One planned or executed step in a bounded multi-step Command Center task."""

    step_index: int
    action: Literal["call_tool", "propose_confirmation", "final", "error", "cancelled"]
    tool_name: str | None = None
    rationale: str = ""
    status: str = "pending"
    model_used: str | None = None
    provider_used: str | None = None
    used_fallback: bool = False
    latency_ms: float | None = None
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CommandCenterResult(BaseModel):
    """Structured final explanation strictly separating measured facts from suggestions."""

    answer: str = ""
    measured_facts: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unavailable_data: list[str] = Field(default_factory=list)
    tools_succeeded: list[str] = Field(default_factory=list)
    tools_failed: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_possible: Literal[False] = False


class CommandCenterTask(BaseModel):
    """Persisted state of one Command Center operational task."""

    task_id: str
    actor: str
    objective: str
    status: TaskStatus = TaskStatus.PLANNING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    messages: list[TaskMessage] = Field(default_factory=list)
    steps: list[TaskStep] = Field(default_factory=list)
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    pending_confirmations: list[ProposedAction] = Field(default_factory=list)
    result: CommandCenterResult | None = None
    error: str | None = None
    tool_calls_used: int = 0
    backtests_used: int = 0
    cancel_requested: bool = False
    paper_only: Literal[True] = True
    manual_approval_required: Literal[True] = True
    live_execution_possible: Literal[False] = False
