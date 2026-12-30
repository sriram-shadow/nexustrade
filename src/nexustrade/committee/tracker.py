"""Provider reliability, rate-limit classification, cooldown, recovery, and usage tracking."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from nexustrade.committee.models import (
    AgentCallStatus,
    ProviderHealthSnapshot,
    TokenUsage,
)

_RETRY_AFTER_RE = re.compile(r"reset\s*~?\s*(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def extract_retry_after_seconds(exc: Exception) -> float | None:
    """Extract numeric Retry-After or provider cooldown seconds without guessing."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is not None:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                val = float(str(raw).strip())
                if val >= 0.0:
                    return val
            except ValueError:
                pass
    match = _RETRY_AFTER_RE.search(str(exc))
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def classify_call_exception(exc: Exception) -> AgentCallStatus:
    """Map provider/asyncio exceptions conservatively to reliability failure statuses."""
    if isinstance(exc, TimeoutError):
        return AgentCallStatus.TIMEOUT
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "ratelimit" in name or "rate limit" in msg or "429" in msg or "too many requests" in msg:
        return AgentCallStatus.RATE_LIMITED
    if "timeout" in name or "timed out" in msg:
        return AgentCallStatus.TIMEOUT
    return AgentCallStatus.PROVIDER_ERROR


def is_retryable_status(status: AgentCallStatus) -> bool:
    return status in {
        AgentCallStatus.RATE_LIMITED,
        AgentCallStatus.TIMEOUT,
        AgentCallStatus.PROVIDER_ERROR,
    }


@dataclass
class _ProviderRecord:
    provider: str
    model: str
    total_calls: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    timeouts: int = 0
    malformed_outputs: int = 0
    consecutive_failures: int = 0
    cooldown_triggers: int = 0
    recoveries: int = 0
    cooldown_until: datetime | None = None
    in_degraded_state: bool = False
    latencies_ms: list[float] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    usage_reported_calls: int = 0


class ProviderReliabilityTracker:
    """Per-(provider, model) cooldown circuit breaker, latency & actual token ledger."""

    def __init__(
        self,
        *,
        cooldown_threshold: int = 2,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._cooldown_threshold = max(1, cooldown_threshold)
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._records: dict[str, _ProviderRecord] = {}

    @staticmethod
    def key_for(provider: str, model: str) -> str:
        p = (provider or "unknown").strip()
        m = (model or "unknown").strip()
        return f"{p}/{m}"

    def _get(self, provider: str, model: str) -> _ProviderRecord:
        k = self.key_for(provider, model)
        rec = self._records.get(k)
        if rec is None:
            rec = _ProviderRecord(provider=provider or "unknown", model=model or "unknown")
            self._records[k] = rec
        return rec

    def is_in_cooldown(self, provider: str, model: str) -> tuple[bool, datetime | None]:
        rec = self._get(provider, model)
        if rec.cooldown_until is None:
            return False, None
        now = self._clock().astimezone(UTC)
        if now < rec.cooldown_until:
            return True, rec.cooldown_until
        # Cooldown elapsed; allow trial call to test recovery
        rec.cooldown_until = None
        return False, None

    def record_success(
        self,
        provider: str,
        model: str,
        *,
        latency_ms: float,
        usage: TokenUsage,
    ) -> bool:
        """Record successful structured response; return True if recovered from failures."""
        rec = self._get(provider, model)
        recovered = rec.in_degraded_state
        if recovered:
            rec.recoveries += 1
        rec.total_calls += 1
        rec.successes += 1
        rec.consecutive_failures = 0
        rec.cooldown_until = None
        rec.in_degraded_state = False
        rec.latencies_ms.append(float(latency_ms))
        if usage.usage_available:
            rec.usage_reported_calls += 1
            if usage.input_tokens is not None:
                rec.total_input_tokens += usage.input_tokens
            if usage.output_tokens is not None:
                rec.total_output_tokens += usage.output_tokens
        return recovered

    def record_failure(
        self,
        provider: str,
        model: str,
        *,
        status: AgentCallStatus,
        latency_ms: float = 0.0,
        retry_after_seconds: float | None = None,
    ) -> None:
        rec = self._get(provider, model)
        rec.total_calls += 1
        if status == AgentCallStatus.COOLDOWN_SKIPPED:
            return
        rec.failures += 1
        rec.consecutive_failures += 1
        rec.in_degraded_state = True
        if latency_ms > 0.0:
            rec.latencies_ms.append(float(latency_ms))

        if status == AgentCallStatus.RATE_LIMITED:
            rec.rate_limits += 1
        elif status == AgentCallStatus.TIMEOUT:
            rec.timeouts += 1
        elif status == AgentCallStatus.MALFORMED_OUTPUT:
            rec.malformed_outputs += 1

        # Explicit rate-limit cooldown / Retry-After triggers immediate cooldown
        # so subsequent calls skip rather than hammering the upstream provider.
        if (
            status == AgentCallStatus.RATE_LIMITED
            and retry_after_seconds is not None
            and retry_after_seconds > 0.0
        ):
            rec.cooldown_until = self._clock().astimezone(UTC) + timedelta(
                seconds=retry_after_seconds
            )
            rec.cooldown_triggers += 1
            return

        if (
            self._cooldown_seconds > 0.0
            and rec.consecutive_failures >= self._cooldown_threshold
            and status != AgentCallStatus.MALFORMED_OUTPUT
        ):
            rec.cooldown_until = self._clock().astimezone(UTC) + timedelta(
                seconds=self._cooldown_seconds
            )
            rec.cooldown_triggers += 1

    def snapshots(self) -> dict[str, ProviderHealthSnapshot]:
        now = self._clock().astimezone(UTC)
        out: dict[str, ProviderHealthSnapshot] = {}
        for k, rec in sorted(self._records.items()):
            active = rec.cooldown_until is not None and now < rec.cooldown_until
            avg_lat = (
                round(sum(rec.latencies_ms) / len(rec.latencies_ms), 2)
                if rec.latencies_ms
                else None
            )
            out[k] = ProviderHealthSnapshot(
                provider_key=k,
                provider=rec.provider,
                model=rec.model,
                total_calls=rec.total_calls,
                successes=rec.successes,
                failures=rec.failures,
                rate_limits=rec.rate_limits,
                timeouts=rec.timeouts,
                malformed_outputs=rec.malformed_outputs,
                consecutive_failures=rec.consecutive_failures,
                cooldown_triggers=rec.cooldown_triggers,
                recoveries=rec.recoveries,
                cooldown_active=active,
                cooldown_until=rec.cooldown_until if active else None,
                avg_latency_ms=avg_lat,
                total_input_tokens=rec.total_input_tokens,
                total_output_tokens=rec.total_output_tokens,
                usage_reported_calls=rec.usage_reported_calls,
            )
        return out
