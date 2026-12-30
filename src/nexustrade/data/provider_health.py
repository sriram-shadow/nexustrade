"""In-memory health tracking, cooldowns, and bounded provider event history."""

from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

_SECRET_TEXT_RE = re.compile(
    r"((?:api[_-]?key|token|secret|password|passphrase)\s*[=:]\s*)([^\s&;,'\"]+)"
    r"|(Bearer\s+)([^\s&;,'\"]+)",
    re.IGNORECASE,
)


def _redact_error(text: str) -> str:
    """Scrub credential-looking tokens from error text before persisting/exposing."""
    if not text:
        return text
    return _SECRET_TEXT_RE.sub(
        lambda m: f"{m.group(1) or m.group(3)}***REDACTED***",
        text,
    )


@dataclass
class ProviderHealth:
    """Mutable health state for one provider."""

    consecutive_failures: int = 0
    unavailable_until: float | None = None
    last_error: str | None = None
    recovery_pending: bool = False


class ProviderHealthTracker:
    """Temporarily quarantine providers and retain recent health transitions.

    Health and event history are intentionally in-memory runtime state. They
    are re-evaluated after a restart and do not affect trading/accounting data.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 30.0,
        max_events: int = 100,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            not isinstance(failure_threshold, int)
            or isinstance(failure_threshold, bool)
            or failure_threshold < 1
        ):
            raise ValueError("failure_threshold must be a positive integer")
        if (
            not isinstance(cooldown_seconds, (int, float))
            or isinstance(cooldown_seconds, bool)
            or not math.isfinite(cooldown_seconds)
            or cooldown_seconds <= 0
        ):
            raise ValueError("cooldown_seconds must be a finite positive number")
        if (
            not isinstance(max_events, int)
            or isinstance(max_events, bool)
            or max_events < 1
        ):
            raise ValueError("max_events must be a positive integer")
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._states: dict[str, ProviderHealth] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)

    def _state(self, provider_name: str) -> ProviderHealth:
        if not provider_name:
            raise ValueError("provider_name must not be empty")
        return self._states.setdefault(provider_name, ProviderHealth())

    def _record_event(
        self, provider_name: str, event: str, status: str, message: str
    ) -> None:
        state = self._state(provider_name)
        self._events.append({
            "timestamp": datetime.now(UTC).isoformat(),
            "provider": provider_name,
            "event": event,
            "status": status,
            "consecutive_failures": state.consecutive_failures,
            "message": message,
        })

    def events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return detached recent events, oldest first within the selected window."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        return [dict(event) for event in list(self._events)[-limit:]]

    def is_in_cooldown(self, provider_name: str) -> bool:
        """Return whether a provider should currently be skipped.

        Once cooldown expires, the next request is allowed to probe again.
        A successful probe records recovery; a failed probe starts a new cycle.
        """
        state = self._state(provider_name)
        if state.unavailable_until is None:
            return False
        if self._clock() < state.unavailable_until:
            return True
        state.unavailable_until = None
        state.consecutive_failures = 0
        state.recovery_pending = True
        self._record_event(
            provider_name, "cooldown_expired", "probe_pending",
            "Cooldown expired; provider is eligible for a recovery probe",
        )
        return False

    def record_failure(self, provider_name: str, error: str) -> None:
        """Record a failed health check, request, or data validation."""
        state = self._state(provider_name)
        safe_error = _redact_error(error or "Provider request failed")
        state.recovery_pending = False
        state.consecutive_failures += 1
        state.last_error = safe_error
        self._record_event(
            provider_name, "failure", "degraded",
            safe_error,
        )
        if state.consecutive_failures >= self._failure_threshold:
            state.unavailable_until = self._clock() + self._cooldown_seconds
            self._record_event(
                provider_name, "cooldown_started", "cooldown",
                f"Provider quarantined for {self._cooldown_seconds:g} seconds",
            )

    def record_success(self, provider_name: str) -> None:
        """Clear failure history and record recovery after an unhealthy period."""
        state = self._state(provider_name)
        was_unhealthy = (
            state.consecutive_failures > 0
            or state.unavailable_until is not None
            or state.recovery_pending
        )
        state.consecutive_failures = 0
        state.unavailable_until = None
        state.last_error = None
        state.recovery_pending = False
        if was_unhealthy:
            self._record_event(
                provider_name, "recovered", "healthy",
                "Provider health check and request succeeded",
            )

    def snapshot(self) -> dict[str, dict[str, int | float | str | None | bool]]:
        """Return a detached provider health snapshot."""
        now = self._clock()
        result: dict[str, dict[str, int | float | str | None | bool]] = {}
        for name, state in self._states.items():
            cooling_down = (
                state.unavailable_until is not None
                and now < state.unavailable_until
            )
            remaining = (
                max(0.0, state.unavailable_until - now)
                if cooling_down and state.unavailable_until is not None
                else 0.0
            )
            result[name] = {
                "status": "cooldown" if cooling_down else (
                    "degraded" if state.consecutive_failures else "healthy"
                ),
                "consecutive_failures": state.consecutive_failures,
                "cooling_down": cooling_down,
                "cooldown_remaining_seconds": round(remaining, 3),
                "last_error": state.last_error,
            }
        return result
