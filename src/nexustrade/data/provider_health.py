"""In-memory health tracking and cooldowns for market-data providers."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class ProviderHealth:
    """Mutable health state for one provider."""

    consecutive_failures: int = 0
    unavailable_until: float | None = None
    last_error: str | None = None


class ProviderHealthTracker:
    """Temporarily quarantine providers after repeated failures.

    The tracker is intentionally in-memory: provider health is runtime state,
    not trading/accounting data, and should be re-evaluated after a restart.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 30.0,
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
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._states: dict[str, ProviderHealth] = {}

    def _state(self, provider_name: str) -> ProviderHealth:
        if not provider_name:
            raise ValueError("provider_name must not be empty")
        return self._states.setdefault(provider_name, ProviderHealth())

    def is_in_cooldown(self, provider_name: str) -> bool:
        """Return whether a provider should currently be skipped.

        Once the cooldown expires, the next request is allowed to perform a
        fresh health check. A failed recovery probe starts a new failure cycle.
        """
        state = self._state(provider_name)
        if state.unavailable_until is None:
            return False
        if self._clock() < state.unavailable_until:
            return True
        state.unavailable_until = None
        state.consecutive_failures = 0
        return False

    def record_failure(self, provider_name: str, error: str) -> None:
        """Record a failed health check, request, or data validation."""
        state = self._state(provider_name)
        state.consecutive_failures += 1
        state.last_error = error
        if state.consecutive_failures >= self._failure_threshold:
            state.unavailable_until = self._clock() + self._cooldown_seconds

    def record_success(self, provider_name: str) -> None:
        """Clear failure history after a successful health check and request."""
        state = self._state(provider_name)
        state.consecutive_failures = 0
        state.unavailable_until = None
        state.last_error = None

    def snapshot(self) -> dict[str, dict[str, int | float | str | None | bool]]:
        """Return a detached, read-only-by-convention health snapshot."""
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
