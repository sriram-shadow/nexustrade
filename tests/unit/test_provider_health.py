"""Tests for provider health tracking and router failover."""

from datetime import datetime, timezone

import pytest

from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import Quote
from nexustrade.data.provider_health import ProviderHealthTracker
from nexustrade.data.router import DataRouter


class FakeClock:
    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class QuoteProvider(DataProviderInterface):
    def __init__(self, name, *, quote_error=None, healthy=True):
        self._name = name
        self.quote_error = quote_error
        self.healthy = healthy
        self.health_calls = 0
        self.quote_calls = 0

    @property
    def name(self):
        return self._name

    @property
    def supported_markets(self):
        return ["us_equity"]

    async def get_ohlcv(self, symbol, timeframe, start, end):
        return []

    async def get_quote(self, symbol):
        self.quote_calls += 1
        if self.quote_error:
            raise ConnectionError(self.quote_error)
        return Quote(
            symbol=symbol,
            bid=99.0,
            ask=100.0,
            last=99.5,
            volume=100,
            timestamp=datetime.now(timezone.utc),
            source=self.name,
        )

    async def health_check(self):
        self.health_calls += 1
        return self.healthy


class TestProviderHealthTracker:
    def test_quarantines_after_failure_threshold(self):
        clock = FakeClock()
        tracker = ProviderHealthTracker(
            failure_threshold=2, cooldown_seconds=15, clock=clock
        )

        tracker.record_failure("primary", "timeout")
        assert not tracker.is_in_cooldown("primary")
        tracker.record_failure("primary", "connection reset")

        assert tracker.is_in_cooldown("primary")
        state = tracker.snapshot()["primary"]
        assert state["consecutive_failures"] == 2
        assert state["cooling_down"] is True
        assert state["last_error"] == "connection reset"

    def test_provider_can_recover_after_cooldown(self):
        clock = FakeClock()
        tracker = ProviderHealthTracker(
            failure_threshold=1, cooldown_seconds=10, clock=clock
        )
        tracker.record_failure("primary", "offline")

        assert tracker.is_in_cooldown("primary")
        clock.advance(10)
        assert not tracker.is_in_cooldown("primary")
        tracker.record_success("primary")

        state = tracker.snapshot()["primary"]
        assert state["consecutive_failures"] == 0
        assert state["cooling_down"] is False
        assert state["last_error"] is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"failure_threshold": 0},
            {"failure_threshold": True},
            {"cooldown_seconds": 0},
            {"cooldown_seconds": float("nan")},
            {"cooldown_seconds": float("inf")},
        ],
    )
    def test_rejects_invalid_configuration(self, kwargs):
        with pytest.raises(ValueError):
            ProviderHealthTracker(**kwargs)


class TestRouterProviderFailover:
    async def test_failed_provider_is_cooled_down_and_fallback_is_used(self):
        router = DataRouter(
            provider_failure_threshold=1, provider_cooldown_seconds=60
        )
        primary = QuoteProvider("primary", quote_error="provider offline")
        fallback = QuoteProvider("fallback")
        router.register_provider(primary)
        router.register_provider(fallback)
        router.configure_routing({"us_equity": ["primary", "fallback"]})

        first = await router.get_quote("AAPL")
        second = await router.get_quote("AAPL")

        assert first.source == "fallback"
        assert second.source == "fallback"
        assert primary.quote_calls == 1
        assert primary.health_calls == 1
        assert fallback.quote_calls == 2
        assert router.provider_health["primary"]["cooling_down"] is True

    async def test_success_resets_previous_failure_count(self):
        router = DataRouter(provider_failure_threshold=3)
        provider = QuoteProvider("primary")
        router.register_provider(provider)
        router.configure_routing({"us_equity": ["primary"]})

        router._provider_health.record_failure("primary", "transient")
        await router.get_quote("AAPL")

        state = router.provider_health["primary"]
        assert state["consecutive_failures"] == 0
        assert state["last_error"] is None


class TestProviderHealthSnapshot:
    def test_registered_provider_starts_healthy(self):
        router = DataRouter()
        provider = QuoteProvider("primary")
        router.register_provider(provider)

        assert router.provider_health["primary"] == {
            "status": "healthy",
            "consecutive_failures": 0,
            "cooling_down": False,
            "cooldown_remaining_seconds": 0.0,
            "last_error": None,
        }

    def test_snapshot_reports_degraded_and_cooldown_status(self):
        clock = FakeClock()
        tracker = ProviderHealthTracker(
            failure_threshold=2, cooldown_seconds=10, clock=clock
        )
        tracker.record_failure("primary", "timeout")
        assert tracker.snapshot()["primary"]["status"] == "degraded"
        tracker.record_failure("primary", "connection reset")
        state = tracker.snapshot()["primary"]
        assert state["status"] == "cooldown"
        assert state["cooling_down"] is True
        assert state["cooldown_remaining_seconds"] == 10.0


class TestProviderHealthEvents:
    def test_records_failure_cooldown_expiry_and_recovery_in_order(self):
        clock = FakeClock()
        tracker = ProviderHealthTracker(
            failure_threshold=1, cooldown_seconds=5, clock=clock
        )

        tracker.record_failure("primary", "network timeout")
        assert [event["event"] for event in tracker.events()] == [
            "failure", "cooldown_started"
        ]

        clock.advance(5)
        assert not tracker.is_in_cooldown("primary")
        tracker.record_success("primary")

        events = tracker.events()
        assert [event["event"] for event in events] == [
            "failure", "cooldown_started", "cooldown_expired", "recovered"
        ]
        assert events[-1]["status"] == "healthy"
        assert events[-1]["provider"] == "primary"

    def test_event_history_is_bounded_and_returns_detached_items(self):
        tracker = ProviderHealthTracker(
            failure_threshold=10, cooldown_seconds=5, max_events=3
        )
        for index in range(5):
            tracker.record_failure("primary", f"failure {index}")

        events = tracker.events()
        assert len(events) == 3
        assert [event["message"] for event in events] == [
            "failure 2", "failure 3", "failure 4"
        ]
        events[-1]["message"] = "mutated"
        assert tracker.events()[-1]["message"] == "failure 4"

    @pytest.mark.parametrize("limit", [0, -1, True, 1.5])
    def test_event_history_rejects_invalid_limits(self, limit):
        tracker = ProviderHealthTracker()
        with pytest.raises(ValueError):
            tracker.events(limit)


class TestRouterProviderEvents:
    def test_exposes_recent_provider_events(self):
        router = DataRouter(provider_failure_threshold=2)
        router.register_provider(QuoteProvider("primary"))
        router._provider_health.record_failure("primary", "timeout")

        events = router.provider_events
        assert len(events) == 1
        assert events[0]["provider"] == "primary"
        assert events[0]["event"] == "failure"
