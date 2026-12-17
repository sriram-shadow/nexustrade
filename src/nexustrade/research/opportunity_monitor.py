"""Background opportunity monitoring, independent of the paper trading loop."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from nexustrade.research.watchlist_opportunity import scan_watchlist_opportunities


class OpportunityMonitor:
    """One non-overlapping periodic scanner task; never creates trading orders."""

    def __init__(self, loop: Any) -> None:
        self.loop = loop
        self._task: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None
        self._symbols: list[str] | None = None
        self._timeframes: list[str] = ["15m", "1h", "4h"]
        self._interval_seconds = 900
        self._max_candidates = 1
        self.started_at: str | None = None
        self.last_scan_at: str | None = None
        self.last_result: dict[str, Any] | None = None
        self.last_error: str | None = None
        self.scan_count = 0

    @property
    def active(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(
        self,
        symbols: list[str] | None = None,
        timeframes: list[str] | None = None,
        interval_seconds: int = 900,
        max_candidates: int = 1,
    ) -> bool:
        if self.active:
            return False
        self._symbols = list(symbols) if symbols else None
        self._timeframes = list(timeframes or ["15m", "1h", "4h"])
        self._interval_seconds = int(interval_seconds)
        self._max_candidates = int(max_candidates)
        self._stop_event = asyncio.Event()
        self.started_at = datetime.now(UTC).isoformat()
        self.last_error = None
        self._task = asyncio.create_task(self._run(), name="nexustrade-opportunity-monitor")
        return True

    async def _run(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            self.last_scan_at = datetime.now(UTC).isoformat()
            try:
                self.last_result = await scan_watchlist_opportunities(
                    self.loop,
                    symbols=self._symbols,
                    timeframes=self._timeframes,
                    max_candidates=self._max_candidates,
                )
                self.last_error = None
                self.scan_count += 1
            except Exception as exc:
                self.last_error = str(exc)[:1000]
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self._interval_seconds
                )
            except asyncio.TimeoutError:
                continue

    async def stop(self) -> bool:
        if not self.active:
            return False
        assert self._stop_event is not None
        self._stop_event.set()
        assert self._task is not None
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        return True

    def status(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "started_at": self.started_at,
            "last_scan_at": self.last_scan_at,
            "scan_count": self.scan_count,
            "interval_seconds": self._interval_seconds,
            "symbols": self._symbols or [],
            "timeframes": self._timeframes,
            "max_candidates": self._max_candidates,
            "last_error": self.last_error,
            "last_result": self.last_result,
            "research_only": True,
            "trading_loop_started": False,
            "orders_created": 0,
        }


_MONITOR: OpportunityMonitor | None = None


def get_opportunity_monitor(loop: Any) -> OpportunityMonitor:
    """Return the process-local monitor associated with the initialized runtime."""
    global _MONITOR
    if _MONITOR is None or _MONITOR.loop is not loop:
        if _MONITOR is not None and _MONITOR.active:
            asyncio.create_task(_MONITOR.stop())
        _MONITOR = OpportunityMonitor(loop)
    return _MONITOR
