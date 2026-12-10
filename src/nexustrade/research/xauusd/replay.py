"""Chronological, prefix-only replay and conservative setup outcome labeling."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from nexustrade.core.models import OHLCV

from .engine import XAUUSDMarketStateEngine
from .models import Opportunity, ReplayRecord
from .setups import detect_opportunities, review_opportunity


@dataclass(frozen=True)
class ReplayOutcome:
    setup: str
    side: str
    signal_timestamp: str
    entry_price: float | None
    exit_timestamp: str | None
    exit_price: float | None
    exit_reason: str
    r_multiple: float | None


def replay_market_states(
    bars: Sequence[OHLCV],
    *,
    engine: XAUUSDMarketStateEngine | None = None,
    warmup_bars: int = 60,
) -> tuple[ReplayRecord, ...]:
    """Analyze each completed-candle prefix; no future candle enters a snapshot."""
    if warmup_bars < 60:
        raise ValueError("warmup_bars must be at least 60")
    selected_engine = engine or XAUUSDMarketStateEngine()
    records: list[ReplayRecord] = []
    for end in range(warmup_bars, len(bars) + 1):
        prefix = bars[:end]
        state = selected_engine.analyze(prefix)
        opportunities = detect_opportunities(prefix, state)
        records.append(ReplayRecord(
            timestamp=state.as_of,
            state=state,
            opportunities=opportunities,
        ))
    return tuple(records)


def evaluate_forward_outcome(
    opportunity: Opportunity,
    future_bars: Sequence[OHLCV],
    *,
    max_holding_bars: int = 96,
) -> ReplayOutcome:
    """Label a signal using bars opening at or after the completed signal close.

    When stop and target are both touched in one OHLC candle, stop is assumed
    first. This deliberately conservative rule avoids optimistic intrabar path
    assumptions. Gap-through exits use the candle open.
    """
    if max_holding_bars < 1:
        raise ValueError("max_holding_bars must be positive")
    if any(a.timestamp >= b.timestamp for a, b in zip(future_bars, future_bars[1:])):
        raise ValueError("Future bars must be strictly chronological and unique")
    # OHLCV timestamps mark candle opens; the candle opening at signal close
    # is the first eligible next-bar execution candle.
    later = [bar for bar in future_bars if bar.timestamp >= opportunity.timestamp]
    later = later[:max_holding_bars]
    if not later:
        return ReplayOutcome(opportunity.setup, opportunity.side,
            opportunity.timestamp.isoformat(), None, None, None, "no_future_bars", None)
    entry = later[0].open
    risk = abs(entry - opportunity.invalidation_price)
    if risk <= 0:
        return ReplayOutcome(opportunity.setup, opportunity.side,
            opportunity.timestamp.isoformat(), entry, later[0].timestamp.isoformat(),
            entry, "invalid_next_open", None)
    if opportunity.side == "long" and entry <= opportunity.invalidation_price:
        return ReplayOutcome(opportunity.setup, opportunity.side,
            opportunity.timestamp.isoformat(), entry, later[0].timestamp.isoformat(),
            entry, "entry_invalidated_at_open", 0.0)
    if opportunity.side == "short" and entry >= opportunity.invalidation_price:
        return ReplayOutcome(opportunity.setup, opportunity.side,
            opportunity.timestamp.isoformat(), entry, later[0].timestamp.isoformat(),
            entry, "entry_invalidated_at_open", 0.0)
    if (
        opportunity.side == "long"
        and opportunity.target_price is not None
        and entry >= opportunity.target_price
    ):
        return ReplayOutcome(opportunity.setup, opportunity.side,
            opportunity.timestamp.isoformat(), entry, later[0].timestamp.isoformat(),
            entry, "entry_gap_beyond_target", 0.0)
    if (
        opportunity.side == "short"
        and opportunity.target_price is not None
        and entry <= opportunity.target_price
    ):
        return ReplayOutcome(opportunity.setup, opportunity.side,
            opportunity.timestamp.isoformat(), entry, later[0].timestamp.isoformat(),
            entry, "entry_gap_beyond_target", 0.0)
    for bar in later:
        if opportunity.side == "long":
            stop_hit = bar.low <= opportunity.invalidation_price
            target_hit = (
                opportunity.target_price is not None
                and bar.high >= opportunity.target_price
            )
            if stop_hit:
                price = min(bar.open, opportunity.invalidation_price)
                return ReplayOutcome(opportunity.setup, opportunity.side,
                    opportunity.timestamp.isoformat(), entry, bar.timestamp.isoformat(),
                    price, "stop", (price - entry) / risk)
            if target_hit:
                assert opportunity.target_price is not None
                price = max(bar.open, opportunity.target_price)
                return ReplayOutcome(opportunity.setup, opportunity.side,
                    opportunity.timestamp.isoformat(), entry, bar.timestamp.isoformat(),
                    price, "target", (price - entry) / risk)
        else:
            stop_hit = bar.high >= opportunity.invalidation_price
            target_hit = (
                opportunity.target_price is not None
                and bar.low <= opportunity.target_price
            )
            if stop_hit:
                price = max(bar.open, opportunity.invalidation_price)
                return ReplayOutcome(opportunity.setup, opportunity.side,
                    opportunity.timestamp.isoformat(), entry, bar.timestamp.isoformat(),
                    price, "stop", (entry - price) / risk)
            if target_hit:
                assert opportunity.target_price is not None
                price = min(bar.open, opportunity.target_price)
                return ReplayOutcome(opportunity.setup, opportunity.side,
                    opportunity.timestamp.isoformat(), entry, bar.timestamp.isoformat(),
                    price, "target", (entry - price) / risk)
    last = later[-1]
    pnl = last.close - entry if opportunity.side == "long" else entry - last.close
    return ReplayOutcome(opportunity.setup, opportunity.side,
        opportunity.timestamp.isoformat(), entry, last.timestamp.isoformat(),
        last.close, "time_exit", pnl / risk)


def build_replay_report(
    bars: Sequence[OHLCV],
    records: Sequence[ReplayRecord],
    *,
    equity: float = 100_000.0,
    risk_fraction: float = 0.005,
    max_holding_bars: int = 96,
) -> dict:
    """Serialize prefix snapshots, detector events, risk reviews, and forward labels.

    Detector events are intentionally not deduplicated: repeated detections on
    later snapshots remain visible and must not be mistaken for independent
    trades. Forward labels are gross OHLC research outcomes, not executions.
    """
    snapshots = [
        {
            "timestamp": record.timestamp.isoformat(),
            "direction": record.state.direction,
            "regime": record.state.regime,
            "momentum": record.state.momentum,
            "trend_strength": record.state.trend_strength,
            "data_quality_valid": record.state.data_quality.valid,
            "opportunity_count": len(record.opportunities),
        }
        for record in records
    ]
    events = []
    for snapshot_index, record in enumerate(records):
        for opportunity_index, opportunity in enumerate(record.opportunities):
            review = review_opportunity(
                opportunity, equity=equity, risk_fraction=risk_fraction
            )
            outcome = evaluate_forward_outcome(
                opportunity, bars, max_holding_bars=max_holding_bars
            )
            events.append({
                "event_id": f"{snapshot_index}:{opportunity_index}",
                "snapshot_timestamp": record.timestamp.isoformat(),
                "opportunity": opportunity.to_agent_payload(),
                "risk_review": asdict(review),
                "forward_outcome": asdict(outcome),
            })
    return {
        "schema_version": "xauusd-replay-report-v1",
        "snapshot_count": len(snapshots),
        "raw_detector_event_count": len(events),
        "risk_approved_event_count": sum(
            event["risk_review"]["approved_for_consideration"] for event in events
        ),
        "snapshots": snapshots,
        "events": events,
        "methodology": {
            "state_calculation": "Each snapshot uses only candles in its historical prefix.",
            "entry": "First candle opening at or after the signal close; entry price is that candle open.",
            "exit": "Stop, target, or close after max_holding_bars; stop is assumed first if stop and target touch in the same OHLC candle.",
            "max_holding_bars": max_holding_bars,
            "costs_included": False,
            "price_semantics": "Single-price OHLC; no executable bid/ask or broker contract multiplier.",
            "events_deduplicated": False,
            "warning": "Repeated detector events may refer to the same continuing setup. These are labels, not executed trades or evidence of profitability.",
        },
    }
