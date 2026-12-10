from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nexustrade.core.models import OHLCV
from nexustrade.research.xauusd import (
    XAUUSDMarketStateEngine,
    build_replay_report,
    evaluate_forward_outcome,
    replay_market_states,
    review_opportunity,
)
from nexustrade.research.xauusd.models import Opportunity, ReplayRecord


pytestmark = pytest.mark.unit


def make_bars(count: int = 1200) -> list[OHLCV]:
    start = datetime(2026, 10, 1, tzinfo=UTC)
    result = []
    for index in range(count):
        # Deterministic directional wave gives pivots while preserving an upward drift.
        center = 2600 + index * 0.08 + 7 * __import__("math").sin(index / 9)
        result.append(OHLCV(
            timestamp=start + timedelta(minutes=15 * index),
            open=center - 0.4,
            high=center + 1.0,
            low=center - 1.0,
            close=center + 0.4,
            volume=0.0,
            symbol="XAUUSD=X",
            timeframe="15m",
            source="deriv",
            metadata={"quote_type": "single_price", "volume_available": False},
        ))
    return result


def test_engine_builds_multi_timeframe_state_and_agent_payload_is_json_ready():
    import json

    bars = make_bars()
    state = XAUUSDMarketStateEngine().analyze(bars)
    payload = state.to_agent_payload()
    encoded = json.dumps(payload)
    assert state.symbol == "XAUUSD=X"
    assert state.as_of == bars[-1].timestamp + timedelta(minutes=15)
    assert set(state.timeframes) == {"15m", "1h", "4h"}
    assert state.timeframes["1h"].bars_used > 0
    assert state.timeframes["4h"].bars_used > 0
    assert state.data_quality.valid
    assert payload["data_quality"]["volume_available"] is False
    assert "not a trade instruction" in payload["instruction"]
    assert encoded


def test_engine_rejects_unordered_duplicate_invalid_and_wrong_timeframe_data():
    bars = make_bars(80)
    duplicate = bars.copy()
    duplicate[10] = duplicate[9]
    with pytest.raises(ValueError, match="Duplicate"):
        XAUUSDMarketStateEngine().analyze(duplicate)

    unordered = bars.copy()
    unordered[10], unordered[11] = unordered[11], unordered[10]
    with pytest.raises(ValueError, match="chronological"):
        XAUUSDMarketStateEngine().analyze(unordered)

    wrong_tf = bars.copy()
    wrong_tf[0] = OHLCV(
        timestamp=wrong_tf[0].timestamp, open=1, high=2, low=0.5, close=1,
        volume=0, symbol="XAUUSD=X", timeframe="1h", source="deriv",
    )
    with pytest.raises(ValueError, match="15m"):
        XAUUSDMarketStateEngine().analyze(wrong_tf)

    missing_semantics = bars.copy()
    missing_semantics[0] = OHLCV(
        timestamp=missing_semantics[0].timestamp, open=1, high=2, low=0.5, close=1,
        volume=0, symbol="XAUUSD=X", timeframe="15m", source="deriv",
    )
    with pytest.raises(ValueError, match="Price semantics"):
        XAUUSDMarketStateEngine().analyze(missing_semantics)


def test_gap_is_reported_and_never_filled():
    bars = make_bars(100)
    del bars[50]
    state = XAUUSDMarketStateEngine().analyze(bars)
    assert state.data_quality.valid
    assert state.data_quality.gap_count == 1
    assert state.data_quality.issues


def test_state_is_prefix_only_and_does_not_change_when_future_bars_are_appended():
    bars = make_bars(900)
    engine = XAUUSDMarketStateEngine()
    prefix_state = engine.analyze(bars[:600])
    later_replay = replay_market_states(bars[:610], engine=engine, warmup_bars=600)
    assert prefix_state.to_agent_payload() == later_replay[0].state.to_agent_payload()
    assert prefix_state.as_of == bars[599].timestamp + timedelta(minutes=15)


def test_replay_emits_only_completed_prefix_timestamps():
    bars = make_bars(75)
    records = replay_market_states(bars, warmup_bars=60)
    assert len(records) == 16
    assert records[0].timestamp == bars[59].timestamp + timedelta(minutes=15)
    assert records[-1].timestamp == bars[-1].timestamp + timedelta(minutes=15)


def test_replay_report_exports_snapshots_events_risk_reviews_and_forward_labels():
    bars = make_bars(120)
    engine = XAUUSDMarketStateEngine()
    state = engine.analyze(bars[:60])
    entry_reference = bars[60].open
    opportunity = Opportunity(
        setup="report_test",
        side="long",
        timestamp=bars[60].timestamp,
        reference_price=entry_reference,
        invalidation_price=entry_reference - 2.0,
        target_price=entry_reference + 4.0,
        confluence_score=0.7,
        rationale=("synthetic test candidate",),
    )
    record = ReplayRecord(
        timestamp=state.as_of,
        state=state,
        opportunities=(opportunity,),
    )

    report = build_replay_report(bars, (record,))

    assert report["schema_version"] == "xauusd-replay-report-v1"
    assert report["snapshot_count"] == 1
    assert report["raw_detector_event_count"] == 1
    assert report["snapshots"][0]["timestamp"] == state.as_of.isoformat()
    assert report["events"][0]["event_id"] == "0:0"
    assert report["events"][0]["opportunity"]["setup"] == "report_test"
    assert "approved_for_consideration" in report["events"][0]["risk_review"]
    assert report["events"][0]["forward_outcome"]["exit_reason"] != ""
    assert report["methodology"]["costs_included"] is False
    assert report["methodology"]["events_deduplicated"] is False


def test_risk_review_rejects_bad_stop_and_insufficient_reward_risk():
    opportunity = Opportunity(
        setup="test", side="long", timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        reference_price=100, invalidation_price=99, target_price=100.5,
        confluence_score=0.8, rationale=("test",),
    )
    review = review_opportunity(opportunity, equity=100_000)
    assert not review.approved_for_consideration
    assert "Target missing or reward/risk below configured minimum" in review.reasons


def test_risk_review_sizes_in_abstract_price_units_and_respects_notional_cap():
    opportunity = Opportunity(
        setup="test", side="long", timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        reference_price=100, invalidation_price=98, target_price=104,
        confluence_score=0.8, rationale=("test",),
    )
    review = review_opportunity(opportunity, equity=100_000, risk_fraction=0.005)
    assert review.approved_for_consideration
    assert review.risk_cash == pytest.approx(500)
    assert review.quantity == pytest.approx(250)
    assert review.reward_risk == pytest.approx(2.0)


def test_forward_label_uses_stop_first_when_stop_and_target_hit_same_bar():
    signal_time = datetime(2026, 1, 1, tzinfo=UTC)
    opportunity = Opportunity(
        setup="test", side="long", timestamp=signal_time,
        reference_price=100, invalidation_price=98, target_price=104,
        confluence_score=0.7, rationale=("test",),
    )
    future = [OHLCV(
        timestamp=signal_time + timedelta(minutes=15),
        open=100, high=105, low=97, close=103, volume=0,
        symbol="XAUUSD=X", timeframe="15m", source="deriv",
    )]
    outcome = evaluate_forward_outcome(opportunity, future)
    assert outcome.exit_reason == "stop"
    assert outcome.exit_price == 98
    assert outcome.r_multiple == pytest.approx(-1.0)


def test_forward_label_rejects_no_future_lookahead_or_invalid_hold_window():
    signal_time = datetime(2026, 1, 1, tzinfo=UTC)
    opportunity = Opportunity(
        setup="test", side="short", timestamp=signal_time,
        reference_price=100, invalidation_price=102, target_price=96,
        confluence_score=0.7, rationale=("test",),
    )
    same_time = [OHLCV(
        timestamp=signal_time - timedelta(minutes=15),
        open=100, high=101, low=99, close=100,
        volume=0, symbol="XAUUSD=X", timeframe="15m", source="deriv",
    )]
    assert evaluate_forward_outcome(opportunity, same_time).exit_reason == "no_future_bars"
    with pytest.raises(ValueError, match="positive"):
        evaluate_forward_outcome(opportunity, [], max_holding_bars=0)
