"""Inspect the isolated XAUUSD market-state research add-on on exported Deriv data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nexustrade.backtest.gold_research import load_deriv_gold_history
from nexustrade.research.xauusd import (
    XAUUSDMarketStateEngine,
    build_agent_context,
    build_replay_report,
    detect_opportunities,
    replay_market_states,
    review_opportunity,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Deriv XAUUSD 15m JSON export")
    parser.add_argument("--replay", action="store_true", help="Replay each completed-candle prefix and label detector events")
    parser.add_argument("--equity", type=float, default=100_000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--json-out", help="Write market state and, when --replay is set, the full replay report")
    args = parser.parse_args()

    history = load_deriv_gold_history(args.history)
    engine = XAUUSDMarketStateEngine()
    state = engine.analyze(history.bars)
    opportunities = detect_opportunities(history.bars, state)
    reviews = [
        review_opportunity(item, equity=args.equity, risk_fraction=args.risk_fraction)
        for item in opportunities
    ]

    print("NEXUSTRADE XAUUSD MARKET STATE — RESEARCH ADD-ON")
    print(f"Closed candles: {len(history.bars)}")
    print(f"Range: {history.bars[0].timestamp.isoformat()} -> {history.bars[-1].timestamp.isoformat()}")
    print(f"Provider: {history.bars[-1].source}; price type: {state.data_quality.price_type}")
    print(f"Volume available: {state.data_quality.volume_available}")
    print(f"Timestamp gaps: {state.data_quality.gap_count} (reported, never filled)")
    print(f"Direction: {state.direction}; regime: {state.regime}; momentum: {state.momentum}")
    for timeframe, item in state.timeframes.items():
        print(f"  {timeframe}: {item.direction}; structure={item.structure}; bars={item.bars_used}")
    print(f"Session: {state.levels.session}")
    print(f"Summary: {state.summary}")
    print(f"Opportunities on latest candle: {len(opportunities)}")
    for item, review in zip(opportunities, reviews, strict=True):
        print(
            f"  {item.setup} {item.side}: ref={item.reference_price:.2f}, "
            f"stop={item.invalidation_price:.2f}, target={item.target_price}, "
            f"RR={item.reward_risk}, confluence={item.confluence_score:.2f}, "
            f"risk_gate={review.approved_for_consideration}"
        )
        if review.reasons:
            print("    reasons: " + "; ".join(review.reasons))
        if review.approved_for_consideration:
            print(f"    abstract quantity={review.quantity}; risk cash={review.risk_cash}")

    replay_report = None
    if args.replay:
        records = replay_market_states(history.bars, engine=engine)
        replay_report = build_replay_report(
            history.bars,
            records,
            equity=args.equity,
            risk_fraction=args.risk_fraction,
        )
        print(f"Walk-forward snapshots: {replay_report['snapshot_count']}")
        print(f"Raw detector events: {replay_report['raw_detector_event_count']}")
        print(f"Risk-approved detector events: {replay_report['risk_approved_event_count']}")
        print("Forward outcomes are gross labels; repeated detections are not deduplicated.")
        print("Replay uses a fresh historical prefix at every timestamp; no future candles enter state.")
    if args.json_out:
        payload = {
            "agent_context": build_agent_context(state, opportunities, reviews),
            "market_state": state.to_agent_payload(),
            "opportunities": [item.to_agent_payload() for item in opportunities],
            "risk_reviews": [review.__dict__ for review in reviews],
            "replay": replay_report,
            "research_only": True,
            "orders_created": False,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Research JSON: {args.json_out}")
    print("No LLM calls, orders, broker actions, or paper-loop changes were made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
