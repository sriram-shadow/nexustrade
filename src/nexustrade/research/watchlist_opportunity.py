"""Multi-market opportunity scanner with a separately gated AI review committee.

This service is research-only. It screens configured watchlists using closed OHLCV
candles, then sends only the strongest candidates to the four configured AI
analysts, the deterministic baseline, and a review chair. It never calls a broker,
risk engine, order API, or trading loop.
"""
from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from statistics import mean
from typing import Any

from nexustrade.agents.aggregator import SignalAggregator
from nexustrade.agents.executor import AgentExecutor
from nexustrade.core.models import (
    OHLCV,
    MarketContext,
    PortfolioState,
    TechnicalIndicators,
)
from nexustrade.research.xauusd_opportunity import (
    _TIMEFRAME_DAYS,
    _TIMEFRAME_MINUTES,
    _ema,
    _normalize_bars,
    _rsi,
    screen_latest,
)

MAX_WATCHLIST_SYMBOLS = 20
MAX_COMMITTEE_CANDIDATES = 3
AI_ANALYST_COUNT = 4


def history_days_for_market(market: str, timeframe: str) -> int:
    """Request enough history for 60 closed bars across 24h and session markets."""
    if market in {"us_equity", "india_equity"}:
        return {"15m": 7, "1h": 30, "4h": 60}[timeframe]
    if market == "forex":
        return {"15m": 3, "1h": 10, "4h": 30}[timeframe]
    return _TIMEFRAME_DAYS[timeframe]


def configured_watchlist(config: Any) -> list[tuple[str, str]]:
    """Return (symbol, market) pairs from the active NexusTrade config."""
    result: list[tuple[str, str]] = []
    for market, market_config in config.markets.items():
        for symbol in market_config.symbols:
            result.append((str(symbol), str(market)))
    return result


def _technical_indicators(
    symbol: str, timeframe: str, candles: list[dict[str, Any]]
) -> TechnicalIndicators:
    closes = [float(item["close"]) for item in candles]
    true_ranges = []
    for index, item in enumerate(candles):
        previous_close = closes[index - 1] if index else closes[index]
        true_ranges.append(max(
            float(item["high"]) - float(item["low"]),
            abs(float(item["high"]) - previous_close),
            abs(float(item["low"]) - previous_close),
        ))
    atr = mean(true_ranges[-14:])
    timestamp = datetime.fromisoformat(candles[-1]["timestamp"])
    return TechnicalIndicators(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=timestamp,
        rsi=_rsi(closes),
        sma_20=mean(closes[-20:]),
        sma_50=mean(closes[-50:]),
        ema_9=_ema(closes, 9),
        ema_21=_ema(closes, 21),
        atr=atr,
        source="configured_market_data",
        extra={"closed_candles": len(candles)},
    )


def _to_ohlcv(
    symbol: str, timeframe: str, candles: list[dict[str, Any]]
) -> list[OHLCV]:
    return [
        OHLCV(
            timestamp=datetime.fromisoformat(item["timestamp"]),
            open=float(item["open"]),
            high=float(item["high"]),
            low=float(item["low"]),
            close=float(item["close"]),
            volume=float(item.get("volume") or 0.0),
            symbol=symbol,
            timeframe=timeframe,
            source="opportunity_scanner",
            metadata={"volume_is_zero_when_provider_omits_it": item.get("volume") == 0.0},
        )
        for item in candles
    ]


def _signal_record(signal: Any) -> dict[str, Any]:
    metadata = signal.metadata if isinstance(signal.metadata, dict) else {}
    return {
        "agent": signal.agent_name,
        "agent_type": signal.agent_type,
        "direction": signal.direction.value,
        "confidence": float(signal.confidence),
        "reasoning": str(signal.reasoning),
        "configured_model": metadata.get("configured_model"),
        "parse_error": bool(metadata.get("parse_error")),
        "metadata": metadata,
    }


def _side(direction: str) -> str:
    value = str(direction).lower()
    if value in {"buy", "strong_buy"}:
        return "BUY"
    if value in {"sell", "strong_sell"}:
        return "SELL"
    return "HOLD"


def _parse_review(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned[:4].lower() == "json":
            cleaned = cleaned[4:].strip()
    decoder = json.JSONDecoder()
    parsed = None
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            parsed = candidate
            break
    if not isinstance(parsed, dict):
        raise ValueError("Review response did not contain a JSON object.")
    direction = str(parsed.get("direction", "")).upper()
    if direction not in {"BUY", "SELL", "HOLD"}:
        raise ValueError("Review direction must be BUY, SELL, or HOLD.")
    confidence = parsed.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0 <= float(confidence) <= 1
    ):
        raise ValueError("Review confidence must be a number from 0 to 1.")
    decision = str(parsed.get("decision", "")).upper()
    if decision not in {"TRADE_SETUP", "NO_TRADE"}:
        raise ValueError("Review decision must be TRADE_SETUP or NO_TRADE.")
    dissent = parsed.get("dissent", [])
    if not isinstance(dissent, list) or not all(isinstance(item, str) for item in dissent):
        raise ValueError("Review dissent must be an array of strings.")
    reasoning = parsed.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("Review reasoning is required.")
    return {
        "direction": direction,
        "confidence": float(confidence),
        "decision": decision,
        "reasoning": reasoning.strip(),
        "dissent": dissent[:8],
    }


async def _run_committee(
    loop: Any,
    symbol: str,
    market: str,
    timeframe_candles: dict[str, list[dict[str, Any]]],
    timeframe_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run four distinct configured AI personas plus baseline and review chair."""
    ohlcv = {
        timeframe: _to_ohlcv(symbol, timeframe, candles)
        for timeframe, candles in timeframe_candles.items()
    }
    technicals = {
        timeframe: _technical_indicators(symbol, timeframe, candles)
        for timeframe, candles in timeframe_candles.items()
    }
    latest_timeframe = max(
        technicals, key=lambda tf: technicals[tf].timestamp
    )
    current_price = float(ohlcv[latest_timeframe][-1].close)
    context = MarketContext(
        symbol=symbol,
        current_price=current_price,
        ohlcv=ohlcv,
        technicals=technicals,
        news=[],
        fundamentals={},
        sentiment_scores=[],
        factor_signals={},
        recent_signals=[],
        memory=[],
        # Agents do not need account data for research. Avoid broker/account calls.
        portfolio=PortfolioState(
            cash=0.0, positions=[], total_value=0.0, daily_pnl=0.0,
            total_pnl=0.0, open_orders=[],
        ),
        config={"market": market, "research_only": True},
    )
    signals = await AgentExecutor(mode="sequential").execute(loop.agents, context)
    signal_by_name = {signal.agent_name: signal for signal in signals}
    expected_ai = [
        entry.name for entry in loop.config.agents.enabled
        if entry.enabled and entry.source == "ai_hedge_fund"
    ]
    valid_ai: list[str] = []
    failed_ai: list[str] = []
    for name in expected_ai:
        signal = signal_by_name.get(name)
        if signal is None:
            failed_ai.append(name)
            continue
        metadata = signal.metadata if isinstance(signal.metadata, dict) else {}
        reasoning = str(signal.reasoning)
        failed = (
            bool(metadata.get("parse_error"))
            or reasoning.startswith("Error during analysis:")
            or "mock response" in reasoning.lower()
            or "invalid llm response" in reasoning.lower()
        )
        (failed_ai if failed else valid_ai).append(name)

    aggregator = SignalAggregator(
        mode=loop.config.agents.aggregation_mode,
        min_confidence=loop.config.agents.min_confidence,
    )
    composite = aggregator.aggregate(signals, symbol)
    opinions = [_signal_record(signal) for signal in signals]
    chart_evidence = {
        "symbol": symbol,
        "market": market,
        "timeframes": [
            {key: value for key, value in item.items() if key != "chart_data"}
            for item in timeframe_results
        ],
        "latest_timeframe": latest_timeframe,
        "last_five_ohlc": {
            timeframe: [
                {key: item[key] for key in ("open", "high", "low", "close")}
                for item in candles[-5:]
            ]
            for timeframe, candles in timeframe_candles.items()
        },
        "opinions": opinions,
        "valid_ai_analysts": valid_ai,
        "failed_ai_analysts": failed_ai,
    }
    review_prompt = (
        "You are the independent review chair of a systematic trading committee. "
        "Audit the supplied closed-candle evidence and every analyst opinion. "
        "Do not invent data, do not treat a failed analyst as a vote, and challenge "
        "unsupported claims. If fewer than four AI analysts returned valid opinions, "
        "state that the review is partial and choose NO_TRADE. If the evidence or "
        "analyst directions conflict, choose NO_TRADE. A high confidence number is "
        "not proof. The review is research-only and cannot authorize an order.\n"
        + json.dumps(chart_evidence, separators=(",", ":"), default=str)
        + '\nReturn only JSON: {"direction":"BUY|SELL|HOLD","confidence":0.0,'
        + '"decision":"TRADE_SETUP|NO_TRADE","reasoning":"...","dissent":[]}'
    )
    try:
        raw_review = await loop.llm_router.complete(
            messages=[{"role": "user", "content": review_prompt}],
            channel="fast",
            allow_fallback=False,
            response_format={"type": "json_object"},
        )
        review = _parse_review(str(raw_review))
        review_status = "accepted" if len(valid_ai) == AI_ANALYST_COUNT else "partial"
    except Exception as exc:
        review = {"status": "unavailable", "error": str(exc)[:500]}
        review_status = "unavailable"

    ai_sides = {
        _side(signal_by_name[name].direction.value)
        for name in valid_ai if name in signal_by_name
    }
    baseline = signal_by_name.get("momentum_baseline")
    baseline_side = _side(baseline.direction.value) if baseline else "HOLD"
    unanimous_ai_side = next(iter(ai_sides)) if len(ai_sides) == 1 else "HOLD"
    committee_gate = (
        len(valid_ai) == AI_ANALYST_COUNT
        and not failed_ai
        and unanimous_ai_side in {"BUY", "SELL"}
        and baseline_side == unanimous_ai_side
        and review_status == "accepted"
        and review.get("direction") == unanimous_ai_side
        and review.get("decision") == "TRADE_SETUP"
    )
    return {
        "status": "complete" if len(valid_ai) == AI_ANALYST_COUNT else "partial",
        "expected_ai_analysts": expected_ai,
        "valid_ai_analysts": valid_ai,
        "failed_ai_analysts": failed_ai,
        "ai_analyst_count": len(valid_ai),
        "agent_opinions": opinions,
        "aggregator": {
            "direction": composite.direction.value,
            "confidence": composite.confidence,
            "reasoning": composite.reasoning,
            "minimum_confidence": loop.config.agents.min_confidence,
        },
        "review_status": review_status,
        "review": review,
        "baseline_direction": baseline.direction.value if baseline else None,
        "committee_gate_passed": bool(committee_gate),
        "committee_decision": "TRADE_SETUP" if committee_gate else "NO_TRADE",
        "confidence_note": "LLM confidence is self-reported and not calibrated.",
        "safety": {
            "broker_called": False,
            "risk_engine_called": False,
            "order_api_called": False,
            "trading_loop_started": False,
            "orders_created": 0,
        },
    }


async def scan_watchlist_opportunities(
    loop: Any,
    symbols: list[str] | None = None,
    timeframes: list[str] | None = None,
    max_candidates: int = 2,
) -> dict[str, Any]:
    """Screen configured watchlist and send only top candidates to the committee."""
    timeframes = timeframes or ["15m", "1h", "4h"]
    if not timeframes or len(set(timeframes)) != len(timeframes):
        raise ValueError("Select one to three unique timeframes.")
    if len(timeframes) > 3 or any(tf not in _TIMEFRAME_MINUTES for tf in timeframes):
        raise ValueError("Supported timeframes are 15m, 1h, and 4h.")
    if isinstance(max_candidates, bool) or not 1 <= max_candidates <= MAX_COMMITTEE_CANDIDATES:
        raise ValueError(f"max_candidates must be between 1 and {MAX_COMMITTEE_CANDIDATES}.")

    watchlist = configured_watchlist(loop.config)
    allowed = {symbol.upper(): (symbol, market) for symbol, market in watchlist}
    allowed.setdefault("XAUUSD", allowed.get("XAUUSD=X", ("", "")))
    requested = symbols or [symbol for symbol, _ in watchlist]
    if not requested:
        raise ValueError("No market symbols are configured in the active watchlist.")
    if len(requested) > MAX_WATCHLIST_SYMBOLS:
        raise ValueError(f"Select at most {MAX_WATCHLIST_SYMBOLS} symbols.")
    selected: list[tuple[str, str]] = []
    for requested_symbol in requested:
        lookup = str(requested_symbol).strip().upper()
        if lookup not in allowed or not allowed[lookup][0]:
            raise ValueError(f"{requested_symbol} is not in the configured market watchlist.")
        item = allowed[lookup]
        if item not in selected:
            selected.append(item)

    scan_results: list[dict[str, Any]] = []
    committee_candidates: list[dict[str, Any]] = []
    for symbol, market in selected:
        timeframe_results = []
        timeframe_candles: dict[str, list[dict[str, Any]]] = {}
        for timeframe in timeframes:
            end = datetime.now(UTC)
            start = end - timedelta(days=history_days_for_market(market, timeframe))
            set_symbol_market = getattr(loop.data_provider, "set_symbol_market", None)
            if callable(set_symbol_market):
                set_symbol_market(symbol, market)
            try:
                bars = await loop.data_provider.get_ohlcv(symbol, timeframe, start, end)
                candles = _normalize_bars(bars, timeframe)
                last_closed = (
                    datetime.fromisoformat(candles[-1]["timestamp"])
                    + timedelta(minutes=_TIMEFRAME_MINUTES[timeframe])
                )
                age_minutes = max(
                    0.0, (datetime.now(UTC) - last_closed).total_seconds() / 60.0
                )
                max_age_hours = {"15m": 24, "1h": 48, "4h": 96}[timeframe]
                if age_minutes > max_age_hours * 60:
                    result = {
                        "status": "stale_market_data",
                        "timeframe": timeframe,
                        "last_closed_candle": candles[-1]["timestamp"],
                        "age_minutes": round(age_minutes, 1),
                    }
                else:
                    # Do not mistake normal overnight/weekend/session closures for
                    # missing candles; staleness is checked separately above.
                    result = screen_latest(candles, timeframe, check_gap=False)
                    result["last_closed_age_minutes"] = round(age_minutes, 1)
                    result["session_gap_check"] = "not_calendar_aware"
                    timeframe_candles[timeframe] = candles
                result["chart_data"] = candles[-60:]
            except Exception as exc:
                result = {
                    "status": "data_unavailable",
                    "timeframe": timeframe,
                    "error": str(exc)[:300],
                }
            timeframe_results.append(result)

        candidate_frames = [
            item for item in timeframe_results
            if item.get("status") == "candidate_for_review"
        ]
        candidate_score = (
            min(100, max(item.get("score", 0) for item in candidate_frames)
                + 5 * (len(candidate_frames) - 1))
            if candidate_frames else 0
        )
        entry = {
            "symbol": symbol,
            "market": market,
            "status": "candidate_for_review" if candidate_frames else "no_setup",
            "screen_score": candidate_score,
            "candidate_timeframes": [x["timeframe"] for x in candidate_frames],
            "timeframes": timeframe_results,
            "research_only": True,
        }
        scan_results.append(entry)
        if candidate_frames:
            committee_candidates.append({
                **entry,
                "_timeframe_candles": timeframe_candles,
            })

    committee_candidates.sort(key=lambda entry: entry["screen_score"], reverse=True)
    selected_candidates = committee_candidates[:max_candidates]
    selected_symbols = {entry["symbol"] for entry in selected_candidates}
    for entry in scan_results:
        if entry["symbol"] in selected_symbols:
            candidate = next(x for x in selected_candidates if x["symbol"] == entry["symbol"])
            entry["committee"] = await _run_committee(
                loop,
                entry["symbol"],
                entry["market"],
                candidate["_timeframe_candles"],
                entry["timeframes"],
            )
        elif entry["status"] == "candidate_for_review":
            entry["committee_status"] = "not_reviewed_candidate_limit"

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "symbols_requested": [symbol for symbol, _ in selected],
        "symbols_scanned": len(scan_results),
        "candidate_count": len(committee_candidates),
        "committee_candidate_limit": max_candidates,
        "results": scan_results,
        "research_only": True,
        "orders_created": 0,
        "automatic_execution": False,
        "manual_approval_required": True,
        "notes": [
            "Screening scores are heuristic ranks, not probabilities.",
            "Only the highest-ranked candidates are sent to the AI committee.",
            "A committee setup requires four valid AI analysts, baseline agreement, and an "
            "agreeing review chair.",
            "No broker, risk engine, order API, or trading loop is invoked.",
        ],
    }
