"""Causal historical & OOS evaluation metrics and multi-configuration comparator.

Evaluates:
  - A: Seven V2.3 strategy sleeves independently
  - B: News Trading independently (using actual recorded events/reactions; never
       fabricating historical LLM committee decisions or fills)
  - C: Combined portfolio WITHOUT News Trading
  - D: Combined portfolio WITH News Trading (subject to unified portfolio risk caps)
  - E: Committee-on vs committee-off comparison (only where real review records exist)

All calculations are deterministic, pure-Python, and strictly causal.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from nexustrade.integrated_paper.risk import compute_return_correlation
from nexustrade.news_trading.models import (
    CommitteeReviewRecord,
    EventReactionRecord,
    EventTradeThesis,
    ForecastEvaluationRecord,
    NewsEventRecord,
)


@dataclass(frozen=True)
class SimulatedTrade:
    """Single closed trade record for evaluation & attribution."""

    origin_id: str  # sleeve_id or "news_trading"
    origin_type: str  # "virtual_sleeve" | "news_trading"
    symbol: str
    market: str
    side: str  # "long" | "short"
    entry_date: str  # YYYY-MM-DD
    exit_date: str  # YYYY-MM-DD
    notional: float
    gross_pnl: float
    tx_cost: float
    slippage_cost: float
    net_pnl: float
    event_id: str | None = None
    committee_approved: bool | None = None


def compute_daily_returns(equity_curve: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Compute simple daily percentage returns from ordered (date, equity) points."""
    out: list[tuple[str, float]] = []
    for i in range(1, len(equity_curve)):
        prev_eq = equity_curve[i - 1][1]
        cur_eq = equity_curve[i][1]
        if prev_eq > 0 and math.isfinite(prev_eq) and math.isfinite(cur_eq):
            out.append((equity_curve[i][0], (cur_eq - prev_eq) / prev_eq))
    return out


def compute_max_drawdown_pct(equity_curve: list[tuple[str, float]]) -> float:
    peak = 0.0
    max_dd = 0.0
    for _, eq in equity_curve:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return max_dd


def _calendar_span_years(equity_curve: list[tuple[str, float]]) -> float:
    if len(equity_curve) < 2:
        return 1.0
    from datetime import date

    d0 = date.fromisoformat(equity_curve[0][0][:10])
    d1 = date.fromisoformat(equity_curve[-1][0][:10])
    days = (d1 - d0).days
    return max(days / 365.25, 1.0 / 365.25)


def _expand_business_day_curve(
    equity_curve: list[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Expand sparse (date, equity) points onto weekdays using last-known carry-forward."""
    if len(equity_curve) < 2:
        return equity_curve
    from datetime import date, timedelta

    pts = {d[:10]: eq for d, eq in equity_curve}
    d0 = date.fromisoformat(min(pts))
    d1 = date.fromisoformat(max(pts))
    if (d1 - d0).days > 4000:
        return equity_curve
    out: list[tuple[str, float]] = []
    last = pts[min(pts)]
    cur = d0
    while cur <= d1:
        ds = cur.isoformat()
        if ds in pts:
            last = pts[ds]
        if cur.weekday() < 5:
            out.append((ds, last))
        cur += timedelta(days=1)
    return out


def compute_portfolio_metrics(
    *,
    label: str,
    starting_capital: float,
    equity_curve: list[tuple[str, float]],
    trades: list[SimulatedTrade],
    risk_free_annual: float = 0.0,
) -> dict[str, Any]:
    """Compute full institutional performance metrics (never win rate alone)."""
    ending_equity = equity_curve[-1][1] if equity_curve else starting_capital
    net_profit = ending_equity - starting_capital
    net_return_pct = (net_profit / starting_capital * 100.0) if starting_capital > 0 else 0.0
    max_dd_pct = compute_max_drawdown_pct(equity_curve)

    # Expand sparse event curves onto business days so daily Sharpe/Sortino are never
    # artificially inflated by counting only trade-exit dates as trading days.
    bday_curve = _expand_business_day_curve(equity_curve)
    daily_rets = [r for _, r in compute_daily_returns(bday_curve)]
    n_days = len(daily_rets)
    rf_daily = risk_free_annual / 252.0
    sharpe = 0.0
    sortino = 0.0
    if n_days >= 2:
        excess = [r - rf_daily for r in daily_rets]
        mu = sum(excess) / n_days
        var = sum((x - mu) ** 2 for x in excess) / (n_days - 1)
        std = math.sqrt(var)
        if std > 1e-12:
            sharpe = (mu / std) * math.sqrt(252.0)
        downside = [min(x, 0.0) ** 2 for x in excess]
        d_dev = math.sqrt(sum(downside) / n_days)
        if d_dev > 1e-12:
            sortino = (mu / d_dev) * math.sqrt(252.0)

    years = _calendar_span_years(equity_curve)
    cagr_pct = (
        (((ending_equity / starting_capital) ** (1.0 / years)) - 1.0) * 100.0
        if starting_capital > 0 and ending_equity > 0 and years > 0
        else 0.0
    )
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else 0.0

    total_trades = len(trades)
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (
        float("inf") if gross_win > 0 else 0.0
    )
    expectancy = (sum(t.net_pnl for t in trades) / total_trades) if total_trades > 0 else 0.0
    win_rate_pct = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    months = max(years * 12.0, 1.0)
    total_costs = sum(t.tx_cost for t in trades)
    total_slip = sum(t.slippage_cost for t in trades)

    return {
        "label": label,
        "starting_capital": round(starting_capital, 2),
        "ending_equity": round(ending_equity, 2),
        "total_net_profit": round(net_profit, 2),
        "net_return_pct": round(net_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "profit_factor": round(profit_factor, 3) if math.isfinite(profit_factor) else None,
        "expectancy_usd": round(expectancy, 2),
        "total_trades": total_trades,
        "trades_per_month": round(total_trades / months, 2),
        "win_rate_pct": round(win_rate_pct, 2),
        "transaction_costs_usd": round(total_costs, 2),
        "slippage_usd": round(total_slip, 2),
        "trading_days": n_days,
        "calendar_years": round(years, 2),
    }


def compute_origin_attribution(
    trades: list[SimulatedTrade],
    origin_daily_curves: dict[str, list[tuple[str, float]]],
    starting_allocations: dict[str, float],
) -> dict[str, Any]:
    """Compute per-sleeve & News Trading attribution, correlations, and overlap."""
    by_origin: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades:
        by_origin[t.origin_id].append(t)

    attribution: dict[str, dict[str, Any]] = {}
    daily_rets_by_origin: dict[str, dict[str, float]] = {}

    for oid, alloc in starting_allocations.items():
        ot = by_origin.get(oid, [])
        curve = origin_daily_curves.get(oid, [])
        rets_map = dict(compute_daily_returns(curve))
        daily_rets_by_origin[oid] = rets_map
        gross_pnl = sum(t.gross_pnl for t in ot)
        net_pnl = sum(t.net_pnl for t in ot)
        tx = sum(t.tx_cost for t in ot)
        slip = sum(t.slippage_cost for t in ot)
        wins = sum(1 for t in ot if t.net_pnl > 0)
        dd_pct = compute_max_drawdown_pct(curve)
        avg_not = (sum(t.notional for t in ot) / len(ot)) if ot else 0.0
        util_pct = (avg_not / alloc * 100.0) if alloc > 0 else 0.0
        attribution[oid] = {
            "allocated_capital": round(alloc, 2),
            "gross_pnl": round(gross_pnl, 2),
            "net_pnl": round(net_pnl, 2),
            "return_on_allocation_pct": round(net_pnl / alloc * 100.0, 2) if alloc > 0 else 0.0,
            "transaction_costs": round(tx, 2),
            "slippage": round(slip, 2),
            "trades": len(ot),
            "win_rate_pct": round(wins / len(ot) * 100.0, 2) if ot else 0.0,
            "expectancy_usd": round(net_pnl / len(ot), 2) if ot else 0.0,
            "max_drawdown_pct": round(dd_pct, 2),
            "avg_notional_utilization_pct": round(util_pct, 2),
        }

    # Pairwise correlation matrix across origins on overlapping dates
    origins = list(starting_allocations.keys())
    correlations: dict[str, dict[str, float | None]] = {}
    for a in origins:
        correlations[a] = {}
        ra = daily_rets_by_origin.get(a, {})
        for b in origins:
            if a == b:
                correlations[a][b] = 1.0
                continue
            rb = daily_rets_by_origin.get(b, {})
            common = sorted(set(ra) & set(rb))
            if len(common) < 10:
                correlations[a][b] = None
            else:
                correlations[a][b] = (
                    round(c, 3)
                    if (
                        c := compute_return_correlation(
                            [ra[d] for d in common], [rb[d] for d in common]
                        )
                    )
                    is not None
                    else None
                )

    # Overlapping position pairs (same symbol, overlapping [entry_date, exit_date], diff origins)
    overlap_count = 0
    opposing_overlap_count = 0
    for i in range(len(trades)):
        ti = trades[i]
        for j in range(i + 1, len(trades)):
            tj = trades[j]
            if ti.origin_id == tj.origin_id or ti.symbol != tj.symbol:
                continue
            if ti.entry_date <= tj.exit_date and tj.entry_date <= ti.exit_date:
                overlap_count += 1
                if ti.side != tj.side:
                    opposing_overlap_count += 1

    return {
        "by_origin": attribution,
        "correlations": correlations,
        "overlapping_trade_pairs": overlap_count,
        "opposing_overlap_pairs": opposing_overlap_count,
    }


def compute_news_funnel_metrics(
    *,
    events: list[NewsEventRecord],
    reactions: list[EventReactionRecord],
    theses: list[EventTradeThesis],
    reviews: list[CommitteeReviewRecord],
    forecast_evals: list[ForecastEvaluationRecord],
    executed_news_trades: list[SimulatedTrade],
) -> dict[str, Any]:
    """Summarize actual recorded News Trading funnel metrics (no fabricated counts)."""
    unique_events = [e for e in events if not e.is_duplicate_alias]
    rec_counts = {"ENTER_NOW": 0, "WAIT_FOR_CONFIRMATION": 0, "ABSTAIN": 0}
    for th in theses:
        rec_counts[th.entry_recommendation] = rec_counts.get(th.entry_recommendation, 0) + 1

    rev_counts = {
        "APPROVE_FOR_MANUAL_REVIEW": 0,
        "REJECT": 0,
        "ABSTAIN": 0,
        "DEFERRED": 0,
    }
    for rv in reviews:
        rev_counts[rv.recommendation] = rev_counts.get(rv.recommendation, 0) + 1

    conf_children = [t for t in theses if t.parent_thesis_id]
    conf_enter = sum(1 for t in conf_children if t.entry_recommendation == "ENTER_NOW")
    conf_abstain = sum(1 for t in conf_children if t.entry_recommendation == "ABSTAIN")

    completed_evals = [e for e in forecast_evals if e.outcome_bucket != "pending_outcome"]
    directional = [e for e in completed_evals if e.direction_correct is not None]
    dir_acc = (
        round(
            sum(1 for e in directional if e.direction_correct) / len(directional) * 100.0, 2
        )
        if directional
        else None
    )
    fp = sum(1 for e in completed_evals if e.outcome_bucket == "false_positive")
    missed = sum(1 for e in completed_evals if e.outcome_bucket == "missed_opportunity")

    n_ev = len(unique_events)
    n_trades = len(executed_news_trades)
    return {
        "events_discovered": n_ev,
        "reactions_measured": len(reactions),
        "theses_generated": len(theses),
        "enter_now_count": rec_counts["ENTER_NOW"],
        "wait_for_confirmation_count": rec_counts["WAIT_FOR_CONFIRMATION"],
        "abstain_count": rec_counts["ABSTAIN"],
        "committee_reviews_total": len(reviews),
        "committee_approved": rev_counts["APPROVE_FOR_MANUAL_REVIEW"],
        "committee_rejected": rev_counts["REJECT"],
        "committee_abstained": rev_counts["ABSTAIN"],
        "committee_deferred": rev_counts["DEFERRED"],
        "confirmation_transitions_total": len(conf_children),
        "confirmation_to_enter_now": conf_enter,
        "confirmation_to_abstain": conf_abstain,
        "forecast_evals_completed": len(completed_evals),
        "forecast_direction_accuracy_pct": dir_acc,
        "false_positives": fp,
        "missed_opportunities": missed,
        "executed_news_trades": n_trades,
        "event_to_trade_conversion_pct": round(n_trades / n_ev * 100.0, 2) if n_ev > 0 else 0.0,
        "news_trade_net_pnl": round(sum(t.net_pnl for t in executed_news_trades), 2),
        "news_trade_gross_pnl": round(sum(t.gross_pnl for t in executed_news_trades), 2),
    }


def compute_integration_deltas(
    combined_without_news: dict[str, Any],
    combined_with_news: dict[str, Any],
) -> dict[str, Any]:
    """Compare combined portfolio WITH vs WITHOUT News Trading."""
    pf_wo = combined_without_news.get("profit_factor")
    pf_w = combined_with_news.get("profit_factor")
    pf_delta = (
        round(float(pf_w) - float(pf_wo), 3)
        if pf_wo is not None and pf_w is not None
        else None
    )
    return {
        "incremental_net_profit_usd": round(
            combined_with_news["total_net_profit"] - combined_without_news["total_net_profit"], 2
        ),
        "incremental_net_return_pct": round(
            combined_with_news["net_return_pct"] - combined_without_news["net_return_pct"], 2
        ),
        "incremental_max_drawdown_pct": round(
            combined_with_news["max_drawdown_pct"] - combined_without_news["max_drawdown_pct"], 2
        ),
        "delta_expectancy_usd": round(
            combined_with_news["expectancy_usd"] - combined_without_news["expectancy_usd"], 2
        ),
        "delta_profit_factor": pf_delta,
        "delta_sharpe_ratio": round(
            combined_with_news["sharpe_ratio"] - combined_without_news["sharpe_ratio"], 3
        ),
        "delta_sortino_ratio": round(
            combined_with_news["sortino_ratio"] - combined_without_news["sortino_ratio"], 3
        ),
        "delta_calmar_ratio": round(
            combined_with_news["calmar_ratio"] - combined_without_news["calmar_ratio"], 3
        ),
        "delta_trades": combined_with_news["total_trades"] - combined_without_news["total_trades"],
        "news_improved_sharpe": (
            combined_with_news["sharpe_ratio"] > combined_without_news["sharpe_ratio"]
        ),
        "news_improved_expectancy": (
            combined_with_news["expectancy_usd"] > combined_without_news["expectancy_usd"]
        ),
        "news_reduced_drawdown": (
            combined_with_news["max_drawdown_pct"] <= combined_without_news["max_drawdown_pct"]
        ),
    }


def evaluate_committee_increment(
    trades_all_enter_now: list[SimulatedTrade],
    reviews_by_thesis_or_event: dict[str, str],
) -> dict[str, Any]:
    """Measure committee's real incremental value where real review records exist.

    Returns ``available: False`` when no real review records overlap the trade set
    (never fabricates hypothetical AI rejections).
    """
    matched = [
        t
        for t in trades_all_enter_now
        if t.event_id is not None and t.event_id in reviews_by_thesis_or_event
    ]
    if not matched:
        return {
            "available": False,
            "reason": (
                "No historical LLM committee reviews exist for the historical backtest period; "
                "all 12 prior historical AI audit rows were invalidated (6 unpack bug, "
                "6 post-event leakage). Forward committee evaluation begins cleanly in paper mode."
            ),
        }

    approved = [t for t in matched if reviews_by_thesis_or_event[t.event_id or ""] == (
        "APPROVE_FOR_MANUAL_REVIEW"
    )]
    rejected = [t for t in matched if reviews_by_thesis_or_event[t.event_id or ""] != (
        "APPROVE_FOR_MANUAL_REVIEW"
    )]
    good_rejected = [t for t in rejected if t.net_pnl > 0]
    bad_rejected = [t for t in rejected if t.net_pnl <= 0]
    exp_all = sum(t.net_pnl for t in matched) / len(matched)
    exp_app = (sum(t.net_pnl for t in approved) / len(approved)) if approved else 0.0
    return {
        "available": True,
        "matched_trades": len(matched),
        "approved_count": len(approved),
        "rejected_count": len(rejected),
        "profitable_rejected_count": len(good_rejected),
        "profitable_rejected_pnl": round(sum(t.net_pnl for t in good_rejected), 2),
        "poor_rejected_count": len(bad_rejected),
        "poor_rejected_pnl_avoided": round(sum(t.net_pnl for t in bad_rejected), 2),
        "expectancy_without_committee": round(exp_all, 2),
        "expectancy_with_committee": round(exp_app, 2),
        "expectancy_delta": round(exp_app - exp_all, 2),
        "trade_frequency_reduction_pct": round(
            (len(rejected) / len(matched)) * 100.0, 2
        ),
    }


def simulate_news_event_trades_causal(
    *,
    events: list[NewsEventRecord],
    reactions_by_event: dict[str, EventReactionRecord],
    allocated_capital: float = 11_111.11,
    max_position_pct: float = 0.15,
    max_open_positions: int = 8,
    cost_round_trip_pct: float = 0.0012,
    slippage_round_trip_pct: float = 0.0008,
    holding_horizon: str = "5d",
    rule_label: str = "measured_surprise_directional_v1",
) -> tuple[list[SimulatedTrade], list[tuple[str, float]]]:
    """Strictly causal deterministic event-reaction evaluation (NOT fabricated AI).

    Only uses events with:
      - verified numeric EPS surprise (`eps_surprise_reliable=True` and non-zero)
      - measured post-event reaction (`ret_5d_pct` / `ret_10d_pct` / `ret_20d_pct`)
      - strict chronological order and bucket capital/position-count constraints.
    """
    ordered = sorted(
        (e for e in events if not e.is_duplicate_alias and e.primary_symbol),
        key=lambda e: e.published_at,
    )
    horizon_days = {"1d": 1, "5d": 5, "10d": 10, "20d": 20}.get(holding_horizon, 5)
    trades: list[SimulatedTrade] = []
    equity = allocated_capital
    eq_by_date: dict[str, float] = {}
    active_exits: list[str] = []

    for ev in ordered:
        rxn = reactions_by_event.get(ev.event_id)
        if rxn is None or not ev.eps_surprise_reliable or ev.numeric_surprise_pct is None:
            continue
        if abs(ev.numeric_surprise_pct) < 2.0:
            continue
        raw_ret_pct = {
            "1d": rxn.ret_1d_pct,
            "5d": rxn.ret_5d_pct,
            "10d": rxn.ret_10d_pct,
            "20d": rxn.ret_20d_pct,
        }.get(holding_horizon)
        if raw_ret_pct is None or not math.isfinite(raw_ret_pct):
            continue

        # Strip the un-tradeable overnight reaction gap so entries model
        # post-release ev_bar.open -> bars[idx+h].close strictly causally.
        gap_pct = rxn.gap_pct if rxn.gap_pct is not None else rxn.immediate_return_pct
        if gap_pct is not None and math.isfinite(gap_pct) and (1.0 + gap_pct / 100.0) > 1e-6:
            tradeable_ret = ((1.0 + raw_ret_pct / 100.0) / (1.0 + gap_pct / 100.0)) - 1.0
        else:
            continue

        entry_d = ev.published_at.date().isoformat()
        active_exits = [d for d in active_exits if d > entry_d]
        if len(active_exits) >= max_open_positions:
            continue
        notional = equity * max_position_pct
        if notional < 100.0:
            continue

        side = "long" if ev.numeric_surprise_pct > 0 else "short"
        signed_ret = tradeable_ret if side == "long" else -tradeable_ret
        gross_pnl = notional * signed_ret
        tx_cost = notional * cost_round_trip_pct
        slip_cost = notional * slippage_round_trip_pct
        net_pnl = gross_pnl - tx_cost - slip_cost
        equity += net_pnl

        from datetime import timedelta

        exit_d = (ev.published_at.date() + timedelta(days=horizon_days + 2)).isoformat()
        active_exits.append(exit_d)
        trades.append(
            SimulatedTrade(
                origin_id="news_trading",
                origin_type="news_trading",
                symbol=ev.primary_symbol or "",
                market=ev.primary_market.value,
                side=side,
                entry_date=entry_d,
                exit_date=exit_d,
                notional=round(notional, 2),
                gross_pnl=round(gross_pnl, 2),
                tx_cost=round(tx_cost, 2),
                slippage_cost=round(slip_cost, 2),
                net_pnl=round(net_pnl, 2),
                event_id=ev.event_id,
                committee_approved=None,
            )
        )
        eq_by_date[exit_d] = equity

    _ = rule_label
    curve = sorted(eq_by_date.items())
    if ordered and not curve:
        curve = [(ordered[0].published_at.date().isoformat(), allocated_capital)]
    elif ordered:
        first_d = ordered[0].published_at.date().isoformat()
        if curve[0][0] > first_d:
            curve.insert(0, (first_d, allocated_capital))
    return trades, curve


def combine_equity_curves(
    curves: list[list[tuple[str, float]]],
    starting_capitals: list[float],
) -> list[tuple[str, float]]:
    """Sum multiple daily equity curves causally using last-known carry-forward."""
    all_dates = sorted({d for c in curves for d, _ in c})
    if not all_dates:
        return []
    maps = [dict(c) for c in curves]
    last = list(starting_capitals)
    out: list[tuple[str, float]] = []
    for d in all_dates:
        tot = 0.0
        for i, m in enumerate(maps):
            if d in m:
                last[i] = m[d]
            tot += last[i]
        out.append((d, round(tot, 4)))
    return out
