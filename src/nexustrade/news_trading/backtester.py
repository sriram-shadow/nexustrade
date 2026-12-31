"""Zero-leakage chronological news event backtester with walk-forward & baselines."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, Literal

from nexustrade.backtest.metrics import compute_metrics
from nexustrade.core.models import OHLCV
from nexustrade.news_trading.analyzer import classify_market_session
from nexustrade.news_trading.models import (
    MarketType,
    NewsBacktestConfig,
    NewsBacktestSummary,
    NewsBacktestTrade,
    NewsEventRecord,
    WalkForwardFold,
)

DecisionFn = Callable[
    [NewsEventRecord, list[OHLCV], list[NewsEventRecord]],
    tuple[Literal["long", "short", "abstain"], float],
]


def earnings_surprise_baseline(
    event: NewsEventRecord,
    prior_bars: list[OHLCV],
    prior_events: list[NewsEventRecord],
) -> tuple[Literal["long", "short", "abstain"], float]:
    """Non-AI baseline: long EPS beat >= +2%, short EPS miss <= -2%, abstain else."""
    del prior_bars, prior_events
    if event.numeric_surprise_pct is None:
        return "abstain", 0.0
    if event.numeric_surprise_pct >= 2.0:
        return "long", min(0.85, 0.55 + abs(event.numeric_surprise_pct) / 40.0)
    if event.numeric_surprise_pct <= -2.0:
        return "short", min(0.85, 0.55 + abs(event.numeric_surprise_pct) / 40.0)
    return "abstain", 0.30


def momentum_baseline(
    event: NewsEventRecord,
    prior_bars: list[OHLCV],
    prior_events: list[NewsEventRecord],
) -> tuple[Literal["long", "short", "abstain"], float]:
    """Non-AI baseline: follow last completed bar return prior to decision time."""
    del event, prior_events
    if len(prior_bars) < 2 or prior_bars[-2].close <= 0:
        return "abstain", 0.0
    r1 = (prior_bars[-1].close - prior_bars[-2].close) / prior_bars[-2].close
    if r1 >= 0.005:
        return "long", 0.58
    if r1 <= -0.005:
        return "short", 0.58
    return "abstain", 0.30


def always_abstain_baseline(
    event: NewsEventRecord,
    prior_bars: list[OHLCV],
    prior_events: list[NewsEventRecord],
) -> tuple[Literal["long", "short", "abstain"], float]:
    del event, prior_bars, prior_events
    return "abstain", 0.0


def _first_tradable_bar_index(
    bars: list[OHLCV],
    decision_at: datetime,
    market: MarketType = MarketType.US_EQUITY,
) -> int | None:
    """Strictly causal entry using exchange-aware DST/IST session alignment.

    Maps ``decision_at`` to its exchange-local session date via
    ``classify_market_session`` (Asia/Kolkata 15:30 IST, America/New_York
    16:00 ET DST-aware) so after-close and intraday releases always enter on
    the strictly next tradable session open.
    """
    _phase, local_date, _after_close = classify_market_session(decision_at, market)
    for i, b in enumerate(bars):
        if b.timestamp.date() > local_date:
            return i
    return None


def _cost_rates(cfg: NewsBacktestConfig, market: str) -> tuple[float, float, float, float, float]:
    cp = cfg.cost_profiles.get(market, cfg.cost_profiles["us_equity"])
    m = cfg.cost_multiplier
    return (
        cp.commission_pct * m,
        (cp.spread_pct * m) / 2.0,
        cp.slippage_pct * m,
        cp.statutory_tax_per_side_pct * m,
        cp.fx_conv_per_side_pct * m,
    )


class NewsEventBacktester:
    """Chronological event-replay engine enforcing strict anti-leakage and execution delays."""

    def __init__(self, bars_by_symbol: dict[str, list[OHLCV]]) -> None:
        self._bars = bars_by_symbol

    def run(
        self,
        events: list[NewsEventRecord],
        decision_fn: DecisionFn,
        config: NewsBacktestConfig,
        *,
        strategy_name: str = "custom",
        period_start: datetime | None = None,
        period_end: datetime | None = None,
        evaluation_now: datetime | None = None,
    ) -> NewsBacktestSummary:
        """Replay events strictly chronologically with latency, slippage, fees, and risk limits."""
        ordered = sorted(
            [e for e in events if not e.is_duplicate_alias],
            key=lambda e: e.published_at,
        )
        if period_start is not None:
            ordered = [e for e in ordered if e.published_at >= period_start]
        if period_end is not None:
            ordered = [e for e in ordered if e.published_at < period_end]

        cash = config.initial_capital
        locked_coll = 0.0
        open_positions: list[dict[str, Any]] = []
        trades: list[NewsBacktestTrade] = []
        equity_curve: list[dict[str, Any]] = []
        abstained = 0
        stale_rejected = 0
        risk_rejected = 0
        missing_skipped = 0
        total_costs = 0.0
        seen_prior_events: list[NewsEventRecord] = []

        # Collect all dates inside the window for clean daily mark-to-market equity curve.
        date_set: set[Any] = set()
        bar_maps: dict[str, dict[Any, tuple[int, OHLCV]]] = {}
        for sym, blist in self._bars.items():
            bmap: dict[Any, tuple[int, OHLCV]] = {}
            for i, b in enumerate(blist):
                bmap[b.timestamp.date()] = (i, b)
                if period_start and b.timestamp < period_start:
                    continue
                if period_end and b.timestamp >= period_end:
                    continue
                date_set.add(b.timestamp.date())
            bar_maps[sym] = bmap

        # Pre-plan entries by entry date ONLY using information strictly <= decision_at!
        scheduled_entries: dict[Any, list[dict[str, Any]]] = {}
        for ev in ordered:
            raw_sym = ev.primary_symbol
            if not raw_sym or raw_sym not in self._bars:
                missing_skipped += 1
                seen_prior_events.append(ev)
                continue
            sym = raw_sym
            bars = self._bars[sym]
            decision_at = ev.published_at + timedelta(
                seconds=config.ai_latency_seconds + config.entry_delay_seconds
            )
            # Delayed/stale-news rejection when evaluated against a reference wall clock.
            if evaluation_now is not None:
                age_hours = (evaluation_now - ev.published_at).total_seconds() / 3600.0
                if age_hours > config.max_event_age_hours:
                    stale_rejected += 1
                    seen_prior_events.append(ev)
                    continue

            if config.skip_date_only_timestamps and ev.timestamp_precision == "date_only":
                stale_rejected += 1
                seen_prior_events.append(ev)
                continue

            # Expose ONLY bars strictly before the exchange-local event date (zero leakage!).
            _phase, local_ev_date, _after_close = classify_market_session(
                ev.published_at, ev.primary_market
            )
            prior_bars = [b for b in bars if b.timestamp.date() < local_ev_date]
            if len(prior_bars) < 20:
                missing_skipped += 1
                seen_prior_events.append(ev)
                continue

            entry_idx = _first_tradable_bar_index(bars, decision_at, ev.primary_market)
            if entry_idx is None:
                missing_skipped += 1
                seen_prior_events.append(ev)
                continue

            # Volatility risk filter using strictly pre-event 20 bars.
            rngs = [(b.high - b.low) / b.close * 100.0 for b in prior_bars[-20:] if b.close > 0]
            avg_rng_pct = sum(rngs) / len(rngs) if rngs else 0.0
            if avg_rng_pct > config.max_pre_vol_pct:
                risk_rejected += 1
                seen_prior_events.append(ev)
                continue

            # Pass only strictly prior events to decision_fn!
            direction, conf = decision_fn(ev, prior_bars, list(seen_prior_events))
            seen_prior_events.append(ev)
            if direction == "abstain" or conf < config.min_confidence:
                abstained += 1
                continue
            if direction == "short" and not config.allow_short:
                abstained += 1
                continue

            entry_date = bars[entry_idx].timestamp.date()
            scheduled_entries.setdefault(entry_date, []).append(
                {
                    "event": ev,
                    "symbol": sym,
                    "side": direction,
                    "conf": conf,
                    "entry_idx": entry_idx,
                    "decision_at": decision_at,
                }
            )

        last_px: dict[str, float] = {}
        eval_dates = sorted(date_set)
        if not eval_dates and scheduled_entries:
            eval_dates = sorted(scheduled_entries.keys())

        def _mtm_equity() -> float:
            l_mv = sum(
                p["qty"] * last_px.get(p["symbol"], p["entry_px"])
                for p in open_positions
                if p["side"] == "long"
            )
            s_unr = sum(
                (p["entry_px"] - last_px.get(p["symbol"], p["entry_px"])) * p["qty"]
                for p in open_positions
                if p["side"] == "short"
            )
            return cash + locked_coll + l_mv + s_unr

        def _close_pos(p: dict[str, Any], raw_px: float, d: Any, reason: str) -> None:
            nonlocal cash, locked_coll, total_costs
            comm, hs, slip, stt, fx = _cost_rates(config, p["market"])
            side, qty = p["side"], p["qty"]
            exec_px = raw_px * (1.0 - hs - slip) if side == "long" else raw_px * (1.0 + hs + slip)
            ex_comm = qty * exec_px * comm
            ex_stt = qty * exec_px * stt
            ex_fx = qty * exec_px * fx
            ex_slip = abs(exec_px - raw_px) * qty
            ex_cash_fee = ex_comm + ex_stt + ex_fx
            if side == "long":
                cash += qty * exec_px - ex_cash_fee
                g_after_slip = (exec_px - p["entry_px"]) * qty
                raw_gross = (raw_px - p["raw_entry_px"]) * qty
            else:
                locked_coll -= p["collateral"]
                if abs(locked_coll) < 1e-9:
                    locked_coll = 0.0
                g_after_slip = (p["entry_px"] - exec_px) * qty
                cash += p["collateral"] + g_after_slip - ex_cash_fee
                raw_gross = (p["raw_entry_px"] - raw_px) * qty
            net_pnl = g_after_slip - p["en_cash_fee"] - ex_cash_fee
            t_cost = p["en_total_cost"] + ex_comm + ex_stt + ex_fx + ex_slip
            total_costs += ex_comm + ex_stt + ex_fx + ex_slip
            trades.append(
                NewsBacktestTrade(
                    trade_id=f"ntrd_{uuid.uuid4().hex[:10]}",
                    event_id=p["event_id"],
                    category=p["category"],
                    symbol=p["symbol"],
                    market=p["market"],
                    side=side,
                    qty=qty,
                    published_at=p["published_at"],
                    decision_at=p["decision_at"],
                    entry_date=str(p["entry_date"]),
                    exit_date=str(d),
                    raw_entry_price=round(p["raw_entry_px"], 4),
                    entry_fill_price=round(p["entry_px"], 4),
                    raw_exit_price=round(raw_px, 4),
                    exit_fill_price=round(exec_px, 4),
                    gross_pnl=round(raw_gross, 4),
                    total_cost=round(t_cost, 4),
                    net_pnl=round(net_pnl, 4),
                    exit_reason=reason,
                    confidence=round(p["conf"], 3),
                    surprise_pct=p["surprise_pct"],
                )
            )
            open_positions.remove(p)

        for d in eval_dates:
            for sym, bmap in bar_maps.items():
                tup = bmap.get(d)
                if tup is not None:
                    last_px[sym] = tup[1].open

            # Time-based exits at bar open
            for p in list(open_positions):
                tup = bar_maps.get(p["symbol"], {}).get(d)
                if tup is not None and (tup[0] - p["entry_idx"]) >= config.holding_bars:
                    _close_pos(p, tup[1].open, d, "time_horizon_exit")

            # Scheduled causal entries at bar open
            for item in scheduled_entries.get(d, []):
                entry_ev: NewsEventRecord = item["event"]
                sym = item["symbol"]
                side = item["side"]
                tup = bar_maps.get(sym, {}).get(d)
                if tup is None:
                    missing_skipped += 1
                    continue
                if len(open_positions) >= config.max_concurrent_positions:
                    risk_rejected += 1
                    continue
                if any(p["symbol"] == sym for p in open_positions):
                    risk_rejected += 1
                    continue
                bar = tup[1]
                raw_px = bar.open
                if raw_px <= 0:
                    missing_skipped += 1
                    continue
                comm, hs, slip, stt, fx = _cost_rates(config, entry_ev.primary_market.value)
                exec_px = (
                    raw_px * (1.0 + hs + slip) if side == "long" else raw_px * (1.0 - hs - slip)
                )
                eq_now = _mtm_equity()
                sl_dist = raw_px * config.stop_loss_pct
                risk_qty = (eq_now * config.risk_pct_per_trade) / max(sl_dist, 1e-6)
                cap_notional = min(
                    eq_now * config.max_position_pct,
                    max(cash, 0.0) * 0.95 / (1.0 + comm + stt + fx),
                )
                gross_now = sum(
                    p["qty"] * last_px.get(p["symbol"], p["entry_px"]) for p in open_positions
                )
                avail_gross = max(eq_now * (config.max_gross_exposure_pct / 100.0) - gross_now, 0.0)
                cap_notional = min(cap_notional, avail_gross)
                qty = float(int(min(risk_qty, cap_notional / exec_px)))
                if qty <= 0:
                    risk_rejected += 1
                    continue
                notional = qty * exec_px
                ec = notional * comm
                estt = notional * stt
                efx = notional * fx
                eslip = abs(exec_px - raw_px) * qty
                en_cash_fee = ec + estt + efx
                if notional + en_cash_fee > cash + 1e-9:
                    risk_rejected += 1
                    continue
                cash -= notional + en_cash_fee
                coll = notional if side == "short" else 0.0
                locked_coll += coll
                total_costs += ec + estt + efx + eslip
                sl_px = (
                    raw_px * (1.0 - config.stop_loss_pct)
                    if side == "long"
                    else raw_px * (1.0 + config.stop_loss_pct)
                )
                tp_px = (
                    raw_px * (1.0 + config.take_profit_pct)
                    if side == "long"
                    else raw_px * (1.0 - config.take_profit_pct)
                )
                open_positions.append(
                    {
                        "event_id": entry_ev.event_id,
                        "category": entry_ev.category.value,
                        "symbol": sym,
                        "market": entry_ev.primary_market.value,
                        "side": side,
                        "qty": qty,
                        "collateral": coll,
                        "raw_entry_px": raw_px,
                        "entry_px": exec_px,
                        "en_cash_fee": en_cash_fee,
                        "en_total_cost": ec + estt + efx + eslip,
                        "entry_idx": tup[0],
                        "entry_date": d,
                        "sl": sl_px,
                        "tp": tp_px,
                        "published_at": entry_ev.published_at,
                        "decision_at": item["decision_at"],
                        "conf": item["conf"],
                        "surprise_pct": entry_ev.numeric_surprise_pct,
                    }
                )

            # Intraday conservative SL-first / TP checks with gap-through fills
            for p in list(open_positions):
                tup = bar_maps.get(p["symbol"], {}).get(d)
                if tup is None:
                    continue
                bar = tup[1]
                if p["side"] == "long":
                    if bar.low <= p["sl"]:
                        _close_pos(p, min(bar.open, p["sl"]), d, "stop_loss")
                    elif bar.high >= p["tp"]:
                        _close_pos(p, max(bar.open, p["tp"]), d, "take_profit")
                else:
                    if bar.high >= p["sl"]:
                        _close_pos(p, max(bar.open, p["sl"]), d, "stop_loss")
                    elif bar.low <= p["tp"]:
                        _close_pos(p, min(bar.open, p["tp"]), d, "take_profit")

            for sym, bmap in bar_maps.items():
                tup = bmap.get(d)
                if tup is not None:
                    last_px[sym] = tup[1].close
            equity_curve.append({"date": str(d), "equity": round(_mtm_equity(), 2)})

        # Close remaining positions at final available mark on period end.
        if eval_dates:
            end_d = eval_dates[-1]
            for p in list(open_positions):
                _close_pos(p, last_px.get(p["symbol"], p["entry_px"]), end_d, "period_end_close")
            equity_curve[-1]["equity"] = round(cash, 2)

        final_eq = cash
        net_pnl = final_eq - config.initial_capital
        net_ret_pct = (net_pnl / config.initial_capital) * 100.0
        eq_vals = [config.initial_capital] + [pt["equity"] for pt in equity_curve]

        # Canonical metrics (None when undefined — never inf/nan).
        sharpe: float | None = None
        sortino: float | None = None
        calmar: float | None = None
        max_dd_pct = 0.0
        if len(eq_vals) >= 3:
            cm = compute_metrics(
                eq_vals,
                [{"pnl": t.net_pnl} for t in trades],
                initial_capital=config.initial_capital,
                timeframe="1d",
                risk_free_rate=0.04,
            )
            max_dd_pct = round(cm.max_drawdown * 100.0, 2)
            sharpe = round(cm.sharpe_ratio, 3) if cm.sharpe_ratio is not None else None
            sortino = round(cm.sortino_ratio, 3) if cm.sortino_ratio is not None else None
            calmar = round(cm.calmar_ratio, 3) if cm.calmar_ratio is not None else None
        else:
            pk = config.initial_capital
            for v in eq_vals:
                pk = max(pk, v)
                if pk > 0:
                    max_dd_pct = max(max_dd_pct, (pk - v) / pk * 100.0)
            max_dd_pct = round(max_dd_pct, 2)

        wins = sum(1 for t in trades if t.net_pnl > 0)
        gw = sum(t.net_pnl for t in trades if t.net_pnl > 0)
        gl = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
        wr = round(wins / len(trades) * 100.0, 2) if trades else None
        pf = round(gw / gl, 3) if (gl > 0) else None
        exp = round(sum(t.net_pnl for t in trades) / len(trades), 2) if trades else None

        return NewsBacktestSummary(
            label=config.label,
            strategy_name=strategy_name,
            period_start=str(period_start.date()) if period_start else None,
            period_end=str(period_end.date()) if period_end else None,
            initial_capital=config.initial_capital,
            final_equity=round(final_eq, 2),
            net_pnl=round(net_pnl, 2),
            net_return_pct=round(net_ret_pct, 2),
            events_seen=len(ordered),
            trades=len(trades),
            abstained=abstained,
            stale_rejected=stale_rejected,
            risk_rejected=risk_rejected,
            missing_data_skipped=missing_skipped,
            win_rate_pct=wr,
            profit_factor=pf,
            expectancy=exp,
            max_drawdown_pct=max_dd_pct,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            total_costs=round(total_costs, 2),
            cost_multiplier=config.cost_multiplier,
            trades_detail=trades,
            equity_curve=equity_curve,
        )

    def run_walk_forward(
        self,
        events: list[NewsEventRecord],
        decision_fn: DecisionFn,
        config: NewsBacktestConfig,
        splits: list[tuple[datetime, datetime, datetime, datetime]],
    ) -> list[WalkForwardFold]:
        """Run expanding/rolling chronological OOS folds: (tr_s, tr_e, te_s, te_e)."""
        folds: list[WalkForwardFold] = []
        for idx, (tr_s, tr_e, te_s, te_e) in enumerate(splits, start=1):
            res = self.run(
                events,
                decision_fn,
                config.model_copy(update={"label": f"{config.label}_wf{idx}"}),
                period_start=te_s,
                period_end=te_e,
            )
            folds.append(
                WalkForwardFold(
                    fold=idx,
                    train_start=str(tr_s.date()),
                    train_end=str(tr_e.date()),
                    test_start=str(te_s.date()),
                    test_end=str(te_e.date()),
                    test_events=res.events_seen,
                    test_trades=res.trades,
                    test_net_pnl=res.net_pnl,
                    test_return_pct=res.net_return_pct,
                    test_win_rate_pct=res.win_rate_pct,
                    test_profit_factor=res.profit_factor,
                    test_max_dd_pct=res.max_drawdown_pct,
                )
            )
        return folds
