"""Standalone retrospective causal AI historical backtest engine for News Trading.

Strictly isolated from NexusTrade V2.3 seven strategy sleeves:
  - Uses the real News Trading architecture (EventReactionAnalyzer, causal
    analogue retrieval, MarketContextBuilder, AINewsIntelligenceEngine,
    evaluate_confirmation_transition, NewsCommitteeReviewer / 4-agent AICommittee,
    and default_news_cost_profiles).
  - Enforces strict point-in-time data cutoffs (including masking incomplete
    analogue horizons so ret_5d/ret_10d/ret_20d never leak!).
  - Enforces realistic market-session-aware entry timing AFTER publication +
    analysis + committee latency (never fills post-open events at same-day open!).
  - Enforces immediate SL / TP / invalidation / max-hold exits with conservative
    same-candle SL-before-TP ambiguity resolution.
  - Cooldown applies ONLY to new entries after an exit — NEVER delays any exit!
  - Full standalone portfolio accounting with daily mark-to-market, cash,
    collateral, exposure/sector/position caps, duplicate protection, and costs.

Note on scientific labeling: when exact historical LLM model checkpoints are
unavailable, runs are explicitly marked ``retrospective_causal_ai_replay=True``.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.analyzer import classify_market_session
from nexustrade.news_trading.entities import SECTOR_FOR_SYMBOL
from nexustrade.news_trading.models import (
    CommitteeReviewRecord,
    EventReactionRecord,
    EventTradeThesis,
    MarketType,
    NewsEventRecord,
    default_news_cost_profiles,
)

PROMPT_VERSION = "nt_causal_replay_v2"
CONFIG_VERSION = "nt_bt_cfg_v2"

_IST = ZoneInfo("Asia/Kolkata")
_NY = ZoneInfo("America/New_York")


def market_for_symbol(symbol: str) -> MarketType:
    """Infer MarketType deterministically from ticker suffix/convention."""
    sym = symbol.upper().strip()
    if sym.endswith((".NS", ".BO")) or sym in ("^NSEI", "^BSESN"):
        return MarketType.INDIA_EQUITY
    if sym.endswith("=X"):
        return MarketType.FOREX
    if sym.endswith("=F"):
        return MarketType.PRECIOUS_METALS
    return MarketType.US_EQUITY


def exchange_tz_for(market: MarketType) -> ZoneInfo:
    """Return canonical exchange timezone for a market."""
    if market == MarketType.INDIA_EQUITY:
        return _IST
    if market == MarketType.US_EQUITY:
        return _NY
    return ZoneInfo("UTC")


def exchange_local_date_of_bar(bar: OHLCV, market: MarketType | None = None) -> date:
    """Return the true exchange-local trading date of a daily OHLCV bar.

    Critical correctness guarantee:
      - If ``bar.timestamp`` is timezone-aware (e.g., an NSE daily bar stored as
        ``2026-12-30T18:30:00+00:00`` representing ``2026-12-31 00:00:00+05:30``),
        converting into ``Asia/Kolkata`` recovers the TRUE trading date
        ``2026-12-31`` instead of the shifted UTC date ``2026-12-30``.
      - If ``bar.timestamp`` is naive (as returned by ``yf.download``), its
        calendar date already represents the exchange-local trading date.
    """
    dt = bar.timestamp
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.date()
    mkt = market or market_for_symbol(bar.symbol)
    return dt.astimezone(exchange_tz_for(mkt)).date()


def exchange_session_open_utc(local_d: date, market: MarketType) -> datetime:
    """Return the exact exchange session OPEN timestamp in UTC for ``local_d``."""
    tz = exchange_tz_for(market)
    if market == MarketType.INDIA_EQUITY:
        return datetime(local_d.year, local_d.month, local_d.day, 9, 15, tzinfo=tz).astimezone(UTC)
    if market == MarketType.US_EQUITY:
        return datetime(local_d.year, local_d.month, local_d.day, 9, 30, tzinfo=tz).astimezone(UTC)
    return datetime(local_d.year, local_d.month, local_d.day, 0, 0, tzinfo=UTC)


def exchange_session_close_utc(local_d: date, market: MarketType) -> datetime:
    """Return the exact exchange session CLOSE timestamp in UTC for ``local_d``."""
    tz = exchange_tz_for(market)
    if market == MarketType.INDIA_EQUITY:
        return datetime(local_d.year, local_d.month, local_d.day, 15, 30, tzinfo=tz).astimezone(UTC)
    if market == MarketType.US_EQUITY:
        return datetime(local_d.year, local_d.month, local_d.day, 16, 0, tzinfo=tz).astimezone(UTC)
    return datetime(local_d.year, local_d.month, local_d.day, 21, 0, tzinfo=UTC)


def config_fingerprint(config: BacktestConfig, *, model_id: str = "") -> str:
    """Stable short hash of backtest configuration and model identifier."""
    payload = json.dumps({"cfg": config.__dict__, "model_id": model_id}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

DecisionMode = Literal["ai_committee_on", "ai_committee_off", "deterministic_eps_baseline"]
ExitReason = Literal[
    "take_profit",
    "stop_loss",
    "stop_loss_ambiguous_same_bar",
    "gap_through_stop",
    "gap_through_take_profit",
    "thesis_invalidation",
    "max_hold_exit",
    "end_of_data_mark_close",
]


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def mask_future_analogue_horizons(
    reactions_by_event: dict[str, EventReactionRecord],
    *,
    target_local_date: date,
) -> dict[str, EventReactionRecord]:
    """Return a strictly causal reactions mapping relative to ``target_local_date``.

    Prevents leaking in-flight future outcomes from recent historical analogues:
      - Drops any reaction whose event_bar_date >= target_local_date.
      - Masks ret_3d_pct unless >= 5 calendar days elapsed since event_bar_date.
      - Masks ret_5d_pct / abnormal_ret_5d_pct unless >= 8 calendar days elapsed.
      - Masks ret_10d_pct / abnormal_ret_10d_pct unless >= 15 calendar days elapsed.
      - Masks ret_20d_pct / abnormal_ret_20d_pct unless >= 30 calendar days elapsed.
    """
    out: dict[str, EventReactionRecord] = {}
    for eid, rxn in reactions_by_event.items():
        try:
            rdate = date.fromisoformat(rxn.event_bar_date)
        except ValueError:
            continue
        elapsed = (target_local_date - rdate).days
        if elapsed <= 0:
            continue
        updates: dict[str, Any] = {}
        if elapsed < 5:
            updates["ret_3d_pct"] = None
        if elapsed < 8:
            updates["ret_5d_pct"] = None
            updates["abnormal_ret_5d_pct"] = None
            updates["cross_market_moves_5d"] = {}
        if elapsed < 15:
            updates["ret_10d_pct"] = None
            updates["abnormal_ret_10d_pct"] = None
        if elapsed < 30:
            updates["ret_20d_pct"] = None
            updates["abnormal_ret_20d_pct"] = None
        if updates:
            out[eid] = rxn.model_copy(update=updates)
        else:
            out[eid] = rxn
    return out


@dataclass(frozen=True)
class BacktestConfig:
    """Configurable standalone News Trading backtest & risk parameters."""

    initial_capital: float = 100_000.0
    risk_pct_per_trade: float = 0.01
    max_position_pct: float = 0.15
    max_gross_exposure_pct: float = 100.0
    max_sector_gross_pct: float = 40.0
    max_concurrent_positions: int = 8
    max_hold_bars: int = 10
    default_stop_loss_pct: float = 0.05
    default_take_profit_pct: float = 0.10
    min_confidence: float = 0.50
    cooldown_trading_days: int = 3
    analysis_latency_seconds: float = 120.0
    committee_latency_seconds: float = 180.0
    max_wait_sessions: int = 3
    cost_multiplier: float = 1.0
    short_borrow_pa_pct: float = 0.0075
    allow_short: bool = True
    min_eps_surprise_pct: float = 2.0
    paper_only: bool = True
    manual_approval_required: bool = True
    live_execution_enabled: bool = False


@dataclass
class ReplayDecisionRecord:
    """Auditable point-in-time decision record for a single historical event."""

    event_id: str
    symbol: str
    category: str
    market: str
    published_at: str
    data_cutoff_at: str
    decision_ready_at: str
    mode: DecisionMode
    entry_recommendation: str  # ENTER_NOW | WAIT_FOR_CONFIRMATION | ABSTAIN | UNTESTABLE
    direction: str  # long | short | abstain
    confidence: float
    stop_loss: float | None
    take_profit: float | None
    thesis_id: str | None = None
    committee_review_id: str | None = None
    committee_recommendation: str | None = None
    committee_verdict: str | None = None
    committee_agents_valid: int = 0
    committee_agents_failed: int = 0
    provider_used: str = ""
    model_used: str = ""
    analysis_latency_ms: float = 0.0
    committee_latency_ms: float = 0.0
    prompt_version: str = PROMPT_VERSION
    config_version: str = CONFIG_VERSION
    missing_fields: list[str] = field(default_factory=list)
    abstain_reason: str | None = None
    wait_outcome: str | None = None  # confirmed_enter_now | invalidated | expired | None
    retrospective_causal_ai_replay: bool = True
    analogue_count_with_outcomes: int = 0
    priced_in_prob: float | None = None
    # Enhanced v2 auditability fields
    exchange_local_event_date: str = ""
    latest_visible_bar_date: str | None = None
    config_hash: str = ""
    ai_response_status: str = ""
    committee_agent_statuses: dict[str, dict[str, Any]] = field(default_factory=dict)
    earliest_eligible_entry_at: str | None = None
    actual_entry_at: str | None = None
    actual_exit_at: str | None = None


@dataclass
class OpenPosition:
    position_id: str
    event_id: str
    thesis_id: str | None
    symbol: str
    sector: str
    market: str
    category: str
    side: Literal["long", "short"]
    qty: float
    entry_price_raw: float
    entry_price_fill: float
    entry_date: date
    entry_timestamp: str
    entry_cash_fee: float
    entry_slippage: float
    collateral_locked: float
    stop_loss: float
    take_profit: float
    confidence: float
    max_hold_bars: int
    bars_held: int = 0
    last_close: float = 0.0
    accrued_borrow: float = 0.0
    invalidation_date: date | None = None


@dataclass
class ClosedBacktestTrade:
    trade_id: str
    event_id: str
    thesis_id: str | None
    mode: DecisionMode
    symbol: str
    sector: str
    market: str
    category: str
    side: Literal["long", "short"]
    qty: float
    entry_date: str
    entry_timestamp: str
    exit_date: str
    exit_timestamp: str
    entry_price_raw: float
    entry_price_fill: float
    exit_price_raw: float
    exit_price_fill: float
    stop_loss: float
    take_profit: float
    bars_held: int
    confidence: float
    notional: float
    gross_pnl: float
    commission_and_taxes: float
    spread_and_slippage: float
    borrow_cost: float
    total_cost: float
    net_pnl: float
    return_pct: float
    exit_reason: ExitReason
    cooldown_active_at_exit: bool
    entry_delay_bars: int = 0


@dataclass
class AuditEventLog:
    timestamp: str
    event_type: str
    event_id: str | None
    symbol: str | None
    detail: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _cost_rates_for(market: str, mult: float) -> tuple[float, float, float, float, float]:
    """Return (comm, half_spread, slip, stt, fx) scaled by cost_multiplier."""
    profiles = default_news_cost_profiles()
    p = profiles.get(market, profiles["us_equity"])
    return (
        p.commission_pct * mult,
        (p.spread_pct * mult) / 2.0,
        p.slippage_pct * mult,
        p.statutory_tax_per_side_pct * mult,
        p.fx_conv_per_side_pct * mult,
    )


def _apply_fill_costs(
    market: str,
    order_side: Literal["buy", "sell"],
    qty: float,
    ref_price: float,
    mult: float,
) -> tuple[float, float, float]:
    """Return (fill_price, cash_fees, spread_plus_slippage)."""
    comm_r, hs_r, slip_r, stt_r, fx_r = _cost_rates_for(market, mult)
    if order_side == "buy":
        fill_px = ref_price * (1.0 + hs_r + slip_r)
    else:
        fill_px = ref_price * (1.0 - hs_r - slip_r)
    notional = qty * fill_px
    cash_fees = notional * (comm_r + stt_r + fx_r)
    spread_slip = abs(fill_px - ref_price) * qty
    return fill_px, cash_fees, spread_slip


def find_causal_entry_bar(
    bars: list[OHLCV],
    decision_ready_at: datetime,
    market: MarketType,
) -> tuple[int | None, int]:
    """Find the earliest tradable bar open strictly AFTER ``decision_ready_at``.

    Uses **exchange-local** trading dates (never shifted UTC dates for NSE/US!)
    and checks the actual session open timestamp in UTC:
      - If ``decision_ready_at`` is strictly before bar D's exchange open in UTC
        (e.g., pre-market on D, or weekend/holiday before next open), bar D's
        open is eligible.
      - If ``decision_ready_at`` is at/after bar D's exchange open (regular or
        after-market), bar D's open ALREADY passed — MUST advance to the next
        trading bar whose exchange-local open UTC is strictly > ``decision_ready_at``.
    Returns ``(bar_index, delay_calendar_days_from_decision_date)``.
    """
    ready_utc = _ensure_utc(decision_ready_at)
    phase, local_d, _after_close = classify_market_session(ready_utc, market)
    can_use_same_day_open = phase == "pre_market"
    for idx, bar in enumerate(bars):
        bd = exchange_local_date_of_bar(bar, market)
        open_utc = exchange_session_open_utc(bd, market)
        if open_utc < ready_utc:
            continue
        if can_use_same_day_open and bd >= local_d:
            return idx, max((bd - local_d).days, 0)
        if not can_use_same_day_open and bd > local_d:
            return idx, max((bd - local_d).days, 1)
    return None, 0


def check_bar_exit(
    pos: OpenPosition,
    bar: OHLCV,
) -> tuple[ExitReason | None, float]:
    """Evaluate immediate exit conditions on a single bar.

    Conservative same-candle ambiguity rule:
      If BOTH stop-loss and take-profit lie inside ``[bar.low, bar.high]``,
      assume STOP-LOSS triggered first (``stop_loss_ambiguous_same_bar``).
    """
    # 1) Gap open checks (realistic gap-through fill at bar.open)
    if pos.side == "long":
        if bar.open <= pos.stop_loss:
            return "gap_through_stop", bar.open
        if bar.open >= pos.take_profit:
            return "gap_through_take_profit", bar.open
        hit_sl = bar.low <= pos.stop_loss
        hit_tp = bar.high >= pos.take_profit
    else:
        if bar.open >= pos.stop_loss:
            return "gap_through_stop", bar.open
        if bar.open <= pos.take_profit:
            return "gap_through_take_profit", bar.open
        hit_sl = bar.high >= pos.stop_loss
        hit_tp = bar.low <= pos.take_profit

    # 2) Same-candle SL/TP ambiguity -> conservative SL first!
    if hit_sl and hit_tp:
        return "stop_loss_ambiguous_same_bar", pos.stop_loss
    if hit_sl:
        return "stop_loss", pos.stop_loss
    if hit_tp:
        return "take_profit", pos.take_profit

    # 3) Explicit thesis invalidation date (exchange-local bar date)
    bar_local_d = exchange_local_date_of_bar(bar)
    if pos.invalidation_date is not None and bar_local_d >= pos.invalidation_date:
        return "thesis_invalidation", bar.close

    # 4) Max holding bars exit
    if pos.bars_held >= pos.max_hold_bars:
        return "max_hold_exit", bar.close

    return None, bar.close


class ReplayDecisionCache:
    """Append-only JSONL cache keyed by (event_id, cutoff_date, prompt_version, mode)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, dict[str, Any]] = {}
        if self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    k = str(obj.get("cache_key", ""))
                    if k:
                        self._entries[k] = obj
                except json.JSONDecodeError:
                    continue

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, key: str, payload: dict[str, Any]) -> None:
        row = {"cache_key": key, **payload}
        self._entries[key] = row
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


class NewsPortfolioSimulator:
    """Standalone cash-, collateral-, risk-, and cooldown-aware portfolio simulator."""

    def __init__(
        self,
        config: BacktestConfig,
        bars_by_symbol: dict[str, list[OHLCV]],
    ) -> None:
        if not config.paper_only or not config.manual_approval_required or (
            config.live_execution_enabled
        ):
            raise ValueError("Safety violation: simulator is strictly paper-only.")
        self._cfg = config
        self._bars = bars_by_symbol
        self._bar_by_sym_date: dict[str, dict[date, OHLCV]] = {
            sym: {exchange_local_date_of_bar(b, market_for_symbol(sym)): b for b in blist}
            for sym, blist in bars_by_symbol.items()
        }
        self.cash: float = config.initial_capital
        self.locked_collateral: float = 0.0
        self.realized_pnl: float = 0.0
        self.positions: dict[str, OpenPosition] = {}
        self.closed_trades: list[ClosedBacktestTrade] = []
        self.equity_curve: list[tuple[str, float]] = []
        self.audit_log: list[AuditEventLog] = []
        self.seen_event_ids: set[str] = set()
        self.cooldown_until_idx: dict[str, int] = {}
        self.cooldown_blocked_events: list[dict[str, Any]] = []
        self.capital_blocked_events: list[str] = []
        self.risk_blocked_events: list[dict[str, Any]] = []
        self.duplicate_events_skipped: int = 0
        self._trading_dates: list[date] = sorted(
            {
                exchange_local_date_of_bar(b, market_for_symbol(sym))
                for sym, blist in bars_by_symbol.items()
                for b in blist
            }
        )
        self._date_to_idx: dict[date, int] = {d: i for i, d in enumerate(self._trading_dates)}

    def _audit(
        self,
        ts: str,
        event_type: str,
        detail: str,
        *,
        event_id: str | None = None,
        symbol: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.audit_log.append(
            AuditEventLog(
                timestamp=ts,
                event_type=event_type,
                event_id=event_id,
                symbol=symbol,
                detail=detail,
                metadata=metadata or {},
            )
        )

    def current_equity(self) -> float:
        long_mv = sum(p.qty * p.last_close for p in self.positions.values() if p.side == "long")
        short_unr = sum(
            (p.entry_price_fill - p.last_close) * p.qty
            for p in self.positions.values()
            if p.side == "short"
        )
        return self.cash + self.locked_collateral + long_mv + short_unr

    def gross_exposure(self) -> float:
        return sum(p.qty * p.last_close for p in self.positions.values())

    def sector_exposure(self, sector: str) -> float:
        return sum(p.qty * p.last_close for p in self.positions.values() if p.sector == sector)

    def is_symbol_in_cooldown(self, symbol: str, cur_date: date) -> bool:
        """True ONLY when a new ENTRY should be blocked — never used for exits!"""
        until_idx = self.cooldown_until_idx.get(symbol)
        if until_idx is None:
            return False
        cur_idx = self._date_to_idx.get(cur_date)
        if cur_idx is None:
            # Find nearest trading date index
            cur_idx = sum(1 for d in self._trading_dates if d <= cur_date) - 1
        return cur_idx < until_idx

    def _close_position(
        self,
        pos: OpenPosition,
        *,
        mode: DecisionMode,
        raw_exit_px: float,
        exit_date: date,
        exit_ts: str,
        reason: ExitReason,
    ) -> ClosedBacktestTrade:
        order_side: Literal["buy", "sell"] = "sell" if pos.side == "long" else "buy"
        fill_px, ex_cash_fee, ex_slip = _apply_fill_costs(
            pos.market, order_side, pos.qty, raw_exit_px, self._cfg.cost_multiplier
        )
        if pos.side == "long":
            self.cash += pos.qty * fill_px - ex_cash_fee
            gross_pnl = (raw_exit_px - pos.entry_price_raw) * pos.qty
            net_before_fees = (fill_px - pos.entry_price_fill) * pos.qty
        else:
            self.locked_collateral -= pos.collateral_locked
            if abs(self.locked_collateral) < 1e-9:
                self.locked_collateral = 0.0
            net_before_fees = (pos.entry_price_fill - fill_px) * pos.qty
            gross_pnl = (pos.entry_price_raw - raw_exit_px) * pos.qty
            self.cash += pos.collateral_locked + net_before_fees - ex_cash_fee

        comm_tax = pos.entry_cash_fee + ex_cash_fee
        spread_slip = pos.entry_slippage + ex_slip
        net_pnl = net_before_fees - pos.entry_cash_fee - ex_cash_fee - pos.accrued_borrow
        total_cost = comm_tax + spread_slip + pos.accrued_borrow
        self.realized_pnl += net_pnl
        notional = pos.qty * pos.entry_price_fill
        ret_pct = (net_pnl / notional * 100.0) if notional > 0 else 0.0

        # Check whether cooldown was active at the moment of exit (for audit proof!)
        cd_at_exit = self.is_symbol_in_cooldown(pos.symbol, exit_date)

        # Activate post-exit re-entry cooldown (applies ONLY to future NEW entries!).
        if self._cfg.cooldown_trading_days > 0:
            ex_idx = self._date_to_idx.get(exit_date)
            if ex_idx is None:
                ex_idx = sum(1 for d in self._trading_dates if d <= exit_date) - 1
            self.cooldown_until_idx[pos.symbol] = ex_idx + self._cfg.cooldown_trading_days

        trade = ClosedBacktestTrade(
            trade_id=_new_id("ntrd"),
            event_id=pos.event_id,
            thesis_id=pos.thesis_id,
            mode=mode,
            symbol=pos.symbol,
            sector=pos.sector,
            market=pos.market,
            category=pos.category,
            side=pos.side,
            qty=pos.qty,
            entry_date=pos.entry_date.isoformat(),
            entry_timestamp=pos.entry_timestamp,
            exit_date=exit_date.isoformat(),
            exit_timestamp=exit_ts,
            entry_price_raw=round(pos.entry_price_raw, 4),
            entry_price_fill=round(pos.entry_price_fill, 4),
            exit_price_raw=round(raw_exit_px, 4),
            exit_price_fill=round(fill_px, 4),
            stop_loss=round(pos.stop_loss, 4),
            take_profit=round(pos.take_profit, 4),
            bars_held=pos.bars_held,
            confidence=pos.confidence,
            notional=round(notional, 2),
            gross_pnl=round(gross_pnl, 2),
            commission_and_taxes=round(comm_tax, 2),
            spread_and_slippage=round(spread_slip, 2),
            borrow_cost=round(pos.accrued_borrow, 2),
            total_cost=round(total_cost, 2),
            net_pnl=round(net_pnl, 2),
            return_pct=round(ret_pct, 3),
            exit_reason=reason,
            cooldown_active_at_exit=cd_at_exit,
        )
        del self.positions[pos.position_id]
        self.closed_trades.append(trade)
        self._audit(
            exit_ts,
            "position_exited",
            f"Exited {pos.symbol} ({pos.side}) qty={pos.qty:g} @ {fill_px:.4f} "
            f"reason={reason} net_pnl=${net_pnl:+.2f} (cooldown_at_exit={cd_at_exit})",
            event_id=pos.event_id,
            symbol=pos.symbol,
            metadata={"reason": reason, "cooldown_active_at_exit": cd_at_exit},
        )
        return trade

    def _process_bar_exits(self, cur_date: date, mode: DecisionMode) -> None:
        """Process ALL open positions' exits FIRST — NEVER checks cooldown!"""
        for pid in list(self.positions.keys()):
            pos = self.positions.get(pid)
            if pos is None:
                continue
            bar = self._bar_by_sym_date.get(pos.symbol, {}).get(cur_date)
            if bar is None:
                continue
            pos.bars_held += 1
            pos.last_close = bar.close
            # Short borrow daily accrual
            if pos.side == "short":
                b_fee = pos.qty * bar.close * (
                    self._cfg.short_borrow_pa_pct * self._cfg.cost_multiplier / 252.0
                )
                pos.accrued_borrow += b_fee
                self.cash -= b_fee

            reason, exit_px = check_bar_exit(pos, bar)
            if reason is not None:
                self._close_position(
                    pos,
                    mode=mode,
                    raw_exit_px=exit_px,
                    exit_date=cur_date,
                    exit_ts=_ensure_utc(bar.timestamp).isoformat(),
                    reason=reason,
                )

    def _try_open_position(
        self,
        *,
        entry_date: date,
        bar: OHLCV,
        decision: ReplayDecisionRecord,
        event_id: str,
    ) -> tuple[bool, str | None]:
        """Attempt to open a position enforcing cooldown, cash, duplicate & risk caps."""
        if event_id in self.seen_event_ids:
            self.duplicate_events_skipped += 1
            self._audit(
                _ensure_utc(bar.timestamp).isoformat(),
                "duplicate_event_skipped",
                f"Skipped duplicate event {event_id} on {decision.symbol}.",
                event_id=event_id,
                symbol=decision.symbol,
            )
            return False, "duplicate_event"

        sym = decision.symbol.upper().strip()
        if decision.direction not in ("long", "short"):
            return False, "non_directional"
        if decision.direction == "short" and not self._cfg.allow_short:
            return False, "short_disabled"

        # Cooldown blocks NEW entries only!
        if self.is_symbol_in_cooldown(sym, entry_date):
            self.cooldown_blocked_events.append(
                {
                    "event_id": event_id,
                    "symbol": sym,
                    "entry_date": entry_date.isoformat(),
                    "direction": decision.direction,
                }
            )
            self._audit(
                _ensure_utc(bar.timestamp).isoformat(),
                "entry_blocked_cooldown",
                f"Entry blocked by cooldown for {sym} (event={event_id}).",
                event_id=event_id,
                symbol=sym,
            )
            return False, "cooldown_active"

        # One open position per symbol inside standalone News bucket
        if any(p.symbol == sym for p in self.positions.values()):
            self.risk_blocked_events.append(
                {"event_id": event_id, "symbol": sym, "reason": "symbol_already_open"}
            )
            return False, "symbol_already_open"

        if len(self.positions) >= self._cfg.max_concurrent_positions:
            self.risk_blocked_events.append(
                {"event_id": event_id, "symbol": sym, "reason": "max_concurrent_positions"}
            )
            return False, "max_concurrent_positions"

        raw_px = bar.open
        if not math.isfinite(raw_px) or raw_px <= 0:
            return False, "invalid_entry_price"

        # Stop-loss & take-profit levels
        sl = decision.stop_loss
        tp = decision.take_profit
        if decision.direction == "long":
            if sl is None or not math.isfinite(sl) or sl <= 0 or sl >= raw_px:
                sl = raw_px * (1.0 - self._cfg.default_stop_loss_pct)
            if tp is None or not math.isfinite(tp) or tp <= raw_px:
                tp = raw_px * (1.0 + self._cfg.default_take_profit_pct)
            order_side: Literal["buy", "sell"] = "buy"
        else:
            if sl is None or not math.isfinite(sl) or sl <= raw_px:
                sl = raw_px * (1.0 + self._cfg.default_stop_loss_pct)
            if tp is None or not math.isfinite(tp) or tp <= 0 or tp >= raw_px:
                tp = raw_px * (1.0 - self._cfg.default_take_profit_pct)
            order_side = "sell"

        eq = self.current_equity()
        risk_unit = max(abs(raw_px - sl), raw_px * 0.005)
        desired_notional = ((eq * self._cfg.risk_pct_per_trade) / risk_unit) * raw_px
        cap_notional = eq * self._cfg.max_position_pct
        sector = SECTOR_FOR_SYMBOL.get(sym, "other")
        sec_headroom = max(eq * (self._cfg.max_sector_gross_pct / 100.0) - (
            self.sector_exposure(sector)
        ), 0.0)
        gross_headroom = max(eq * (self._cfg.max_gross_exposure_pct / 100.0) - (
            self.gross_exposure()
        ), 0.0)
        max_allowed = min(desired_notional, cap_notional, sec_headroom, gross_headroom)
        if max_allowed < 100.0:
            self.risk_blocked_events.append(
                {"event_id": event_id, "symbol": sym, "reason": "exposure_or_sector_cap"}
            )
            return False, "exposure_or_sector_cap"

        qty = float(int(max_allowed / raw_px))
        if qty < 1.0:
            # Allow fractional sizing on metals/forex/high-priced tickers below cash cap
            qty = round(max_allowed / raw_px, 4)
        if qty <= 0:
            return False, "zero_qty"

        fill_px, cash_fee, slip_cost = _apply_fill_costs(
            decision.market, order_side, qty, raw_px, self._cfg.cost_multiplier
        )
        notional = qty * fill_px
        if notional + cash_fee > self.cash - 1e-6:
            self.capital_blocked_events.append(event_id)
            self._audit(
                _ensure_utc(bar.timestamp).isoformat(),
                "entry_blocked_capital",
                f"Insufficient cash for {sym}: need ${notional + cash_fee:,.2f}, "
                f"have ${self.cash:,.2f}",
                event_id=event_id,
                symbol=sym,
            )
            return False, "insufficient_cash"

        self.cash -= notional + cash_fee
        coll = notional if decision.direction == "short" else 0.0
        self.locked_collateral += coll
        self.seen_event_ids.add(event_id)

        pos = OpenPosition(
            position_id=_new_id("npos"),
            event_id=event_id,
            thesis_id=decision.thesis_id,
            symbol=sym,
            sector=sector,
            market=decision.market,
            category=decision.category,
            side=decision.direction,  # type: ignore[arg-type]
            qty=qty,
            entry_price_raw=raw_px,
            entry_price_fill=fill_px,
            entry_date=entry_date,
            entry_timestamp=_ensure_utc(bar.timestamp).isoformat(),
            entry_cash_fee=cash_fee,
            entry_slippage=slip_cost,
            collateral_locked=coll,
            stop_loss=sl,
            take_profit=tp,
            confidence=decision.confidence,
            max_hold_bars=self._cfg.max_hold_bars,
            last_close=bar.close,
        )
        self.positions[pos.position_id] = pos
        self._audit(
            _ensure_utc(bar.timestamp).isoformat(),
            "position_opened",
            f"Opened {sym} ({decision.direction}) qty={qty:g} @ {fill_px:.4f} "
            f"SL={sl:.4f} TP={tp:.4f} (event={event_id})",
            event_id=event_id,
            symbol=sym,
        )
        return True, None

    def run(
        self,
        decisions: list[ReplayDecisionRecord],
        *,
        mode: DecisionMode,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Execute chronological daily simulation for a given decision mode."""
        # Map eligible decisions to their causal entry bar date
        entries_by_date: dict[date, list[tuple[OHLCV, ReplayDecisionRecord]]] = defaultdict(list)
        untestable = 0
        committee_rejected = 0
        committee_approved = 0
        low_conf_rejected = 0
        seen_schedule: set[str] = set()

        for dec in decisions:
            if dec.entry_recommendation != "ENTER_NOW":
                if dec.entry_recommendation == "UNTESTABLE":
                    untestable += 1
                continue
            if dec.event_id in seen_schedule:
                self.duplicate_events_skipped += 1
                continue
            seen_schedule.add(dec.event_id)

            if mode == "ai_committee_on":
                if dec.committee_recommendation != "APPROVE_FOR_MANUAL_REVIEW":
                    committee_rejected += 1
                    continue
                committee_approved += 1
            elif mode == "ai_committee_off":
                if dec.confidence < self._cfg.min_confidence:
                    low_conf_rejected += 1
                    continue

            bars = self._bars.get(dec.symbol, [])
            if not bars:
                untestable += 1
                continue
            ready_dt = datetime.fromisoformat(dec.decision_ready_at)
            # In committee-off mode, subtract committee latency cleanly
            if mode == "ai_committee_off":
                ready_dt = ready_dt - timedelta(seconds=self._cfg.committee_latency_seconds)
            mkt = MarketType(dec.market) if dec.market in MarketType._value2member_map_ else (
                MarketType.US_EQUITY
            )
            bar_idx, _delay = find_causal_entry_bar(bars, ready_dt, mkt)
            if bar_idx is None:
                untestable += 1
                continue
            entry_bar = bars[bar_idx]
            ed = exchange_local_date_of_bar(entry_bar, mkt)
            dec.earliest_eligible_entry_at = exchange_session_open_utc(ed, mkt).isoformat()
            if start_date and ed < start_date:
                continue
            if end_date and ed > end_date:
                continue
            entries_by_date[ed].append((entry_bar, dec))

        sim_dates = [
            d
            for d in self._trading_dates
            if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)
        ]

        for cur_date in sim_dates:
            # 1) Exits FIRST (cooldown NEVER blocks or delays exits!)
            self._process_bar_exits(cur_date, mode)
            # 2) New causal entries scheduled for today's open
            for bar, dec in entries_by_date.get(cur_date, []):
                opened, _ = self._try_open_position(
                    entry_date=cur_date, bar=bar, decision=dec, event_id=dec.event_id
                )
                if opened:
                    # Also check same-bar SL/TP immediately on entry day!
                    # (Never skip entry-day stop-loss/take-profit.)
                    for p in list(self.positions.values()):
                        if p.event_id == dec.event_id:
                            p.bars_held = 1
                            p.last_close = bar.close
                            r_ex, ex_px = check_bar_exit(p, bar)
                            if r_ex is not None:
                                self._close_position(
                                    p,
                                    mode=mode,
                                    raw_exit_px=ex_px,
                                    exit_date=cur_date,
                                    exit_ts=_ensure_utc(bar.timestamp).isoformat(),
                                    reason=r_ex,
                                )
            # 3) Mark-to-market snapshot
            self.equity_curve.append((cur_date.isoformat(), round(self.current_equity(), 4)))

        # Close remaining open positions at final available mark close (for fair comparison)
        if sim_dates and self.positions:
            last_d = sim_dates[-1]
            for pid in list(self.positions.keys()):
                pos = self.positions[pid]
                self._close_position(
                    pos,
                    mode=mode,
                    raw_exit_px=pos.last_close,
                    exit_date=last_d,
                    exit_ts=f"{last_d.isoformat()}T21:00:00+00:00",
                    reason="end_of_data_mark_close",
                )
            self.equity_curve[-1] = (last_d.isoformat(), round(self.current_equity(), 4))

        # Backfill actual simulated entry/exit timestamps on decision records for full auditability
        trades_by_ev: dict[str, ClosedBacktestTrade] = {t.event_id: t for t in self.closed_trades}
        for dec in decisions:
            tr = trades_by_ev.get(dec.event_id)
            if tr is not None:
                dec.actual_entry_at = tr.entry_timestamp
                dec.actual_exit_at = tr.exit_timestamp

        report = summarize_backtest_run(
            mode=mode,
            config=self._cfg,
            decisions=decisions,
            trades=self.closed_trades,
            equity_curve=self.equity_curve,
            untestable=untestable,
            committee_approved=committee_approved,
            committee_rejected=committee_rejected,
            low_conf_rejected=low_conf_rejected,
            cooldown_blocked=self.cooldown_blocked_events,
            capital_blocked=self.capital_blocked_events,
            risk_blocked=self.risk_blocked_events,
            duplicate_events_skipped=self.duplicate_events_skipped,
        )
        return report

    def reconcile(self) -> dict[str, Any]:
        """Verify cash + locked collateral + open cost basis == initial_capital + realized."""
        open_basis = sum(
            p.qty * p.entry_price_fill + p.entry_cash_fee + p.accrued_borrow
            for p in self.positions.values()
            if p.side == "long"
        ) + sum(
            p.entry_cash_fee + p.accrued_borrow
            for p in self.positions.values()
            if p.side == "short"
        )
        expected_cash = self._cfg.initial_capital + self.realized_pnl - open_basis - (
            self.locked_collateral
        )
        diff = abs(self.cash - expected_cash)
        return {
            "ok": diff < 0.05,
            "cash": round(self.cash, 4),
            "expected_cash": round(expected_cash, 4),
            "diff": round(diff, 6),
            "locked_collateral": round(self.locked_collateral, 4),
            "open_positions": len(self.positions),
            "closed_trades": len(self.closed_trades),
        }


def summarize_backtest_run(
    *,
    mode: DecisionMode,
    config: BacktestConfig,
    decisions: list[ReplayDecisionRecord],
    trades: list[ClosedBacktestTrade],
    equity_curve: list[tuple[str, float]],
    untestable: int = 0,
    committee_approved: int = 0,
    committee_rejected: int = 0,
    low_conf_rejected: int = 0,
    cooldown_blocked: list[dict[str, Any]] | None = None,
    capital_blocked: list[str] | None = None,
    risk_blocked: list[dict[str, Any]] | None = None,
    duplicate_events_skipped: int = 0,
) -> dict[str, Any]:
    """Compute complete standalone News Trading performance & attribution report."""
    start_cap = config.initial_capital
    end_cap = equity_curve[-1][1] if equity_curve else start_cap
    net_pnl = end_cap - start_cap
    net_ret_pct = (net_pnl / start_cap * 100.0) if start_cap > 0 else 0.0

    # Max drawdown
    peak = 0.0
    max_dd = 0.0
    for _, eq in equity_curve:
        peak = max(peak, eq)
        if peak > 0:
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)

    # Daily returns & annualized risk-adjusted metrics
    daily_rets = [
        (equity_curve[i][1] - equity_curve[i - 1][1]) / equity_curve[i - 1][1]
        for i in range(1, len(equity_curve))
        if equity_curve[i - 1][1] > 0
    ]
    n_days = len(daily_rets)
    sharpe = sortino = 0.0
    if n_days >= 2:
        mu = sum(daily_rets) / n_days
        std = math.sqrt(sum((r - mu) ** 2 for r in daily_rets) / (n_days - 1))
        if std > 1e-12:
            sharpe = (mu / std) * math.sqrt(252.0)
        ddev = math.sqrt(sum(min(r, 0.0) ** 2 for r in daily_rets) / n_days)
        if ddev > 1e-12:
            sortino = (mu / ddev) * math.sqrt(252.0)

    cal_years = 1.0
    if len(equity_curve) >= 2:
        d0 = date.fromisoformat(equity_curve[0][0])
        d1 = date.fromisoformat(equity_curve[-1][0])
        cal_years = max((d1 - d0).days / 365.25, 1.0 / 365.25)
    cagr_pct = (
        (((end_cap / start_cap) ** (1.0 / cal_years)) - 1.0) * 100.0
        if start_cap > 0 and end_cap > 0
        else 0.0
    )
    calmar = (cagr_pct / max_dd) if max_dd > 1e-6 else 0.0

    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl < 0]
    g_win = sum(wins)
    g_loss = abs(sum(losses))
    pf = round(g_win / g_loss, 3) if g_loss > 1e-9 else (None if g_win > 0 else 0.0)
    n_tr = len(trades)

    by_cat: dict[str, dict[str, Any]] = {}
    cat_groups: dict[str, list[ClosedBacktestTrade]] = defaultdict(list)
    sym_groups: dict[str, list[ClosedBacktestTrade]] = defaultdict(list)
    conf_groups: dict[str, list[ClosedBacktestTrade]] = defaultdict(list)
    exit_counts: Counter[str] = Counter()
    for t in trades:
        cat_groups[t.category].append(t)
        sym_groups[t.symbol].append(t)
        cbin = (
            "0.75-1.00"
            if t.confidence >= 0.75
            else ("0.50-0.74" if t.confidence >= 0.50 else "<0.50")
        )
        conf_groups[cbin].append(t)
        exit_counts[t.exit_reason] += 1

    def _bucket_stats(items: list[ClosedBacktestTrade]) -> dict[str, Any]:
        tot = sum(x.net_pnl for x in items)
        wc = sum(1 for x in items if x.net_pnl > 0)
        return {
            "trades": len(items),
            "net_pnl": round(tot, 2),
            "win_rate_pct": round(wc / len(items) * 100.0, 2) if items else 0.0,
            "expectancy_usd": round(tot / len(items), 2) if items else 0.0,
        }

    for k, v in sorted(cat_groups.items()):
        by_cat[k] = _bucket_stats(v)
    by_sym = {k: _bucket_stats(v) for k, v in sorted(sym_groups.items())}
    by_conf = {k: _bucket_stats(v) for k, v in sorted(conf_groups.items())}

    rec_counts = Counter(d.entry_recommendation for d in decisions)
    return {
        "mode": mode,
        "starting_capital": round(start_cap, 2),
        "ending_capital": round(end_cap, 2),
        "net_pnl": round(net_pnl, 2),
        "net_return_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "win_rate_pct": round(len(wins) / n_tr * 100.0, 2) if n_tr else 0.0,
        "profit_factor": pf,
        "expectancy_usd": round(sum(t.net_pnl for t in trades) / n_tr, 2) if n_tr else 0.0,
        "avg_win_usd": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss_usd": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "total_trades": n_tr,
        "trades_per_month": round(n_tr / max(cal_years * 12.0, 1.0), 2),
        "avg_holding_bars": round(sum(t.bars_held for t in trades) / n_tr, 2) if n_tr else 0.0,
        "commission_and_taxes_usd": round(sum(t.commission_and_taxes for t in trades), 2),
        "spread_and_slippage_usd": round(sum(t.spread_and_slippage for t in trades), 2),
        "borrow_cost_usd": round(sum(t.borrow_cost for t in trades), 2),
        "total_cost_usd": round(sum(t.total_cost for t in trades), 2),
        "exit_reasons": dict(exit_counts),
        "decision_counts": dict(rec_counts),
        "untestable_count": untestable,
        "committee_approved": committee_approved,
        "committee_rejected": committee_rejected,
        "low_confidence_rejected": low_conf_rejected,
        "cooldown_blocked_count": len(cooldown_blocked or []),
        "capital_blocked_count": len(capital_blocked or []),
        "risk_blocked_count": len(risk_blocked or []),
        "duplicate_events_skipped": duplicate_events_skipped,
        "by_category": by_cat,
        "by_symbol": by_sym,
        "by_confidence": by_conf,
        "trading_days": n_days,
        "calendar_years": round(cal_years, 2),
    }


def build_deterministic_eps_decisions(
    events: list[NewsEventRecord],
    config: BacktestConfig,
) -> list[ReplayDecisionRecord]:
    """Build baseline decisions from existing verified numeric EPS surprise rule."""
    out: list[ReplayDecisionRecord] = []
    for ev in sorted(events, key=lambda e: e.published_at):
        if ev.is_duplicate_alias or not ev.primary_symbol:
            continue
        pub = _ensure_utc(ev.published_at)
        _, local_ev_d, _ = classify_market_session(pub, ev.primary_market)
        ready = pub + timedelta(seconds=config.analysis_latency_seconds)
        if not ev.eps_surprise_reliable or ev.numeric_surprise_pct is None or (
            abs(ev.numeric_surprise_pct) < config.min_eps_surprise_pct
        ):
            out.append(
                ReplayDecisionRecord(
                    event_id=ev.event_id,
                    symbol=ev.primary_symbol,
                    category=ev.category.value,
                    market=ev.primary_market.value,
                    published_at=pub.isoformat(),
                    data_cutoff_at=pub.isoformat(),
                    decision_ready_at=ready.isoformat(),
                    mode="deterministic_eps_baseline",
                    entry_recommendation="ABSTAIN",
                    direction="abstain",
                    confidence=0.0,
                    stop_loss=None,
                    take_profit=None,
                    provider_used="deterministic",
                    model_used="eps_surprise_rule_v1",
                    abstain_reason="missing_or_small_reliable_eps_surprise",
                    retrospective_causal_ai_replay=False,
                    exchange_local_event_date=local_ev_d.isoformat(),
                    config_hash=config_fingerprint(config, model_id="eps_surprise_rule_v1"),
                    ai_response_status="abstained",
                )
            )
            continue
        direction = "long" if ev.numeric_surprise_pct > 0 else "short"
        out.append(
            ReplayDecisionRecord(
                event_id=ev.event_id,
                symbol=ev.primary_symbol,
                category=ev.category.value,
                market=ev.primary_market.value,
                published_at=pub.isoformat(),
                data_cutoff_at=pub.isoformat(),
                decision_ready_at=ready.isoformat(),
                mode="deterministic_eps_baseline",
                entry_recommendation="ENTER_NOW",
                direction=direction,
                confidence=0.60,
                stop_loss=None,  # simulator applies default_stop_loss_pct
                take_profit=None,  # simulator applies default_take_profit_pct
                provider_used="deterministic",
                model_used="eps_surprise_rule_v1",
                retrospective_causal_ai_replay=False,
                exchange_local_event_date=local_ev_d.isoformat(),
                config_hash=config_fingerprint(config, model_id="eps_surprise_rule_v1"),
                ai_response_status="ok",
            )
        )
    return out


def thesis_and_review_to_decision(
    event: NewsEventRecord,
    thesis: EventTradeThesis,
    review: CommitteeReviewRecord | None,
    *,
    config: BacktestConfig,
    analysis_latency_ms: float = 0.0,
    committee_latency_ms: float = 0.0,
    wait_outcome: str | None = None,
) -> ReplayDecisionRecord:
    """Convert real AINewsIntelligenceEngine + NewsCommitteeReviewer output to decision."""
    pub = _ensure_utc(event.published_at)
    cutoff = _ensure_utc(thesis.decision_timestamp)
    a_sec = max(analysis_latency_ms / 1000.0, config.analysis_latency_seconds)
    c_sec = (
        max(committee_latency_ms / 1000.0, config.committee_latency_seconds)
        if review is not None
        else 0.0
    )
    ready = pub + timedelta(seconds=a_sec + c_sec)
    return ReplayDecisionRecord(
        event_id=event.event_id,
        symbol=thesis.symbol or event.primary_symbol or "",
        category=event.category.value,
        market=event.primary_market.value,
        published_at=pub.isoformat(),
        data_cutoff_at=cutoff.isoformat(),
        decision_ready_at=ready.isoformat(),
        mode="ai_committee_on" if review is not None else "ai_committee_off",
        entry_recommendation=thesis.entry_recommendation,
        direction=thesis.direction_decision,
        confidence=thesis.confidence,
        stop_loss=thesis.stop_loss_price,
        take_profit=thesis.take_profit_price,
        thesis_id=thesis.thesis_id,
        committee_review_id=review.review_id if review else None,
        committee_recommendation=review.recommendation if review else None,
        committee_verdict=review.verdict if review else None,
        committee_agents_valid=review.valid_agents if review else 0,
        committee_agents_failed=review.failed_agents if review else 0,
        provider_used=thesis.provider_used,
        model_used=thesis.model_used,
        analysis_latency_ms=round(analysis_latency_ms, 2),
        committee_latency_ms=round(committee_latency_ms, 2),
        missing_fields=list(thesis.unknowns),
        abstain_reason=thesis.abstain_reason,
        wait_outcome=wait_outcome,
        retrospective_causal_ai_replay=True,
        analogue_count_with_outcomes=(
            thesis.analogue_evidence.count_with_outcomes if thesis.analogue_evidence else 0
        ),
        priced_in_prob=thesis.already_priced_in_prob,
    )


def evaluate_with_splits(
    decisions: list[ReplayDecisionRecord],
    bars_by_symbol: dict[str, list[OHLCV]],
    config: BacktestConfig,
    *,
    mode: DecisionMode,
    train_end: date,
    val_end: date,
) -> dict[str, Any]:
    """Run full-period plus strictly chronological Train / Val / OOS evaluations."""
    sim_full = NewsPortfolioSimulator(config, bars_by_symbol)
    full = sim_full.run(decisions, mode=mode)

    sim_tr = NewsPortfolioSimulator(config, bars_by_symbol)
    train = sim_tr.run(decisions, mode=mode, end_date=train_end)

    sim_val = NewsPortfolioSimulator(config, bars_by_symbol)
    val = sim_val.run(
        decisions, mode=mode, start_date=train_end + timedelta(days=1), end_date=val_end
    )

    sim_oos = NewsPortfolioSimulator(config, bars_by_symbol)
    oos = sim_oos.run(decisions, mode=mode, start_date=val_end + timedelta(days=1))

    return {
        "mode": mode,
        "full": full,
        "train_is": train,
        "validation": val,
        "oos": oos,
        "reconcile": sim_full.reconcile(),
        "trades": [t.__dict__ for t in sim_full.closed_trades],
        "audit_count": len(sim_full.audit_log),
    }


def make_replay_cache_key(
    event_id: str,
    cutoff_iso: str,
    mode: str,
    *,
    prompt_version: str = PROMPT_VERSION,
    model_id: str = "",
    config_hash: str = "",
) -> str:
    return f"{event_id}|{cutoff_iso[:10]}|{mode}|{prompt_version}|{model_id}|{config_hash}"


def run_causal_ai_replay_batch(
    *,
    events: list[NewsEventRecord],
    reactions_by_event: dict[str, EventReactionRecord],
    bars_by_symbol: dict[str, list[OHLCV]],
    intelligence_engine: Any,
    committee_reviewer: Any | None,
    config: BacktestConfig,
    model_id: str = "",
    cache: ReplayDecisionCache | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> list[ReplayDecisionRecord]:
    """Replay historical events chronologically using the REAL AI + 4-agent committee.

    Zero lookahead:
      - Passes ONLY strictly prior events & horizon-masked reactions into
        ``AINewsIntelligenceEngine.analyze_event_to_thesis()``.
      - For ``WAIT_FOR_CONFIRMATION``, advances day-by-day up to ``max_wait_sessions``
        and calls ``evaluate_confirmation_transition()`` with strictly point-in-time
        ``MarketContextBuilder`` data.
      - For ``ENTER_NOW``, invokes ``NewsCommitteeReviewer.review_thesis()`` (4 agents!).
      - Caches real responses atomically so interrupted runs resume cleanly.
    """
    from nexustrade.news_trading.market_context import (
        MarketContextBuilder,
        evaluate_confirmation_transition,
    )

    ordered = sorted(
        (e for e in events if not e.is_duplicate_alias and e.primary_symbol),
        key=lambda e: _ensure_utc(e.published_at),
    )
    ctx_builder = MarketContextBuilder(bars_by_symbol)
    results: list[ReplayDecisionRecord] = []

    cfg_hash = config_fingerprint(config, model_id=model_id)
    for i, ev in enumerate(ordered, 1):
        sym = ev.primary_symbol or ""
        pub = _ensure_utc(ev.published_at)
        _, local_d, _ = classify_market_session(pub, ev.primary_market)
        ckey = make_replay_cache_key(
            ev.event_id,
            pub.isoformat(),
            "ai_replay",
            model_id=model_id,
            config_hash=cfg_hash,
        )

        if cache is not None:
            hit = cache.get(ckey)
            if hit is not None and "decision" in hit:
                results.append(ReplayDecisionRecord(**hit["decision"]))
                if progress_cb:
                    progress_cb(i, len(ordered), f"cache_hit:{sym}")
                continue

        # Strictly causal prior history + horizon-masked reactions
        prior_events = [e for e in ordered[: i - 1] if _ensure_utc(e.published_at) < pub]
        causal_rxns = mask_future_analogue_horizons(
            reactions_by_event, target_local_date=local_d
        )
        sym_bars_all = bars_by_symbol.get(sym, [])
        visible_bars = [
            b
            for b in sym_bars_all
            if exchange_local_date_of_bar(b, ev.primary_market) < local_d
        ]
        latest_vis_date = (
            exchange_local_date_of_bar(visible_bars[-1], ev.primary_market).isoformat()
            if visible_bars
            else None
        )
        mctx = ctx_builder.build_context(
            ev, as_of=pub, all_events=prior_events, include_reaction_bar=False
        )
        t0_a = datetime.now(UTC)
        try:
            thesis, status = intelligence_engine.analyze_event_to_thesis(
                ev, prior_events, causal_rxns, market_ctx=mctx
            )
        except Exception as exc:
            dec_err = ReplayDecisionRecord(
                event_id=ev.event_id,
                symbol=sym,
                category=ev.category.value,
                market=ev.primary_market.value,
                published_at=pub.isoformat(),
                data_cutoff_at=pub.isoformat(),
                decision_ready_at=(
                    pub + timedelta(seconds=config.analysis_latency_seconds)
                ).isoformat(),
                mode="ai_committee_on",
                entry_recommendation="UNTESTABLE",
                direction="abstain",
                confidence=0.0,
                stop_loss=None,
                take_profit=None,
                abstain_reason=f"analysis_error: {type(exc).__name__}: {exc}"[:300],
            )
            results.append(dec_err)
            if progress_cb:
                progress_cb(i, len(ordered), f"err:{sym}")
            continue
        a_ms = (datetime.now(UTC) - t0_a).total_seconds() * 1000.0
        # Override decision_timestamp to causal replay cutoff for honest auditability
        thesis = thesis.model_copy(update={"decision_timestamp": pub})

        wait_outcome: str | None = None
        if thesis.entry_recommendation == "WAIT_FOR_CONFIRMATION":
            sym_bars = bars_by_symbol.get(sym, [])
            future_bars = [
                b
                for b in sym_bars
                if exchange_local_date_of_bar(b, ev.primary_market) > local_d
            ][: config.max_wait_sessions]
            resolved = False
            for fb in future_bars:
                w_ctx = ctx_builder.build_context(
                    ev, as_of=fb.timestamp, all_events=prior_events, include_reaction_bar=True
                )
                chk = evaluate_confirmation_transition(ev, thesis, w_ctx, now_utc=fb.timestamp)
                if chk.outcome == "confirmed_enter_now" and chk.new_thesis is not None:
                    thesis = chk.new_thesis.model_copy(update={"decision_timestamp": fb.timestamp})
                    wait_outcome = "confirmed_enter_now"
                    resolved = True
                    break
                if chk.outcome == "invalidated_abstain" and chk.new_thesis is not None:
                    thesis = chk.new_thesis.model_copy(update={"decision_timestamp": fb.timestamp})
                    wait_outcome = "invalidated"
                    resolved = True
                    break
            if not resolved:
                wait_outcome = "expired"
                thesis = thesis.model_copy(
                    update={
                        "entry_recommendation": "ABSTAIN",
                        "direction_decision": "abstain",
                        "abstain_reason": (
                            f"WAIT thesis expired after {config.max_wait_sessions} sessions "
                            "without confirmation."
                        ),
                    }
                )

        review: CommitteeReviewRecord | None = None
        c_ms = 0.0
        if (
            status not in ("deferred_cooldown", "failed")
            and thesis.entry_recommendation == "ENTER_NOW"
            and committee_reviewer is not None
            and committee_reviewer.should_review(thesis)
        ):
            t0_c = datetime.now(UTC)
            try:
                review = committee_reviewer.review_thesis(ev, thesis)
                c_ms = (datetime.now(UTC) - t0_c).total_seconds() * 1000.0
            except Exception:
                review = None

        dec = thesis_and_review_to_decision(
            ev,
            thesis,
            review,
            config=config,
            analysis_latency_ms=a_ms,
            committee_latency_ms=c_ms,
            wait_outcome=wait_outcome,
        )
        if status == "deferred_cooldown":
            dec.entry_recommendation = "UNTESTABLE"
            dec.abstain_reason = dec.abstain_reason or "llm_unavailable_or_cooldown"
        # Populate v2 auditability fields
        dec.exchange_local_event_date = local_d.isoformat()
        dec.latest_visible_bar_date = latest_vis_date
        dec.config_hash = cfg_hash
        if dec.entry_recommendation == "UNTESTABLE":
            reason_low = (dec.abstain_reason or "").lower()
            dec.ai_response_status = (
                "timeout"
                if "timeout" in reason_low
                else ("deferred_cooldown" if status == "deferred_cooldown" else "error")
            )
        elif "invalid thesis json" in (dec.abstain_reason or "").lower():
            dec.ai_response_status = "malformed_json"
        elif dec.entry_recommendation == "ABSTAIN":
            dec.ai_response_status = "abstained"
        else:
            dec.ai_response_status = "ok"
        if review is not None and review.opinions_json:
            dec.committee_agent_statuses = {
                str(op.get("role", f"agent_{idx}")): {
                    "provider": op.get("provider", ""),
                    "model": op.get("model", ""),
                    "status": op.get("status", "ok"),
                    "verdict": op.get("verdict", ""),
                    "confidence": op.get("confidence", 0.0),
                    "latency_ms": op.get("latency_ms", 0.0),
                }
                for idx, op in enumerate(review.opinions_json)
            }
        # Compute earliest eligible entry open timestamp in UTC
        if dec.entry_recommendation == "ENTER_NOW" and sym_bars_all:
            ready_dt = datetime.fromisoformat(dec.decision_ready_at)
            e_idx, _ = find_causal_entry_bar(sym_bars_all, ready_dt, ev.primary_market)
            if e_idx is not None:
                e_date = exchange_local_date_of_bar(sym_bars_all[e_idx], ev.primary_market)
                dec.earliest_eligible_entry_at = exchange_session_open_utc(
                    e_date, ev.primary_market
                ).isoformat()
        results.append(dec)
        if cache is not None and status not in ("deferred_cooldown", "failed"):
            cache.put(ckey, {"decision": dec.__dict__, "status": status})
        if progress_cb:
            progress_cb(i, len(ordered), f"{dec.entry_recommendation}:{sym}")

    return results
