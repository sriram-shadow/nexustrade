"""Read-only market-data loader & controlled one-shot signal poller for V2.3.

Guarantees:
  - Strictly read-only Yahoo Finance daily CLOSED candles (drops incomplete bars!).
  - NEVER runs an infinite loop or permanent background daemon.
  - NEVER auto-approves or auto-executes orders; proposals remain PENDING_APPROVAL.
  - Preserves zero cross-strategy duplicate suppression (all 7 sleeves independent).
  - Idempotent: re-polling the same closed candle never creates duplicate proposals.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from nexustrade.core.models import OHLCV
from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import (
    CandidateSignal,
    PersistedSignalRecord,
    PollRunRecord,
    SignalOutcome,
    VirtualAuditEvent,
    VirtualOrderStatus,
)
from nexustrade.virtual_sleeves.signals import generate_latest_signals

# Frozen V2.2.1 Configuration B1 25-instrument universe
V221_UNIVERSE: dict[str, dict[str, Any]] = {
    "SPY": {"market": "us_equity", "fractional": False},
    "QQQ": {"market": "us_equity", "fractional": False},
    "IWM": {"market": "us_equity", "fractional": False},
    "DIA": {"market": "us_equity", "fractional": False},
    "AAPL": {"market": "us_equity", "fractional": False},
    "MSFT": {"market": "us_equity", "fractional": False},
    "NVDA": {"market": "us_equity", "fractional": False},
    "AMZN": {"market": "us_equity", "fractional": False},
    "GOOGL": {"market": "us_equity", "fractional": False},
    "META": {"market": "us_equity", "fractional": False},
    "JPM": {"market": "us_equity", "fractional": False},
    "XOM": {"market": "us_equity", "fractional": False},
    "JNJ": {"market": "us_equity", "fractional": False},
    "UNH": {"market": "us_equity", "fractional": False},
    "PG": {"market": "us_equity", "fractional": False},
    "^NSEI": {"market": "india_equity", "fractional": False},
    "RELIANCE.NS": {"market": "india_equity", "fractional": False},
    "TCS.NS": {"market": "india_equity", "fractional": False},
    "INFY.NS": {"market": "india_equity", "fractional": False},
    "HDFCBANK.NS": {"market": "india_equity", "fractional": False},
    "ICICIBANK.NS": {"market": "india_equity", "fractional": False},
    "SBIN.NS": {"market": "india_equity", "fractional": False},
    "LT.NS": {"market": "india_equity", "fractional": False},
    "GC=F": {"market": "precious_metals", "fractional": True},
    "EURUSD=X": {"market": "forex", "fractional": True},
}


class SymbolDataHealth(BaseModel):
    symbol: str
    market: str
    bars_loaded: int = 0
    latest_closed_date: str | None = None
    latest_close: float | None = None
    skipped_invalid: int = 0
    skipped_incomplete: int = 0
    error: str | None = None


class PollCycleReport(BaseModel):
    """Structured output of a single controlled one-shot polling cycle."""

    poll_id: str = ""
    polled_at: datetime
    mode: Literal["dry_run", "propose_only"]
    symbols_requested: int
    symbols_loaded: int
    symbols_failed: int
    tbill_annual_rate_pct: float | None = None
    signals_total: int = 0
    signals_by_sleeve: dict[str, int] = Field(default_factory=dict)
    proposals_submitted: int = 0
    proposals_skipped_duplicate: int = 0
    proposals_blocked_or_rejected: int = 0
    mtm_trims_triggered: int = 0
    reconcile_all_ok: bool = True
    candidate_signals: list[CandidateSignal] = Field(default_factory=list)
    data_health: list[SymbolDataHealth] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def fetch_closed_daily_bars(
    symbols: list[str] | None = None,
    *,
    period: str = "2y",
    now_utc: datetime | None = None,
) -> tuple[dict[str, list[OHLCV]], list[SymbolDataHealth]]:
    """Read-only Yahoo Finance daily CLOSED candle loader with strict OHLC checks."""
    now = now_utc or datetime.now(UTC)
    target_syms = symbols or list(V221_UNIVERSE.keys())
    bars_map: dict[str, list[OHLCV]] = {}
    health_list: list[SymbolDataHealth] = []

    for sym in target_syms:
        meta = V221_UNIVERSE.get(sym, {"market": "us_equity", "fractional": False})
        mkt = str(meta["market"])
        h = SymbolDataHealth(symbol=sym, market=mkt)
        try:
            df = yf.download(
                sym, period=period, interval="1d", progress=False, auto_adjust=True
            )
            if df is None or df.empty:
                h.error = "empty_response"
                health_list.append(h)
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            bars: list[OHLCV] = []
            seen: set[datetime] = set()
            for ts, row in df.iterrows():
                try:
                    o = float(row["Open"])
                    hi = float(row["High"])
                    lo = float(row["Low"])
                    c = float(row["Close"])
                    v = float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0
                except Exception:
                    h.skipped_invalid += 1
                    continue
                if (
                    not all(math.isfinite(x) for x in (o, hi, lo, c, v))
                    or min(o, hi, lo, c) <= 0
                    or v < 0
                ):
                    h.skipped_invalid += 1
                    continue
                if hi < max(o, c, lo) or lo > min(o, c, hi):
                    h.skipped_invalid += 1
                    continue
                dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.fromisoformat(
                    str(ts)
                )
                dt = (
                    dt.replace(tzinfo=UTC)
                    if (dt.tzinfo is None or dt.utcoffset() is None)
                    else dt.astimezone(UTC)
                )
                # Drop incomplete in-progress current-day candle before 21:00 UTC.
                if dt.date() == now.date() and now.hour < 21:
                    h.skipped_incomplete += 1
                    continue
                if dt.date() > now.date() or dt in seen:
                    continue
                seen.add(dt)
                bars.append(
                    OHLCV(
                        symbol=sym,
                        timestamp=dt,
                        open=o,
                        high=hi,
                        low=lo,
                        close=c,
                        volume=v,
                        timeframe="1d",
                        source="yahoo",
                    )
                )
            bars.sort(key=lambda b: b.timestamp)
            if bars:
                bars_map[sym] = bars
                h.bars_loaded = len(bars)
                h.latest_closed_date = bars[-1].timestamp.date().isoformat()
                h.latest_close = round(bars[-1].close, 4)
            else:
                h.error = "no_valid_closed_bars"
        except Exception as exc:
            h.error = f"{type(exc).__name__}: {exc}"
        health_list.append(h)

    return bars_map, health_list


def fetch_latest_tbill_rate() -> float | None:
    """Read-only latest ^IRX (13-week US T-Bill) annualized decimal rate."""
    try:
        df = yf.download("^IRX", period="1mo", interval="1d", progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        val = float(df["Close"].dropna().iloc[-1])
        if math.isfinite(val) and 0.0 <= val <= 20.0:
            return val / 100.0
    except Exception:
        return None
    return None


def compute_proposal_qty(
    engine: VirtualSevenSleeveEngine,
    sig: CandidateSignal,
    *,
    fractional: bool,
) -> float:
    """Conservative V2.2.1 position sizing respecting reserve floor & short cap."""
    port = engine.portfolio_summary()
    sl_rows = {s["sleeve_id"]: s for s in engine.sleeve_summaries()}
    sl = sl_rows[sig.sleeve_id]
    eq_acct = float(port["trading_equity"])
    sl_eq = float(sl["trading_equity"])
    dd_pct = float(sl["current_dd_pct"])
    eff_risk = engine.config.risk_pct_per_trade * (
        0.25 if dd_pct >= 10.0 else (0.5 if dd_pct >= 5.0 else 1.0)
    )
    px = sig.reference_close
    if px <= 0:
        return 0.0
    if sig.stop_loss is not None and abs(px - sig.stop_loss) > 0:
        risk_unit = max(abs(px - sig.stop_loss), px * 0.005)
    elif sig.atr_14 is not None and sig.atr_14 > 0:
        risk_unit = max(2.0 * sig.atr_14, px * 0.005)
    else:
        risk_unit = px * 0.04
    desired_qty = (eq_acct * eff_risk) / risk_unit
    req_res = engine.config.required_reserve_for(sl_eq)
    avail_cash = max(float(sl["free_cash"]) - req_res, 0.0) * 0.98
    max_sym = sl_eq * engine.config.max_symbol_pct_of_sleeve
    max_not = min(avail_cash, max_sym)
    if sig.action == "enter_short":
        cur_sh = sl_eq * (float(sl["short_exposure_pct"]) / 100.0)
        avail_sh = max(sl_eq * (engine.config.short_cap_limit_pct / 100.0) - cur_sh, 0.0)
        max_not = min(max_not, avail_sh)
    if max_not < 50.0:
        return 0.0
    qty = min(desired_qty, max_not / px)
    if not fractional:
        qty = float(int(qty))
    return round(qty, 4) if fractional else qty


class ControlledSignalPoller:
    """Single-cycle, manual-approval-only signal poller (no permanent loop)."""

    def __init__(self, engine: VirtualSevenSleeveEngine) -> None:
        self._engine = engine

    def poll_once(
        self,
        *,
        bars_by_symbol: dict[str, list[OHLCV]] | None = None,
        symbols: list[str] | None = None,
        tbill_annual_rate: float | None = None,
        submit_proposals: bool = False,
        run_mtm: bool = True,
        now_utc: datetime | None = None,
        poll_id: str | None = None,
    ) -> PollCycleReport:
        """Execute ONE controlled read-only closed-candle scan.

        Default is `submit_proposals=False` (dry-run preview). Even when
        `submit_proposals=True`, every generated order is strictly PENDING_APPROVAL.
        Persists the poll run, every individual candidate signal, and an idempotent
        `poll_completed` audit record atomically in SQLite.
        """
        now = now_utc or datetime.now(UTC)
        pid = poll_id or f"poll_{uuid.uuid4().hex[:12]}"
        target_syms = symbols or list(V221_UNIVERSE.keys())
        notes: list[str] = []

        if bars_by_symbol is None:
            loaded_bars, health_list = fetch_closed_daily_bars(target_syms, now_utc=now)
            rate = tbill_annual_rate if tbill_annual_rate is not None else fetch_latest_tbill_rate()
        else:
            loaded_bars = bars_by_symbol
            health_list = [
                SymbolDataHealth(
                    symbol=s,
                    market=str(V221_UNIVERSE.get(s, {"market": "us_equity"})["market"]),
                    bars_loaded=len(b),
                    latest_closed_date=b[-1].timestamp.date().isoformat() if b else None,
                    latest_close=round(b[-1].close, 4) if b else None,
                )
                for s, b in loaded_bars.items()
            ]
            rate = tbill_annual_rate

        trims_count = 0
        if run_mtm and loaded_bars:
            marks = {s: b[-1].close for s, b in loaded_bars.items() if b}
            trims = self._engine.mark_to_market(
                marks, as_of=now, tbill_annual_rate=rate
            )
            trims_count = len(trims)

        markets = {
            s: str(V221_UNIVERSE.get(s, {"market": "us_equity"})["market"])
            for s in loaded_bars
        }
        signals = generate_latest_signals(loaded_bars, markets)
        by_sleeve: dict[str, int] = {sid: 0 for sid in self._engine.config.sleeve_ids}
        for sig in signals:
            by_sleeve[sig.sleeve_id] = by_sleeve.get(sig.sleeve_id, 0) + 1

        submitted = 0
        skipped_dup = 0
        blocked = 0
        outcomes: list[tuple[SignalOutcome, str | None]] = []
        if submit_proposals:
            if self._engine.portfolio_state.kill_switch_active:
                notes.append("Kill switch active — zero proposals submitted.")
                outcomes = [("blocked_or_rejected", None) for _ in signals]
            elif self._engine.portfolio_state.portfolio_paused:
                notes.append("Portfolio paused — zero proposals submitted.")
                outcomes = [("blocked_or_rejected", None) for _ in signals]
            else:
                existing_keys = {
                    (o.sleeve_id, o.symbol, o.intent, o.signal_time.isoformat())
                    for o in self._engine.store.load_orders()
                    if o.status != VirtualOrderStatus.CANCELLED
                }
                for sig in signals:
                    key = (sig.sleeve_id, sig.symbol, sig.action, sig.signal_time.isoformat())
                    if key in existing_keys:
                        skipped_dup += 1
                        outcomes.append(("skipped_duplicate", None))
                        continue
                    meta = V221_UNIVERSE.get(sig.symbol, {"fractional": False})
                    fractional = bool(meta["fractional"])
                    if sig.action in ("enter_long", "enter_short"):
                        qty = compute_proposal_qty(self._engine, sig, fractional=fractional)
                        if qty <= 0:
                            blocked += 1
                            outcomes.append(("blocked_or_rejected", None))
                            continue
                    else:
                        side_needed = "long" if sig.action == "exit_long" else "short"
                        matching = [
                            p
                            for p in self._engine.store.load_positions()
                            if p.sleeve_id == sig.sleeve_id
                            and p.symbol == sig.symbol
                            and p.side == side_needed
                        ]
                        if not matching:
                            outcomes.append(("detected_only", None))
                            continue
                        qty = sum(p.qty for p in matching)
                    ord_rec = self._engine.submit_signal_order(
                        sleeve_id=sig.sleeve_id,
                        symbol=sig.symbol,
                        market=sig.market,
                        intent=sig.action,
                        qty=qty,
                        reference_price=sig.reference_close,
                        signal_time=sig.signal_time,
                        order_time=max(now, sig.signal_time),
                        stop_loss=sig.stop_loss,
                        take_profit=sig.take_profit,
                        max_hold_bars=sig.max_hold_bars,
                        fractional=fractional,
                        metadata={
                            "source": "controlled_poller",
                            "poll_id": pid,
                            "reason": sig.reason,
                        },
                    )
                    if ord_rec.status == VirtualOrderStatus.PENDING_APPROVAL:
                        submitted += 1
                        existing_keys.add(key)
                        outcomes.append(("proposed", ord_rec.order_id))
                    else:
                        blocked += 1
                        outcomes.append(("blocked_or_rejected", ord_rec.order_id))
        else:
            notes.append("Dry-run mode — no orders submitted (manual approval required).")
            outcomes = [("detected_only", None) for _ in signals]

        rec = self._engine.reconcile(now=now)
        mode_lit: Literal["dry_run", "propose_only"] = (
            "propose_only" if submit_proposals else "dry_run"
        )
        poll_record = PollRunRecord(
            poll_id=pid,
            polled_at=now,
            mode=mode_lit,
            symbols_requested=len(target_syms),
            symbols_loaded=len(loaded_bars),
            symbols_failed=sum(1 for h in health_list if h.error is not None),
            tbill_annual_rate_pct=round(rate * 100.0, 3) if rate is not None else None,
            signals_total=len(signals),
            signals_by_sleeve=by_sleeve,
            proposals_submitted=submitted,
            proposals_skipped_duplicate=skipped_dup,
            proposals_blocked_or_rejected=blocked,
            mtm_trims_triggered=trims_count,
            reconcile_all_ok=rec.all_ok,
            notes=notes,
        )
        persisted_signals = [
            PersistedSignalRecord(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                poll_id=pid,
                sleeve_id=sig.sleeve_id,
                symbol=sig.symbol,
                market=sig.market,
                action=sig.action,
                signal_time=sig.signal_time,
                reference_close=sig.reference_close,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                max_hold_bars=sig.max_hold_bars,
                atr_14=sig.atr_14,
                signal_strength=sig.signal_strength,
                reason=sig.reason,
                signal_outcome=outcome,
                proposal_order_id=order_id,
                recorded_at=now,
            )
            for sig, (outcome, order_id) in zip(signals, outcomes, strict=True)
        ]
        with self._engine.store.transaction() as conn:
            self._engine.store.save_poll_and_signals(conn, poll_record, persisted_signals)
            self._engine.store.save_audit(
                conn,
                VirtualAuditEvent(
                    event_id=f"aud_{uuid.uuid4().hex[:12]}",
                    timestamp=now,
                    event_type="poll_completed",
                    severity="info",
                    message=(
                        f"Poll {pid} ({mode_lit}) completed: "
                        f"{len(loaded_bars)}/{len(target_syms)} symbols, "
                        f"{len(signals)} signals, {submitted} proposals, "
                        f"{skipped_dup} dups skipped, {blocked} blocked/rejected, "
                        f"{trims_count} trims."
                    ),
                    details={
                        "poll_id": pid,
                        "mode": mode_lit,
                        "symbols_loaded": len(loaded_bars),
                        "symbols_failed": poll_record.symbols_failed,
                        "signals_total": len(signals),
                        "proposals_submitted": submitted,
                        "proposals_skipped_duplicate": skipped_dup,
                        "proposals_blocked_or_rejected": blocked,
                        "mtm_trims_triggered": trims_count,
                        "reconcile_all_ok": rec.all_ok,
                    },
                    idempotency_key=f"poll:{pid}",
                ),
            )

        return PollCycleReport(
            poll_id=pid,
            polled_at=now,
            mode=mode_lit,
            symbols_requested=len(target_syms),
            symbols_loaded=len(loaded_bars),
            symbols_failed=poll_record.symbols_failed,
            tbill_annual_rate_pct=poll_record.tbill_annual_rate_pct,
            signals_total=len(signals),
            signals_by_sleeve=by_sleeve,
            proposals_submitted=submitted,
            proposals_skipped_duplicate=skipped_dup,
            proposals_blocked_or_rejected=blocked,
            mtm_trims_triggered=trims_count,
            reconcile_all_ok=rec.all_ok,
            candidate_signals=signals,
            data_health=health_list,
            notes=notes,
        )
