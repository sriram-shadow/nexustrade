"""Point-in-time market context builder, confirmation monitor & intraday archiver."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal

import pandas as pd
import yfinance as yf

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.analyzer import (
    _atr_pct,
    _pct,
    _realized_vol_pct,
    classify_market_session,
)
from nexustrade.news_trading.entities import (
    BENCHMARK_FOR_MARKET,
    SECTOR_ETF_MAP,
    SECTOR_FOR_SYMBOL,
)
from nexustrade.news_trading.models import (
    ConfirmationCheckResult,
    EventTradeThesis,
    IntradayBarRecord,
    MarketConfirmationState,
    MarketContextSnapshot,
    NewsEventRecord,
)
from nexustrade.news_trading.store import NewsTradingStore


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def classify_market_confirmation(
    *,
    gap_pct: float | None,
    intraday_change_pct: float | None,
    pre_event_drift_5d_pct: float | None,
    relative_volume_20d: float | None,
    vwap_delta_pct: float | None,
    has_competing_events: bool,
    has_intraday_bars: bool,
    timestamp_precision: str,
) -> tuple[MarketConfirmationState, list[str]]:
    """Classify observed market reaction without fabricating intraday certainty."""
    notes: list[str] = []
    if timestamp_precision == "date_only":
        notes.append("Date-only event timestamp limits intraday reaction attribution.")
    if gap_pct is None and intraday_change_pct is None:
        return "insufficient_evidence", ["Missing price reaction bars for symbol."]

    g = gap_pct or 0.0
    intra = intraday_change_pct or 0.0
    pre = pre_event_drift_5d_pct or 0.0
    rvol = relative_volume_20d or 1.0

    if has_competing_events:
        notes.append("Competing same-day news events overlap this ticker/sector.")

    # Already priced in check (strong pre-event run with muted/opposite reaction)
    if abs(pre) >= 5.0 and (pre * (g + intra) <= 0 or abs(g + intra) < 0.75):
        notes.append(f"Pre-event 5d drift {pre:+.2f}% already priced in direction.")
        return "already_priced_in", notes

    # Failed gap: significant opening gap immediately rejected intraday
    if abs(g) >= 1.5 and (g * intra) < 0 and abs(intra) >= 0.6 * abs(g):
        notes.append(f"Opening gap {g:+.2f}% reversed intraday ({intra:+.2f}%).")
        return "failed_gap", notes

    # Fading reaction: same direction gap partially given back
    if abs(g) >= 1.0 and (g * intra) < 0 and abs(intra) >= 0.35:
        notes.append(f"Initial move {g:+.2f}% fading intraday ({intra:+.2f}%).")
        return "fading_reaction", notes

    # Delayed reaction: quiet open followed by strong follow-through with volume
    if abs(g) < 0.5 and abs(intra) >= 1.25 and rvol >= 1.2:
        notes.append(f"Minimal gap ({g:+.2f}%) followed by delayed move ({intra:+.2f}%).")
        return "delayed_reaction", notes

    # Strong confirmed move (higher bar when VWAP confirmation is available)
    if abs(g + intra) >= 1.5 and (g * intra >= 0) and rvol >= 1.25:
        if has_intraday_bars and vwap_delta_pct is not None:
            if (g + intra) * vwap_delta_pct < 0:
                notes.append(
                    f"Intraday close vs VWAP ({vwap_delta_pct:+.2f}%) conflicts with headline move."
                )
                return "conflicting_behaviour", notes
            notes.append(
                f"Intraday VWAP ({vwap_delta_pct:+.2f}%) confirms move with RVOL {rvol:.2f}x."
            )
        else:
            notes.append(f"Daily-bar confirmation only (RVOL {rvol:.2f}x; no intraday bars).")
        return "strong_confirmed_move", notes

    if has_competing_events and abs(g + intra) >= 0.5:
        return "conflicting_behaviour", notes

    notes.append("Reaction magnitude/volume insufficient for confirmation.")
    return "insufficient_evidence", notes


class MarketContextBuilder:
    """Builds strictly point-in-time MarketContextSnapshot for intelligence & committee."""

    def __init__(
        self,
        bars_by_symbol: dict[str, list[OHLCV]],
        intraday_by_symbol: dict[str, list[IntradayBarRecord]] | None = None,
    ) -> None:
        self._bars = bars_by_symbol
        self._intraday = intraday_by_symbol or {}

    def build_context(
        self,
        event: NewsEventRecord,
        *,
        as_of: datetime | None = None,
        all_events: list[NewsEventRecord] | None = None,
        include_reaction_bar: bool = False,
    ) -> MarketContextSnapshot:
        """Assemble context strictly <= as_of (no future prices or future events).

        When ``include_reaction_bar=False`` (pre-trade decision time before market open),
        only bars strictly before the event's local session date are used.
        When ``include_reaction_bar=True`` (confirmation check after session begins),
        the first tradable session bar (and intraday bars <= as_of) may be inspected.
        """
        sym = event.primary_symbol or BENCHMARK_FOR_MARKET.get(event.primary_market, "SPY")
        bench = BENCHMARK_FOR_MARKET.get(event.primary_market, "SPY")
        sector_etf = SECTOR_ETF_MAP.get(SECTOR_FOR_SYMBOL.get(sym, ""))
        pub_utc = _ensure_utc(event.published_at)
        cutoff = _ensure_utc(as_of) if as_of is not None else pub_utc
        phase, local_d, after_close = classify_market_session(pub_utc, event.primary_market)
        missing: list[str] = []

        bars = self._bars.get(sym, [])
        # Strictly honour ``as_of`` cutoff across ALL bar lookups (zero future leakage!).
        cutoff_date = cutoff.date()
        effective_day = min(local_d, cutoff_date)
        prior_bars = [
            b
            for b in bars
            if _ensure_utc(b.timestamp) <= cutoff
            and (
                b.timestamp.date() <= effective_day
                if (after_close and local_d <= cutoff_date)
                else b.timestamp.date() < effective_day
            )
        ]

        pre_close = prior_bars[-1].close if prior_bars else None
        pre_drift = (
            _pct(prior_bars[-1].close, prior_bars[-6].close) if len(prior_bars) >= 6 else None
        )
        atr14_p = _atr_pct(prior_bars, 14)
        atr14_abs = (
            round((atr14_p / 100.0) * pre_close, 4)
            if (atr14_p is not None and pre_close is not None)
            else None
        )
        rvol_20d_pct = _realized_vol_pct(prior_bars, 20)

        # Reaction bar (only when explicitly observing post-event confirmation)
        first_tradable_session: str | None = None
        reaction_start_utc: str | None = None
        gap_pct: float | None = None
        intraday_chg: float | None = None
        price = pre_close
        vol: float | None = prior_bars[-1].volume if prior_bars else None
        rel_vol: float | None = None
        spread_bps: float | None = None

        if include_reaction_bar:
            for b in bars:
                bd = b.timestamp.date()
                if (after_close and bd > local_d) or (not after_close and bd >= local_d):
                    first_tradable_session = bd.isoformat()
                    reaction_start_utc = _ensure_utc(b.timestamp).isoformat()
                    bar_utc = _ensure_utc(b.timestamp)
                    if bar_utc <= cutoff:
                        if pre_close:
                            gap_pct = _pct(b.open, pre_close)
                        # Do NOT leak daily EOD close/high/low before exchange session close!
                        _c_phase, c_local_d, c_after_close = classify_market_session(
                            cutoff, event.primary_market
                        )
                        session_complete = c_local_d > bd or (c_local_d == bd and c_after_close)
                        if session_complete:
                            price = b.close
                            vol = b.volume
                            intraday_chg = _pct(b.close, b.open)
                            if prior_bars:
                                avg_v = sum(x.volume for x in prior_bars[-20:]) / min(
                                    len(prior_bars), 20
                                )
                                rel_vol = round(b.volume / avg_v, 3) if avg_v > 0 else None
                            if b.close > 0:
                                spread_bps = round(
                                    max(1.0, ((b.high - b.low) / b.close) * 100.0 * 0.5), 2
                                )
                        else:
                            price = b.open
                            missing.append("incomplete_daily_bar_eod_withheld")
                    break
        else:
            missing.append("post_event_reaction_bar")

        if pre_close is None:
            missing.append("pre_event_close")
        if atr14_p is None:
            missing.append("atr_14")

        # Intraday VWAP strictly <= cutoff and never on date_only timestamps
        vwap: float | None = None
        vwap_delta: float | None = None
        data_gran: Literal["intraday_1m", "intraday_5m", "intraday_15m", "daily_only"] = (
            "daily_only"
        )
        ibars = [
            b for b in (self._intraday.get(sym) or []) if pub_utc <= _ensure_utc(b.ts_utc) <= cutoff
        ]
        if ibars and event.timestamp_precision != "date_only":
            tf = ibars[0].timeframe
            data_gran = f"intraday_{tf}"  # type: ignore[assignment]
            tot_v = sum(b.volume for b in ibars if b.volume > 0)
            if tot_v > 0:
                vwap = round(
                    sum(((b.high + b.low + b.close) / 3.0) * b.volume for b in ibars) / tot_v, 4
                )
                last_c = ibars[-1].close
                price = last_c
                vwap_delta = _pct(last_c, vwap)
        else:
            missing.append("intraday_bars")

        # Benchmark, sector ETF & cross-asset strictly pre-event moves
        def _prior_ret(target_sym: str, lookback: int) -> float | None:
            tb = [
                b
                for b in self._bars.get(target_sym, [])
                if _ensure_utc(b.timestamp) <= cutoff and b.timestamp.date() < effective_day
            ]
            if len(tb) <= lookback:
                return None
            r = _pct(tb[-1].close, tb[-(lookback + 1)].close)
            return round(r, 3) if r is not None else None

        bench_1d = _prior_ret(bench, 1)
        bench_5d = _prior_ret(bench, 5)
        sec_5d = _prior_ret(sector_etf, 5) if sector_etf else None
        cross_pre: dict[str, float] = {}
        for cm_sym in (bench, "^NSEI", "SPY", "GC=F", "CL=F", "EURUSD=X", "USDINR=X"):
            if cm_sym == sym:
                continue
            r5 = _prior_ret(cm_sym, 5)
            if r5 is not None:
                cross_pre[cm_sym] = r5

        # Competing events within +/-24h strictly <= cutoff
        competing: list[str] = []
        if all_events:
            for other in all_events:
                if other.event_id == event.event_id or other.is_duplicate_alias:
                    continue
                opub = _ensure_utc(other.published_at)
                if opub > cutoff:
                    continue
                if abs((opub - pub_utc).total_seconds()) <= 86_400:
                    if other.primary_symbol == sym or (sym in other.affected_symbols):
                        competing.append(other.event_id)

        conf_state, conf_notes = classify_market_confirmation(
            gap_pct=round(gap_pct, 3) if gap_pct is not None else None,
            intraday_change_pct=round(intraday_chg, 3) if intraday_chg is not None else None,
            pre_event_drift_5d_pct=round(pre_drift, 3) if pre_drift is not None else None,
            relative_volume_20d=rel_vol,
            vwap_delta_pct=round(vwap_delta, 3) if vwap_delta is not None else None,
            has_competing_events=bool(competing),
            has_intraday_bars=(data_gran != "daily_only"),
            timestamp_precision=event.timestamp_precision,
        )

        return MarketContextSnapshot(
            as_of=cutoff,
            symbol=sym,
            market=event.primary_market,
            benchmark_symbol=bench,
            sector_etf_symbol=sector_etf,
            data_granularity=data_gran,
            price=round(price, 4) if price is not None else None,
            pre_event_close=round(pre_close, 4) if pre_close is not None else None,
            gap_pct=round(gap_pct, 3) if gap_pct is not None else None,
            intraday_change_pct=round(intraday_chg, 3) if intraday_chg is not None else None,
            pre_event_drift_5d_pct=round(pre_drift, 3) if pre_drift is not None else None,
            volume=vol,
            relative_volume_20d=rel_vol,
            vwap=vwap,
            vwap_delta_pct=round(vwap_delta, 3) if vwap_delta is not None else None,
            atr_14=atr14_abs,
            atr_14_pct=atr14_p,
            realized_vol_20d_pct=rvol_20d_pct,
            benchmark_ret_1d_pct=bench_1d,
            benchmark_ret_5d_pct=bench_5d,
            sector_etf_ret_5d_pct=sec_5d,
            spread_proxy_bps=spread_bps,
            cross_asset_pre_moves_5d=cross_pre,
            competing_event_ids=competing[:10],
            session_phase=phase,
            event_published_at=pub_utc.isoformat(),
            first_tradable_session=first_tradable_session,
            reaction_start_utc=reaction_start_utc,
            confirmation_state=conf_state,
            confirmation_notes=conf_notes,
            missing_fields=missing,
        )


def capture_intraday_window(
    store: NewsTradingStore,
    symbol: str,
    *,
    timeframe: Literal["5m", "15m"] = "15m",
    lookback_days: int = 5,
) -> int:
    """Capture recent event-window intraday bars from Yahoo into nt_intraday_bars.

    Gracefully returns 0 when free intraday history is unavailable.
    """
    end = datetime.now(UTC)
    start = end - timedelta(days=max(1, min(lookback_days, 59)))
    try:
        df = yf.download(
            symbol,
            start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=timeframe,
            progress=False,
            auto_adjust=True,
        )
    except Exception:
        return 0
    if df is None or df.empty:
        return 0
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    records: list[IntradayBarRecord] = []
    for ts, row in df.iterrows():
        try:
            o, h, lo, c = (
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
            )
            v = float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0
        except Exception:
            continue
        if not all(math.isfinite(x) for x in (o, h, lo, c, v)) or min(o, h, lo, c) <= 0 or v < 0:
            continue
        dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.fromisoformat(str(ts))
        dt_utc = _ensure_utc(dt)
        records.append(
            IntradayBarRecord(
                symbol=symbol,
                timeframe=timeframe,
                ts_utc=dt_utc,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=v,
                source="yahoo",
            )
        )
    return store.save_intraday_bars(records)


BLOCKING_CONFIRMATION_STATES: frozenset[MarketConfirmationState] = frozenset(
    {"failed_gap", "fading_reaction", "already_priced_in", "conflicting_behaviour"}
)


def _fresh_snapshot_hash(
    parent_thesis: EventTradeThesis,
    market_ctx: MarketContextSnapshot,
    checked_at: datetime,
) -> str:
    payload = {
        "parent_thesis_id": parent_thesis.thesis_id,
        "event_id": parent_thesis.event_id,
        "checked_at": checked_at.isoformat(),
        "market_ctx": market_ctx.model_dump(mode="json"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[
        :16
    ]


def evaluate_confirmation_transition(
    event: NewsEventRecord,
    parent_thesis: EventTradeThesis,
    fresh_ctx: MarketContextSnapshot | None,
    *,
    now_utc: datetime | None = None,
    max_context_age_seconds: float = 3600.0,
    require_intraday: bool = False,
    exhaustion_atr_mult: float = 2.5,
) -> ConfirmationCheckResult:
    """Evaluate whether a WAIT_FOR_CONFIRMATION thesis qualifies to transition.

    NEVER mutates ``parent_thesis``. When confirmation passes or fails terminally,
    returns a brand-new immutable ``EventTradeThesis`` (linked via ``parent_thesis_id``)
    with fresh evidence snapshot and timestamp so a fresh committee review is required.
    """
    now = _ensure_utc(now_utc or datetime.now(UTC))
    if parent_thesis.entry_recommendation != "WAIT_FOR_CONFIRMATION":
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="invalidated_abstain",
            reasons=[
                f"Thesis entry_recommendation is {parent_thesis.entry_recommendation!r}, "
                "not WAIT_FOR_CONFIRMATION."
            ],
            evidence_snapshot_hash=parent_thesis.evidence_snapshot_hash,
            checked_at=now,
        )

    if fresh_ctx is None or fresh_ctx.price is None or fresh_ctx.pre_event_close is None:
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="insufficient_data",
            confirmation_state="insufficient_evidence",
            reasons=["Missing fresh price or pre-event close context."],
            evidence_snapshot_hash=parent_thesis.evidence_snapshot_hash,
            checked_at=now,
        )

    snap_hash = _fresh_snapshot_hash(parent_thesis, fresh_ctx, now)
    ctx_age_s = (now - _ensure_utc(fresh_ctx.as_of)).total_seconds()
    if ctx_age_s > max_context_age_seconds:
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="stale_data",
            confirmation_state=fresh_ctx.confirmation_state,
            reasons=[
                f"Market context is stale ({ctx_age_s:.0f}s > max {max_context_age_seconds:.0f}s)."
            ],
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    if ctx_age_s < -60.0:
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="stale_data",
            confirmation_state=fresh_ctx.confirmation_state,
            reasons=["Market context timestamp is in the future relative to check time."],
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    # Never claim intraday confirmation from date_only events or daily-only bars
    if require_intraday and (
        event.timestamp_precision == "date_only" or fresh_ctx.data_granularity == "daily_only"
    ):
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="insufficient_data",
            confirmation_state=fresh_ctx.confirmation_state,
            reasons=[
                "Intraday confirmation required, but timestamp is date_only or bars are daily_only."
            ],
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    if "incomplete_daily_bar_eod_withheld" in fresh_ctx.missing_fields and (
        fresh_ctx.data_granularity == "daily_only"
    ):
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="insufficient_data",
            confirmation_state="insufficient_evidence",
            reasons=["Daily session incomplete and no intraday bars available."],
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    state = fresh_ctx.confirmation_state
    total_move = (fresh_ctx.gap_pct or 0.0) + (fresh_ctx.intraday_change_pct or 0.0)
    is_long = parent_thesis.direction_decision == "long"

    def _child_thesis(
        *,
        rec: Literal["ENTER_NOW", "ABSTAIN"],
        direction: Literal["long", "short", "abstain"],
        note: str,
        abstain_reason: str | None = None,
    ) -> EventTradeThesis:
        return parent_thesis.model_copy(
            deep=True,
            update={
                "thesis_id": f"th_{uuid.uuid4().hex[:12]}",
                "parent_thesis_id": parent_thesis.thesis_id,
                "thesis_version": parent_thesis.thesis_version + 1,
                "entry_recommendation": rec,
                "direction_decision": direction,
                "market_context": fresh_ctx.model_copy(deep=True),
                "decision_timestamp": now,
                "evidence_snapshot_hash": snap_hash,
                "confirmation_transition_note": note,
                "abstain_reason": abstain_reason,
                "tier_used": "abstained" if rec == "ABSTAIN" else parent_thesis.tier_used,
            },
        )

    # Hard invalidation on adverse/contradicting confirmation states
    if state in BLOCKING_CONFIRMATION_STATES:
        reason = f"Confirmation invalidated by market state {state!r}."
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="invalidated_abstain",
            confirmation_state=state,
            reasons=[reason, *fresh_ctx.confirmation_notes],
            new_thesis=_child_thesis(
                rec="ABSTAIN",
                direction="abstain",
                note=reason,
                abstain_reason=reason,
            ),
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    if state == "insufficient_evidence":
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="insufficient_data",
            confirmation_state=state,
            reasons=fresh_ctx.confirmation_notes or ["Insufficient evidence for confirmation."],
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    # Directional alignment check
    if (is_long and total_move <= 0.0) or (not is_long and total_move >= 0.0):
        reason = (
            f"Observed move ({total_move:+.2f}%) contradicts thesis direction "
            f"{parent_thesis.direction_decision!r}."
        )
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="invalidated_abstain",
            confirmation_state=state,
            reasons=[reason],
            new_thesis=_child_thesis(
                rec="ABSTAIN",
                direction="abstain",
                note=reason,
                abstain_reason=reason,
            ),
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    # Exhaustion check (move already stretched far beyond ATR)
    atr_p = fresh_ctx.atr_14_pct
    if atr_p is not None and atr_p > 0.0 and abs(total_move) >= exhaustion_atr_mult * atr_p:
        reason = (
            f"Potential exhaustion: move {total_move:+.2f}% exceeds "
            f"{exhaustion_atr_mult:.1f}x ATR ({atr_p:.2f}%)."
        )
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="invalidated_abstain",
            confirmation_state=state,
            reasons=[reason],
            new_thesis=_child_thesis(
                rec="ABSTAIN",
                direction="abstain",
                note=reason,
                abstain_reason=reason,
            ),
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    if state in ("strong_confirmed_move", "delayed_reaction"):
        note = (
            f"Confirmed transition from {parent_thesis.thesis_id} via {state!r} "
            f"(move={total_move:+.2f}%, granularity={fresh_ctx.data_granularity}). "
            "Fresh Four-AI committee review required before any proposal."
        )
        child = _child_thesis(
            rec="ENTER_NOW",
            direction=parent_thesis.direction_decision,
            note=note,
        )
        return ConfirmationCheckResult(
            parent_thesis_id=parent_thesis.thesis_id,
            event_id=event.event_id,
            outcome="confirmed_enter_now",
            confirmation_state=state,
            reasons=[note, *fresh_ctx.confirmation_notes],
            new_thesis=child,
            evidence_snapshot_hash=snap_hash,
            checked_at=now,
        )

    return ConfirmationCheckResult(
        parent_thesis_id=parent_thesis.thesis_id,
        event_id=event.event_id,
        outcome="still_waiting",
        confirmation_state=state,
        reasons=["Confirmation criteria not yet met; continue monitoring."],
        evidence_snapshot_hash=snap_hash,
        checked_at=now,
    )
