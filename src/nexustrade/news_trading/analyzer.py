"""Historical event reaction analyzer and outcome-aware causal analogue retrieval."""

from __future__ import annotations

import math
import uuid
from collections import Counter
from datetime import UTC, date, datetime
from statistics import mean
from zoneinfo import ZoneInfo

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.entities import (
    BENCHMARK_FOR_MARKET as _BENCHMARK_MAP,
)
from nexustrade.news_trading.entities import (
    SECTOR_FOR_SYMBOL,
    title_similarity,
)
from nexustrade.news_trading.models import (
    AnalogueEvidenceSummary,
    AnalogueItem,
    EventReactionRecord,
    HorizonDistribution,
    IntradayBarRecord,
    MarketType,
    NewsEventRecord,
    ReactionType,
    SessionPhase,
)

_IST = ZoneInfo("Asia/Kolkata")
_NY = ZoneInfo("America/New_York")


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def classify_market_session(
    dt: datetime,
    market: MarketType,
) -> tuple[SessionPhase, date, bool]:
    """Classify timestamp into (session_phase, local_session_date, after_close).

    Uses exchange-aware local timezones:
      - NSE / india_equity: 09:15-15:30 IST (Asia/Kolkata).
      - US equities:        09:30-16:00 America/New_York (DST-aware EST/EDT).
      - Continuous proxies (precious_metals, commodities, forex, rates): UTC proxy.
    Releases at or after exchange close map to ``after_market`` so daily bar
    alignment advances to the strictly next trading session.
    """
    utc_dt = _ensure_utc(dt)
    if market == MarketType.INDIA_EQUITY:
        local = utc_dt.astimezone(_IST)
        hm = (local.hour, local.minute)
        if hm < (9, 15):
            return "pre_market", local.date(), False
        if hm < (15, 30):
            return "regular_session", local.date(), False
        return "after_market", local.date(), True

    if market == MarketType.US_EQUITY:
        local = utc_dt.astimezone(_NY)
        hm = (local.hour, local.minute)
        if hm < (9, 30):
            return "pre_market", local.date(), False
        if hm < (16, 0):
            return "regular_session", local.date(), False
        return "after_market", local.date(), True

    after_close = utc_dt.hour >= 21
    return ("after_market" if after_close else "regular_session"), utc_dt.date(), after_close


def _find_first_bar_after(
    bars: list[OHLCV],
    dt: datetime,
    market: MarketType = MarketType.US_EQUITY,
) -> tuple[int | None, SessionPhase]:
    """Index of the first reaction bar using exchange-aware DST/IST session close."""
    phase, local_date, after_close = classify_market_session(dt, market)
    for i, b in enumerate(bars):
        bd = b.timestamp.date()
        if after_close and bd > local_date:
            return i, phase
        if not after_close and bd >= local_date:
            return i, phase
    return None, phase


def _pct(new_val: float, old_val: float) -> float | None:
    if old_val <= 0 or not math.isfinite(new_val) or not math.isfinite(old_val):
        return None
    return ((new_val - old_val) / old_val) * 100.0


def _atr_pct(prior_bars: list[OHLCV], period: int = 14) -> float | None:
    if len(prior_bars) < period + 1:
        return None
    tail = prior_bars[-(period + 1) :]
    trs = [
        max(
            tail[i].high - tail[i].low,
            abs(tail[i].high - tail[i - 1].close),
            abs(tail[i].low - tail[i - 1].close),
        )
        for i in range(1, len(tail))
    ]
    last_close = tail[-1].close
    if not trs or last_close <= 0:
        return None
    return round((sum(trs) / len(trs)) / last_close * 100.0, 3)


def _realized_vol_pct(prior_bars: list[OHLCV], period: int = 20) -> float | None:
    if len(prior_bars) < period + 1:
        return None
    closes = [b.close for b in prior_bars[-(period + 1) :] if b.close > 0]
    if len(closes) < period + 1:
        return None
    rets = [(closes[i] / closes[i - 1]) - 1.0 for i in range(1, len(closes))]
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / max(len(rets) - 1, 1)
    return round(math.sqrt(var) * math.sqrt(252.0) * 100.0, 3)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def classify_reaction(
    pre_drift_5d: float | None,
    immediate: float | None,
    ret_5d: float | None,
) -> ReactionType:
    if immediate is None and ret_5d is None:
        return "insufficient_data"
    r0 = immediate or 0.0
    r5 = ret_5d or 0.0
    pre = pre_drift_5d or 0.0
    if abs(pre) >= 3.0 and (pre * r5 <= 0 or abs(r5) < 0.75):
        return "already_priced_in"
    if abs(r0) < 0.3 and abs(r5) < 1.0:
        return "muted"
    if abs(r0) >= 0.3 and (r0 * r5) > 0 and abs(r5) > abs(r0) + 0.3:
        return "continuation"
    if abs(r0) >= 0.3 and (r0 * r5) < 0 and abs(r5 - r0) >= 0.5:
        return "reversal"
    return "mixed"


class EventReactionAnalyzer:
    """Measures price, volume, volatility, abnormal, and optional intraday reactions."""

    def __init__(
        self,
        bars_by_symbol: dict[str, list[OHLCV]],
        intraday_by_symbol: dict[str, list[IntradayBarRecord]] | None = None,
    ) -> None:
        self._bars = bars_by_symbol
        self._intraday = intraday_by_symbol or {}
        self._date_index: dict[str, dict[object, int]] = {}
        for sym, blist in bars_by_symbol.items():
            self._date_index[sym] = {b.timestamp.date(): i for i, b in enumerate(blist)}

    def _compute_intraday_metrics(
        self,
        sym: str,
        published_at: datetime,
        timestamp_precision: str,
    ) -> tuple[float | None, float | None, float | None, str]:
        """Return (ret_15m, ret_1h, vwap_delta_pct, data_granularity).

        NEVER claims intraday precision for date_only timestamps or missing bars.
        """
        if timestamp_precision == "date_only":
            return None, None, None, "daily_only"
        ibars = self._intraday.get(sym) or []
        if not ibars:
            return None, None, None, "daily_only"
        pub_utc = _ensure_utc(published_at)
        after = sorted(
            [b for b in ibars if _ensure_utc(b.ts_utc) >= pub_utc], key=lambda b: b.ts_utc
        )
        if not after:
            return None, None, None, "daily_only"
        tf = after[0].timeframe
        gran = f"intraday_{tf}"
        base_px = after[0].open
        if base_px <= 0:
            return None, None, None, "daily_only"
        r15: float | None = None
        r1h: float | None = None
        for b in after:
            dt_min = (_ensure_utc(b.ts_utc) - pub_utc).total_seconds() / 60.0
            if r15 is None and dt_min >= 15.0:
                r15 = _pct(b.close, base_px)
            if r1h is None and dt_min >= 60.0:
                r1h = _pct(b.close, base_px)
                break
        window = after[:12]
        tot_vol = sum(b.volume for b in window if b.volume > 0)
        vwap_delta: float | None = None
        if tot_vol > 0:
            vwap = sum(((b.high + b.low + b.close) / 3.0) * b.volume for b in window) / tot_vol
            vwap_delta = _pct(window[-1].close, vwap)
        return (
            round(r15, 3) if r15 is not None else None,
            round(r1h, 3) if r1h is not None else None,
            round(vwap_delta, 3) if vwap_delta is not None else None,
            gran,
        )

    def analyze_event(
        self,
        event: NewsEventRecord,
        symbol: str | None = None,
    ) -> EventReactionRecord | None:
        sym = symbol or event.primary_symbol
        if not sym or sym not in self._bars:
            return None
        bars = self._bars[sym]
        if len(bars) < 25:
            return None
        idx, session_phase = _find_first_bar_after(bars, event.published_at, event.primary_market)
        if idx is None or idx < 1:
            return None

        pre_bar = bars[idx - 1]
        ev_bar = bars[idx]
        pre_close = pre_bar.close
        if pre_close <= 0:
            return None

        pre_drift_5d = _pct(pre_close, bars[idx - 6].close) if idx >= 6 else None
        gap_pct = _pct(ev_bar.open, pre_close)
        immediate = gap_pct
        intraday = _pct(ev_bar.close, ev_bar.open)
        eos = _pct(ev_bar.close, pre_close)
        next_sess = _pct(bars[idx + 1].close, pre_close) if idx + 1 < len(bars) else None
        ret_1d = eos
        ret_3d = _pct(bars[idx + 3].close, pre_close) if idx + 3 < len(bars) else None
        ret_5d = _pct(bars[idx + 5].close, pre_close) if idx + 5 < len(bars) else None
        ret_10d = _pct(bars[idx + 10].close, pre_close) if idx + 10 < len(bars) else None
        ret_20d = _pct(bars[idx + 20].close, pre_close) if idx + 20 < len(bars) else None

        # Pre-event 20-bar baseline strictly BEFORE the event bar (no lookahead).
        base_start = max(0, idx - 20)
        base_bars = bars[base_start:idx]
        avg_vol = sum(b.volume for b in base_bars) / len(base_bars) if base_bars else 0.0
        vol_ratio = (ev_bar.volume / avg_vol) if avg_vol > 0 else None
        avg_rng = (
            sum((b.high - b.low) / b.close for b in base_bars if b.close > 0) / len(base_bars)
            if base_bars
            else 0.0
        )
        ev_rng = (ev_bar.high - ev_bar.low) / ev_bar.close if ev_bar.close > 0 else 0.0
        volatility_ratio = (ev_rng / avg_rng) if avg_rng > 0 else None
        atr14 = _atr_pct(bars[:idx], 14)
        pre_vol = _realized_vol_pct(bars[:idx], 20)

        r15, r1h, vwap_delta, gran = self._compute_intraday_metrics(
            sym, event.published_at, event.timestamp_precision
        )

        # Benchmark-adjusted abnormal returns & cross-market moves.
        bench = _BENCHMARK_MAP.get(event.primary_market, "SPY")
        cross_pre_moves: dict[str, float] = {}
        cross_moves: dict[str, float] = {}
        abnormal_1d = abnormal_5d = abnormal_10d = abnormal_20d = None
        ev_date = ev_bar.timestamp.date()
        for cm_sym in (bench, "^NSEI", "SPY", "GC=F", "EURUSD=X", "CL=F"):
            if cm_sym == sym or cm_sym not in self._bars:
                continue
            cm_bars = self._bars[cm_sym]
            cm_idx = self._date_index[cm_sym].get(ev_date)
            if cm_idx is None:
                continue
            if cm_idx >= 6 and cm_sym not in cross_pre_moves:
                pre_mv = _pct(cm_bars[cm_idx - 1].close, cm_bars[cm_idx - 6].close)
                if pre_mv is not None:
                    cross_pre_moves[cm_sym] = round(pre_mv, 3)
            if cm_idx >= 1 and cm_idx + 5 < len(cm_bars) and cm_sym not in cross_moves:
                mv = _pct(cm_bars[cm_idx + 5].close, cm_bars[cm_idx - 1].close)
                if mv is not None:
                    cross_moves[cm_sym] = round(mv, 3)
            if cm_sym == bench and cm_idx >= 1:
                b1 = _pct(cm_bars[cm_idx].close, cm_bars[cm_idx - 1].close)
                if ret_1d is not None and b1 is not None:
                    abnormal_1d = round(ret_1d - b1, 3)
                if ret_5d is not None and cm_idx + 5 < len(cm_bars):
                    b5 = _pct(cm_bars[cm_idx + 5].close, cm_bars[cm_idx - 1].close)
                    if b5 is not None:
                        abnormal_5d = round(ret_5d - b5, 3)
                if ret_10d is not None and cm_idx + 10 < len(cm_bars):
                    b10 = _pct(cm_bars[cm_idx + 10].close, cm_bars[cm_idx - 1].close)
                    if b10 is not None:
                        abnormal_10d = round(ret_10d - b10, 3)
                if ret_20d is not None and cm_idx + 20 < len(cm_bars):
                    b20 = _pct(cm_bars[cm_idx + 20].close, cm_bars[cm_idx - 1].close)
                    if b20 is not None:
                        abnormal_20d = round(ret_20d - b20, 3)

        rtype = classify_reaction(pre_drift_5d, immediate, ret_5d)
        return EventReactionRecord(
            reaction_id=f"rxn_{uuid.uuid4().hex[:12]}",
            event_id=event.event_id,
            symbol=sym,
            market=event.primary_market,
            benchmark_symbol=bench,
            event_bar_date=ev_date.isoformat(),
            session_phase=session_phase,
            reaction_start_utc=_ensure_utc(ev_bar.timestamp).isoformat(),
            first_tradable_session=ev_date.isoformat(),
            data_granularity=gran,  # type: ignore[arg-type]
            pre_event_close=pre_close,
            entry_open=ev_bar.open,
            gap_pct=round(gap_pct, 3) if gap_pct is not None else None,
            pre_event_drift_5d_pct=round(pre_drift_5d, 3) if pre_drift_5d is not None else None,
            pre_event_volatility_pct=pre_vol,
            atr_14_pct=atr14,
            immediate_return_pct=round(immediate, 3) if immediate is not None else None,
            intraday_return_pct=round(intraday, 3) if intraday is not None else None,
            end_of_session_return_pct=round(eos, 3) if eos is not None else None,
            next_session_return_pct=round(next_sess, 3) if next_sess is not None else None,
            vwap_delta_pct=vwap_delta,
            ret_15m_pct=r15,
            ret_1h_pct=r1h,
            ret_1d_pct=round(ret_1d, 3) if ret_1d is not None else None,
            ret_3d_pct=round(ret_3d, 3) if ret_3d is not None else None,
            ret_5d_pct=round(ret_5d, 3) if ret_5d is not None else None,
            ret_10d_pct=round(ret_10d, 3) if ret_10d is not None else None,
            ret_20d_pct=round(ret_20d, 3) if ret_20d is not None else None,
            abnormal_ret_1d_pct=abnormal_1d,
            abnormal_ret_5d_pct=abnormal_5d,
            abnormal_ret_10d_pct=abnormal_10d,
            abnormal_ret_20d_pct=abnormal_20d,
            volume_ratio_20d=round(vol_ratio, 3) if vol_ratio is not None else None,
            volatility_ratio=round(volatility_ratio, 3) if volatility_ratio is not None else None,
            cross_market_pre_moves_5d=cross_pre_moves,
            cross_market_moves_5d=cross_moves,
            reaction_type=rtype,
            measured_at=datetime.now(UTC),
        )


def _analogue_similarity(
    target: NewsEventRecord,
    cand: NewsEventRecord,
    *,
    target_pre_drift: float | None = None,
    cand_rxn: EventReactionRecord | None = None,
) -> float:
    """Multi-factor similarity score (event type, entity, surprise magnitude, regime, text)."""
    score = 0.0
    if cand.category == target.category:
        score += 3.0
    if cand.primary_market == target.primary_market:
        score += 1.5
    if target.primary_symbol and cand.primary_symbol == target.primary_symbol:
        score += 2.5
    elif (
        target.primary_symbol
        and cand.primary_symbol
        and SECTOR_FOR_SYMBOL.get(target.primary_symbol)
        and SECTOR_FOR_SYMBOL.get(target.primary_symbol)
        == SECTOR_FOR_SYMBOL.get(cand.primary_symbol)
    ):
        score += 1.2

    # Earnings surprise sign + magnitude proximity (not just sign!)
    if target.numeric_surprise_pct is not None and cand.numeric_surprise_pct is not None:
        t_s, c_s = target.numeric_surprise_pct, cand.numeric_surprise_pct
        if t_s * c_s > 0:
            score += 1.5
            diff = abs(abs(t_s) - abs(c_s))
            if diff <= 3.0:
                score += 1.5
            elif diff <= 8.0:
                score += 0.8
        else:
            score -= 0.5

    # Pre-event drift similarity when known strictly prior to release
    if (
        target_pre_drift is not None
        and cand_rxn is not None
        and cand_rxn.pre_event_drift_5d_pct is not None
    ):
        d_diff = abs(target_pre_drift - cand_rxn.pre_event_drift_5d_pct)
        if d_diff <= 2.0:
            score += 1.0
        elif d_diff <= 5.0:
            score += 0.4

    # Headline semantic overlap bonus
    score += min(2.0, title_similarity(target.title, cand.title) * 2.5)
    return round(score, 3)


def find_historical_analogues(
    target: NewsEventRecord,
    all_events: list[NewsEventRecord],
    *,
    max_analogues: int = 5,
) -> list[NewsEventRecord]:
    """Return strictly prior historical analogue events (backward-compatible helper)."""
    candidates: list[tuple[float, NewsEventRecord]] = []
    target_pub = _ensure_utc(target.published_at)
    for ev in all_events:
        if ev.event_id == target.event_id or _ensure_utc(ev.published_at) >= target_pub:
            continue
        if ev.is_duplicate_alias:
            continue
        sc = _analogue_similarity(target, ev)
        if sc >= 3.0:
            candidates.append((sc, ev))
    candidates.sort(key=lambda item: (item[0], item[1].published_at), reverse=True)
    return [ev for _, ev in candidates[:max_analogues]]


def _build_horizon_dist(horizon: str, vals: list[float]) -> HorizonDistribution | None:
    if not vals:
        return None
    sv = sorted(vals)
    return HorizonDistribution(
        horizon=horizon,
        count=len(sv),
        mean_pct=round(mean(sv), 3),
        p10_pct=round(_percentile(sv, 0.10), 3),
        p50_pct=round(_percentile(sv, 0.50), 3),
        p90_pct=round(_percentile(sv, 0.90), 3),
        positive_rate_pct=round(sum(1 for v in sv if v > 0.0) / len(sv) * 100.0, 1),
    )


def retrieve_analogue_evidence(
    target: NewsEventRecord,
    all_events: list[NewsEventRecord],
    reactions_by_event: dict[str, EventReactionRecord],
    *,
    target_pre_drift_5d: float | None = None,
    max_analogues: int = 12,
    min_similarity: float = 3.0,
) -> AnalogueEvidenceSummary:
    """Return outcome-aware distributions from strictly prior completed analogues.

    Zero future leakage: excludes any event published at/after target AND excludes
    any analogue reaction whose event bar date is not strictly before target's
    local session date (so overlapping in-flight reactions never leak!).
    """
    target_pub = _ensure_utc(target.published_at)
    _, target_local_d, _ = classify_market_session(target_pub, target.primary_market)
    scored: list[tuple[float, NewsEventRecord, EventReactionRecord | None]] = []

    for ev in all_events:
        if ev.event_id == target.event_id or ev.is_duplicate_alias:
            continue
        if _ensure_utc(ev.published_at) >= target_pub:
            continue
        rxn = reactions_by_event.get(ev.event_id)
        if rxn is not None:
            try:
                rxn_date = date.fromisoformat(rxn.event_bar_date)
                # Ensure historical reaction was actually observable before target decision
                if rxn_date >= target_local_d:
                    rxn = None
            except ValueError:
                rxn = None
        sc = _analogue_similarity(target, ev, target_pre_drift=target_pre_drift_5d, cand_rxn=rxn)
        if sc >= min_similarity:
            scored.append((sc, ev, rxn))

    scored.sort(key=lambda item: (item[0], item[1].published_at), reverse=True)
    chosen = scored[:max_analogues]

    items: list[AnalogueItem] = []
    horizon_buckets: dict[str, list[float]] = {
        k: [] for k in ("15m", "1h", "1d", "3d", "5d", "10d", "20d", "abnormal_5d")
    }
    gaps: list[float] = []
    vols: list[float] = []
    rtypes: Counter[str] = Counter()
    with_outcomes = 0

    for sc, ev, rxn in chosen:
        if rxn is not None:
            with_outcomes += 1
            rtypes[rxn.reaction_type] += 1
            if rxn.gap_pct is not None:
                gaps.append(rxn.gap_pct)
            if rxn.volume_ratio_20d is not None:
                vols.append(rxn.volume_ratio_20d)
            for label, val in (
                ("15m", rxn.ret_15m_pct),
                ("1h", rxn.ret_1h_pct),
                ("1d", rxn.ret_1d_pct),
                ("3d", rxn.ret_3d_pct),
                ("5d", rxn.ret_5d_pct),
                ("10d", rxn.ret_10d_pct),
                ("20d", rxn.ret_20d_pct),
                ("abnormal_5d", rxn.abnormal_ret_5d_pct),
            ):
                if val is not None:
                    horizon_buckets[label].append(val)

        items.append(
            AnalogueItem(
                event_id=ev.event_id,
                published_at=ev.published_at.date().isoformat(),
                symbol=ev.primary_symbol,
                category=ev.category.value,
                title=ev.title[:160],
                similarity_score=sc,
                surprise_pct=ev.numeric_surprise_pct,
                pre_drift_5d_pct=rxn.pre_event_drift_5d_pct if rxn else None,
                gap_pct=rxn.gap_pct if rxn else None,
                ret_1d_pct=rxn.ret_1d_pct if rxn else None,
                ret_5d_pct=rxn.ret_5d_pct if rxn else None,
                ret_10d_pct=rxn.ret_10d_pct if rxn else None,
                ret_20d_pct=rxn.ret_20d_pct if rxn else None,
                abnormal_ret_5d_pct=rxn.abnormal_ret_5d_pct if rxn else None,
                volume_ratio_20d=rxn.volume_ratio_20d if rxn else None,
                reaction_type=rxn.reaction_type if rxn else "insufficient_data",
            )
        )

    horizon_stats: dict[str, HorizonDistribution] = {}
    for h_key, vals in horizon_buckets.items():
        dist = _build_horizon_dist(h_key, vals)
        if dist is not None:
            horizon_stats[h_key] = dist

    def _rate(key: str) -> float | None:
        return round(rtypes[key] / with_outcomes * 100.0, 1) if with_outcomes > 0 else None

    has_intraday = ("15m" in horizon_stats) or ("1h" in horizon_stats)
    gran_note = "includes intraday" if has_intraday else "daily bars only — no 15m/1h history"
    coverage = (
        f"{with_outcomes}/{len(chosen)} prior analogues have realized outcomes ({gran_note})."
    )
    unc_note = (
        "Small analogue sample (<5 outcomes): treat distribution as weak prior only."
        if with_outcomes < 5
        else "Empirical analogue spread reflects correlation, not guaranteed future returns."
    )
    return AnalogueEvidenceSummary(
        target_event_id=target.event_id,
        count=len(chosen),
        count_with_outcomes=with_outcomes,
        horizon_stats=horizon_stats,
        continuation_rate_pct=_rate("continuation"),
        reversal_rate_pct=_rate("reversal"),
        already_priced_in_rate_pct=_rate("already_priced_in"),
        muted_rate_pct=_rate("muted"),
        avg_gap_pct=round(mean(gaps), 3) if gaps else None,
        avg_volume_ratio_20d=round(mean(vols), 3) if vols else None,
        analogues=items,
        regime_match_note=(
            "Matched on category, market, symbol/sector, surprise magnitude, and pre-event drift."
        ),
        data_coverage_note=coverage,
        uncertainty_note=unc_note,
    )
