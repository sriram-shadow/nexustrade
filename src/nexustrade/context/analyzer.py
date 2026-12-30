"""Deterministic Phase 6 Market Context & Regime Detection Analyzer."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from nexustrade.context.models import (
    ContextConfig,
    MarketStructureBias,
    MarketStructureSummary,
    MomentumState,
    MTFAlignmentStatus,
    MultiMarketContextResult,
    RejectedCandidate,
    RejectionReason,
    StrategyCategory,
    StrategySuitability,
    SwingPoint,
    SymbolMarketContext,
    TimeframeContext,
    TrendDirection,
    TrendRegime,
    VolatilityRegime,
    VolumeContext,
)
from nexustrade.context.validation import validate_and_filter_closed_bars
from nexustrade.core.models import OHLCV
from nexustrade.indicators import (
    IndicatorEngine,
    IndicatorSpec,
    detect_support_resistance_levels,
)
from nexustrade.strategy.base import TIMEFRAME_SECONDS, timeframe_duration

CONTEXT_SPECS: tuple[IndicatorSpec, ...] = (
    IndicatorSpec("ema", {"period": 9}),
    IndicatorSpec("ema", {"period": 21}),
    IndicatorSpec("ema", {"period": 50}),
    IndicatorSpec("adx", {"period": 14}),
    IndicatorSpec("atr", {"period": 14}),
    IndicatorSpec("rsi", {"period": 14}),
    IndicatorSpec("macd", {"fast": 12, "slow": 26, "signal": 9}),
    IndicatorSpec("roc", {"period": 10}),
    IndicatorSpec("volume_ratio", {"period": 20}),
)

_STRATEGY_CATEGORIES: dict[str, StrategyCategory] = {
    "ema_crossover": StrategyCategory.TREND_FOLLOWING,
    "sma_crossover": StrategyCategory.TREND_FOLLOWING,
    "macd_crossover": StrategyCategory.TREND_FOLLOWING,
    "supertrend": StrategyCategory.TREND_FOLLOWING,
    "trend_following": StrategyCategory.TREND_FOLLOWING,
    "pullback": StrategyCategory.TREND_FOLLOWING,
    "breakout": StrategyCategory.BREAKOUT,
    "volume_breakout": StrategyCategory.BREAKOUT,
    "opening_range_breakout": StrategyCategory.INTRADAY_MOMENTUM,
    "vwap": StrategyCategory.INTRADAY_MOMENTUM,
    "mean_reversion": StrategyCategory.MEAN_REVERSION,
    "rsi": StrategyCategory.MEAN_REVERSION,
    "support_resistance": StrategyCategory.SUPPORT_RESISTANCE,
}


def _finite(val: float | None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def evaluate_strategy_suitability(
    *,
    direction: TrendDirection,
    regime: TrendRegime,
    volatility: VolatilityRegime,
    volume_context: VolumeContext,
    mtf_alignment: MTFAlignmentStatus | None = None,
    strategy_names: Sequence[str] | None = None,
) -> dict[str, StrategySuitability]:
    """Produce deterministic, explainable suitability ratings per strategy type."""
    targets = list(strategy_names or _STRATEGY_CATEGORIES.keys())
    out: dict[str, StrategySuitability] = {}

    pref_dir: str
    if direction == TrendDirection.BULLISH:
        pref_dir = "long"
    elif direction == TrendDirection.BEARISH:
        pref_dir = "short"
    else:
        pref_dir = "both"

    for stype in targets:
        category = _STRATEGY_CATEGORIES.get(stype, StrategyCategory.TREND_FOLLOWING)
        reasons: list[str] = []
        score = 50.0
        suitable = False
        strategy_pref = pref_dir

        if category == StrategyCategory.TREND_FOLLOWING:
            if regime == TrendRegime.TRENDING and direction != TrendDirection.SIDEWAYS:
                score = 82.0
                reasons.append(f"Trending {direction.value} regime aligns with trend-following")
                if volatility == VolatilityRegime.NORMAL:
                    score += 8.0
                    reasons.append("Normal volatility supports clean trend continuation")
                elif volatility == VolatilityRegime.HIGH:
                    score -= 8.0
                    reasons.append("Elevated volatility increases stop-out whipsaw risk")
                suitable = True
            else:
                score = 25.0
                strategy_pref = "none"
                reasons.append(
                    "Ranging/sideways market causes whipsaws for trend-following strategies"
                )
                suitable = False

        elif category == StrategyCategory.BREAKOUT:
            if stype == "volume_breakout" and volume_context == VolumeContext.UNAVAILABLE:
                score = 20.0
                strategy_pref = "none"
                reasons.append(
                    "Volume data unavailable; volume_breakout cannot confirm participation"
                )
                suitable = False
            elif regime == TrendRegime.TRENDING or volatility == VolatilityRegime.HIGH:
                score = 76.0
                reasons.append("Directional expansion / elevated volatility favors breakout setups")
                if stype == "volume_breakout" and volume_context == VolumeContext.HIGH:
                    score += 12.0
                    reasons.append("Above-average volume confirms breakout potential")
                elif stype == "volume_breakout" and volume_context == VolumeContext.LOW:
                    score -= 18.0
                    reasons.append("Low relative volume weakens breakout conviction")
                suitable = score >= 60.0
            elif volatility == VolatilityRegime.LOW:
                score = 65.0
                reasons.append("Volatility compression often precedes range expansion")
                suitable = stype != "volume_breakout" or volume_context != VolumeContext.LOW
            else:
                score = 45.0
                reasons.append("Normal-volatility range provides mixed breakout follow-through")
                suitable = False

        elif category == StrategyCategory.MEAN_REVERSION:
            if regime == TrendRegime.RANGING:
                score = 82.0
                strategy_pref = "both" if direction == TrendDirection.SIDEWAYS else pref_dir
                reasons.append("Ranging market favors mean-reversion toward equilibrium")
                if volatility == VolatilityRegime.HIGH:
                    score -= 20.0
                    reasons.append("High volatility raises breakout risk against mean-reversion")
                suitable = score >= 60.0
            else:
                score = 22.0
                strategy_pref = "none"
                reasons.append(
                    f"Strong {direction.value} trend threatens counter-trend mean-reversion"
                )
                suitable = False

        elif category == StrategyCategory.SUPPORT_RESISTANCE:
            if regime == TrendRegime.RANGING:
                score = 78.0
                strategy_pref = "both"
                reasons.append("Ranging market favors well-defined support/resistance bounces")
                suitable = True
            else:
                score = 64.0
                reasons.append("Trending structure supports S/R breakout & retest continuations")
                suitable = True

        elif category == StrategyCategory.INTRADAY_MOMENTUM:
            if volume_context == VolumeContext.UNAVAILABLE and stype == "vwap":
                score = 25.0
                strategy_pref = "none"
                reasons.append("Volume unavailable; VWAP anchor cannot be calculated reliably")
                suitable = False
            elif volatility == VolatilityRegime.LOW:
                score = 45.0
                reasons.append("Low intraday range limits opening-range/VWAP expansion")
                suitable = False
            else:
                score = 72.0
                reasons.append("Active volatility supports intraday VWAP/ORB execution")
                suitable = True

        # Multi-timeframe alignment adjustments when known
        if mtf_alignment == MTFAlignmentStatus.CONFLICTING:
            score = max(0.0, score - 18.0)
            reasons.append("Conflicting timeframes reduce overall strategy suitability")
            if category in {StrategyCategory.TREND_FOLLOWING, StrategyCategory.BREAKOUT}:
                suitable = False
        elif mtf_alignment in {
            MTFAlignmentStatus.ALIGNED_BULLISH,
            MTFAlignmentStatus.ALIGNED_BEARISH,
        } and category in {StrategyCategory.TREND_FOLLOWING, StrategyCategory.BREAKOUT}:
            score = min(100.0, score + 8.0)
            reasons.append("Aligned multi-timeframe direction reinforces setup")

        score = round(max(0.0, min(100.0, score)), 2)
        out[stype] = StrategySuitability(
            strategy_type=stype,
            category=category,
            suitable=bool(suitable),
            suitability_score=score,
            preferred_direction=strategy_pref,  # type: ignore[arg-type]
            reasons=tuple(reasons),
        )
    return out


class MarketContextAnalyzer:
    """Stateless, closed-candle deterministic market-context & regime analyzer."""

    def __init__(
        self,
        *,
        config: ContextConfig | None = None,
        indicator_engine: IndicatorEngine | None = None,
    ) -> None:
        self._config = config or ContextConfig()
        self._engine = indicator_engine or IndicatorEngine()

    @property
    def config(self) -> ContextConfig:
        return self._config

    def _analyze_structure(
        self,
        bars: Sequence[OHLCV],
        close: float,
    ) -> MarketStructureSummary:
        cfg = self._config
        lookback = min(len(bars), cfg.structure_lookback)
        window = bars[-lookback:]
        pw = cfg.pivot_window

        swing_highs: list[SwingPoint] = []
        swing_lows: list[SwingPoint] = []

        # Strictly causal swing confirmation: center k only confirmed when k + pw closes.
        # Avoid double-counting consecutive plateau bars sharing the exact same extrema.
        if len(window) >= 2 * pw + 1:
            base_offset = len(bars) - len(window)
            for k in range(pw, len(window) - pw):
                seg = window[k - pw : k + pw + 1]
                center = window[k]
                abs_idx = base_offset + k
                if center.high == max(b.high for b in seg):
                    price_hi = round(float(center.high), 6)
                    if not (
                        swing_highs
                        and swing_highs[-1].index == abs_idx - 1
                        and math.isclose(
                            swing_highs[-1].price, price_hi, rel_tol=1e-9, abs_tol=1e-9
                        )
                    ):
                        swing_highs.append(
                            SwingPoint(
                                index=abs_idx,
                                timestamp=center.timestamp,
                                price=price_hi,
                                kind="high",
                            )
                        )
                if center.low == min(b.low for b in seg):
                    price_lo = round(float(center.low), 6)
                    if not (
                        swing_lows
                        and swing_lows[-1].index == abs_idx - 1
                        and math.isclose(swing_lows[-1].price, price_lo, rel_tol=1e-9, abs_tol=1e-9)
                    ):
                        swing_lows.append(
                            SwingPoint(
                                index=abs_idx,
                                timestamp=center.timestamp,
                                price=price_lo,
                                kind="low",
                            )
                        )

        sr = detect_support_resistance_levels(
            bars,
            lookback=max(lookback, 3),
            pivot_window=pw,
            cluster_pct=cfg.cluster_pct,
        )
        supports = [round(float(x), 6) for x in sr["support_levels"]]  # type: ignore[union-attr]
        resistances = [round(float(x), 6) for x in sr["resistance_levels"]]  # type: ignore[union-attr]
        raw_near_sup = sr["nearest_support"]
        raw_near_res = sr["nearest_resistance"]
        near_sup = (
            round(float(raw_near_sup), 6) if isinstance(raw_near_sup, (int, float)) else None
        )
        near_res = (
            round(float(raw_near_res), 6) if isinstance(raw_near_res, (int, float)) else None
        )

        dist_sup = (
            round((close - near_sup) / close * 100.0, 4)
            if (near_sup is not None and close > 0.0)
            else None
        )
        dist_res = (
            round((near_res - close) / close * 100.0, 4)
            if (near_res is not None and close > 0.0)
            else None
        )

        if len(swing_highs) < 2 or len(swing_lows) < 2:
            bias = MarketStructureBias.INSUFFICIENT_DATA
        else:
            h1, h2 = swing_highs[-2].price, swing_highs[-1].price
            l1, l2 = swing_lows[-2].price, swing_lows[-1].price
            tol = cfg.cluster_pct
            hh = h2 > h1 * (1.0 + tol * 0.25)
            hl = l2 > l1 * (1.0 + tol * 0.25)
            lh = h2 < h1 * (1.0 - tol * 0.25)
            ll = l2 < l1 * (1.0 - tol * 0.25)
            flat_h = abs(h2 - h1) / max(h1, 1e-9) <= tol
            flat_l = abs(l2 - l1) / max(l1, 1e-9) <= tol

            if hh and hl:
                bias = MarketStructureBias.HH_HL
            elif lh and ll:
                bias = MarketStructureBias.LH_LL
            elif flat_h and flat_l:
                bias = MarketStructureBias.CONSOLIDATION
            else:
                bias = MarketStructureBias.MIXED

        return MarketStructureSummary(
            bias=bias,
            swing_highs=swing_highs[-6:],
            swing_lows=swing_lows[-6:],
            support_levels=supports[:5],
            resistance_levels=resistances[:5],
            nearest_support=near_sup,
            nearest_resistance=near_res,
            distance_to_support_pct=dist_sup,
            distance_to_resistance_pct=dist_res,
        )

    def analyze_timeframe(
        self,
        bars: Sequence[OHLCV],
        *,
        symbol: str,
        market: str = "us_equity",
        timeframe: str | None = None,
        as_of: datetime | None = None,
        already_validated_closed: bool = False,
    ) -> tuple[TimeframeContext | None, RejectedCandidate | None]:
        """Validate closed candles for one symbol/timeframe and classify context."""
        tf = timeframe or (bars[0].timeframe if bars else "1d")
        as_of_utc = as_of.astimezone(UTC) if as_of is not None else datetime.now(UTC)
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        if already_validated_closed:
            closed = list(bars)
        else:
            closed_opt, rej = validate_and_filter_closed_bars(
                bars,
                symbol=symbol,
                market=market,
                timeframe=tf,
                as_of_utc=as_of_utc,
                min_candles=self._config.min_candles,
                max_stale_age_seconds=self._config.max_stale_age_seconds,
            )
            if rej is not None or closed_opt is None:
                return None, rej
            closed = closed_opt

        res = self._engine.compute(closed, CONTEXT_SPECS)
        last_bar = closed[-1]
        close = float(last_bar.close)

        ema9 = _finite(res.latest("ema_9"))
        ema21 = _finite(res.latest("ema_21"))
        ema50 = _finite(res.latest("ema_50"))
        adx_val = _finite(res.latest("adx"))
        pdi = _finite(res.latest("plus_di"))
        mdi = _finite(res.latest("minus_di"))
        atr_val = _finite(res.latest("atr"))
        rsi_val = _finite(res.latest("rsi"))
        macd_val = _finite(res.latest("macd"))
        macd_sig = _finite(res.latest("macd_signal"))
        macd_hist = _finite(res.latest("macd_histogram"))
        roc_val = _finite(res.latest("roc_10"))
        vol_ratio = _finite(res.latest("volume_ratio_20"))

        atr_pct = (atr_val / close * 100.0) if (atr_val is not None and close > 0.0) else None
        atr_series = [_finite(x) for x in res.series.get("atr", [])]
        valid_prior_atrs = [x for x in atr_series[:-1][-30:] if x is not None and x > 0.0]
        atr_baseline_ratio: float | None = None
        if atr_val is not None and len(valid_prior_atrs) >= 5:
            baseline = sum(valid_prior_atrs) / len(valid_prior_atrs)
            if baseline > 0.0:
                atr_baseline_ratio = atr_val / baseline

        reasons: list[str] = []

        # 1. Structure + Support/Resistance
        structure = self._analyze_structure(closed, close)

        # 2. Volatility Regime (low / normal / high / unavailable)
        if atr_pct is None:
            vol_regime = VolatilityRegime.UNAVAILABLE
            reasons.append("Volatility unavailable (insufficient ATR bars)")
        elif atr_pct >= self._config.high_atr_pct or (
            atr_baseline_ratio is not None and atr_baseline_ratio >= self._config.high_vol_ratio
        ):
            vol_regime = VolatilityRegime.HIGH
            reasons.append(f"High volatility regime (ATR%={atr_pct:.2f}%)")
        elif atr_pct <= self._config.low_atr_pct or (
            atr_baseline_ratio is not None and atr_baseline_ratio <= self._config.low_vol_ratio
        ):
            vol_regime = VolatilityRegime.LOW
            reasons.append(f"Low volatility regime (ATR%={atr_pct:.2f}%)")
        else:
            vol_regime = VolatilityRegime.NORMAL
            reasons.append(f"Normal volatility regime (ATR%={atr_pct:.2f}%)")

        # 3. Momentum State
        if rsi_val is None and macd_hist is None and roc_val is None:
            momentum = MomentumState.UNAVAILABLE
        else:
            bull_votes = 0
            bear_votes = 0
            if rsi_val is not None:
                if rsi_val >= 55.0:
                    bull_votes += 1
                elif rsi_val <= 45.0:
                    bear_votes += 1
            if macd_hist is not None:
                if macd_hist > 1e-12:
                    bull_votes += 1
                elif macd_hist < -1e-12:
                    bear_votes += 1
            if roc_val is not None:
                if roc_val > 0.5:
                    bull_votes += 1
                elif roc_val < -0.5:
                    bear_votes += 1

            if bull_votes > bear_votes and bull_votes >= 2:
                momentum = MomentumState.BULLISH
            elif bear_votes > bull_votes and bear_votes >= 2:
                momentum = MomentumState.BEARISH
            elif bull_votes > 0 and bear_votes == 0:
                momentum = MomentumState.BULLISH
            elif bear_votes > 0 and bull_votes == 0:
                momentum = MomentumState.BEARISH
            else:
                momentum = MomentumState.NEUTRAL

        # 4. Volume / Liquidity Context
        has_positive_vol = any(b.volume > 0.0 for b in closed[-20:])
        if not has_positive_vol or vol_ratio is None:
            vol_ctx = VolumeContext.UNAVAILABLE
        elif vol_ratio >= self._config.high_volume_ratio:
            vol_ctx = VolumeContext.HIGH
            reasons.append(f"High volume participation (ratio={vol_ratio:.2f}x)")
        elif vol_ratio <= self._config.low_volume_ratio:
            vol_ctx = VolumeContext.LOW
            reasons.append(f"Low volume participation (ratio={vol_ratio:.2f}x)")
        else:
            vol_ctx = VolumeContext.NORMAL

        # 5. Trend Direction & Trending vs Ranging Regime
        ema_bull = (
            ema9 is not None
            and ema21 is not None
            and close > ema9
            and ema9 > ema21
            and (ema50 is None or ema21 >= ema50 or close > ema50)
        )
        ema_bear = (
            ema9 is not None
            and ema21 is not None
            and close < ema9
            and ema9 < ema21
            and (ema50 is None or ema21 <= ema50 or close < ema50)
        )

        adx_thresh = self._config.adx_trending_threshold
        if adx_val is not None and adx_val < adx_thresh:
            direction = TrendDirection.SIDEWAYS
            regime = TrendRegime.RANGING
            reasons.append(f"ADX={adx_val:.1f} < {adx_thresh:.1f} indicates ranging conditions")
        elif ema_bull and (pdi is None or mdi is None or pdi >= mdi):
            direction = TrendDirection.BULLISH
            regime = TrendRegime.TRENDING
            reasons.append(
                f"Bullish trend: close ({close:.4f}) > EMA(9) ({ema9:.4f}) > EMA(21) ({ema21:.4f})"
            )
        elif ema_bear and (pdi is None or mdi is None or mdi >= pdi):
            direction = TrendDirection.BEARISH
            regime = TrendRegime.TRENDING
            reasons.append(
                f"Bearish trend: close ({close:.4f}) < EMA(9) ({ema9:.4f}) < EMA(21) ({ema21:.4f})"
            )
        else:
            direction = TrendDirection.SIDEWAYS
            regime = TrendRegime.RANGING
            reasons.append("Mixed moving averages / DI alignment classifies regime as ranging")

        # Structure agreement/conflict note
        if structure.bias == MarketStructureBias.HH_HL and direction == TrendDirection.BULLISH:
            reasons.append("Confirmed higher-highs and higher-lows structure supports uptrend")
        elif structure.bias == MarketStructureBias.LH_LL and direction == TrendDirection.BEARISH:
            reasons.append("Confirmed lower-highs and lower-lows structure supports downtrend")

        # 6. Derived Quality & Clarity Confidence (honest closed-candle metric)
        core_indicators = [ema9, ema21, adx_val, atr_val, rsi_val, macd_hist]
        availability_pts = (
            sum(1 for x in core_indicators if x is not None) / len(core_indicators) * 45.0
        )
        history_pts = min(20.0, len(closed) / max(self._config.min_candles, 1) * 10.0)
        clarity_pts = 0.0
        if regime == TrendRegime.TRENDING:
            clarity_pts += 20.0
            if (direction == TrendDirection.BULLISH and momentum == MomentumState.BULLISH) or (
                direction == TrendDirection.BEARISH and momentum == MomentumState.BEARISH
            ):
                clarity_pts += 15.0
            elif momentum != MomentumState.UNAVAILABLE:
                clarity_pts += 6.0
        else:
            clarity_pts += 18.0
            if structure.bias in {MarketStructureBias.CONSOLIDATION, MarketStructureBias.MIXED}:
                clarity_pts += 12.0
            elif structure.nearest_support is not None and structure.nearest_resistance is not None:
                clarity_pts += 10.0

        quality = round(min(100.0, availability_pts + history_pts + clarity_pts), 2)
        confidence = round(quality / 100.0, 4)

        suitability = evaluate_strategy_suitability(
            direction=direction,
            regime=regime,
            volatility=vol_regime,
            volume_context=vol_ctx,
        )

        metrics: dict[str, float | None] = {
            "ema_9": round(ema9, 6) if ema9 is not None else None,
            "ema_21": round(ema21, 6) if ema21 is not None else None,
            "ema_50": round(ema50, 6) if ema50 is not None else None,
            "adx": round(adx_val, 4) if adx_val is not None else None,
            "plus_di": round(pdi, 4) if pdi is not None else None,
            "minus_di": round(mdi, 4) if mdi is not None else None,
            "rsi": round(rsi_val, 4) if rsi_val is not None else None,
            "macd": round(macd_val, 6) if macd_val is not None else None,
            "macd_signal": round(macd_sig, 6) if macd_sig is not None else None,
            "macd_histogram": round(macd_hist, 6) if macd_hist is not None else None,
            "roc_10": round(roc_val, 4) if roc_val is not None else None,
            "atr": round(atr_val, 6) if atr_val is not None else None,
            "atr_pct": round(atr_pct, 4) if atr_pct is not None else None,
            "atr_baseline_ratio": (
                round(atr_baseline_ratio, 4) if atr_baseline_ratio is not None else None
            ),
            "volume_ratio": round(vol_ratio, 4) if vol_ratio is not None else None,
        }

        closed_at = last_bar.timestamp.astimezone(UTC) + timeframe_duration(tf)
        ctx = TimeframeContext(
            symbol=symbol,
            market=market,
            timeframe=tf,
            as_of=as_of_utc,
            last_bar_timestamp=last_bar.timestamp,
            closed_at=closed_at,
            closed_candles=len(closed),
            close=round(close, 6),
            direction=direction,
            regime=regime,
            volatility=vol_regime,
            momentum=momentum,
            volume_context=vol_ctx,
            structure=structure,
            suitability=suitability,
            quality_score=quality,
            confidence=confidence,
            metrics=metrics,
            reasons=tuple(reasons),
        )
        return ctx, None

    def analyze_symbol(
        self,
        bars_by_timeframe: Mapping[str, Sequence[OHLCV]],
        *,
        symbol: str,
        market: str = "us_equity",
        as_of: datetime | None = None,
        already_validated_closed: bool = False,
        existing_rejections: Mapping[str, RejectedCandidate] | None = None,
    ) -> tuple[SymbolMarketContext | None, list[RejectedCandidate]]:
        """Analyze one symbol across timeframes, computing MTF alignment & conflicts."""
        as_of_utc = as_of.astimezone(UTC) if as_of is not None else datetime.now(UTC)
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        ordered_tfs = sorted(
            [tf for tf in bars_by_timeframe if tf in TIMEFRAME_SECONDS],
            key=lambda tf: TIMEFRAME_SECONDS[tf],
        )
        tf_contexts: dict[str, TimeframeContext] = {}
        rejected_tfs: dict[str, RejectedCandidate] = dict(existing_rejections or {})
        rejected_list: list[RejectedCandidate] = []

        for tf in ordered_tfs:
            ctx, rej = self.analyze_timeframe(
                bars_by_timeframe[tf],
                symbol=symbol,
                market=market,
                timeframe=tf,
                as_of=as_of_utc,
                already_validated_closed=already_validated_closed,
            )
            if rej is not None or ctx is None:
                assert rej is not None
                rejected_tfs[tf] = rej
                rejected_list.append(rej)
            else:
                tf_contexts[tf] = ctx

        if not tf_contexts:
            return None, rejected_list

        valid_tfs = sorted(tf_contexts.keys(), key=lambda tf: TIMEFRAME_SECONDS[tf])
        lower_tf = valid_tfs[0]
        higher_tf = valid_tfs[-1]

        bull_tfs = [tf for tf in valid_tfs if tf_contexts[tf].direction == TrendDirection.BULLISH]
        bear_tfs = [tf for tf in valid_tfs if tf_contexts[tf].direction == TrendDirection.BEARISH]
        side_tfs = [tf for tf in valid_tfs if tf_contexts[tf].direction == TrendDirection.SIDEWAYS]

        conflicts: list[str] = []
        if len(valid_tfs) == 1:
            alignment = MTFAlignmentStatus.SINGLE_TIMEFRAME
            align_score = 70.0
        elif bull_tfs and bear_tfs:
            alignment = MTFAlignmentStatus.CONFLICTING
            for btf in bull_tfs:
                for stf in bear_tfs:
                    conflicts.append(f"{btf}:bullish vs {stf}:bearish")
            align_score = 20.0
        elif bull_tfs and not bear_tfs:
            alignment = MTFAlignmentStatus.ALIGNED_BULLISH
            align_score = 100.0 if not side_tfs else 75.0
            if side_tfs and tf_contexts[higher_tf].direction == TrendDirection.SIDEWAYS:
                conflicts.append(f"{higher_tf}:sideways vs {', '.join(bull_tfs)}:bullish")
                align_score = 60.0
        elif bear_tfs and not bull_tfs:
            alignment = MTFAlignmentStatus.ALIGNED_BEARISH
            align_score = 100.0 if not side_tfs else 75.0
            if side_tfs and tf_contexts[higher_tf].direction == TrendDirection.SIDEWAYS:
                conflicts.append(f"{higher_tf}:sideways vs {', '.join(bear_tfs)}:bearish")
                align_score = 60.0
        else:
            alignment = MTFAlignmentStatus.NEUTRAL
            align_score = 80.0

        # Higher timeframe sets primary context anchor
        anchor = tf_contexts[higher_tf]
        dom_dir = anchor.direction
        dom_reg = anchor.regime
        dom_vol = anchor.volatility

        if any(tf_contexts[tf].volatility == VolatilityRegime.HIGH for tf in valid_tfs):
            dom_vol = VolatilityRegime.HIGH

        summary_reasons: list[str] = [
            f"Primary anchor {higher_tf}: {dom_dir.value}/{dom_reg.value} (vol={dom_vol.value})",
            f"MTF alignment: {alignment.value} (score={align_score:.1f})",
        ]
        if conflicts:
            summary_reasons.append(f"Timeframe conflicts: {'; '.join(conflicts)}")

        suitable = evaluate_strategy_suitability(
            direction=dom_dir,
            regime=dom_reg,
            volatility=dom_vol,
            volume_context=anchor.volume_context,
            mtf_alignment=alignment,
        )

        # Re-evaluate individual timeframe suitabilities with overall MTF alignment context too
        sym_ctx = SymbolMarketContext(
            symbol=symbol,
            market=market,
            as_of=as_of_utc,
            timeframe_contexts=tf_contexts,
            rejected_timeframes=rejected_tfs,
            mtf_alignment=alignment,
            higher_timeframe=higher_tf,
            lower_timeframe=lower_tf,
            dominant_direction=dom_dir,
            dominant_regime=dom_reg,
            dominant_volatility=dom_vol,
            conflicting_timeframes=conflicts,
            alignment_score=align_score,
            suitable_strategies=suitable,
            summary_reasons=tuple(summary_reasons),
        )
        return sym_ctx, rejected_list

    def analyze_watchlist(
        self,
        bars_by_key: Mapping[tuple[str, str], Sequence[OHLCV]],
        *,
        instruments: Sequence[tuple[str, str]],
        timeframes: Sequence[str],
        as_of: datetime | None = None,
    ) -> MultiMarketContextResult:
        """Analyze multiple instruments cleanly with strict per-symbol isolation."""
        now_utc = datetime.now(UTC)
        as_of_utc = as_of.astimezone(UTC) if as_of is not None else now_utc
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        norm_bars: dict[tuple[str, str], Sequence[OHLCV]] = {
            (sym.strip().upper(), tf): seq for (sym, tf), seq in bars_by_key.items()
        }
        symbols_out: dict[str, SymbolMarketContext] = {}
        all_rejected: list[RejectedCandidate] = []
        seen: set[tuple[str, str]] = set()

        for symbol, market in instruments:
            clean_sym = symbol.strip()
            key = (clean_sym.upper(), market)
            if not clean_sym or key in seen:
                continue
            seen.add(key)

            per_sym_bars: dict[str, Sequence[OHLCV]] = {}
            pre_rej: dict[str, RejectedCandidate] = {}
            for tf in timeframes:
                if tf not in TIMEFRAME_SECONDS:
                    rej = RejectedCandidate(
                        symbol=clean_sym,
                        market=market,
                        timeframe=tf,
                        reason_code=RejectionReason.FILTER_EXCLUDED,
                        reason_detail=f"Unsupported timeframe: {tf!r}",
                    )
                    pre_rej[tf] = rej
                    all_rejected.append(rej)
                    continue
                seq = norm_bars.get((clean_sym.upper(), tf))
                if seq is None:
                    rej = RejectedCandidate(
                        symbol=clean_sym,
                        market=market,
                        timeframe=tf,
                        reason_code=RejectionReason.EMPTY_DATA,
                        reason_detail=f"No bars supplied for ({clean_sym}, {tf})",
                    )
                    pre_rej[tf] = rej
                    all_rejected.append(rej)
                else:
                    per_sym_bars[tf] = seq

            sym_ctx, rejs = self.analyze_symbol(
                per_sym_bars,
                symbol=clean_sym,
                market=market,
                as_of=as_of_utc,
                existing_rejections=pre_rej,
            )
            all_rejected.extend(rejs)
            if sym_ctx is not None:
                symbols_out[clean_sym] = sym_ctx

        return MultiMarketContextResult(
            generated_at=now_utc,
            as_of=as_of_utc,
            symbols=symbols_out,
            rejected=all_rejected,
        )
