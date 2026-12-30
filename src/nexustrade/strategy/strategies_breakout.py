"""Breakout, pullback, opening-range, support/resistance, and volume strategies."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC
from typing import Any

from nexustrade.core.models import OHLCV
from nexustrade.indicators import IndicatorResult, IndicatorSpec, detect_support_resistance_levels
from nexustrade.strategy.base import (
    BaseStrategy,
    StrategyAction,
    StrategySignal,
    StrategyState,
    is_finite_num,
    latest_htf_trend,
)
from nexustrade.strategy.strategies_reversion import _resolve_session


class _ChannelBreakoutBase(BaseStrategy):
    """Shared causal breakout against prior closed Donchian range."""

    _require_volume: bool = False

    def _validate_params(self) -> None:
        if int(self.param("lookback", 20)) < 2:
            raise ValueError("lookback must be >= 2")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        lb = int(self.param("lookback", 20))
        vol_p = int(self.param("volume_period", 20))
        atr_p = int(self.param("atr_period", 14))
        return {
            self._config.primary_timeframe: (
                IndicatorSpec("donchian_channels", {"period": lb}),
                IndicatorSpec("volume_ratio", {"period": vol_p}),
                IndicatorSpec("atr", {"period": atr_p}),
            )
        }

    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        bar = bars[-1]
        if len(bars) < 2:
            return self._hold_signal(bar, "Need at least 2 bars for breakout check")

        upper_s = primary_result.series["donchian_upper"]
        lower_s = primary_result.series["donchian_lower"]
        mid_s = primary_result.series["donchian_middle"]
        vol_col = f"volume_ratio_{int(self.param('volume_period', 20))}"
        vratio = primary_result.latest(vol_col)
        atr_val = primary_result.latest("atr")

        # Compare current close against PRIOR bar's channel bounds (zero self-inclusion)
        if not (is_finite_num(upper_s[-2]) and is_finite_num(lower_s[-2])):
            return self._hold_signal(bar, "Donchian channel warm-up incomplete")

        prior_upper = float(upper_s[-2])  # type: ignore[arg-type]
        prior_lower = float(lower_s[-2])  # type: ignore[arg-type]
        mid_val = (
            float(mid_s[-1])
            if is_finite_num(mid_s[-1])
            else (prior_upper + prior_lower) / 2.0
        )
        prev_close = bars[-2].close
        evidence = {
            "prior_donchian_upper": prior_upper,
            "prior_donchian_lower": prior_lower,
            vol_col: vratio,
            "atr": atr_val,
        }

        if state.active_direction == "long":
            if bar.close < prior_lower:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Price broke below channel support",),
                    evidence=evidence,
                )
            if bar.close < mid_val:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Price fell below Donchian mid-channel",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Long breakout holding above mid-channel", evidence)

        if state.active_direction == "short":
            if bar.close > prior_upper:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Price broke above channel resistance",),
                    evidence=evidence,
                )
            if bar.close > mid_val:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("Price rose above Donchian mid-channel",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Short breakdown holding below mid-channel", evidence)

        min_vr = float(self.param("min_volume_ratio", 1.5 if self._require_volume else 0.0))
        if self._require_volume or bool(self.param("volume_confirm", False)):
            if not is_finite_num(vratio) or float(vratio) < min_vr:  # type: ignore[arg-type]
                return self._hold_signal(bar, (
                    "Volume breakout threshold not met or volume unavailable"
                ), evidence)

        stop_mult = float(self.param("stop_atr_mult", 1.5))
        target_mult = float(self.param("target_atr_mult", 3.0))

        if prev_close <= prior_upper and bar.close > prior_upper:
            sl = (
                (bar.close - stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else prior_lower
            )
            tp = (
                bar.close + target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl if sl < bar.close else None,
                take_profit_price=tp,
                invalidation_price=mid_val,
                reasons=(f"Breakout close {bar.close:.4f} > prior upper {prior_upper:.4f}",),
                evidence=evidence,
                setup_key=f"{self.strategy_type}:long:{bar.timestamp.isoformat()}",
            )

        if prev_close >= prior_lower and bar.close < prior_lower:
            sl = (
                (bar.close + stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else prior_upper
            )
            tp = (
                bar.close - target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl > bar.close else None,
                take_profit_price=tp if tp and tp > 0 else None,
                invalidation_price=mid_val,
                reasons=(f"Breakdown close {bar.close:.4f} < prior lower {prior_lower:.4f}",),
                evidence=evidence,
                setup_key=f"{self.strategy_type}:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "Price within channel range", evidence)


class BreakoutStrategy(_ChannelBreakoutBase):
    strategy_type = "breakout"
    _require_volume = False

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "lookback": 20,
            "volume_period": 20,
            "volume_confirm": False,
            "min_volume_ratio": 1.2,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 3.0,
        }


class VolumeBreakoutStrategy(_ChannelBreakoutBase):
    strategy_type = "volume_breakout"
    _require_volume = True

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "lookback": 20,
            "volume_period": 20,
            "min_volume_ratio": 1.5,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 3.0,
        }


class PullbackStrategy(BaseStrategy):
    """Trend pullback strategy: enters on EMA retest and resume close in trend direction."""

    strategy_type = "pullback"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "ema_fast": 9,
            "ema_slow": 21,
            "trend_sma": 50,
            "pullback_tolerance_atr": 0.5,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 3.0,
        }

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        fast = int(self.param("ema_fast", 9))
        slow = int(self.param("ema_slow", 21))
        tsma = int(self.param("trend_sma", 50))
        atr_p = int(self.param("atr_period", 14))
        specs: dict[str, tuple[IndicatorSpec, ...]] = {
            self._config.primary_timeframe: (
                IndicatorSpec("ema", {"period": fast}),
                IndicatorSpec("ema", {"period": slow}),
                IndicatorSpec("sma", {"period": tsma}),
                IndicatorSpec("atr", {"period": atr_p}),
            )
        }
        if self._config.higher_timeframe is not None:
            specs[self._config.higher_timeframe] = (
                IndicatorSpec("ema", {"period": fast}),
                IndicatorSpec("ema", {"period": slow}),
            )
        return specs

    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        bar = bars[-1]
        if len(bars) < 2:
            return self._hold_signal(bar, "Need at least 2 bars for pullback check")

        fast_col = f"ema_{int(self.param('ema_fast', 9))}"
        slow_col = f"ema_{int(self.param('ema_slow', 21))}"
        sma_col = f"sma_{int(self.param('trend_sma', 50))}"

        ef_s = primary_result.series[fast_col]
        es_s = primary_result.series[slow_col]
        tsma_v = primary_result.latest(sma_col)
        atr_v = primary_result.latest("atr")

        if not (
            is_finite_num(ef_s[-2])
            and is_finite_num(ef_s[-1])
            and is_finite_num(es_s[-1])
            and is_finite_num(tsma_v)
            and is_finite_num(atr_v)
        ):
            return self._hold_signal(bar, "Pullback indicators warming up")

        prev_ef = float(ef_s[-2])  # type: ignore[arg-type]
        ef = float(ef_s[-1])  # type: ignore[arg-type]
        es = float(es_s[-1])  # type: ignore[arg-type]
        tsma = float(tsma_v)  # type: ignore[arg-type]
        atr_f = float(atr_v)  # type: ignore[arg-type]
        tol = float(self.param("pullback_tolerance_atr", 0.5)) * atr_f
        evidence = {fast_col: ef, slow_col: es, sma_col: tsma, "atr": atr_f}

        htf_dir: int | None = None
        if self._config.higher_timeframe is not None:
            htf_dir = latest_htf_trend(higher_result, fast_col=fast_col, slow_col=slow_col)
            evidence["htf_trend"] = float(htf_dir) if htf_dir is not None else None

        if state.active_direction == "long":
            if bar.close < es or ef < es:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Pullback failed below slow EMA trend support",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Pullback long remains in uptrend", evidence)

        if state.active_direction == "short":
            if bar.close > es or ef > es:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("Pullback failed above slow EMA trend resistance",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Pullback short remains in downtrend", evidence)

        prev_bar = bars[-2]
        stop_mult = float(self.param("stop_atr_mult", 1.5))
        target_mult = float(self.param("target_atr_mult", 3.0))

        # Uptrend pullback: price touched near fast EMA then resumes above fast EMA
        uptrend = ef > es and bar.close > tsma
        pulled_back_long = prev_bar.low <= prev_ef + tol or bar.low <= ef + tol
        resumed_long = bar.close > ef and bar.close > bar.open and prev_bar.close <= prev_ef + tol

        if uptrend and pulled_back_long and resumed_long:
            if htf_dir == -1 or (self._config.higher_timeframe is not None and htf_dir is None):
                return self._hold_signal(bar, "Long pullback blocked by HTF filter", evidence)
            sl = bar.close - stop_mult * atr_f if atr_f > 0 else es
            tp = bar.close + target_mult * atr_f if atr_f > 0 else None
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl if sl < bar.close else None,
                take_profit_price=tp,
                invalidation_price=es,
                reasons=(f"Bullish pullback resume off {fast_col} ({ef:.4f}) in uptrend",),
                evidence=evidence,
                setup_key=f"pullback:long:{bar.timestamp.isoformat()}",
            )

        downtrend = ef < es and bar.close < tsma
        pulled_back_short = prev_bar.high >= prev_ef - tol or bar.high >= ef - tol
        resumed_short = bar.close < ef and bar.close < bar.open and prev_bar.close >= prev_ef - tol

        if downtrend and pulled_back_short and resumed_short:
            if htf_dir == 1 or (self._config.higher_timeframe is not None and htf_dir is None):
                return self._hold_signal(bar, "Short pullback blocked by HTF filter", evidence)
            sl = bar.close + stop_mult * atr_f if atr_f > 0 else es
            tp = bar.close - target_mult * atr_f if atr_f > 0 else None
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl > bar.close else None,
                take_profit_price=tp if tp and tp > 0 else None,
                invalidation_price=es,
                reasons=(f"Bearish pullback rejection off {fast_col} ({ef:.4f}) in downtrend",),
                evidence=evidence,
                setup_key=f"pullback:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No pullback setup", evidence)


class OpeningRangeStrategy(BaseStrategy):
    """Causal Opening Range Breakout (ORB) strategy over intraday session bars."""

    strategy_type = "opening_range_breakout"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "opening_bars": 1,
            "session": None,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 2.5,
        }

    def _validate_params(self) -> None:
        if int(self.param("opening_bars", 1)) < 1:
            raise ValueError("opening_bars must be >= 1")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        return {
            self._config.primary_timeframe: (
                IndicatorSpec("atr", {"period": int(self.param("atr_period", 14))}),
            )
        }

    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        bar = bars[-1]
        if self._config.primary_timeframe in {"1d", "1w", "1wk", "1M"}:
            return self._hold_signal(bar, "Opening Range Breakout requires intraday bars")

        session = _resolve_session(self.param("session"), bar.symbol)
        zone = session.zone if session is not None else UTC
        curr_date = bar.timestamp.astimezone(zone).date()

        session_bars = [b for b in bars if b.timestamp.astimezone(zone).date() == curr_date]
        opening_n = int(self.param("opening_bars", 1))
        if len(session_bars) <= opening_n:
            return self._hold_signal(bar, "Session opening range still forming")

        opening_slice = session_bars[:opening_n]
        or_high = max(b.high for b in opening_slice)
        or_low = min(b.low for b in opening_slice)
        or_mid = (or_high + or_low) / 2.0
        atr_val = primary_result.latest("atr")
        evidence = {"or_high": or_high, "or_low": or_low, "close": bar.close, "atr": atr_val}

        if state.active_direction == "long":
            if bar.close < or_mid:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Price failed back below opening-range midpoint",),
                    evidence=evidence,
                )
            if (
                len(session_bars) >= 2
                and bar.timestamp.astimezone(zone).date()
                != bars[-2].timestamp.astimezone(zone).date()
            ):
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Session rotated",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "ORB long holding above opening midpoint", evidence)

        if state.active_direction == "short":
            if bar.close > or_mid:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Price reclaimed opening-range midpoint",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "ORB short holding below opening midpoint", evidence)

        prev_bar = session_bars[-2]
        stop_mult = float(self.param("stop_atr_mult", 1.5))
        target_mult = float(self.param("target_atr_mult", 2.5))

        if prev_bar.close <= or_high and bar.close > or_high:
            sl = (
                (bar.close - stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else or_low
            )  # type: ignore[operator]
            sl_final = (
                max(or_low, sl) if sl < bar.close else (or_low if or_low < bar.close else None)
            )
            tp = (
                bar.close + target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl_final,
                take_profit_price=tp,
                invalidation_price=or_mid,
                reasons=(f"ORB upward breakout: {bar.close:.4f} > OR high {or_high:.4f}",),
                evidence=evidence,
                setup_key=f"orb:long:{curr_date.isoformat()}",
            )

        if prev_bar.close >= or_low and bar.close < or_low:
            sl = (
                (bar.close + stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else or_high
            )  # type: ignore[operator]
            sl_final = (
                min(or_high, sl) if sl > bar.close else (or_high if or_high > bar.close else None)
            )
            tp = (
                bar.close - target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl_final,
                take_profit_price=tp if tp and tp > 0 else None,
                invalidation_price=or_mid,
                reasons=(f"ORB downward breakout: {bar.close:.4f} < OR low {or_low:.4f}",),
                evidence=evidence,
                setup_key=f"orb:short:{curr_date.isoformat()}",
            )

        return self._hold_signal(bar, "Price remains inside opening range", evidence)


class SupportResistanceStrategy(BaseStrategy):
    """Causal support/resistance bounce and breakout strategy."""

    strategy_type = "support_resistance"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "mode": "both",
            "lookback": 50,
            "pivot_window": 2,
            "cluster_pct": 0.005,
            "zone_atr_mult": 0.5,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 2.5,
        }

    def _validate_params(self) -> None:
        mode = str(self.param("mode", "both")).strip().lower()
        if mode not in {"both", "bounce", "breakout"}:
            raise ValueError(f"mode must be 'both', 'bounce', or 'breakout', got {mode!r}")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        return {
            self._config.primary_timeframe: (
                IndicatorSpec(
                    "support_resistance",
                    {
                        "lookback": int(self.param("lookback", 50)),
                        "pivot_window": int(self.param("pivot_window", 2)),
                        "cluster_pct": float(self.param("cluster_pct", 0.005)),
                    },
                ),
                IndicatorSpec("atr", {"period": int(self.param("atr_period", 14))}),
            )
        }

    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        bar = bars[-1]
        if len(bars) < 2:
            return self._hold_signal(bar, "Need at least 2 bars for S/R evaluation")

        lb = int(self.param("lookback", 50))
        pw = int(self.param("pivot_window", 2))
        cpct = float(self.param("cluster_pct", 0.005))
        mode = str(self.param("mode", "both")).strip().lower()
        atr_val = primary_result.latest("atr")

        # Causal levels known as of prior close bars[:-1] avoid shifting target on breakout bar
        prior_sr = detect_support_resistance_levels(
            bars[:-1], lookback=lb, pivot_window=pw, cluster_pct=cpct
        )
        prior_sup = prior_sr["nearest_support"]
        prior_res = prior_sr["nearest_resistance"]
        curr_sup = primary_result.latest("nearest_support")
        curr_res = primary_result.latest("nearest_resistance")
        evidence = {
            "nearest_support": curr_sup,
            "nearest_resistance": curr_res,
            "prior_support": prior_sup if isinstance(prior_sup, float) else None,
            "prior_resistance": prior_res if isinstance(prior_res, float) else None,
            "atr": atr_val,
        }

        if state.active_direction == "long":
            if is_finite_num(prior_sup) and bar.close < float(prior_sup):  # type: ignore[arg-type]
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=(f"Long invalidated below support {float(prior_sup):.4f}",),  # type: ignore[arg-type]
                    evidence=evidence,
                )
            if is_finite_num(curr_res) and bar.high >= float(curr_res):  # type: ignore[arg-type]
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=(f"Price reached resistance {float(curr_res):.4f}",),  # type: ignore[arg-type]
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Long S/R position holding", evidence)

        if state.active_direction == "short":
            if is_finite_num(prior_res) and bar.close > float(prior_res):  # type: ignore[arg-type]
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=(f"Short invalidated above resistance {float(prior_res):.4f}",),  # type: ignore[arg-type]
                    evidence=evidence,
                )
            if is_finite_num(curr_sup) and bar.low <= float(curr_sup):  # type: ignore[arg-type]
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=(f"Price reached support {float(curr_sup):.4f}",),  # type: ignore[arg-type]
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Short S/R position holding", evidence)

        if not (is_finite_num(atr_val) and atr_val > 0):  # type: ignore[operator]
            return self._hold_signal(bar, "ATR warming up for S/R zone sizing", evidence)

        atr_f = float(atr_val)  # type: ignore[arg-type]
        zone = float(self.param("zone_atr_mult", 0.5)) * atr_f
        stop_mult = float(self.param("stop_atr_mult", 1.5))
        target_mult = float(self.param("target_atr_mult", 2.5))
        prev_close = bars[-2].close

        # Breakout signals against prior confirmed levels
        if mode in {"both", "breakout"}:
            if is_finite_num(prior_res) and prev_close <= float(prior_res) < bar.close:  # type: ignore[arg-type]
                res_f = float(prior_res)  # type: ignore[arg-type]
                sl = min(res_f, bar.close - stop_mult * atr_f)
                return self._make_signal(
                    bar,
                    StrategyAction.ENTRY_LONG,
                    direction="long",
                    stop_loss_price=sl if sl < bar.close else None,
                    take_profit_price=bar.close + target_mult * atr_f,
                    invalidation_price=res_f,
                    reasons=(f"Resistance breakout above {res_f:.4f}",),
                    evidence=evidence,
                    setup_key=f"sr:breakout:long:{bar.timestamp.isoformat()}",
                )
            if is_finite_num(prior_sup) and prev_close >= float(prior_sup) > bar.close:  # type: ignore[arg-type]
                sup_f = float(prior_sup)  # type: ignore[arg-type]
                sl = max(sup_f, bar.close + stop_mult * atr_f)
                tp = bar.close - target_mult * atr_f
                return self._make_signal(
                    bar,
                    StrategyAction.ENTRY_SHORT,
                    direction="short",
                    stop_loss_price=sl if sl > bar.close else None,
                    take_profit_price=tp if tp > 0 else None,
                    invalidation_price=sup_f,
                    reasons=(f"Support breakdown below {sup_f:.4f}",),
                    evidence=evidence,
                    setup_key=f"sr:breakout:short:{bar.timestamp.isoformat()}",
                )

        # Bounce signals off confirmed levels
        if mode in {"both", "bounce"}:
            if is_finite_num(prior_sup):
                sup_f = float(prior_sup)  # type: ignore[arg-type]
                if bar.low <= sup_f + zone and bar.close > sup_f and bar.close > bar.open:
                    sl = sup_f - stop_mult * atr_f
                    tp = (
                        float(prior_res)  # type: ignore[arg-type]
                        if (is_finite_num(prior_res) and float(prior_res) > bar.close)
                        else bar.close + target_mult * atr_f
                    )
                    return self._make_signal(
                        bar,
                        StrategyAction.ENTRY_LONG,
                        direction="long",
                        stop_loss_price=sl if 0 < sl < bar.close else None,
                        take_profit_price=tp,
                        invalidation_price=sup_f,
                        reasons=(f"Bullish bounce off causal support {sup_f:.4f}",),
                        evidence=evidence,
                        setup_key=f"sr:bounce:long:{bar.timestamp.isoformat()}",
                    )
            if is_finite_num(prior_res):
                res_f = float(prior_res)  # type: ignore[arg-type]
                if bar.high >= res_f - zone and bar.close < res_f and bar.close < bar.open:
                    sl = res_f + stop_mult * atr_f
                    tp = (
                        float(prior_sup)  # type: ignore[arg-type]
                        if (is_finite_num(prior_sup) and float(prior_sup) < bar.close)
                        else bar.close - target_mult * atr_f
                    )
                    return self._make_signal(
                        bar,
                        StrategyAction.ENTRY_SHORT,
                        direction="short",
                        stop_loss_price=sl,
                        take_profit_price=tp if tp > 0 else None,
                        invalidation_price=res_f,
                        reasons=(f"Bearish rejection off causal resistance {res_f:.4f}",),
                        evidence=evidence,
                        setup_key=f"sr:bounce:short:{bar.timestamp.isoformat()}",
                    )

        return self._hold_signal(bar, "No S/R bounce or breakout", evidence)
