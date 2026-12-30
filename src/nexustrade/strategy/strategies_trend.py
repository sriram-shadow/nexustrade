"""Trend-following built-in strategies: EMA, SMA, MACD, Supertrend, Trend-Following."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from nexustrade.core.models import OHLCV
from nexustrade.indicators import IndicatorResult, IndicatorSpec
from nexustrade.strategy.base import (
    BaseStrategy,
    StrategyAction,
    StrategySignal,
    StrategyState,
    is_finite_num,
    latest_htf_trend,
)


def _validate_fast_slow(
    fast: int, slow: int, name_fast: str = "fast_period", name_slow: str = "slow_period"
) -> None:
    if isinstance(fast, bool) or isinstance(slow, bool) or int(fast) < 1 or int(slow) < 2:
        raise ValueError(f"{name_fast} must be >= 1 and {name_slow} >= 2")
    if int(fast) >= int(slow):
        raise ValueError(f"{name_fast} ({fast}) must be strictly smaller than {name_slow} ({slow})")


class _MACrossoverBase(BaseStrategy):
    """Shared implementation for fast/slow moving-average crossover strategies."""

    _ma_type: str = "ema"

    def _validate_params(self) -> None:
        _validate_fast_slow(int(self.param("fast_period")), int(self.param("slow_period")))
        if int(self.param("atr_period", 14)) < 1:
            raise ValueError("atr_period must be >= 1")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        fast = int(self.param("fast_period"))
        slow = int(self.param("slow_period"))
        atr_p = int(self.param("atr_period", 14))
        specs: dict[str, tuple[IndicatorSpec, ...]] = {
            self._config.primary_timeframe: (
                IndicatorSpec(self._ma_type, {"period": fast}),
                IndicatorSpec(self._ma_type, {"period": slow}),
                IndicatorSpec("atr", {"period": atr_p}),
            )
        }
        htf = self._config.higher_timeframe
        if htf is not None:
            htf_fast = int(self.param("htf_fast_period", fast))
            htf_slow = int(self.param("htf_slow_period", slow))
            specs[htf] = (
                IndicatorSpec(self._ma_type, {"period": htf_fast}),
                IndicatorSpec(self._ma_type, {"period": htf_slow}),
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
            return self._hold_signal(bar, "Need at least 2 bars for crossover detection")

        fast_col = f"{self._ma_type}_{int(self.param('fast_period'))}"
        slow_col = f"{self._ma_type}_{int(self.param('slow_period'))}"
        fast_s = primary_result.series[fast_col]
        slow_s = primary_result.series[slow_col]
        atr_val = primary_result.latest("atr")

        if not (
            is_finite_num(fast_s[-2])
            and is_finite_num(slow_s[-2])
            and is_finite_num(fast_s[-1])
            and is_finite_num(slow_s[-1])
        ):
            return self._hold_signal(bar, f"{self._ma_type.upper()} warm-up incomplete")

        prev_f, prev_s = float(fast_s[-2]), float(slow_s[-2])  # type: ignore[arg-type]
        curr_f, curr_s = float(fast_s[-1]), float(slow_s[-1])  # type: ignore[arg-type]
        evidence = {
            fast_col: curr_f,
            slow_col: curr_s,
            "atr": atr_val,
            "close": bar.close,
        }

        htf_dir: int | None = None
        if self._config.higher_timeframe is not None:
            htf_fast = (
                f"{self._ma_type}_{int(self.param('htf_fast_period', self.param('fast_period')))}"
            )
            htf_slow = f"{self._ma_type}_{int(self.param((
                'htf_slow_period'
            ), self.param('slow_period')))}"
            htf_dir = latest_htf_trend(higher_result, fast_col=htf_fast, slow_col=htf_slow)
            evidence["htf_trend"] = float(htf_dir) if htf_dir is not None else None

        crossed_up = prev_f <= prev_s and curr_f > curr_s
        crossed_down = prev_f >= prev_s and curr_f < curr_s

        # Active position exits / invalidations take precedence over fresh entries
        if state.active_direction == "long":
            if htf_dir == -1 and self.param("invalidate_on_htf_flip", True):
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Higher-timeframe trend turned bearish against long position",),
                    evidence=evidence,
                )
            if crossed_down or curr_f < curr_s:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=(f"{fast_col} crossed/fell below {slow_col}",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Long MA trend remains intact", evidence)

        if state.active_direction == "short":
            if htf_dir == 1 and self.param("invalidate_on_htf_flip", True):
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Higher-timeframe trend turned bullish against short position",),
                    evidence=evidence,
                )
            if crossed_up or curr_f > curr_s:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=(f"{fast_col} crossed/rose above {slow_col}",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Short MA trend remains intact", evidence)

        stop_mult = float(self.param("stop_atr_mult", 2.0))
        target_mult = float(self.param("target_atr_mult", 3.0))

        if crossed_up:
            if htf_dir == -1 or (self._config.higher_timeframe is not None and htf_dir is None):
                return self._hold_signal(
                    bar, "Bullish cross blocked by HTF filter/warm-up", evidence
                )
            sl = (
                (bar.close - stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                bar.close + target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl,
                take_profit_price=tp,
                invalidation_price=curr_s,
                reasons=(f"{fast_col} ({curr_f:.4f}) crossed above {slow_col} ({curr_s:.4f})",),
                evidence=evidence,
                setup_key=f"{self.strategy_type}:long:{bar.timestamp.isoformat()}",
            )

        if crossed_down:
            if htf_dir == 1 or (self._config.higher_timeframe is not None and htf_dir is None):
                return self._hold_signal(
                    bar, "Bearish cross blocked by HTF filter/warm-up", evidence
                )
            sl = (
                (bar.close + stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                bar.close - target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl and sl > 0 else None,
                take_profit_price=tp if tp and tp > 0 else None,
                invalidation_price=curr_s,
                reasons=(f"{fast_col} ({curr_f:.4f}) crossed below {slow_col} ({curr_s:.4f})",),
                evidence=evidence,
                setup_key=f"{self.strategy_type}:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No moving-average crossover", evidence)


class EMACrossoverStrategy(_MACrossoverBase):
    strategy_type = "ema_crossover"
    _ma_type = "ema"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "fast_period": 9,
            "slow_period": 21,
            "atr_period": 14,
            "stop_atr_mult": 2.0,
            "target_atr_mult": 3.0,
            "invalidate_on_htf_flip": True,
        }


class SMACrossoverStrategy(_MACrossoverBase):
    strategy_type = "sma_crossover"
    _ma_type = "sma"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "fast_period": 20,
            "slow_period": 50,
            "atr_period": 14,
            "stop_atr_mult": 2.0,
            "target_atr_mult": 3.0,
            "invalidate_on_htf_flip": True,
        }


class MACDCrossoverStrategy(BaseStrategy):
    strategy_type = "macd_crossover"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "fast": 12,
            "slow": 26,
            "signal": 9,
            "atr_period": 14,
            "stop_atr_mult": 2.0,
            "target_atr_mult": 3.0,
            "zero_line_filter": False,
        }

    def _validate_params(self) -> None:
        _validate_fast_slow(int(self.param("fast")), int(self.param("slow")), "fast", "slow")
        if int(self.param("signal")) < 1:
            raise ValueError("signal must be >= 1")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        return {
            self._config.primary_timeframe: (
                IndicatorSpec(
                    "macd",
                    {
                        "fast": int(self.param("fast")),
                        "slow": int(self.param("slow")),
                        "signal": int(self.param("signal")),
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
            return self._hold_signal(bar, "Need at least 2 bars for MACD crossover")

        m = primary_result.series["macd"]
        sig = primary_result.series["macd_signal"]
        hist = primary_result.series["macd_histogram"]
        atr_val = primary_result.latest("atr")

        if not (
            is_finite_num(m[-2])
            and is_finite_num(sig[-2])
            and is_finite_num(m[-1])
            and is_finite_num(sig[-1])
        ):
            return self._hold_signal(bar, "MACD warm-up incomplete")

        pm, ps = float(m[-2]), float(sig[-2])  # type: ignore[arg-type]
        cm, cs = float(m[-1]), float(sig[-1])  # type: ignore[arg-type]
        evidence = {"macd": cm, "macd_signal": cs, "macd_histogram": hist[-1], "atr": atr_val}

        tol = 1e-12
        cross_up = (pm - ps) <= tol and (cm - cs) > tol
        cross_down = (pm - ps) >= -tol and (cm - cs) < -tol

        if state.active_direction == "long":
            if cross_down or (cm - cs) < -tol:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("MACD crossed below signal line",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Long MACD momentum active", evidence)

        if state.active_direction == "short":
            if cross_up or (cm - cs) > tol:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("MACD crossed above signal line",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Short MACD momentum active", evidence)

        zero_filter = bool(self.param("zero_line_filter", False))
        stop_mult = float(self.param("stop_atr_mult", 2.0))
        target_mult = float(self.param("target_atr_mult", 3.0))

        if cross_up and (not zero_filter or cm > 0.0):
            sl = (
                (bar.close - stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                bar.close + target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl,
                take_profit_price=tp,
                reasons=(f"MACD ({cm:.4f}) crossed above signal ({cs:.4f})",),
                evidence=evidence,
                setup_key=f"macd:long:{bar.timestamp.isoformat()}",
            )

        if cross_down and (not zero_filter or cm < 0.0):
            sl = (
                (bar.close + stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                bar.close - target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl and sl > 0 else None,
                take_profit_price=tp if tp and tp > 0 else None,
                reasons=(f"MACD ({cm:.4f}) crossed below signal ({cs:.4f})",),
                evidence=evidence,
                setup_key=f"macd:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No MACD crossover", evidence)


class SupertrendStrategy(BaseStrategy):
    strategy_type = "supertrend"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"period": 10, "multiplier": 3.0, "target_atr_mult": 4.0}

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        p = int(self.param("period", 10))
        return {
            self._config.primary_timeframe: (
                IndicatorSpec(
                    "supertrend", {"period": p, "multiplier": float(self.param("multiplier", 3.0))}
                ),
                IndicatorSpec("atr", {"period": p}),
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
            return self._hold_signal(bar, "Need at least 2 bars for Supertrend flip")

        st_line = primary_result.series["supertrend"]
        st_dir = primary_result.series["supertrend_direction"]
        atr_val = primary_result.latest("atr")

        if not (
            is_finite_num(st_dir[-2]) and is_finite_num(st_dir[-1]) and is_finite_num(st_line[-1])
        ):
            return self._hold_signal(bar, "Supertrend warm-up incomplete")

        prev_d, curr_d = float(st_dir[-2]), float(st_dir[-1])  # type: ignore[arg-type]
        curr_level = float(st_line[-1])  # type: ignore[arg-type]
        evidence = {"supertrend": curr_level, "supertrend_direction": curr_d, "atr": atr_val}

        if state.active_direction == "long":
            if curr_d < 0.0:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Supertrend flipped bearish",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Supertrend remains bullish", evidence)

        if state.active_direction == "short":
            if curr_d > 0.0:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("Supertrend flipped bullish",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Supertrend remains bearish", evidence)

        target_mult = float(self.param("target_atr_mult", 4.0))
        if prev_d < 0.0 and curr_d > 0.0:
            tp = (
                bar.close + target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=curr_level if curr_level < bar.close else None,
                take_profit_price=tp,
                invalidation_price=curr_level,
                reasons=(f"Supertrend flipped bullish at {curr_level:.4f}",),
                evidence=evidence,
                setup_key=f"supertrend:long:{bar.timestamp.isoformat()}",
            )

        if prev_d > 0.0 and curr_d < 0.0:
            tp = (
                bar.close - target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=curr_level if curr_level > bar.close else None,
                take_profit_price=tp if tp and tp > 0 else None,
                invalidation_price=curr_level,
                reasons=(f"Supertrend flipped bearish at {curr_level:.4f}",),
                evidence=evidence,
                setup_key=f"supertrend:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No Supertrend transition", evidence)


class TrendFollowingStrategy(BaseStrategy):
    """Multi-factor trend-following using EMA alignment + ADX trend strength."""

    strategy_type = "trend_following"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "ema_fast": 9,
            "ema_slow": 21,
            "adx_period": 14,
            "min_adx": 25.0,
            "atr_period": 14,
            "stop_atr_mult": 2.0,
            "target_atr_mult": 4.0,
        }

    def _validate_params(self) -> None:
        _validate_fast_slow(int(self.param(
            "ema_fast"
        )), int(self.param("ema_slow")), "ema_fast", "ema_slow")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        fast = int(self.param("ema_fast", 9))
        slow = int(self.param("ema_slow", 21))
        adx_p = int(self.param("adx_period", 14))
        atr_p = int(self.param("atr_period", 14))
        specs: dict[str, tuple[IndicatorSpec, ...]] = {
            self._config.primary_timeframe: (
                IndicatorSpec("ema", {"period": fast}),
                IndicatorSpec("ema", {"period": slow}),
                IndicatorSpec("adx", {"period": adx_p}),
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
            return self._hold_signal(bar, "Insufficient bars for trend-following")

        fast_col = f"ema_{int(self.param('ema_fast', 9))}"
        slow_col = f"ema_{int(self.param('ema_slow', 21))}"
        ef = primary_result.latest(fast_col)
        es = primary_result.latest(slow_col)
        adx_v = primary_result.latest("adx")
        pdi = primary_result.latest("plus_di")
        mdi = primary_result.latest("minus_di")
        atr_val = primary_result.latest("atr")

        if not (
            is_finite_num(ef)
            and is_finite_num(es)
            and is_finite_num(adx_v)
            and is_finite_num(pdi)
            and is_finite_num(mdi)
        ):
            return self._hold_signal(bar, "Trend-following indicators warming up")

        ef_f, es_f = float(ef), float(es)  # type: ignore[arg-type]
        adx_f, pdi_f, mdi_f = float(adx_v), float(pdi), float(mdi)  # type: ignore[arg-type]
        min_adx = float(self.param("min_adx", 25.0))
        evidence = {
            fast_col: ef_f,
            slow_col: es_f,
            "adx": adx_f,
            "plus_di": pdi_f,
            "minus_di": mdi_f,
            "atr": atr_val,
        }

        htf_dir: int | None = None
        if self._config.higher_timeframe is not None:
            htf_dir = latest_htf_trend(higher_result, fast_col=fast_col, slow_col=slow_col)
            evidence["htf_trend"] = float(htf_dir) if htf_dir is not None else None

        bullish_aligned = adx_f >= min_adx and pdi_f > mdi_f and ef_f > es_f and bar.close > ef_f
        bearish_aligned = adx_f >= min_adx and mdi_f > pdi_f and ef_f < es_f and bar.close < ef_f

        if state.active_direction == "long":
            if htf_dir == -1 or mdi_f > pdi_f:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Directional movement reversed against long trend",),
                    evidence=evidence,
                )
            if ef_f < es_f or bar.close < es_f:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Price/EMA trend alignment lost",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Long trend active", evidence)

        if state.active_direction == "short":
            if htf_dir == 1 or pdi_f > mdi_f:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Directional movement reversed against short trend",),
                    evidence=evidence,
                )
            if ef_f > es_f or bar.close > es_f:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("Bearish trend alignment lost",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Short trend active", evidence)

        stop_mult = float(self.param("stop_atr_mult", 2.0))
        target_mult = float(self.param("target_atr_mult", 4.0))

        if bullish_aligned:
            if htf_dir == -1 or (self._config.higher_timeframe is not None and htf_dir is None):
                return self._hold_signal(bar, "Long trend blocked by HTF filter", evidence)
            sl = (
                (bar.close - stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                bar.close + target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl,
                take_profit_price=tp,
                invalidation_price=es_f,
                reasons=(f"Bullish trend confirmed: ADX={adx_f:.1f} >= {min_adx}, +DI>{'-DI'}",),
                evidence=evidence,
                setup_key=f"trend:long:{bars[-2].timestamp.isoformat()}:{bar.timestamp.isoformat()}",
            )

        if bearish_aligned:
            if htf_dir == 1 or (self._config.higher_timeframe is not None and htf_dir is None):
                return self._hold_signal(bar, "Short trend blocked by HTF filter", evidence)
            sl = (
                (bar.close + stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                bar.close - target_mult * atr_val  # type: ignore[operator]
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl and sl > 0 else None,
                take_profit_price=tp if tp and tp > 0 else None,
                invalidation_price=es_f,
                reasons=(f"Bearish trend confirmed: ADX={adx_f:.1f} >= {min_adx}, -DI>+DI",),
                evidence=evidence,
                setup_key=f"trend:short:{bars[-2].timestamp.isoformat()}:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "Trend strength/alignment criteria not met", evidence)
