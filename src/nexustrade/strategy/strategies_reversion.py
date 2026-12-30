"""Mean-reversion, VWAP, and RSI strategies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from nexustrade.core.models import OHLCV
from nexustrade.data.sessions import NSE_REGULAR, US_EQUITY_REGULAR, TradingSession
from nexustrade.indicators import IndicatorResult, IndicatorSpec
from nexustrade.strategy.base import (
    BaseStrategy,
    StrategyAction,
    StrategySignal,
    StrategyState,
    is_finite_num,
)


def _resolve_session(param_val: Any, symbol: str) -> TradingSession | None:
    if isinstance(param_val, TradingSession):
        return param_val
    if isinstance(param_val, str):
        norm = param_val.strip().lower()
        if norm in {"nse", "india", "india_equity"}:
            return NSE_REGULAR
        if norm in {"us", "us_equity", "nyse", "nasdaq"}:
            return US_EQUITY_REGULAR
        if norm in {"none", "utc", ""}:
            return None
        raise ValueError(f"Unknown session preset: {param_val!r}")
    up = symbol.strip().upper()
    if up.endswith((".NS", ".BO")):
        return NSE_REGULAR
    if "=" not in up and "/" not in up and not up.endswith(("-USD", "-USDT")):
        return US_EQUITY_REGULAR
    return None


class VWAPStrategy(BaseStrategy):
    """VWAP strategy supporting both VWAP crossover and VWAP trend-pullback modes."""

    strategy_type = "vwap"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "mode": "crossover",
            "ema_fast": 9,
            "ema_slow": 21,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 2.5,
            "session": None,
        }

    def _validate_params(self) -> None:
        mode = str(self.param("mode", "crossover")).strip().lower()
        if mode not in {"crossover", "trend"}:
            raise ValueError(f"VWAP mode must be 'crossover' or 'trend', got {mode!r}")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        fast = int(self.param("ema_fast", 9))
        slow = int(self.param("ema_slow", 21))
        atr_p = int(self.param("atr_period", 14))
        session_opt = self.param("session")
        session = session_opt if isinstance(session_opt, TradingSession) else None
        return {
            self._config.primary_timeframe: (
                IndicatorSpec("vwap", {"session": session}),
                IndicatorSpec("ema", {"period": fast}),
                IndicatorSpec("ema", {"period": slow}),
                IndicatorSpec("atr", {"period": atr_p}),
            )
        }

    def evaluate_bar(
        self,
        bars: Sequence[OHLCV],
        *,
        higher_timeframe_bars: Sequence[OHLCV] | None = None,
        indicator_engine: Any = None,
        state: StrategyState | None = None,
        market: str | None = None,
    ) -> StrategySignal:
        # Resolve exchange session locally if caller left session=None (do not mutate self._config)
        orig_session = self._config.params.get("session")
        if bars and orig_session is None:
            session = _resolve_session(None, bars[-1].symbol)
            if session is not None:
                self._config.params["session"] = session
        try:
            return super().evaluate_bar(
                bars,
                higher_timeframe_bars=higher_timeframe_bars,
                indicator_engine=indicator_engine,
                state=state,
                market=market,
            )
        finally:
            if orig_session is None and "session" in self._config.params:
                self._config.params["session"] = orig_session

    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        bar = bars[-1]
        if len(bars) < 2:
            return self._hold_signal(bar, "Need at least 2 bars for VWAP evaluation")

        vwap_s = primary_result.series["vwap"]
        atr_val = primary_result.latest("atr")
        if not (is_finite_num(vwap_s[-2]) and is_finite_num(vwap_s[-1]) and is_finite_num(atr_val)):
            return self._hold_signal(bar, "VWAP or ATR warm-up incomplete")

        prev_vwap = float(vwap_s[-2])  # type: ignore[arg-type]
        curr_vwap = float(vwap_s[-1])  # type: ignore[arg-type]
        prev_close = bars[-2].close
        mode = str(self.param("mode", "crossover")).strip().lower()
        fast_col = f"ema_{int(self.param('ema_fast', 9))}"
        slow_col = f"ema_{int(self.param('ema_slow', 21))}"
        ef = primary_result.latest(fast_col)
        es = primary_result.latest(slow_col)

        evidence = {
            "vwap": curr_vwap,
            "close": bar.close,
            fast_col: ef,
            slow_col: es,
            "atr": atr_val,
        }

        if state.active_direction == "long":
            if bar.close < curr_vwap and prev_close < prev_vwap:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Two consecutive closes below VWAP invalidated long bias",),
                    evidence=evidence,
                )
            if bar.close < curr_vwap:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Close fell below session VWAP",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Price holding above VWAP", evidence)

        if state.active_direction == "short":
            if bar.close > curr_vwap and prev_close > prev_vwap:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=("Two consecutive closes above VWAP invalidated short bias",),
                    evidence=evidence,
                )
            if bar.close > curr_vwap:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("Close rose above session VWAP",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Price holding below VWAP", evidence)

        stop_mult = float(self.param("stop_atr_mult", 1.5))
        target_mult = float(self.param("target_atr_mult", 2.5))

        cross_up = prev_close <= prev_vwap and bar.close > curr_vwap
        cross_down = prev_close >= prev_vwap and bar.close < curr_vwap

        if mode == "trend":
            if not (is_finite_num(ef) and is_finite_num(es)):
                return self._hold_signal(bar, "VWAP trend EMAs warming up", evidence)
            assert ef is not None and es is not None
            bull_trend = (
                ef > es
                and bar.close > curr_vwap
                and bar.low <= curr_vwap * 1.003
                and bar.close > bar.open
            )
            bear_trend = (
                ef < es
                and bar.close < curr_vwap
                and bar.high >= curr_vwap * 0.997
                and bar.close < bar.open
            )
            long_trigger, short_trigger = bull_trend, bear_trend
            long_reason = (
                f"VWAP trend bounce above VWAP ({curr_vwap:.4f}) with {fast_col}>{slow_col}"
            )
            short_reason = (
                f"VWAP trend rejection below VWAP ({curr_vwap:.4f}) with {fast_col}<{slow_col}"
            )
        else:
            long_trigger, short_trigger = cross_up, cross_down
            long_reason = f"Close crossed above session VWAP ({curr_vwap:.4f})"
            short_reason = f"Close crossed below session VWAP ({curr_vwap:.4f})"

        if long_trigger:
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
                invalidation_price=curr_vwap,
                reasons=(long_reason,),
                evidence=evidence,
                setup_key=f"vwap:{mode}:long:{bar.timestamp.isoformat()}",
            )

        if short_trigger:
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
                invalidation_price=curr_vwap,
                reasons=(short_reason,),
                evidence=evidence,
                setup_key=f"vwap:{mode}:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No VWAP entry trigger", evidence)


class RSIStrategy(BaseStrategy):
    """RSI overbought/oversold reversal and causal divergence strategy."""

    strategy_type = "rsi"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "period": 14,
            "oversold": 30.0,
            "overbought": 70.0,
            "exit_level": 50.0,
            "enable_divergence": True,
            "divergence_lookback": 10,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
            "target_atr_mult": 2.5,
        }

    def _validate_params(self) -> None:
        oversold = float(self.param("oversold"))
        overbought = float(self.param("overbought"))
        if not (0.0 < oversold < overbought < 100.0):
            raise ValueError("Require 0 < oversold < overbought < 100")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        return {
            self._config.primary_timeframe: (
                IndicatorSpec("rsi", {"period": int(self.param("period", 14))}),
                IndicatorSpec("atr", {"period": int(self.param("atr_period", 14))}),
            )
        }

    def _detect_bullish_divergence(
        self, bars: Sequence[OHLCV], rsi_vals: Sequence[float | None], lookback: int
    ) -> bool:
        n = len(bars)
        if n < lookback + 3 or rsi_vals[-1] is None:
            return False
        prior_window_indices = [
            idx for idx in range(max(0, n - lookback - 1), n - 2)
            if is_finite_num(rsi_vals[idx])
        ]
        if not prior_window_indices:
            return False
        min_idx = min(prior_window_indices, key=lambda idx: bars[idx].low)
        prior_rsi = float(rsi_vals[min_idx])  # type: ignore[arg-type]
        curr_rsi = float(rsi_vals[-1])  # type: ignore[arg-type]
        return (
            bars[-1].low < bars[min_idx].low
            and curr_rsi > prior_rsi
            and curr_rsi < 45.0
            and bars[-1].close > bars[-1].open
        )

    def _detect_bearish_divergence(
        self, bars: Sequence[OHLCV], rsi_vals: Sequence[float | None], lookback: int
    ) -> bool:
        n = len(bars)
        if n < lookback + 3 or rsi_vals[-1] is None:
            return False
        prior_window_indices = [
            idx for idx in range(max(0, n - lookback - 1), n - 2)
            if is_finite_num(rsi_vals[idx])
        ]
        if not prior_window_indices:
            return False
        max_idx = max(prior_window_indices, key=lambda idx: bars[idx].high)
        prior_rsi = float(rsi_vals[max_idx])  # type: ignore[arg-type]
        curr_rsi = float(rsi_vals[-1])  # type: ignore[arg-type]
        return (
            bars[-1].high > bars[max_idx].high
            and curr_rsi < prior_rsi
            and curr_rsi > 55.0
            and bars[-1].close < bars[-1].open
        )

    def _evaluate_latest(
        self,
        bars: Sequence[OHLCV],
        primary_result: IndicatorResult,
        higher_result: IndicatorResult | None,
        state: StrategyState,
    ) -> StrategySignal:
        bar = bars[-1]
        if len(bars) < 2:
            return self._hold_signal(bar, "Need at least 2 bars for RSI evaluation")

        rsi_s = primary_result.series["rsi"]
        atr_val = primary_result.latest("atr")
        if not (is_finite_num(rsi_s[-2]) and is_finite_num(rsi_s[-1])):
            return self._hold_signal(bar, "RSI warm-up incomplete")

        prev_rsi = float(rsi_s[-2])  # type: ignore[arg-type]
        curr_rsi = float(rsi_s[-1])  # type: ignore[arg-type]
        oversold = float(self.param("oversold", 30.0))
        overbought = float(self.param("overbought", 70.0))
        exit_lvl = float(self.param("exit_level", 50.0))
        evidence = {"rsi": curr_rsi, "prev_rsi": prev_rsi, "atr": atr_val}

        if state.active_direction == "long":
            if curr_rsi >= overbought or curr_rsi >= exit_lvl and prev_rsi < exit_lvl:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=(f"RSI reached exit target ({curr_rsi:.1f})",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Long RSI mean-reversion holding", evidence)

        if state.active_direction == "short":
            if curr_rsi <= oversold or curr_rsi <= exit_lvl and prev_rsi > exit_lvl:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=(f"RSI reached short exit target ({curr_rsi:.1f})",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Short RSI mean-reversion holding", evidence)

        div_on = bool(self.param("enable_divergence", True))
        div_lb = int(self.param("divergence_lookback", 10))
        stop_mult = float(self.param("stop_atr_mult", 1.5))
        target_mult = float(self.param("target_atr_mult", 2.5))

        oversold_reversal = prev_rsi <= oversold and curr_rsi > oversold
        overbought_reversal = prev_rsi >= overbought and curr_rsi < overbought
        bull_div = div_on and self._detect_bullish_divergence(bars, rsi_s, div_lb)
        bear_div = div_on and self._detect_bearish_divergence(bars, rsi_s, div_lb)

        if oversold_reversal or bull_div:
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
            reason = (
                f"RSI bullish divergence (RSI={curr_rsi:.1f})"
                if bull_div and not oversold_reversal
                else f"RSI recovered above oversold {oversold} ({prev_rsi:.1f} -> {curr_rsi:.1f})"
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl,
                take_profit_price=tp,
                reasons=(reason,),
                evidence=evidence,
                setup_key=f"rsi:long:{bar.timestamp.isoformat()}",
            )

        if overbought_reversal or bear_div:
            sl = (
                (bar.close + stop_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            tp = (
                (bar.close - target_mult * atr_val)
                if (is_finite_num(atr_val) and atr_val > 0)
                else None
            )  # type: ignore[operator]
            reason = (
                f"RSI bearish divergence (RSI={curr_rsi:.1f})"
                if bear_div and not overbought_reversal
                else (
                    f"RSI rejected below overbought {overbought} ({prev_rsi:.1f} -> {curr_rsi:.1f})"
                )
            )
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl and sl > 0 else None,
                take_profit_price=tp if tp and tp > 0 else None,
                reasons=(reason,),
                evidence=evidence,
                setup_key=f"rsi:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No RSI reversal or divergence setup", evidence)


class MeanReversionStrategy(BaseStrategy):
    """Range-filtered Bollinger Band + RSI mean-reversion strategy."""

    strategy_type = "mean_reversion"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "bb_period": 20,
            "bb_std": 2.0,
            "rsi_period": 14,
            "rsi_oversold": 35.0,
            "rsi_overbought": 65.0,
            "adx_period": 14,
            "max_adx": 30.0,
            "atr_period": 14,
            "stop_atr_mult": 1.5,
        }

    def _validate_params(self) -> None:
        rsi_os = float(self.param("rsi_oversold"))
        rsi_ob = float(self.param("rsi_overbought"))
        if not (0.0 < rsi_os < rsi_ob < 100.0):
            raise ValueError("Require 0 < rsi_oversold < rsi_overbought < 100")
        if int(self.param("bb_period")) < 2:
            raise ValueError("bb_period must be >= 2")
        if float(self.param("max_adx")) <= 0.0:
            raise ValueError("max_adx must be > 0")

    def required_indicators(self) -> dict[str, tuple[IndicatorSpec, ...]]:
        return {
            self._config.primary_timeframe: (
                IndicatorSpec(
                    "bollinger_bands",
                    {
                        "period": int(self.param("bb_period", 20)),
                        "std_dev": float(self.param("bb_std", 2.0)),
                    },
                ),
                IndicatorSpec("rsi", {"period": int(self.param("rsi_period", 14))}),
                IndicatorSpec("adx", {"period": int(self.param("adx_period", 14))}),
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
        bb_u = primary_result.latest("bb_upper")
        bb_m = primary_result.latest("bb_middle")
        bb_l = primary_result.latest("bb_lower")
        rsi_v = primary_result.latest("rsi")
        adx_v = primary_result.latest("adx")
        atr_v = primary_result.latest("atr")

        if not (
            is_finite_num(bb_u)
            and is_finite_num(bb_m)
            and is_finite_num(bb_l)
            and is_finite_num(rsi_v)
            and is_finite_num(adx_v)
        ):
            return self._hold_signal(bar, "Mean-reversion indicators warming up")

        u_f, m_f, l_f = float(bb_u), float(bb_m), float(bb_l)  # type: ignore[arg-type]
        rsi_f, adx_f = float(rsi_v), float(adx_v)  # type: ignore[arg-type]
        max_adx = float(self.param("max_adx", 30.0))
        evidence = {
            "bb_upper": u_f,
            "bb_middle": m_f,
            "bb_lower": l_f,
            "rsi": rsi_f,
            "adx": adx_f,
            "atr": atr_v,
        }

        if state.active_direction == "long":
            if adx_f > max_adx * 1.25 and bar.close < m_f:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=(
                        f"Strong trend regime emerged (ADX={adx_f:.1f}) against mean reversion",
                    ),
                    evidence=evidence,
                )
            if bar.close >= m_f:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_LONG,
                    direction="long",
                    reasons=("Price reverted to Bollinger middle band",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Holding mean-reversion long toward mid-band", evidence)

        if state.active_direction == "short":
            if adx_f > max_adx * 1.25 and bar.close > m_f:
                return self._make_signal(
                    bar,
                    StrategyAction.INVALIDATE,
                    reasons=(
                        f"Strong trend regime emerged (ADX={adx_f:.1f}) against mean reversion",
                    ),
                    evidence=evidence,
                )
            if bar.close <= m_f:
                return self._make_signal(
                    bar,
                    StrategyAction.EXIT_SHORT,
                    direction="short",
                    reasons=("Price reverted to Bollinger middle band",),
                    evidence=evidence,
                )
            return self._hold_signal(bar, "Holding mean-reversion short toward mid-band", evidence)

        if adx_f > max_adx:
            return self._hold_signal(bar, (
                f"Trending regime (ADX={adx_f:.1f} > {max_adx}); skipping mean reversion"
            ), evidence)

        oversold = float(self.param("rsi_oversold", 35.0))
        overbought = float(self.param("rsi_overbought", 65.0))
        stop_mult = float(self.param("stop_atr_mult", 1.5))

        if bar.close <= l_f and rsi_f <= oversold and m_f > bar.close:
            sl = (bar.close - stop_mult * atr_v) if (is_finite_num(atr_v) and atr_v > 0) else None  # type: ignore[operator]
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_LONG,
                direction="long",
                stop_loss_price=sl,
                take_profit_price=m_f,
                invalidation_price=sl,
                reasons=(f"Oversold stretch: close <= BB lower ({l_f:.4f}) & RSI={rsi_f:.1f}",),
                evidence=evidence,
                setup_key=f"mean_reversion:long:{bar.timestamp.isoformat()}",
            )

        if bar.close >= u_f and rsi_f >= overbought and m_f < bar.close:
            sl = (bar.close + stop_mult * atr_v) if (is_finite_num(atr_v) and atr_v > 0) else None  # type: ignore[operator]
            return self._make_signal(
                bar,
                StrategyAction.ENTRY_SHORT,
                direction="short",
                stop_loss_price=sl if sl and sl > 0 else None,
                take_profit_price=m_f if m_f > 0 else None,
                invalidation_price=sl,
                reasons=(f"Overbought stretch: close >= BB upper ({u_f:.4f}) & RSI={rsi_f:.1f}",),
                evidence=evidence,
                setup_key=f"mean_reversion:short:{bar.timestamp.isoformat()}",
            )

        return self._hold_signal(bar, "No mean-reversion band extremity", evidence)
