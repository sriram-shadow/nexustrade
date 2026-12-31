"""Read-only frozen V2.2.1 signal adapters for the seven independent sleeves.

Strictly causal (closed-candle only) and read-only: emits CandidateSignal objects
with auto_submitted=False. Never submits or executes orders automatically.
"""

from __future__ import annotations

import math
from typing import Any

from nexustrade.core.models import OHLCV
from nexustrade.indicators.engine import IndicatorEngine
from nexustrade.strategy.base import StrategyAction, StrategyConfig, StrategyState
from nexustrade.strategy.registry import StrategyRegistry
from nexustrade.virtual_sleeves.models import CandidateSignal


def _sma(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    acc = 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= period:
            acc -= values[i - period]
        if i >= period - 1:
            out[i] = acc / period
    return out


def _wilder_rsi(closes: list[float], period: int) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out
    gains = sum(max(closes[i] - closes[i - 1], 0.0) for i in range(1, period + 1))
    losses = sum(max(closes[i - 1] - closes[i], 0.0) for i in range(1, period + 1))
    ag, al = gains / period, losses / period
    out[period] = 100.0 if al == 0 else (100.0 - 100.0 / (1.0 + ag / al))
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0.0)) / period
        al = (al * (period - 1) + max(-d, 0.0)) / period
        out[i] = 100.0 if al == 0 else (100.0 - 100.0 / (1.0 + ag / al))
    return out


def _bollinger_pct_b(
    closes: list[float], period: int = 20, mult: float = 2.0
) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    for i in range(period - 1, n):
        w = closes[i - period + 1 : i + 1]
        mean = sum(w) / period
        std = math.sqrt(sum((x - mean) ** 2 for x in w) / period)
        out[i] = 0.5 if std == 0 else (closes[i] - (mean - mult * std)) / (2.0 * mult * std)
    return out


def _atr_wilder(bars: list[OHLCV], period: int = 14) -> list[float | None]:
    n = len(bars)
    out: list[float | None] = [None] * n
    if n < period + 1:
        return out
    trs = [bars[0].high - bars[0].low]
    for i in range(1, n):
        b, pc = bars[i], bars[i - 1].close
        trs.append(max(b.high - b.low, abs(b.high - pc), abs(b.low - pc)))
    prev = sum(trs[1 : period + 1]) / period
    out[period] = prev
    for i in range(period + 1, n):
        prev = (prev * (period - 1) + trs[i]) / period
        out[i] = prev
    return out


def eval_ibs_latest(bars: list[OHLCV], market: str) -> CandidateSignal | None:
    if not bars:
        return None
    b = bars[-1]
    rng = b.high - b.low
    if rng <= 0:
        return None
    atr = _atr_wilder(bars, 14)[-1]
    ibs = (b.close - b.low) / rng
    if ibs > 0.8:
        return CandidateSignal(
            sleeve_id="ibs_1d",
            symbol=b.symbol,
            market=market,
            action="exit_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason=f"ibs={ibs:.2f}>0.8",
        )
    if ibs < 0.2:
        return CandidateSignal(
            sleeve_id="ibs_1d",
            symbol=b.symbol,
            market=market,
            action="enter_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            atr_14=atr,
            signal_strength=(0.2 - ibs) / 0.2,
            reason=f"ibs={ibs:.2f}<0.2",
        )
    return None


def eval_connors_rsi2_latest(bars: list[OHLCV], market: str) -> CandidateSignal | None:
    if len(bars) < 201:
        return None
    c = [b.close for b in bars]
    s200 = _sma(c, 200)[-1]
    s5 = _sma(c, 5)[-1]
    r2 = _wilder_rsi(c, 2)[-1]
    atr = _atr_wilder(bars, 14)[-1]
    if s200 is None or s5 is None or r2 is None:
        return None
    b = bars[-1]
    if b.close > s5:
        return CandidateSignal(
            sleeve_id="connors_rsi2_1d",
            symbol=b.symbol,
            market=market,
            action="exit_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason="close_gt_sma5",
        )
    if b.close > s200 and r2 < 5.0:
        return CandidateSignal(
            sleeve_id="connors_rsi2_1d",
            symbol=b.symbol,
            market=market,
            action="enter_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            atr_14=atr,
            signal_strength=(5.0 - r2) / 5.0,
            reason=f"rsi2={r2:.1f}<5",
        )
    return None


def eval_rayner_rsi10_latest(bars: list[OHLCV], market: str) -> CandidateSignal | None:
    if len(bars) < 201:
        return None
    c = [b.close for b in bars]
    s200 = _sma(c, 200)[-1]
    r10 = _wilder_rsi(c, 10)[-1]
    atr = _atr_wilder(bars, 14)[-1]
    if s200 is None or r10 is None:
        return None
    b = bars[-1]
    if r10 > 40.0:
        return CandidateSignal(
            sleeve_id="rayner_rsi10_1d",
            symbol=b.symbol,
            market=market,
            action="exit_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason="rsi10_gt_40",
        )
    if b.close > s200 and r10 < 30.0:
        return CandidateSignal(
            sleeve_id="rayner_rsi10_1d",
            symbol=b.symbol,
            market=market,
            action="enter_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            max_hold_bars=10,
            atr_14=atr,
            signal_strength=(30.0 - r10) / 30.0,
            reason=f"rsi10={r10:.1f}<30",
        )
    return None


def eval_connors_double7_latest(bars: list[OHLCV], market: str) -> CandidateSignal | None:
    if len(bars) < 201:
        return None
    c = [b.close for b in bars]
    s200 = _sma(c, 200)[-1]
    atr = _atr_wilder(bars, 14)[-1]
    if s200 is None:
        return None
    b = bars[-1]
    win = c[-7:]
    if b.close >= max(win):
        return CandidateSignal(
            sleeve_id="connors_double7_1d",
            symbol=b.symbol,
            market=market,
            action="exit_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason="7d_high",
        )
    if b.close > s200 and b.close <= min(win):
        rng = max(max(win) - min(win), 1e-9)
        return CandidateSignal(
            sleeve_id="connors_double7_1d",
            symbol=b.symbol,
            market=market,
            action="enter_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            atr_14=atr,
            signal_strength=min((max(win) - b.close) / rng, 1.0),
            reason="7d_low",
        )
    return None


def eval_connors_pct_b_latest(bars: list[OHLCV], market: str) -> CandidateSignal | None:
    if len(bars) < 201:
        return None
    c = [b.close for b in bars]
    s200 = _sma(c, 200)[-1]
    pb = _bollinger_pct_b(c, 20, 2.0)
    atr = _atr_wilder(bars, 14)[-1]
    p0, p1, p2 = pb[-1], pb[-2], pb[-3]
    if s200 is None or p0 is None or p1 is None or p2 is None:
        return None
    b = bars[-1]
    if p0 > 0.8:
        return CandidateSignal(
            sleeve_id="connors_pct_b_1d",
            symbol=b.symbol,
            market=market,
            action="exit_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason="pctb_gt_0.8",
        )
    if b.close > s200 and p0 < 0.2 and p1 < 0.2 and p2 < 0.2:
        return CandidateSignal(
            sleeve_id="connors_pct_b_1d",
            symbol=b.symbol,
            market=market,
            action="enter_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            atr_14=atr,
            signal_strength=min(max(0.2 - p0, 0.0) / 0.4, 1.0),
            reason=f"pctb_3d={p0:.2f}<0.2",
        )
    return None


def eval_builtin_latest(
    bars: list[OHLCV],
    market: str,
    strategy_type: str,
    registry: StrategyRegistry | None = None,
    indicator_engine: IndicatorEngine | None = None,
) -> CandidateSignal | None:
    """Evaluate a built-in NexusTrade strategy on the latest closed candle."""
    if len(bars) < 60:
        return None
    reg = registry or StrategyRegistry.default()
    eng = indicator_engine or IndicatorEngine()
    cls = reg.get_class(strategy_type)
    strat = reg.create(
        strategy_type,
        config=StrategyConfig(
            name=strategy_type,
            primary_timeframe="1d",
            params=cls.default_params(),
        ),
    )
    specs = strat.required_indicators().get("1d", ())
    full_res = eng.compute(bars, specs)
    atr = _atr_wilder(bars, 14)[-1]
    state = StrategyState()
    sig: Any = strat._evaluate_latest(bars, full_res, None, state)
    act = sig.action
    b = bars[-1]
    sid = f"nt_{strategy_type}_1d"
    if act == StrategyAction.ENTRY_LONG:
        sl = (
            float(sig.stop_loss_price)
            if (sig.stop_loss_price and 0 < sig.stop_loss_price < b.close)
            else None
        )
        tp = (
            float(sig.take_profit_price)
            if (sig.take_profit_price and sig.take_profit_price > b.close)
            else None
        )
        return CandidateSignal(
            sleeve_id=sid,
            symbol=b.symbol,
            market=market,
            action="enter_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            stop_loss=sl,
            take_profit=tp,
            atr_14=atr,
            signal_strength=0.5,
            reason=strategy_type,
        )
    if act in (StrategyAction.EXIT_LONG, StrategyAction.INVALIDATE):
        return CandidateSignal(
            sleeve_id=sid,
            symbol=b.symbol,
            market=market,
            action="exit_long",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason=f"{strategy_type}_exit_long",
        )
    if act == StrategyAction.ENTRY_SHORT and getattr(strat.config, "allow_short", False):
        sl = (
            float(sig.stop_loss_price)
            if (sig.stop_loss_price and sig.stop_loss_price > b.close)
            else None
        )
        tp = (
            float(sig.take_profit_price)
            if (sig.take_profit_price and 0 < sig.take_profit_price < b.close)
            else None
        )
        return CandidateSignal(
            sleeve_id=sid,
            symbol=b.symbol,
            market=market,
            action="enter_short",
            signal_time=b.timestamp,
            reference_close=b.close,
            stop_loss=sl,
            take_profit=tp,
            atr_14=atr,
            signal_strength=0.5,
            reason=strategy_type,
        )
    if act == StrategyAction.EXIT_SHORT:
        return CandidateSignal(
            sleeve_id=sid,
            symbol=b.symbol,
            market=market,
            action="exit_short",
            signal_time=b.timestamp,
            reference_close=b.close,
            reason=f"{strategy_type}_exit_short",
        )
    return None


def generate_latest_signals(
    bars_by_symbol: dict[str, list[OHLCV]],
    markets_by_symbol: dict[str, str],
) -> list[CandidateSignal]:
    """Produce read-only candidate signals across all seven frozen sleeves.

    Does NOT suppress same-symbol signals across different sleeves.
    Does NOT submit or execute any orders.
    """
    reg = StrategyRegistry.default()
    eng = IndicatorEngine()
    out: list[CandidateSignal] = []
    for sym, bars in bars_by_symbol.items():
        if not bars:
            continue
        mkt = markets_by_symbol.get(sym, "us_equity")
        evaluators = [
            eval_ibs_latest(bars, mkt),
            eval_connors_double7_latest(bars, mkt),
            eval_connors_pct_b_latest(bars, mkt),
            eval_connors_rsi2_latest(bars, mkt),
            eval_rayner_rsi10_latest(bars, mkt),
            eval_builtin_latest(bars, mkt, "supertrend", reg, eng),
            eval_builtin_latest(bars, mkt, "sma_crossover", reg, eng),
        ]
        for sig in evaluators:
            if sig is not None:
                out.append(sig)
    return out
