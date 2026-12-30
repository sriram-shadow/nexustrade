"""Multi-instrument deterministic opportunity scanner for NexusTrade Phase 5."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TypeGuard

from nexustrade.context.analyzer import MarketContextAnalyzer
from nexustrade.context.models import SymbolMarketContext
from nexustrade.core.interfaces import DataProviderInterface
from nexustrade.core.models import OHLCV
from nexustrade.indicators import IndicatorEngine
from nexustrade.scanner.models import (
    MarketTrend,
    OpportunityCandidate,
    RejectedCandidate,
    RejectionReason,
    ScannerConfig,
    ScanResult,
    ScoreBreakdown,
    TrendClassification,
    WatchlistItem,
    build_candidate_id,
    watchlist_from_config,
)
from nexustrade.scanner.trend import classify_market_trend
from nexustrade.scanner.validation import validate_and_filter_closed_bars
from nexustrade.strategy.base import (
    TIMEFRAME_SECONDS,
    BaseStrategy,
    StrategyAction,
    StrategyConfig,
    StrategySignal,
    StrategyState,
    timeframe_duration,
)
from nexustrade.strategy.registry import StrategyRegistry

logger = logging.getLogger(__name__)

_SIDEWAYS_FRIENDLY_STRATEGIES = frozenset(
    {"mean_reversion", "rsi", "support_resistance", "vwap"}
)


def _is_finite_pos(value: float | None) -> TypeGuard[float]:
    return (
        value is not None
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _validate_and_filter_closed_bars(
    bars: Sequence[OHLCV],
    *,
    symbol: str,
    market: str,
    timeframe: str,
    as_of_utc: datetime,
    config: ScannerConfig,
) -> tuple[list[OHLCV] | None, RejectedCandidate | None]:
    return validate_and_filter_closed_bars(
        bars,
        symbol=symbol,
        market=market,
        timeframe=timeframe,
        as_of_utc=as_of_utc,
        min_candles=config.min_candles,
        max_stale_age_seconds=config.max_stale_age_seconds,
    )


class OpportunityScanner:
    """Deterministic multi-instrument opportunity scanner built on Phase 3 & Phase 4."""

    def __init__(
        self,
        *,
        config: ScannerConfig | None = None,
        registry: StrategyRegistry | None = None,
        indicator_engine: IndicatorEngine | None = None,
        custom_strategies: Sequence[BaseStrategy] | None = None,
        context_analyzer: MarketContextAnalyzer | None = None,
    ) -> None:
        self._config = config or ScannerConfig()
        self._registry = registry or StrategyRegistry.default()
        self._indicator_engine = indicator_engine or IndicatorEngine()
        self._custom_strategies = list(custom_strategies or [])
        self._context_analyzer = context_analyzer or MarketContextAnalyzer(
            indicator_engine=self._indicator_engine
        )

        # Strictly validate configured strategy names early so invalid config fails fast.
        if self._config.strategies and not self._custom_strategies:
            for stype in self._config.strategies:
                self._registry.get_class(stype)

        # Isolated state keyed by (strategy_name, normalized_symbol, timeframe)
        self._strategy_states: dict[tuple[str, str, str], StrategyState] = {}
        self._seen_dedup_keys: set[str] = set()

    @property
    def config(self) -> ScannerConfig:
        return self._config

    def reset_state(
        self,
        *,
        strategy_name: str | None = None,
        symbol: str | None = None,
        clear_dedup: bool = True,
    ) -> None:
        """Reset scanner strategy states and optionally deduplication history."""
        norm_sym = symbol.strip().upper() if symbol is not None else None
        if strategy_name is None and norm_sym is None:
            self._strategy_states.clear()
        else:
            to_drop = [
                k
                for k in self._strategy_states
                if (strategy_name is None or k[0] == strategy_name)
                and (norm_sym is None or k[1] == norm_sym)
            ]
            for k in to_drop:
                self._strategy_states.pop(k, None)

        if clear_dedup:
            if norm_sym is None and strategy_name is None:
                self._seen_dedup_keys.clear()
            else:
                self._seen_dedup_keys = {
                    dk
                    for dk in self._seen_dedup_keys
                    if not (
                        (norm_sym is None or dk.startswith(f"{norm_sym}:"))
                        and (strategy_name is None or f":{strategy_name}:" in dk)
                    )
                }

    def _strategies_for_pair(
        self,
        item: WatchlistItem,
        timeframe: str,
        available_higher_tfs: Sequence[str],
        config: ScannerConfig,
    ) -> list[BaseStrategy]:
        if self._custom_strategies:
            selected = item.strategies or config.strategies
            return [
                strat
                for strat in self._custom_strategies
                if strat.config.primary_timeframe == timeframe
                and (
                    not selected
                    or strat.name in selected
                    or strat.strategy_type in selected
                    or strat.strategy_id in selected
                )
            ]

        strategy_names = (
            item.strategies
            or config.strategies
            or self._registry.list_types()
        )
        higher_tf = available_higher_tfs[0] if available_higher_tfs else None
        built: list[BaseStrategy] = []
        for stype in strategy_names:
            cfg = StrategyConfig(
                name=stype,
                primary_timeframe=timeframe,
                higher_timeframe=higher_tf,
                markets=[item.market],
            )
            built.append(self._registry.create(stype, config=cfg))
        return built

    @staticmethod
    def _compute_entry_zone(bar: OHLCV, atr_val: float | None) -> tuple[float, float]:
        price = float(bar.close)
        if _is_finite_pos(atr_val):
            band = min(0.25 * float(atr_val), 0.01 * price)
            lo = max(1e-9, price - band)
            hi = price + band
            return (round(lo, 6), round(hi, 6))
        lo = min(float(bar.low), price)
        hi = max(float(bar.high), price)
        return (round(lo, 6), round(hi, 6))

    @staticmethod
    def _compute_score(
        *,
        direction: str,
        strategy_type: str,
        trend_info: TrendClassification,
        signal: StrategySignal,
        stop_loss: float | None,
        targets: tuple[float, ...],
        reward_risk: float | None,
        peer_trends: Sequence[TrendClassification],
    ) -> ScoreBreakdown:
        # 1. Trend alignment (0..30)
        adx = trend_info.adx
        if (direction == "long" and trend_info.trend == MarketTrend.BULLISH) or (
            direction == "short" and trend_info.trend == MarketTrend.BEARISH
        ):
            base = 20.0
            bonus = min(10.0, max(0.0, (adx - 20.0) * 0.5)) if adx is not None else 4.0
            trend_pts = base + bonus
        elif trend_info.trend == MarketTrend.SIDEWAYS:
            trend_pts = 20.0 if strategy_type in _SIDEWAYS_FRIENDLY_STRATEGIES else 12.0
        else:
            trend_pts = 6.0

        # 2. Indicator confirmation (0..25)
        finite_evidence = sum(
            1
            for v in signal.evidence.values()
            if v is not None and not (isinstance(v, float) and not math.isfinite(v))
        )
        ind_pts = min(15.0, finite_evidence * 3.0) + min(10.0, len(signal.reasons) * 5.0)

        # 3. Setup clarity (0..20) - never rewards or forces an invented 2R target
        clarity = 0.0
        if stop_loss is not None:
            clarity += 8.0
        if targets:
            clarity += 6.0
        elif signal.invalidation_price is not None:
            clarity += 3.0
        if reward_risk is not None:
            clarity += min(6.0, reward_risk * 2.0)

        # 4. Volatility suitability (0..15)
        atr_pct = trend_info.atr_pct
        if atr_pct is None:
            vol_pts = 5.0
        elif atr_pct <= 0.0:
            vol_pts = 0.0
        elif 0.05 <= atr_pct <= 5.0:
            vol_pts = 15.0
        else:
            vol_pts = 8.0

        # 5. Multi-timeframe agreement (0..10)
        desired_trend = MarketTrend.BULLISH if direction == "long" else MarketTrend.BEARISH
        opposite_trend = MarketTrend.BEARISH if direction == "long" else MarketTrend.BULLISH
        if not peer_trends:
            mtf_pts = 5.0
        else:
            agrees = sum(1 for pt in peer_trends if pt.trend == desired_trend)
            opposes = sum(1 for pt in peer_trends if pt.trend == opposite_trend)
            if agrees > 0 and opposes == 0:
                mtf_pts = 10.0
            elif agrees > 0 and opposes > 0:
                mtf_pts = 4.0
            elif opposes > 0:
                mtf_pts = 0.0
            else:
                mtf_pts = 5.0

        total = round(min(100.0, trend_pts + ind_pts + clarity + vol_pts + mtf_pts), 2)
        return ScoreBreakdown(
            trend_alignment=round(trend_pts, 2),
            indicator_confirmation=round(ind_pts, 2),
            setup_clarity=round(clarity, 2),
            volatility_suitability=round(vol_pts, 2),
            mtf_agreement=round(mtf_pts, 2),
            total_score=total,
        )

    def _normalize_watchlist(
        self,
        watchlist: Sequence[WatchlistItem | tuple[str, str]] | None,
        nexus_config: Any = None,
    ) -> list[WatchlistItem]:
        if watchlist is None:
            return watchlist_from_config(nexus_config) if nexus_config is not None else []

        items: list[WatchlistItem] = []
        seen: set[tuple[str, str]] = set()
        for raw in watchlist:
            if isinstance(raw, WatchlistItem):
                item = raw
            elif isinstance(raw, tuple) and len(raw) == 2:
                item = WatchlistItem(symbol=str(raw[0]), market=str(raw[1]))
            else:
                raise ValueError(f"Invalid watchlist entry: {raw!r}")
            key = (item.symbol.upper(), item.market)
            if key not in seen:
                seen.add(key)
                items.append(item)
        return items

    def scan_bars(
        self,
        bars_by_key: Mapping[tuple[str, str], Sequence[OHLCV]],
        *,
        watchlist: Sequence[WatchlistItem | tuple[str, str]] | None = None,
        nexus_config: Any = None,
        as_of: datetime | None = None,
        config: ScannerConfig | None = None,
        fetch_errors: Mapping[tuple[str, str], str] | None = None,
    ) -> ScanResult:
        """Scan pre-loaded OHLCV bars deterministically across instruments and timeframes."""
        cfg = config or self._config
        if cfg is not self._config and cfg.strategies and not self._custom_strategies:
            for stype in cfg.strategies:
                self._registry.get_class(stype)

        now_utc = datetime.now(UTC)
        as_of_utc = (as_of.astimezone(UTC) if as_of is not None else now_utc)
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        items = self._normalize_watchlist(watchlist, nexus_config=nexus_config)
        if not items:
            return ScanResult(
                generated_at=now_utc,
                as_of=as_of_utc,
                watchlist_size=0,
                instruments_scanned=0,
                evaluations_run=0,
                warnings=["Empty watchlist: no instruments configured to scan."],
            )

        trends: dict[str, list[TrendClassification]] = {}
        contexts: dict[str, SymbolMarketContext] = {}
        rejected: list[RejectedCandidate] = []
        raw_candidates: list[OpportunityCandidate] = []
        warnings: list[str] = []
        evaluations_run = 0
        instruments_scanned = 0

        # Lookup helper handling symbol case transparently
        normalized_bars: dict[tuple[str, str], Sequence[OHLCV]] = {
            (sym.strip().upper(), tf): seq for (sym, tf), seq in bars_by_key.items()
        }
        normalized_errors: dict[tuple[str, str], str] = {
            (sym.strip().upper(), tf): msg
            for (sym, tf), msg in (fetch_errors or {}).items()
        }

        for item in items:
            sym_key = item.symbol.upper()
            item_tfs = item.timeframes or cfg.timeframes
            sorted_tfs = sorted(item_tfs, key=lambda tf: TIMEFRAME_SECONDS[tf])

            closed_by_tf: dict[str, list[OHLCV]] = {}
            trend_by_tf: dict[str, TrendClassification] = {}

            for tf in sorted_tfs:
                err_msg = normalized_errors.get((sym_key, tf))
                if err_msg is not None:
                    rejected.append(
                        RejectedCandidate(
                            symbol=item.symbol,
                            market=item.market,
                            timeframe=tf,
                            reason_code=RejectionReason.DATA_UNAVAILABLE,
                            reason_detail=err_msg,
                        )
                    )
                    continue

                raw_bars = normalized_bars.get((sym_key, tf))
                if raw_bars is None:
                    rejected.append(
                        RejectedCandidate(
                            symbol=item.symbol,
                            market=item.market,
                            timeframe=tf,
                            reason_code=RejectionReason.EMPTY_DATA,
                            reason_detail=f"No bars available for ({item.symbol}, {tf})",
                        )
                    )
                    continue

                closed, rej = _validate_and_filter_closed_bars(
                    raw_bars,
                    symbol=item.symbol,
                    market=item.market,
                    timeframe=tf,
                    as_of_utc=as_of_utc,
                    config=cfg,
                )
                if rej is not None or closed is None:
                    assert rej is not None
                    rejected.append(rej)
                    continue

                closed_by_tf[tf] = closed
                trend_cls = classify_market_trend(
                    closed, market=item.market, indicator_engine=self._indicator_engine
                )
                trend_by_tf[tf] = trend_cls

            if trend_by_tf:
                trends[item.symbol] = [trend_by_tf[tf] for tf in sorted_tfs if tf in trend_by_tf]
                instruments_scanned += 1
            else:
                warnings.append(
                    f"All requested timeframes unavailable or invalid for {item.symbol}"
                )
                continue

            sym_ctx: SymbolMarketContext | None = None
            if cfg.include_market_context:
                sym_ctx, _ = self._context_analyzer.analyze_symbol(
                    closed_by_tf,
                    symbol=item.symbol,
                    market=item.market,
                    as_of=as_of_utc,
                    already_validated_closed=True,
                )
                if sym_ctx is not None:
                    contexts[item.symbol] = sym_ctx

            for tf in sorted_tfs:
                closed = closed_by_tf.get(tf)
                if closed is None:
                    continue
                trend_info = trend_by_tf[tf]
                peer_trends = [t for k, t in trend_by_tf.items() if k != tf]
                higher_tfs = [
                    htf
                    for htf in sorted_tfs
                    if htf in closed_by_tf
                    and TIMEFRAME_SECONDS[htf] > TIMEFRAME_SECONDS[tf]
                    and len(closed_by_tf[htf]) >= 25
                ]
                strategies = self._strategies_for_pair(item, tf, higher_tfs, cfg)
                tf_entry_count = 0

                for strat in strategies:
                    if not strat.supports_symbol(item.symbol, market=item.market):
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                market_trend=trend_info.trend,
                                reason_code=RejectionReason.MARKET_NOT_SUPPORTED,
                                reason_detail=(
                                    f"{strat.name} does not support {item.symbol} ({item.market})"
                                ),
                            )
                        )
                        continue

                    evaluations_run += 1
                    state_key = (strat.strategy_id or strat.name, sym_key, tf)
                    state = self._strategy_states.setdefault(state_key, StrategyState())
                    htf_bars = (
                        closed_by_tf.get(strat.config.higher_timeframe)
                        if strat.config.higher_timeframe
                        else None
                    )
                    signal = strat.evaluate_bar(
                        closed,
                        higher_timeframe_bars=htf_bars,
                        indicator_engine=self._indicator_engine,
                        state=state,
                        market=item.market,
                    )

                    if signal.action == StrategyAction.HOLD:
                        reason_text = signal.reasons[0] if signal.reasons else ""
                        if (
                            state.active_direction is not None
                            or "Duplicate setup suppressed" in reason_text
                            or "Already in " in reason_text
                        ):
                            rejected.append(
                                RejectedCandidate(
                                    symbol=item.symbol,
                                    market=item.market,
                                    timeframe=tf,
                                    strategy_name=strat.name,
                                    direction=state.active_direction,
                                    market_trend=trend_info.trend,
                                    signal_timestamp=signal.timestamp,
                                    reason_code=RejectionReason.DUPLICATE_SETUP,
                                    reason_detail=reason_text
                                    or f"Active {state.active_direction} setup already tracked",
                                    evidence=dict(signal.evidence),
                                )
                            )
                        continue

                    if signal.action not in {StrategyAction.ENTRY_LONG, StrategyAction.ENTRY_SHORT}:
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.NON_ENTRY_SIGNAL,
                                reason_detail=(
                                    f"Emitted {signal.action.value}: "
                                    + (
                                        "; ".join(signal.reasons)
                                        if signal.reasons
                                        else "management/invalidation signal"
                                    )
                                ),
                                evidence=dict(signal.evidence),
                            )
                        )
                        continue

                    tf_entry_count += 1
                    direction = "long" if signal.action == StrategyAction.ENTRY_LONG else "short"

                    setup_token = signal.setup_key or signal.timestamp.isoformat()
                    strat_identity = strat.strategy_id or strat.name
                    dedup_key = f"{sym_key}:{tf}:{direction}:{strat_identity}:{setup_token}"
                    if cfg.deduplicate and dedup_key in self._seen_dedup_keys:
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                direction=direction,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.DUPLICATE_SETUP,
                                reason_detail=f"Duplicate setup already recorded ({dedup_key})",
                                evidence=dict(signal.evidence),
                            )
                        )
                        continue

                    entry_price = float(closed[-1].close)
                    stop_loss: float | None = None
                    if _is_finite_pos(signal.stop_loss_price):
                        sl_cand = float(signal.stop_loss_price)  # type: ignore[arg-type]
                        if (direction == "long" and sl_cand < entry_price) or (
                            direction == "short" and sl_cand > entry_price
                        ):
                            stop_loss = round(sl_cand, 6)

                    targets: tuple[float, ...] = ()
                    if _is_finite_pos(signal.take_profit_price):
                        tp_cand = float(signal.take_profit_price)  # type: ignore[arg-type]
                        if (direction == "long" and tp_cand > entry_price) or (
                            direction == "short" and tp_cand < entry_price
                        ):
                            targets = (round(tp_cand, 6),)

                    reward_risk: float | None = None
                    if stop_loss is not None and targets:
                        risk_dist = abs(entry_price - stop_loss)
                        reward_dist = abs(targets[0] - entry_price)
                        if risk_dist > 0.0:
                            reward_risk = round(reward_dist / risk_dist, 4)

                    breakdown = self._compute_score(
                        direction=direction,
                        strategy_type=strat.strategy_type,
                        trend_info=trend_info,
                        signal=signal,
                        stop_loss=stop_loss,
                        targets=targets,
                        reward_risk=reward_risk,
                        peer_trends=peer_trends,
                    )

                    # Direction & regime filters
                    if direction not in cfg.allowed_directions:
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                direction=direction,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.FILTER_EXCLUDED,
                                reason_detail=f"Direction '{direction}' excluded by scanner config",
                                score=breakdown.total_score,
                                evidence=dict(signal.evidence),
                            )
                        )
                        continue

                    if trend_info.trend not in cfg.allowed_trends:
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                direction=direction,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.FILTER_EXCLUDED,
                                reason_detail=(
                                    f"Trend '{trend_info.trend}' excluded by scanner config"
                                ),
                                score=breakdown.total_score,
                                evidence=dict(signal.evidence),
                            )
                        )
                        continue

                    if cfg.min_reward_risk is not None and (
                        reward_risk is None or reward_risk < cfg.min_reward_risk
                    ):
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                direction=direction,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.LOW_REWARD_RISK,
                                reason_detail=(
                                    f"Reward/risk {reward_risk} below minimum {cfg.min_reward_risk}"
                                ),
                                score=breakdown.total_score,
                                evidence=dict(signal.evidence),
                            )
                        )
                        continue

                    tf_ctx = sym_ctx.timeframe_contexts.get(tf) if sym_ctx is not None else None
                    # Prefer symbol-level suitability: it incorporates higher-timeframe
                    # anchoring and MTF conflict penalties. Fall back to local timeframe
                    # suitability only when a symbol-level assessment is unavailable.
                    suit = (
                        sym_ctx.suitable_strategies.get(strat.strategy_type)
                        if sym_ctx is not None
                        else None
                    )
                    if suit is None and tf_ctx is not None:
                        suit = tf_ctx.suitability.get(strat.strategy_type)

                    if cfg.filter_by_regime_suitability and suit is not None and (
                        not suit.suitable
                        or suit.suitability_score < cfg.min_regime_suitability_score
                    ):
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                direction=direction,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.REGIME_UNSUITABLE,
                                reason_detail=(
                                    f"{strat.strategy_type} unsuitable for "
                                    f"{tf_ctx.regime.value if tf_ctx else 'current'} "
                                    f"regime ({', '.join(suit.reasons)})"
                                ),
                                score=breakdown.total_score,
                                evidence={
                                    **signal.evidence,
                                    "suitability_score": suit.suitability_score,
                                },
                            )
                        )
                        continue

                    if breakdown.total_score < cfg.min_quality_score:
                        rejected.append(
                            RejectedCandidate(
                                symbol=item.symbol,
                                market=item.market,
                                timeframe=tf,
                                strategy_name=strat.name,
                                direction=direction,
                                market_trend=trend_info.trend,
                                signal_timestamp=signal.timestamp,
                                reason_code=RejectionReason.LOW_QUALITY_SCORE,
                                reason_detail=(
                                    f"Quality score {breakdown.total_score:.2f} < min "
                                    f"{cfg.min_quality_score:.2f}"
                                ),
                                score=breakdown.total_score,
                                evidence=dict(signal.evidence),
                            )
                        )
                        continue

                    closed_at = closed[-1].timestamp.astimezone(UTC) + timeframe_duration(tf)
                    strat_meta = strat.config.metadata or {}
                    cand = OpportunityCandidate(
                        candidate_id=build_candidate_id(
                            item.symbol, tf, strat.strategy_id, direction, signal.timestamp
                        ),
                        dedup_key=dedup_key,
                        symbol=item.symbol,
                        market=item.market,
                        timeframe=tf,
                        direction=direction,
                        market_trend=trend_info.trend,
                        strategy_id=strat.strategy_id,
                        strategy_name=strat.name,
                        strategy_version=strat.version,
                        strategy_config_id=(
                            str(strat_meta["config_id"]) if strat_meta.get("config_id") else None
                        ),
                        strategy_config_version=(
                            str(strat_meta["config_version"])
                            if strat_meta.get("config_version")
                            else None
                        ),
                        strategy_params_snapshot=(
                            dict(strat.config.params) if strat_meta.get("config_id") else {}
                        ),
                        signal_timestamp=signal.timestamp,
                        closed_at=closed_at,
                        entry_price=round(entry_price, 6),
                        entry_zone=self._compute_entry_zone(closed[-1], trend_info.atr),
                        stop_loss_price=stop_loss,
                        targets=targets,
                        reward_risk_ratio=reward_risk,
                        invalidation_price=signal.invalidation_price,
                        score=breakdown.total_score,
                        score_breakdown=breakdown,
                        reasons=signal.reasons,
                        evidence={**signal.evidence, "market_trend": trend_info.trend.value},
                        market_regime=tf_ctx.regime.value if tf_ctx is not None else None,
                        volatility_regime=tf_ctx.volatility.value if tf_ctx is not None else None,
                        mtf_alignment=sym_ctx.mtf_alignment.value if sym_ctx is not None else None,
                        regime_suitable=suit.suitable if suit is not None else None,
                        regime_suitability_score=suit.suitability_score
                        if suit is not None
                        else None,
                        paper_only=True,
                        manual_approval_required=True,
                    )
                    if cfg.deduplicate:
                        self._seen_dedup_keys.add(dedup_key)
                    raw_candidates.append(cand)

                if tf_entry_count == 0 and strategies:
                    rejected.append(
                        RejectedCandidate(
                            symbol=item.symbol,
                            market=item.market,
                            timeframe=tf,
                            market_trend=trend_info.trend,
                            reason_code=RejectionReason.NO_STRATEGY_SIGNAL,
                            reason_detail=(
                                f"Evaluated {len(strategies)} strategies on {item.symbol} ({tf}); "
                                "no qualifying entry triggered"
                            ),
                        )
                    )

        raw_candidates.sort(
            key=lambda c: (
                -c.score,
                c.symbol,
                TIMEFRAME_SECONDS.get(c.timeframe, 0),
                c.strategy_name,
                c.direction,
                c.signal_timestamp,
            )
        )
        accepted = raw_candidates[: cfg.max_candidates]
        for overflow in raw_candidates[cfg.max_candidates :]:
            rejected.append(
                RejectedCandidate(
                    symbol=overflow.symbol,
                    market=overflow.market,
                    timeframe=overflow.timeframe,
                    strategy_name=overflow.strategy_name,
                    direction=overflow.direction,
                    market_trend=overflow.market_trend,
                    signal_timestamp=overflow.signal_timestamp,
                    reason_code=RejectionReason.FILTER_EXCLUDED,
                    reason_detail=f"Excluded by max_candidates limit ({cfg.max_candidates})",
                    score=overflow.score,
                    evidence=overflow.evidence,
                )
            )

        return ScanResult(
            generated_at=now_utc,
            as_of=as_of_utc,
            watchlist_size=len(items),
            instruments_scanned=instruments_scanned,
            evaluations_run=evaluations_run,
            trends=trends,
            contexts=contexts,
            candidates=accepted,
            rejected=rejected,
            warnings=warnings,
            paper_only=True,
            manual_approval_required=True,
            orders_created=0,
        )

    async def scan_provider(
        self,
        data_provider: DataProviderInterface,
        *,
        watchlist: Sequence[WatchlistItem | tuple[str, str]] | None = None,
        nexus_config: Any = None,
        as_of: datetime | None = None,
        config: ScannerConfig | None = None,
    ) -> ScanResult:
        """Fetch historical OHLCV bars for configured watchlists and run deterministic scan."""
        cfg = config or self._config
        as_of_utc = as_of.astimezone(UTC) if as_of is not None else datetime.now(UTC)
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        items = self._normalize_watchlist(watchlist, nexus_config=nexus_config)
        bars_by_key: dict[tuple[str, str], Sequence[OHLCV]] = {}
        fetch_errors: dict[tuple[str, str], str] = {}

        set_symbol_market = getattr(data_provider, "set_symbol_market", None)
        for item in items:
            item_tfs = item.timeframes or cfg.timeframes
            for tf in item_tfs:
                lookback_bars = max(cfg.min_candles, cfg.history_bars_buffer)
                # Multiply calendar span generously for session closures / weekends
                multiplier = 4 if tf in {"15m", "1h", "4h"} else 2
                start = as_of_utc - timeframe_duration(tf) * (lookback_bars * multiplier)
                if callable(set_symbol_market):
                    set_symbol_market(item.symbol, item.market)
                try:
                    bars = await data_provider.get_ohlcv(item.symbol, tf, start, as_of_utc)
                    bars_by_key[(item.symbol.upper(), tf)] = bars
                except Exception as exc:
                    fetch_errors[(item.symbol.upper(), tf)] = str(exc)[:300]

        return self.scan_bars(
            bars_by_key,
            watchlist=items,
            as_of=as_of_utc,
            config=cfg,
            fetch_errors=fetch_errors,
        )
