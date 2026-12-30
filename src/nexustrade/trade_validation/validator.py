"""Phase 8 Trade Setup Validation Engine & SQLite Audit Store."""

from __future__ import annotations

import math
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from nexustrade.backtest.research import MarketCostProfile
from nexustrade.committee.models import CommitteeDecision, CommitteeVerdict
from nexustrade.context import MarketContextAnalyzer, SymbolMarketContext
from nexustrade.context.validation import validate_and_filter_closed_bars
from nexustrade.core.models import OHLCV
from nexustrade.scanner.models import OpportunityCandidate
from nexustrade.strategy.base import timeframe_duration
from nexustrade.trade_validation.models import (
    CheckSeverity,
    CommitteeSummaryForSetup,
    CostEstimate,
    EntryOrderType,
    PositionSizingPlan,
    ProfitTarget,
    SetupValidationConfig,
    SetupValidationStatus,
    StructuralStopPlan,
    ValidatedTradePlan,
    ValidationCheckRecord,
)


def _finite_pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def _normalize_direction(raw: str) -> Literal["LONG", "SHORT"]:
    norm = raw.strip().upper()
    if norm in {"LONG", "BUY", "STRONG_BUY"}:
        return "LONG"
    if norm in {"SHORT", "SELL", "STRONG_SELL"}:
        return "SHORT"
    raise ValueError(f"Direction must be LONG/SHORT (or buy/sell), got {raw!r}")


def _allocate_partial_exits(count: int) -> list[float]:
    if count <= 1:
        return [1.0]
    if count == 2:
        return [0.5, 0.5]
    if count == 3:
        return [0.4, 0.35, 0.25]
    base = round(1.0 / count, 4)
    allocs = [base] * (count - 1)
    allocs.append(round(1.0 - sum(allocs), 4))
    return allocs


class SetupValidationStore:
    """SQLite persistence store preserving valid, review, and rejected trade setups."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS validated_trade_plans (
                        plan_id TEXT PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        direction TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        status TEXT NOT NULL,
                        validated_at TEXT NOT NULL,
                        plan_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save(self, plan: ValidatedTradePlan) -> None:
        payload = plan.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO validated_trade_plans (
                        plan_id, symbol, direction, timeframe, status, validated_at, plan_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        plan.plan_id,
                        plan.symbol,
                        plan.direction,
                        plan.timeframe,
                        plan.status.value,
                        plan.validated_at.isoformat(),
                        payload,
                    ),
                )
        finally:
            conn.close()

    def load(self, plan_id: str) -> ValidatedTradePlan | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT plan_json FROM validated_trade_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            return ValidatedTradePlan.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def list_plans(
        self,
        *,
        symbol: str | None = None,
        status: SetupValidationStatus | None = None,
        limit: int = 50,
    ) -> list[ValidatedTradePlan]:
        clauses: list[str] = []
        params: list[Any] = []
        if symbol is not None:
            clauses.append("UPPER(symbol) = ?")
            params.append(symbol.strip().upper())
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))

        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT plan_json FROM validated_trade_plans
                {where}
                ORDER BY validated_at DESC LIMIT ?
                """,
                params,
            ).fetchall()
            return [ValidatedTradePlan.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()


class TradeSetupValidator:
    """
    Objective trade setup validator combining closed market data, Phase 6 context, and Phase 7
    committee.
    """

    def __init__(
        self,
        *,
        config: SetupValidationConfig | None = None,
        context_analyzer: MarketContextAnalyzer | None = None,
        store: SetupValidationStore | None = None,
    ) -> None:
        self._config = config or SetupValidationConfig()
        self._context_analyzer = context_analyzer or MarketContextAnalyzer()
        self._store = store

    @property
    def config(self) -> SetupValidationConfig:
        return self._config

    def _parse_candidate_fields(
        self, candidate: OpportunityCandidate | Mapping[str, Any]
    ) -> dict[str, Any]:
        if isinstance(candidate, OpportunityCandidate):
            return {
                "symbol": candidate.symbol,
                "market": candidate.market,
                "direction": _normalize_direction(candidate.direction),
                "timeframe": candidate.timeframe,
                "strategy_name": candidate.strategy_name,
                "strategy_config_id": candidate.strategy_config_id,
                "strategy_config_version": candidate.strategy_config_version,
                "strategy_params_snapshot": dict(candidate.strategy_params_snapshot),
                "signal_timestamp": candidate.signal_timestamp,
                "entry_price": candidate.entry_price,
                "entry_zone": candidate.entry_zone,
                "stop_loss_price": candidate.stop_loss_price,
                "targets": list(candidate.targets),
                "invalidation_price": candidate.invalidation_price,
                "reasons": list(candidate.reasons),
                "provenance": ["phase5_scanner"],
            }
        raw = dict(candidate)
        if "symbol" not in raw or not str(raw["symbol"]).strip():
            raise ValueError("Candidate must include 'symbol'")
        if "direction" not in raw:
            raise ValueError("Candidate must include 'direction'")
        if "timeframe" not in raw or not str(raw["timeframe"]).strip():
            raise ValueError("Candidate must include 'timeframe'")

        raw_targets = raw.get("targets") or ()
        if isinstance(raw_targets, (int, float)):
            raw_targets = [raw_targets]
        if not raw_targets and raw.get("take_profit_price") is not None:
            raw_targets = [raw["take_profit_price"]]

        ez = raw.get("entry_zone")
        zone_tuple = (
            (float(ez[0]), float(ez[1]))
            if isinstance(ez, (list, tuple)) and len(ez) == 2
            else None
        )
        sig_ts = raw.get("signal_timestamp")
        if isinstance(sig_ts, str):
            sig_ts = datetime.fromisoformat(sig_ts.replace("Z", "+00:00"))
        if sig_ts is not None and (
            not isinstance(sig_ts, datetime)
            or sig_ts.tzinfo is None
            or sig_ts.utcoffset() is None
        ):
            raise ValueError("signal_timestamp must be timezone-aware")

        return {
            "symbol": str(raw["symbol"]).strip(),
            "market": str(raw.get("market") or "us_equity").strip(),
            "direction": _normalize_direction(str(raw["direction"])),
            "timeframe": str(raw["timeframe"]).strip(),
            "strategy_name": raw.get("strategy_name"),
            "strategy_config_id": raw.get("strategy_config_id"),
            "strategy_config_version": raw.get("strategy_config_version"),
            "strategy_params_snapshot": dict(raw.get("strategy_params_snapshot") or {}),
            "signal_timestamp": sig_ts,
            "entry_price": raw.get("entry_price"),
            "entry_zone": zone_tuple,
            "stop_loss_price": raw.get("stop_loss_price"),
            "targets": list(raw_targets),
            "invalidation_price": raw.get("invalidation_price"),
            "reasons": list(raw.get("reasons") or ()),
            "provenance": ["supplied_setup"],
        }

    def _estimate_costs(
        self,
        *,
        cost_profile: MarketCostProfile | CostEstimate | Mapping[str, Any] | None,
        entry_price: float,
        exit_price: float | None,
    ) -> CostEstimate:
        if cost_profile is None:
            return CostEstimate(
                cost_data_available=False,
                notes=[
                    "No market cost profile supplied; spread, slippage, and commission unavailable "
                    "(not assumed zero)."
                ],
            )
        if isinstance(cost_profile, CostEstimate):
            return cost_profile

        if isinstance(cost_profile, MarketCostProfile):
            if (
                cost_profile.commission_pct is None
                or cost_profile.spread_pct is None
                or cost_profile.slippage_pct is None
            ):
                return CostEstimate(
                    commission_pct=cost_profile.commission_pct,
                    spread_pct=cost_profile.spread_pct,
                    slippage_pct=cost_profile.slippage_pct,
                    other_cost_pct=0.0,
                    cost_data_available=False,
                    notes=[
                        "Incomplete cost profile: commission_pct, spread_pct, and slippage_pct are "
                        "required."
                    ],
                )
            comm = cost_profile.commission_pct
            spread = cost_profile.spread_pct
            slip = cost_profile.slippage_pct
            other = 0.0
        else:
            raw_comm = cost_profile.get("commission_pct")
            raw_spread = cost_profile.get("spread_pct")
            raw_slip = cost_profile.get("slippage_pct")
            raw_other = cost_profile.get("other_cost_pct", 0.0)
            if raw_comm is None or raw_spread is None or raw_slip is None:
                return CostEstimate(
                    commission_pct=float(raw_comm) if raw_comm is not None else None,
                    spread_pct=float(raw_spread) if raw_spread is not None else None,
                    slippage_pct=float(raw_slip) if raw_slip is not None else None,
                    other_cost_pct=float(raw_other or 0.0),
                    cost_data_available=False,
                    notes=[
                        "Incomplete cost profile: commission_pct, spread_pct, and slippage_pct are "
                        "required."
                    ],
                )
            comm = float(raw_comm)
            spread = float(raw_spread)
            slip = float(raw_slip)
            other = float(raw_other or 0.0)

        for label, val in (
            ("commission_pct", comm),
            ("spread_pct", spread),
            ("slippage_pct", slip),
            ("other_cost_pct", other),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{label} must be finite and >= 0")

        ref_exit = exit_price if (exit_price is not None and exit_price > 0.0) else entry_price
        # Round-trip cost per 1 unit: commission & slippage on entry + exit + full spread + other
        per_unit = (
            (comm + slip) * (entry_price + ref_exit)
            + spread * entry_price
            + other * entry_price
        )
        return CostEstimate(
            commission_pct=comm,
            spread_pct=spread,
            slippage_pct=slip,
            other_cost_pct=other,
            cost_data_available=True,
            per_unit_round_trip_cost=round(per_unit, 6),
        )

    def _build_structural_stop(
        self,
        *,
        direction: Literal["LONG", "SHORT"],
        entry_price: float,
        supplied_stop: Any,
        tf_ctx: Any,
        atr: float | None,
    ) -> tuple[StructuralStopPlan | None, ValidationCheckRecord]:
        cfg = self._config
        buf = (cfg.atr_stop_buffer_mult * atr) if (atr is not None and atr > 0.0) else 0.0

        # If caller explicitly provided a stop, validate sign & relationship FIRST
        if supplied_stop is not None:
            sl_val = _finite_pos(supplied_stop)
            if sl_val is None:
                return None, ValidationCheckRecord(
                    check_name="structural_stop_loss",
                    status=CheckSeverity.FAIL,
                    detail=(
                        f"Supplied stop_loss_price ({supplied_stop!r}) is not finite and positive"
                    ),
                )
            if direction == "LONG" and sl_val >= entry_price:
                return None, ValidationCheckRecord(
                    check_name="structural_stop_loss",
                    status=CheckSeverity.FAIL,
                    detail=(
                        f"LONG stop ({sl_val:.4f}) must be strictly below entry ({entry_price:.4f})"
                    ),
                )
            if direction == "SHORT" and sl_val <= entry_price:
                return None, ValidationCheckRecord(
                    check_name="structural_stop_loss",
                    status=CheckSeverity.FAIL,
                    detail=(
                        f"SHORT stop ({sl_val:.4f}) must be strictly above entry "
                        f"({entry_price:.4f})"
                    ),
                )

            dist = abs(entry_price - sl_val)
            rpct = dist / entry_price
            if rpct < cfg.min_stop_distance_pct or rpct > cfg.max_stop_distance_pct:
                return None, ValidationCheckRecord(
                    check_name="structural_stop_loss",
                    status=CheckSeverity.FAIL,
                    detail=(
                        f"Stop distance {rpct * 100:.2f}% outside allowed band "
                        f"[{cfg.min_stop_distance_pct * 100:.2f}%, "
                        f"{cfg.max_stop_distance_pct * 100:.2f}%]"
                    ),
                )
            plan = StructuralStopPlan(
                stop_loss_price=round(sl_val, 6),
                structure_anchor=round(sl_val, 6),
                structure_source="supplied_strategy_stop",
                volatility_buffer=round(buf, 6),
                atr_used=round(atr, 6) if atr is not None else None,
                distance=round(dist, 6),
                risk_pct=round(rpct, 6),
                explanation=(
                    f"Validated supplied stop at {sl_val:.4f} "
                    f"(risk={dist:.4f}, {rpct * 100:.2f}% of entry)."
                ),
            )
            return plan, ValidationCheckRecord(
                check_name="structural_stop_loss",
                status=CheckSeverity.PASS,
                detail=plan.explanation,
                evidence={"stop_loss_price": plan.stop_loss_price, "risk_pct": plan.risk_pct},
            )

        # Derive objective structural stop from Phase 6 swing highs/lows & S/R levels
        anchors: list[tuple[float, str]] = []
        struct = tf_ctx.structure if tf_ctx is not None else None
        if struct is not None:
            if direction == "LONG":
                for sp in struct.swing_lows:
                    if sp.price < entry_price:
                        anchors.append((sp.price, "swing_low"))
                for lvl in struct.support_levels:
                    if lvl < entry_price:
                        anchors.append((lvl, "clustered_support"))
            else:
                for sp in struct.swing_highs:
                    if sp.price > entry_price:
                        anchors.append((sp.price, "swing_high"))
                for lvl in struct.resistance_levels:
                    if lvl > entry_price:
                        anchors.append((lvl, "clustered_resistance"))

        if not anchors:
            return None, ValidationCheckRecord(
                check_name="structural_stop_loss",
                status=CheckSeverity.FAIL,
                detail=(
                    f"No confirmed structural {'support/swing-low' if direction == 'LONG' else (
                        'resistance/swing-high'
                    )} "
                    "level available on the protective side of entry; refusing arbitrary "
                    "fixed-percentage default."
                ),
            )

        # Choose the closest credible protective anchor with ATR buffer outside it
        if direction == "LONG":
            anchor_price, src = max(anchors, key=lambda x: x[0])
            stop_price = max(1e-6, anchor_price - buf)
        else:
            anchor_price, src = min(anchors, key=lambda x: x[0])
            stop_price = anchor_price + buf

        dist = abs(entry_price - stop_price)
        rpct = dist / entry_price
        if rpct < cfg.min_stop_distance_pct or rpct > cfg.max_stop_distance_pct:
            return None, ValidationCheckRecord(
                check_name="structural_stop_loss",
                status=CheckSeverity.FAIL,
                detail=(
                    f"Derived structural stop at {stop_price:.4f} yields {rpct * 100:.2f}% risk, "
                    f"outside [{cfg.min_stop_distance_pct * 100:.2f}%, "
                    f"{cfg.max_stop_distance_pct * 100:.2f}%]"
                ),
            )

        explanation = (
            f"Anchored to {src} at {anchor_price:.4f} with {cfg.atr_stop_buffer_mult}x ATR buffer "
            f"({buf:.4f}) -> stop={stop_price:.4f} ({rpct * 100:.2f}% risk)."
        )
        plan = StructuralStopPlan(
            stop_loss_price=round(stop_price, 6),
            structure_anchor=round(anchor_price, 6),
            structure_source=src,
            volatility_buffer=round(buf, 6),
            atr_used=round(atr, 6) if atr is not None else None,
            distance=round(dist, 6),
            risk_pct=round(rpct, 6),
            explanation=explanation,
        )
        return plan, ValidationCheckRecord(
            check_name="structural_stop_loss",
            status=CheckSeverity.PASS,
            detail=explanation,
            evidence={
                "anchor": anchor_price,
                "source": src,
                "stop_loss_price": plan.stop_loss_price,
            },
        )

    def _build_realistic_targets(
        self,
        *,
        direction: Literal["LONG", "SHORT"],
        entry_price: float,
        stop_plan: StructuralStopPlan | None,
        supplied_targets: Sequence[Any],
        tf_ctx: Any,
        cost_profile: MarketCostProfile | CostEstimate | Mapping[str, Any] | None,
    ) -> tuple[list[ProfitTarget], float | None, float | None, CostEstimate, ValidationCheckRecord]:
        cfg = self._config
        raw_candidates: list[tuple[float, str]] = []

        # Validate explicitly supplied targets first (reject wrong-side values cleanly!)
        for raw_t in supplied_targets:
            t_val = _finite_pos(raw_t)
            if t_val is None:
                return (
                    [],
                    None,
                    None,
                    self._estimate_costs(
                        cost_profile=cost_profile, entry_price=entry_price, exit_price=None
                    ),
                    ValidationCheckRecord(
                        check_name="realistic_targets",
                        status=CheckSeverity.FAIL,
                        detail=f"Supplied target price {raw_t!r} is not finite and positive",
                    ),
                )
            if direction == "LONG" and t_val <= entry_price:
                return (
                    [],
                    None,
                    None,
                    self._estimate_costs(
                        cost_profile=cost_profile, entry_price=entry_price, exit_price=None
                    ),
                    ValidationCheckRecord(
                        check_name="realistic_targets",
                        status=CheckSeverity.FAIL,
                        detail=(
                            f"LONG target ({t_val:.4f}) must be strictly above entry "
                            f"({entry_price:.4f})"
                        ),
                    ),
                )
            if direction == "SHORT" and t_val >= entry_price:
                return (
                    [],
                    None,
                    None,
                    self._estimate_costs(
                        cost_profile=cost_profile, entry_price=entry_price, exit_price=None
                    ),
                    ValidationCheckRecord(
                        check_name="realistic_targets",
                        status=CheckSeverity.FAIL,
                        detail=(
                            f"SHORT target ({t_val:.4f}) must be strictly below entry "
                            f"({entry_price:.4f})"
                        ),
                    ),
                )
            raw_candidates.append((t_val, "supplied_target"))

        # Enrich with objective structural S/R & confirmed swing targets from Phase 6
        struct = tf_ctx.structure if tf_ctx is not None else None
        if struct is not None:
            if direction == "LONG":
                for lvl in struct.resistance_levels:
                    if lvl > entry_price:
                        raw_candidates.append((lvl, "clustered_resistance"))
                for sp in struct.swing_highs:
                    if sp.price > entry_price:
                        raw_candidates.append((sp.price, "swing_high"))
            else:
                for lvl in struct.support_levels:
                    if lvl < entry_price:
                        raw_candidates.append((lvl, "clustered_support"))
                for sp in struct.swing_lows:
                    if sp.price < entry_price:
                        raw_candidates.append((sp.price, "swing_low"))

        if not raw_candidates:
            cost_est = self._estimate_costs(
                cost_profile=cost_profile, entry_price=entry_price, exit_price=None
            )
            return (
                [],
                None,
                None,
                cost_est,
                ValidationCheckRecord(
                    check_name="realistic_targets",
                    status=CheckSeverity.FAIL,
                    detail=(
                        "No realistic structural or supplied target levels available on profitable "
                        "side "
                        "(refusing arbitrary fixed 2R projection)."
                    ),
                ),
            )

        # Sort outward from entry & deduplicate levels within 0.25% of each other
        ordered = sorted(
            raw_candidates,
            key=lambda item: abs(item[0] - entry_price),
        )
        deduped: list[tuple[float, str]] = []
        for price, src in ordered:
            if not deduped or abs(price - deduped[-1][0]) / max(entry_price, 1e-9) > 0.0025:
                deduped.append((price, src))
            if len(deduped) >= cfg.max_targets:
                break

        allocs = _allocate_partial_exits(len(deduped))
        stop_dist = stop_plan.distance if stop_plan is not None else None
        targets_out: list[ProfitTarget] = []

        weighted_gross_rr = 0.0
        weighted_net_rr = 0.0
        any_cost_avail = False

        for idx, ((t_price, src), alloc) in enumerate(zip(deduped, allocs), start=1):
            gross_reward = abs(t_price - entry_price)
            gross_rr = (gross_reward / stop_dist) if (stop_dist and stop_dist > 0.0) else 0.0
            c_est = self._estimate_costs(
                cost_profile=cost_profile, entry_price=entry_price, exit_price=t_price
            )
            net_reward: float | None = None
            net_rr: float | None = None
            if c_est.cost_data_available and c_est.per_unit_round_trip_cost is not None:
                any_cost_avail = True
                net_reward = gross_reward - c_est.per_unit_round_trip_cost
                if stop_dist and stop_dist > 0.0:
                    net_rr = net_reward / stop_dist
                    weighted_net_rr += alloc * net_rr

            weighted_gross_rr += alloc * gross_rr
            targets_out.append(
                ProfitTarget(
                    label=f"T{idx}_{src}",
                    price=round(t_price, 6),
                    partial_exit_pct=alloc,
                    source=src,
                    gross_reward=round(gross_reward, 6),
                    gross_rr=round(gross_rr, 4),
                    net_reward=round(net_reward, 6) if net_reward is not None else None,
                    net_rr=round(net_rr, 4) if net_rr is not None else None,
                )
            )

        top_cost = self._estimate_costs(
            cost_profile=cost_profile,
            entry_price=entry_price,
            exit_price=targets_out[0].price,
        )
        overall_gross = round(weighted_gross_rr, 4) if stop_dist else None
        overall_net = round(weighted_net_rr, 4) if (stop_dist and any_cost_avail) else None

        if any_cost_avail and overall_net is not None:
            if overall_net < cfg.min_net_reward_risk:
                return (
                    targets_out,
                    overall_gross,
                    overall_net,
                    top_cost,
                    ValidationCheckRecord(
                        check_name="realistic_targets",
                        status=CheckSeverity.FAIL,
                        detail=(
                            f"Net reward/risk after costs ({overall_net:.2f}R) below minimum "
                            f"{cfg.min_net_reward_risk:.2f}R"
                        ),
                        evidence={"overall_net_rr": overall_net, "overall_gross_rr": overall_gross},
                    ),
                )
            return (
                targets_out,
                overall_gross,
                overall_net,
                top_cost,
                ValidationCheckRecord(
                    check_name="realistic_targets",
                    status=CheckSeverity.PASS,
                    detail=(
                        f"{len(targets_out)} structural target(s): gross={overall_gross:.2f}R, "
                        f"net after costs={overall_net:.2f}R."
                    ),
                    evidence={"overall_net_rr": overall_net, "overall_gross_rr": overall_gross},
                ),
            )

        if overall_gross is not None and overall_gross < cfg.min_net_reward_risk:
            return (
                targets_out,
                overall_gross,
                None,
                top_cost,
                ValidationCheckRecord(
                    check_name="realistic_targets",
                    status=CheckSeverity.FAIL,
                    detail=(
                        f"Gross reward/risk ({overall_gross:.2f}R) already below minimum "
                        f"{cfg.min_net_reward_risk:.2f}R even before transaction costs."
                    ),
                    evidence={"overall_gross_rr": overall_gross},
                ),
            )

        gross_str = f"{overall_gross:.2f}R" if overall_gross is not None else (
            "unavailable (no valid stop)"
        )
        if stop_dist is None or overall_gross is None:
            return (
                targets_out,
                None,
                None,
                top_cost,
                ValidationCheckRecord(
                    check_name="realistic_targets",
                    status=CheckSeverity.WARNING
                    if any_cost_avail
                    else (
                        CheckSeverity.WARNING
                        if cfg.allow_missing_cost_profile_review
                        else CheckSeverity.FAIL
                    ),
                    detail=(
                        f"{len(targets_out)} structural target(s) found, but reward/risk cannot be "
                        "evaluated "
                        "without a valid structural stop-loss."
                    ),
                    evidence={
                        "target_count": len(targets_out),
                        "cost_data_available": any_cost_avail,
                    },
                ),
            )

        status = (
            CheckSeverity.WARNING
            if cfg.allow_missing_cost_profile_review
            else CheckSeverity.FAIL
        )
        return (
            targets_out,
            overall_gross,
            None,
            top_cost,
            ValidationCheckRecord(
                check_name="realistic_targets",
                status=status,
                detail=(
                    f"{len(targets_out)} target(s) found (gross={gross_str}), "
                    "but transaction cost data is unavailable; net R:R cannot be confirmed."
                ),
                evidence={"overall_gross_rr": overall_gross, "cost_data_available": False},
            ),
        )

    def _compute_sizing(
        self,
        *,
        entry_price: float,
        stop_plan: StructuralStopPlan | None,
        cost_profile: MarketCostProfile | CostEstimate | Mapping[str, Any] | None,
        portfolio_value: float | None,
        risk_per_trade_pct: float | None,
        costs: CostEstimate,
    ) -> tuple[PositionSizingPlan, CostEstimate]:
        if portfolio_value is None or stop_plan is None or stop_plan.distance <= 0.0:
            missing = []
            if portfolio_value is None:
                missing.append("portfolio_value")
            if stop_plan is None:
                missing.append("stop_loss")
            return (
                PositionSizingPlan(
                    sizing_inputs_available=False,
                    notes=[
                        "Position quantity not computed because required sizing input(s) "
                        f"unavailable: {', '.join(missing)}"
                    ],
                ),
                costs,
            )

        if not math.isfinite(portfolio_value) or portfolio_value <= 0.0:
            raise ValueError("portfolio_value must be finite and positive when supplied")

        rpct = (
            float(risk_per_trade_pct)
            if risk_per_trade_pct is not None
            else self._config.default_risk_pct
        )
        if not math.isfinite(rpct) or not (0.0 < rpct <= 0.10):
            raise ValueError("risk_per_trade_pct must be in (0, 0.10]")

        budget = portfolio_value * rpct
        raw_qty = budget / stop_plan.distance
        step = cost_profile.quantity_step if isinstance(cost_profile, MarketCostProfile) else 1.0
        min_qty = (
            cost_profile.minimum_quantity
            if isinstance(cost_profile, MarketCostProfile)
            else 1.0
        )

        qty = math.floor(raw_qty / step) * step
        max_notional_qty = math.floor((portfolio_value / entry_price) / step) * step
        qty = min(qty, max_notional_qty)
        notes: list[str] = []
        if qty < min_qty:
            notes.append(
                f"Calculated quantity {qty:.4f} is below minimum_quantity {min_qty:.4f}; quantity "
                "clamped to 0."
            )
            qty = 0.0

        notional = round(qty * entry_price, 4)
        max_loss = round(qty * stop_plan.distance, 4)
        updated_costs = costs
        if costs.cost_data_available and costs.per_unit_round_trip_cost is not None:
            updated_costs = costs.model_copy(
                update={"estimated_total_cost": round(costs.per_unit_round_trip_cost * qty, 4)}
            )

        return (
            PositionSizingPlan(
                sizing_inputs_available=True,
                sizing_model="fixed_fraction_structural",
                portfolio_value=portfolio_value,
                risk_per_trade_pct=rpct,
                risk_budget_amount=round(budget, 4),
                estimated_quantity=round(qty, 6),
                quantity_step=step,
                minimum_quantity=min_qty,
                estimated_notional=notional,
                estimated_max_loss=max_loss,
                notes=notes,
            ),
            updated_costs,
        )

    def _evaluate_committee_alignment(
        self,
        *,
        direction: Literal["LONG", "SHORT"],
        decision: CommitteeDecision | None,
    ) -> tuple[CommitteeSummaryForSetup | None, ValidationCheckRecord]:
        if decision is None:
            status = (
                CheckSeverity.FAIL
                if self._config.require_committee
                else CheckSeverity.PASS
            )
            detail = (
                "Committee opinion required by config but not supplied"
                if self._config.require_committee
                else "No AI committee review attached (deterministic validation standalone)"
            )
            return None, ValidationCheckRecord(
                check_name="committee_alignment", status=status, detail=detail
            )

        summary = CommitteeSummaryForSetup(
            verdict=decision.verdict,
            confidence=decision.confidence,
            confidence_note=decision.confidence_note,
            valid_agent_count=decision.valid_agent_count,
            failed_agent_count=decision.failed_agent_count,
            insufficient_data_count=decision.insufficient_data_count,
            failed_agents=list(decision.failed_agents),
            disagreement_detected=decision.disagreement_detected,
            disagreement_summary=decision.disagreement_summary,
            opinions=list(decision.opinions),
            review_mode=decision.review_mode,
            escalated=decision.escalated,
            escalation_reasons=list(decision.escalation_reasons),
            invoked_agents=list(decision.invoked_agents),
            skipped_agents=list(decision.skipped_agents),
            distinct_upstream_providers=list(decision.distinct_upstream_providers),
            independent_provider_count=decision.independent_provider_count,
            correlated_provider_warning=decision.correlated_provider_warning,
            deferred_models=list(decision.deferred_models),
            advisory_only=True,
        )

        opposes = (direction == "LONG" and decision.verdict == CommitteeVerdict.SELL) or (
            direction == "SHORT" and decision.verdict == CommitteeVerdict.BUY
        )
        if opposes:
            sev = (
                CheckSeverity.FAIL
                if self._config.reject_on_committee_conflict
                else CheckSeverity.WARNING
            )
            return summary, ValidationCheckRecord(
                check_name="committee_alignment",
                status=sev,
                detail=(
                    f"AI committee verdict ({decision.verdict.value}) directly opposes "
                    f"setup direction ({direction})"
                ),
            )

        if decision.verdict == CommitteeVerdict.INSUFFICIENT_DATA:
            sev = (
                CheckSeverity.FAIL
                if decision.evidence_quality == "insufficient"
                else CheckSeverity.WARNING
            )
            return summary, ValidationCheckRecord(
                check_name="committee_alignment",
                status=sev,
                detail=(
                    f"Committee returned INSUFFICIENT_DATA "
                    f"(valid={decision.valid_agent_count}, failed={decision.failed_agents})"
                ),
            )

        if (
            decision.disagreement_detected
            or decision.failed_agent_count > 0
            or decision.verdict == CommitteeVerdict.HOLD
        ):
            return summary, ValidationCheckRecord(
                check_name="committee_alignment",
                status=CheckSeverity.WARNING,
                detail=(
                    f"Committee requires human review: verdict={decision.verdict.value}, "
                    f"disagreement={decision.disagreement_detected}, "
                    f"failed_agents={decision.failed_agents}"
                ),
            )

        return summary, ValidationCheckRecord(
            check_name="committee_alignment",
            status=CheckSeverity.PASS,
            detail=(
                f"Committee supports {direction} setup ({decision.valid_agent_count} valid votes)."
            ),
        )

    def _finalize(self, plan: ValidatedTradePlan) -> ValidatedTradePlan:
        if self._store is not None:
            self._store.save(plan)
        return plan

    def validate(
        self,
        candidate: OpportunityCandidate | Mapping[str, Any],
        bars: Sequence[OHLCV],
        *,
        market_context: SymbolMarketContext | None = None,
        committee_decision: CommitteeDecision | None = None,
        cost_profile: MarketCostProfile | CostEstimate | Mapping[str, Any] | None = None,
        portfolio_value: float | None = None,
        risk_per_trade_pct: float | None = None,
        as_of: datetime | None = None,
    ) -> ValidatedTradePlan:
        """
        Validate a setup candidate against closed market data, structure, costs, and committee.
        """
        parsed = self._parse_candidate_fields(candidate)
        symbol = parsed["symbol"]
        market = parsed["market"]
        direction: Literal["LONG", "SHORT"] = parsed["direction"]
        timeframe = parsed["timeframe"]
        now_utc = datetime.now(UTC)
        as_of_utc = as_of.astimezone(UTC) if as_of is not None else now_utc
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("as_of must be timezone-aware")

        plan_id = uuid.uuid4().hex[:16]
        checks: list[ValidationCheckRecord] = []
        warnings: list[str] = []
        rejections: list[str] = []
        supporting: list[str] = list(parsed["reasons"])
        invalidations: list[str] = []
        provenance: list[str] = list(parsed["provenance"])

        # 1. Closed Market Data & Freshness
        closed, bar_rej = validate_and_filter_closed_bars(
            bars,
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            as_of_utc=as_of_utc,
            min_candles=self._config.min_candles,
            max_stale_age_seconds=self._config.max_stale_age_seconds,
        )
        if bar_rej is not None or closed is None:
            msg = bar_rej.reason_detail if bar_rej else "Market data unavailable"
            checks.append(
                ValidationCheckRecord(
                    check_name="closed_market_data",
                    status=CheckSeverity.FAIL,
                    detail=msg,
                )
            )
            comm_sum, comm_chk = self._evaluate_committee_alignment(
                direction=direction, decision=committee_decision
            )
            checks.append(comm_chk)
            return self._finalize(
                ValidatedTradePlan(
                    plan_id=plan_id,
                    validated_at=now_utc,
                    as_of=as_of_utc,
                    status=SetupValidationStatus.INVALID,
                    symbol=symbol,
                    market=market,
                    direction=direction,
                    timeframe=timeframe,
                    strategy_name=parsed["strategy_name"],
                    strategy_config_id=parsed["strategy_config_id"],
                    strategy_config_version=parsed["strategy_config_version"],
                    strategy_params_snapshot=dict(parsed["strategy_params_snapshot"]),
                    committee=comm_sum,
                    rejection_reasons=[msg],
                    checks=checks,
                    data_provenance=provenance,
                    summary=f"INVALID {direction} {symbol}: {msg}",
                    paper_only=True,
                    manual_approval_required=True,
                    orders_created=0,
                )
            )

        last_bar = closed[-1]
        closed_at = last_bar.timestamp.astimezone(UTC) + timeframe_duration(timeframe)
        sources = sorted({b.source for b in closed if b.source})
        provenance = list(dict.fromkeys(sources + provenance))
        source_ts = {
            "first_closed_bar": closed[0].timestamp.isoformat(),
            "last_closed_bar": last_bar.timestamp.isoformat(),
            "last_bar_closed_at": closed_at.isoformat(),
            "closed_bar_count": len(closed),
            "signal_timestamp": (
                parsed["signal_timestamp"].isoformat()
                if parsed["signal_timestamp"] is not None
                else None
            ),
        }

        sig_ts = parsed["signal_timestamp"]
        if sig_ts is not None and (
            sig_ts.tzinfo is None or sig_ts.utcoffset() is None
        ):
            raise ValueError("signal_timestamp must be timezone-aware")
        if sig_ts is not None and sig_ts.astimezone(UTC) > as_of_utc:
            msg = (
                f"Candidate signal_timestamp ({sig_ts.isoformat()}) is after validation as_of "
                f"({as_of_utc.isoformat()})"
            )
            checks.append(
                ValidationCheckRecord(
                    check_name="closed_market_data", status=CheckSeverity.FAIL, detail=msg
                )
            )
            return self._finalize(
                ValidatedTradePlan(
                    plan_id=plan_id,
                    validated_at=now_utc,
                    as_of=as_of_utc,
                    status=SetupValidationStatus.INVALID,
                    symbol=symbol,
                    market=market,
                    direction=direction,
                    timeframe=timeframe,
                    strategy_name=parsed["strategy_name"],
                    rejection_reasons=[msg],
                    checks=checks,
                    source_timestamps=source_ts,
                    data_provenance=provenance,
                    summary=f"INVALID {direction} {symbol}: lookahead signal timestamp rejected.",
                )
            )

        checks.append(
            ValidationCheckRecord(
                check_name="closed_market_data",
                status=CheckSeverity.PASS,
                detail=(
                    f"Validated {len(closed)} closed {timeframe} candles through "
                    f"{closed_at.isoformat()}."
                ),
            )
        )

        # 2. Phase 6 Context & Structure (reuse or analyze on exact closed bars)
        tf_ctx = None
        if market_context is not None:
            supplied_context = market_context.timeframe_contexts.get(timeframe)
            # Reuse only context computed for this exact instrument and last closed bar.
            # A stale or cross-symbol context must never influence stops/targets.
            if (
                market_context.symbol.strip().upper() == symbol.strip().upper()
                and market_context.market == market
                and market_context.as_of.tzinfo is not None
                and market_context.as_of.astimezone(UTC) <= as_of_utc
                and supplied_context is not None
                and supplied_context.symbol.strip().upper() == symbol.strip().upper()
                and supplied_context.market == market
                and supplied_context.timeframe == timeframe
                and supplied_context.last_bar_timestamp.astimezone(UTC)
                    == last_bar.timestamp.astimezone(UTC)
                and math.isclose(
                    supplied_context.close, float(last_bar.close), rel_tol=1e-9, abs_tol=1e-9
                )
            ):
                tf_ctx = supplied_context
                provenance.append("phase6_context")
        if tf_ctx is None:
            tf_ctx, _ = self._context_analyzer.analyze_timeframe(
                closed,
                symbol=symbol,
                market=market,
                timeframe=timeframe,
                as_of=as_of_utc,
                already_validated_closed=True,
            )
            if tf_ctx is not None and "phase6_context" not in provenance:
                provenance.append("phase6_context")

        raw_atr = tf_ctx.metrics.get("atr") if tf_ctx is not None else None
        atr = float(raw_atr) if raw_atr is not None else None

        # 3. Entry Validation
        raw_entry = parsed["entry_price"]
        entry_price = _finite_pos(raw_entry) if raw_entry is not None else float(last_bar.close)
        if entry_price is None:
            msg = f"Invalid entry_price: {raw_entry!r}"
            checks.append(
                ValidationCheckRecord(
                    check_name="entry_validation", status=CheckSeverity.FAIL, detail=msg
                )
            )
            return self._finalize(
                ValidatedTradePlan(
                    plan_id=plan_id,
                    validated_at=now_utc,
                    as_of=as_of_utc,
                    status=SetupValidationStatus.INVALID,
                    symbol=symbol,
                    market=market,
                    direction=direction,
                    timeframe=timeframe,
                    strategy_name=parsed["strategy_name"],
                    rejection_reasons=[msg],
                    checks=checks,
                    source_timestamps=source_ts,
                    data_provenance=provenance,
                    summary=f"INVALID {direction} {symbol}: {msg}",
                )
            )

        diff = abs(entry_price - float(last_bar.close))
        max_dev = (
            self._config.max_entry_deviation_atr * atr
            if (atr is not None and atr > 0.0)
            else self._config.max_entry_deviation_pct * float(last_bar.close)
        )
        entry_zone = parsed["entry_zone"]
        if entry_zone is None:
            band = min(0.25 * atr, 0.01 * entry_price) if (atr and atr > 0.0) else 0.0
            entry_zone = (round(max(1e-6, entry_price - band), 6), round(entry_price + band, 6))
        elif (
            not all(math.isfinite(float(bound)) and float(bound) > 0.0 for bound in entry_zone)
            or entry_zone[0] > entry_zone[1]
            or not entry_zone[0] <= entry_price <= entry_zone[1]
        ):
            msg = (
                f"Invalid entry_zone {entry_zone!r}: bounds must be finite, positive, ordered, "
                f"and contain entry_price {entry_price:.4f}"
            )
            checks.append(
                ValidationCheckRecord(
                    check_name="entry_validation", status=CheckSeverity.FAIL, detail=msg
                )
            )
            entry_zone = None

        if diff > max_dev:
            msg = (
                f"Entry price ({entry_price:.4f}) deviates from closed close "
                f"({last_bar.close:.4f}) "
                f"by {diff:.4f} > max tolerance {max_dev:.4f}"
            )
            checks.append(
                ValidationCheckRecord(
                    check_name="entry_validation", status=CheckSeverity.FAIL, detail=msg
                )
            )
        elif not any(c.check_name == "entry_validation" for c in checks):
            entry_type = (
                EntryOrderType.LIMIT_ZONE
                if diff > 1e-6 and entry_zone is not None and entry_zone[0] < entry_zone[1]
                else EntryOrderType.MARKET
            )
            checks.append(
                ValidationCheckRecord(
                    check_name="entry_validation",
                    status=CheckSeverity.PASS,
                    detail=(
                        f"{entry_type.value} entry validated at {entry_price:.4f} "
                        f"(close={last_bar.close:.4f})."
                    ),
                )
            )

        entry_type = (
            EntryOrderType.LIMIT_ZONE
            if diff > 1e-6 and entry_zone is not None and entry_zone[0] < entry_zone[1]
            else EntryOrderType.MARKET
        )

        # 4. Structural Stop-Loss
        stop_plan, stop_chk = self._build_structural_stop(
            direction=direction,
            entry_price=entry_price,
            supplied_stop=parsed["stop_loss_price"],
            tf_ctx=tf_ctx,
            atr=atr,
        )
        checks.append(stop_chk)

        # 5. Realistic Targets & Cost-Aware Net R:R
        targets_out, gross_rr, net_rr, cost_est, tgt_chk = self._build_realistic_targets(
            direction=direction,
            entry_price=entry_price,
            stop_plan=stop_plan,
            supplied_targets=parsed["targets"],
            tf_ctx=tf_ctx,
            cost_profile=cost_profile,
        )
        checks.append(tgt_chk)

        # 6. Position Sizing Plan
        sizing_plan, final_costs = self._compute_sizing(
            entry_price=entry_price,
            stop_plan=stop_plan,
            cost_profile=cost_profile,
            portfolio_value=portfolio_value,
            risk_per_trade_pct=risk_per_trade_pct,
            costs=cost_est,
        )
        if not sizing_plan.sizing_inputs_available:
            warnings.extend(sizing_plan.notes)
        if sizing_plan.estimated_quantity == 0.0 and sizing_plan.notes:
            checks.append(
                ValidationCheckRecord(
                    check_name="position_sizing",
                    status=CheckSeverity.FAIL,
                    detail=sizing_plan.notes[0],
                )
            )

        # 7. Committee Alignment
        if committee_decision is not None and "phase7_committee" not in provenance:
            provenance.append("phase7_committee")
        comm_summary, comm_chk = self._evaluate_committee_alignment(
            direction=direction, decision=committee_decision
        )
        checks.append(comm_chk)

        # 8. Invalidation & Evidence Synthesis
        if stop_plan is not None:
            invalidations.append(stop_plan.explanation)
        if parsed["invalidation_price"] is not None:
            invalidations.append(f"Setup invalidation trigger level: {parsed[(
                'invalidation_price'
            )]}")
        if committee_decision is not None:
            for op in committee_decision.opinions:
                invalidations.extend(op.invalidation_conditions[:2])
        if tf_ctx is not None:
            supporting.extend(tf_ctx.reasons)

        for chk in checks:
            if chk.status == CheckSeverity.FAIL:
                rejections.append(f"[{chk.check_name}] {chk.detail}")
            elif chk.status == CheckSeverity.WARNING:
                warnings.append(f"[{chk.check_name}] {chk.detail}")

        if not final_costs.cost_data_available and final_costs.notes:
            warnings.extend(final_costs.notes)

        if rejections:
            final_status = SetupValidationStatus.INVALID
            summary = f"INVALID {direction} {symbol} ({timeframe}): {rejections[0]}"
        elif any(chk.status == CheckSeverity.WARNING for chk in checks):
            final_status = SetupValidationStatus.NEEDS_REVIEW
            summary = f"NEEDS_REVIEW {direction} {symbol} ({timeframe}): {warnings[0]}"
        else:
            final_status = SetupValidationStatus.VALID
            rr_str = f"net_rr={net_rr:.2f}R" if net_rr is not None else f"gross_rr={gross_rr:.2f}R"
            stop_text = (
                f"{stop_plan.stop_loss_price:.4f}" if stop_plan is not None else "unavailable"
            )
            summary = (
                f"VALID {direction} {symbol} ({timeframe}): entry={entry_price:.4f}, "
                f"stop={stop_text}, {len(targets_out)} target(s), {rr_str}."
            )

        plan = ValidatedTradePlan(
            plan_id=plan_id,
            validated_at=now_utc,
            as_of=as_of_utc,
            status=final_status,
            symbol=symbol,
            market=market,
            direction=direction,
            timeframe=timeframe,
            strategy_name=parsed["strategy_name"],
            strategy_config_id=parsed["strategy_config_id"],
            strategy_config_version=parsed["strategy_config_version"],
            strategy_params_snapshot=dict(parsed["strategy_params_snapshot"]),
            entry_type=entry_type,
            entry_price=round(entry_price, 6),
            entry_zone=entry_zone,
            stop_loss=stop_plan,
            targets=targets_out,
            overall_gross_rr=gross_rr,
            overall_net_rr=net_rr,
            costs=final_costs,
            position_sizing=sizing_plan,
            committee=comm_summary,
            invalidation_conditions=list(dict.fromkeys(invalidations)),
            supporting_evidence=list(dict.fromkeys(supporting)),
            warnings=list(dict.fromkeys(warnings)),
            rejection_reasons=list(dict.fromkeys(rejections)),
            checks=checks,
            source_timestamps=source_ts,
            data_provenance=provenance,
            summary=summary,
            paper_only=True,
            manual_approval_required=True,
            orders_created=0,
        )
        return self._finalize(plan)
