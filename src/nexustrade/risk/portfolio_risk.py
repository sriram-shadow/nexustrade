"""Phase 9 Deterministic Risk Management, Portfolio Sizing, and Audit Store."""

from __future__ import annotations

import logging
import math
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from nexustrade.backtest.research import MarketCostProfile
from nexustrade.core.models import (
    CompositeSignal,
    Order,
    OrderSide,
    OrderType,
    PortfolioState,
    Position,
    SignalDirection,
)
from nexustrade.risk.circuit_breaker import CircuitBreaker
from nexustrade.risk.india_rules import IndiaRiskRules
from nexustrade.trade_validation.models import (
    ProfitTarget,
    SetupValidationStatus,
    StructuralStopPlan,
    ValidatedTradePlan,
)

logger = logging.getLogger(__name__)


class RiskVerdict(StrEnum):
    APPROVED = "approved"
    REDUCED = "reduced"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


class RiskCheckOutcome(StrEnum):
    PASS = "pass"
    REDUCED = "reduced"
    WARNING = "warning"
    FAIL = "fail"


class RiskCheckRecord(BaseModel):
    """Individual deterministic risk check record."""

    check_name: str
    outcome: RiskCheckOutcome
    detail: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class MarketConstraints(BaseModel):
    """Market-specific lot, minimum quantity, tick size, and shortability constraints."""

    market: str = "us_equity"
    lot_size: float = 1.0
    minimum_quantity: float = 1.0
    tick_size: float | None = None
    is_fno: bool = False
    shortable: bool = True

    @field_validator("lot_size", "minimum_quantity")
    @classmethod
    def _val_pos(cls, value: float, info: Any) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{info.field_name} must be finite and > 0")
        return float(value)

    @field_validator("tick_size")
    @classmethod
    def _val_tick(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("tick_size must be finite and > 0")
        return float(value) if value is not None else None


class PortfolioRiskConfig(BaseModel):
    """Portfolio-level risk limits compatible with NexusTrade RiskConfig."""

    risk_per_trade_pct: float = 0.01
    max_position_pct: float = 0.05
    max_symbol_exposure_pct: float = 0.10
    max_portfolio_risk_pct: float = 0.06
    max_total_exposure_pct: float = 0.50
    max_correlated_exposure_pct: float = 0.25
    correlation_threshold: float = 0.70
    max_daily_loss_pct: float = 0.03
    max_consecutive_losses: int = 5
    max_open_positions: int = 10
    cooldown_minutes: float = 60.0
    enforce_tick_size: bool = True
    require_cash_coverage: bool = True
    allow_review_plan_auto_approval: bool = False

    @field_validator(
        "risk_per_trade_pct",
        "max_position_pct",
        "max_symbol_exposure_pct",
        "max_portfolio_risk_pct",
        "max_total_exposure_pct",
        "max_correlated_exposure_pct",
        "max_daily_loss_pct",
    )
    @classmethod
    def _val_pct(cls, value: float, info: Any) -> float:
        if not math.isfinite(value) or value <= 0.0 or value > 2.0:
            raise ValueError(f"{info.field_name} must be finite and in (0, 2.0]")
        return float(value)

    @field_validator("correlation_threshold")
    @classmethod
    def _val_corr(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 < value <= 1.0):
            raise ValueError("correlation_threshold must be in (0, 1.0]")
        return float(value)

    @field_validator("max_consecutive_losses", "max_open_positions")
    @classmethod
    def _val_pos_int(cls, value: int, info: Any) -> int:
        if value < 1:
            raise ValueError(f"{info.field_name} must be >= 1")
        return value

    @field_validator("cooldown_minutes")
    @classmethod
    def _val_nonneg(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("cooldown_minutes must be finite and >= 0")
        return float(value)

    def model_post_init(self, __context: object) -> None:
        if self.max_symbol_exposure_pct < self.max_position_pct:
            raise ValueError("max_symbol_exposure_pct must be >= max_position_pct")

    @classmethod
    def from_nexus_risk_config(cls, risk_cfg: Any) -> PortfolioRiskConfig:
        """Preserve compatibility with core.config.RiskConfig fields and defaults.

        ``RiskConfig.max_portfolio_risk`` maps to ``max_portfolio_risk_pct``
        (portfolio open stop-risk limit), keeping gross ``max_total_exposure_pct``
        as an independent limit.
        """
        cb = getattr(risk_cfg, "circuit_breaker", None)
        max_pos = float(getattr(risk_cfg, "max_position_pct", 0.05))
        max_port_risk = float(getattr(risk_cfg, "max_portfolio_risk", 0.06))
        max_tot_exp = float(getattr(risk_cfg, "max_total_exposure_pct", 0.50))
        max_sym_exp = float(getattr(risk_cfg, "max_symbol_exposure_pct", max(max_pos, 0.10)))
        max_corr_exp = float(getattr(risk_cfg, "max_correlated_exposure_pct", 0.25))
        risk_per_trade = float(getattr(risk_cfg, "risk_per_trade_pct", 0.01))
        return cls(
            risk_per_trade_pct=risk_per_trade,
            max_position_pct=max_pos,
            max_symbol_exposure_pct=max_sym_exp,
            max_portfolio_risk_pct=max_port_risk,
            max_total_exposure_pct=max_tot_exp,
            max_correlated_exposure_pct=max_corr_exp,
            max_daily_loss_pct=float(getattr(cb, "max_daily_loss_pct", 0.03)),
            max_consecutive_losses=int(getattr(cb, "max_consecutive_losses", 5)),
            max_open_positions=int(getattr(cb, "max_open_positions", 10)),
            cooldown_minutes=float(getattr(cb, "cooldown_minutes", 60.0)),
        )


class PortfolioRiskDecision(BaseModel):
    """Auditable deterministic risk & sizing decision (always final veto)."""

    decision_id: str
    plan_id: str
    decided_at: datetime
    symbol: str
    market: str
    direction: Literal["LONG", "SHORT"]
    timeframe: str
    verdict: RiskVerdict
    entry_price: float | None = None
    stop_loss_price: float | None = None
    requested_risk_quantity: float = 0.0
    approved_quantity: float = 0.0
    estimated_notional: float = 0.0
    estimated_risk_amount: float = 0.0
    estimated_risk_pct: float = 0.0
    portfolio_value: float | None = None
    available_cash: float | None = None
    open_positions_count: int = 0
    existing_symbol_exposure_pct: float = 0.0
    projected_symbol_exposure_pct: float = 0.0
    projected_total_exposure_pct: float = 0.0
    projected_portfolio_risk_pct: float = 0.0
    projected_correlated_exposure_pct: float | None = None
    reduction_reasons: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: list[RiskCheckRecord] = Field(default_factory=list)
    constraints: MarketConstraints | None = None
    requested_risk_per_trade_pct: float | None = None
    summary: str = ""
    paper_only: bool = True
    manual_approval_required: bool = True
    risk_engine_final_veto: bool = True
    orders_created: int = 0


class RiskDecisionStore:
    """
    SQLite audit store persisting all APPROVED, REDUCED, REJECTED, and NEEDS_REVIEW risk decisions.
    """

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
                    CREATE TABLE IF NOT EXISTS risk_decisions (
                        decision_id TEXT PRIMARY KEY,
                        plan_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        direction TEXT NOT NULL,
                        verdict TEXT NOT NULL,
                        approved_quantity REAL NOT NULL,
                        decided_at TEXT NOT NULL,
                        decision_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save(self, decision: PortfolioRiskDecision) -> None:
        payload = decision.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO risk_decisions (
                        decision_id, plan_id, symbol, direction, verdict,
                        approved_quantity, decided_at, decision_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.decision_id,
                        decision.plan_id,
                        decision.symbol,
                        decision.direction,
                        decision.verdict.value,
                        decision.approved_quantity,
                        decision.decided_at.isoformat(),
                        payload,
                    ),
                )
        finally:
            conn.close()

    def load(self, decision_id: str) -> PortfolioRiskDecision | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT decision_json FROM risk_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            return PortfolioRiskDecision.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def list_decisions(
        self,
        *,
        symbol: str | None = None,
        verdict: RiskVerdict | None = None,
        limit: int = 50,
    ) -> list[PortfolioRiskDecision]:
        clauses: list[str] = []
        params: list[Any] = []
        if symbol is not None:
            clauses.append("UPPER(symbol) = ?")
            params.append(symbol.strip().upper())
        if verdict is not None:
            clauses.append("verdict = ?")
            params.append(verdict.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))

        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT decision_json FROM risk_decisions
                {where}
                ORDER BY decided_at DESC LIMIT ?
                """,
                params,
            ).fetchall()
            return [PortfolioRiskDecision.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()


def _is_aligned_to_tick(price: float, tick_size: float) -> bool:
    ratio = price / tick_size
    return math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1e-4)


def _position_notional(pos: Position) -> float | None:
    if (
        not math.isfinite(pos.quantity)
        or not math.isfinite(pos.current_price)
        or pos.current_price <= 0.0
    ):
        return None
    return abs(pos.quantity * pos.current_price)


class PortfolioRiskManager:
    """Deterministic portfolio risk & sizing gate governing Phase 8 validated trade plans."""

    def __init__(
        self,
        *,
        config: PortfolioRiskConfig | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        india_rules: IndiaRiskRules | None = None,
        store: RiskDecisionStore | None = None,
    ) -> None:
        self._config = config or PortfolioRiskConfig()
        self._circuit_breaker = circuit_breaker or CircuitBreaker(
            {
                "max_daily_loss_pct": self._config.max_daily_loss_pct,
                "max_consecutive_losses": self._config.max_consecutive_losses,
                "max_open_positions": self._config.max_open_positions,
                "cooldown_minutes": self._config.cooldown_minutes,
            }
        )
        self._india_rules = india_rules or IndiaRiskRules()
        self._store = store

    @property
    def config(self) -> PortfolioRiskConfig:
        return self._config

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    def _finalize(self, decision: PortfolioRiskDecision) -> PortfolioRiskDecision:
        if self._store is not None:
            self._store.save(decision)
        return decision

    def evaluate(
        self,
        plan: ValidatedTradePlan,
        portfolio: PortfolioState | None,
        *,
        constraints: MarketConstraints | None = None,
        cost_profile: MarketCostProfile | None = None,
        open_position_risks: Mapping[str, float] | None = None,
        correlation_matrix: Mapping[tuple[str, str], float]
        | Mapping[str, Mapping[str, float]]
        | None = None,
        correlation_groups: Mapping[str, str] | None = None,
        recent_trade_pnls: Sequence[float] | None = None,
        market_data: Mapping[str, Any] | None = None,
        risk_per_trade_pct: float | None = None,
    ) -> PortfolioRiskDecision:
        """Evaluate a Phase 8 trade plan against portfolio equity, limits, and circuit breakers.

        Never fabricates missing portfolio/market inputs and never increases risk to force a trade.
        """
        cfg = self._config
        now_utc = datetime.now(UTC)
        decision_id = uuid.uuid4().hex[:16]
        checks: list[RiskCheckRecord] = []
        reductions: list[str] = []
        rejections: list[str] = []
        warnings: list[str] = []

        def _reject(reason: str, check_name: str = "input_integrity") -> PortfolioRiskDecision:
            checks.append(
                RiskCheckRecord(check_name=check_name, outcome=RiskCheckOutcome.FAIL, detail=reason)
            )
            rejections.append(reason)
            return self._finalize(
                PortfolioRiskDecision(
                    decision_id=decision_id,
                    plan_id=plan.plan_id,
                    decided_at=now_utc,
                    symbol=plan.symbol,
                    market=plan.market,
                    direction=plan.direction,
                    timeframe=plan.timeframe,
                    verdict=RiskVerdict.REJECTED,
                    entry_price=plan.entry_price,
                    stop_loss_price=plan.stop_loss.stop_loss_price if plan.stop_loss else None,
                    portfolio_value=(
                        portfolio.total_value
                        if portfolio is not None and math.isfinite(portfolio.total_value)
                        else None
                    ),
                    available_cash=(
                        portfolio.cash
                        if portfolio is not None and math.isfinite(portfolio.cash)
                        else None
                    ),
                    open_positions_count=len(portfolio.positions) if portfolio is not None else 0,
                    rejection_reasons=list(dict.fromkeys(rejections)),
                    warnings=list(dict.fromkeys(warnings)),
                    checks=checks,
                    constraints=constraints,
                    requested_risk_per_trade_pct=risk_per_trade_pct,
                    summary=f"REJECTED {plan.direction} {plan.symbol}: {reason}",
                    paper_only=True,
                    manual_approval_required=True,
                    risk_engine_final_veto=True,
                    orders_created=0,
                )
            )

        # 1. Plan & Portfolio Validity (missing data MUST NEVER silently approve or become 0!)
        if plan.status == SetupValidationStatus.INVALID:
            return _reject(
                "Trade plan failed Phase 8 validation (status=INVALID)", "trade_plan_status"
            )
        if (
            plan.entry_price is None
            or not math.isfinite(plan.entry_price)
            or plan.entry_price <= 0.0
        ):
            return _reject("Trade plan is missing a valid positive entry_price", "trade_plan_entry")
        if (
            plan.stop_loss is None
            or not math.isfinite(plan.stop_loss.distance)
            or plan.stop_loss.distance <= 0.0
        ):
            return _reject("Trade plan is missing a valid structural stop-loss", "trade_plan_stop")

        if portfolio is None:
            return _reject(
                "Portfolio state is unavailable; cannot compute deterministic sizing or exposure",
                "portfolio_availability",
            )
        for pfield, pval in (
            ("total_value", portfolio.total_value),
            ("cash", portfolio.cash),
            ("daily_pnl", portfolio.daily_pnl),
        ):
            if isinstance(pval, bool) or not math.isfinite(float(pval)):
                return _reject(
                    f"Portfolio field '{pfield}' is non-finite ({pval!r})", "portfolio_integrity"
                )
        if portfolio.total_value <= 0.0:
            return _reject(
                f"Portfolio total_value ({portfolio.total_value}) must be > 0",
                "portfolio_integrity",
            )
        if portfolio.cash < 0.0:
            return _reject(
                f"Portfolio cash ({portfolio.cash}) cannot be negative", "portfolio_integrity"
            )

        # Verify all open positions have valid finite prices before trusting exposure sums
        existing_pos_notionals: dict[str, float] = {}
        for pos in portfolio.positions:
            p_not = _position_notional(pos)
            if p_not is None:
                return _reject(
                    f"Existing position {pos.symbol} has invalid/missing price "
                    f"({pos.current_price}) or quantity ({pos.quantity})",
                    "portfolio_integrity",
                )
            sym_u = pos.symbol.strip().upper()
            existing_pos_notionals[sym_u] = existing_pos_notionals.get(sym_u, 0.0) + p_not

        checks.append(
            RiskCheckRecord(
                check_name="portfolio_integrity",
                outcome=RiskCheckOutcome.PASS,
                detail=(
                    f"Verified portfolio total_value={portfolio.total_value:.2f}, "
                    f"cash={portfolio.cash:.2f}."
                ),
            )
        )

        # 2. Circuit Breakers (Portfolio flag, CircuitBreaker instance, & closed-trade streak)
        if portfolio.circuit_breaker_active:
            return _reject("Portfolio circuit_breaker_active flag is enabled", "circuit_breaker")

        cb_ok, cb_reason = self._circuit_breaker.check(portfolio)
        if not cb_ok:
            return _reject(f"Circuit breaker triggered: {cb_reason}", "circuit_breaker")

        if recent_trade_pnls:
            streak = 0
            for pnl_val in reversed(list(recent_trade_pnls)):
                if not math.isfinite(float(pnl_val)):
                    return _reject(
                        "Recent trade P&L history contains non-finite value", "circuit_breaker"
                    )
                if pnl_val < 0.0:
                    streak += 1
                elif pnl_val > 0.0:
                    break
            if streak >= cfg.max_consecutive_losses:
                self._circuit_breaker._trigger(
                    f"Consecutive closed losses ({streak}) reached max "
                    f"({cfg.max_consecutive_losses})"
                )
                return _reject(
                    f"Consecutive losses ({streak}) reached max ({cfg.max_consecutive_losses})",
                    "circuit_breaker",
                )

        checks.append(
            RiskCheckRecord(
                check_name="circuit_breaker",
                outcome=RiskCheckOutcome.PASS,
                detail="Daily loss and consecutive-loss limits within bounds.",
            )
        )

        # 3. Market Constraints (Shortability, Lot Size, Min Qty, Tick Size, India Rules)
        explicit_lot = constraints is not None and "lot_size" in constraints.model_fields_set
        explicit_min = (
            constraints is not None and "minimum_quantity" in constraints.model_fields_set
        )
        explicit_is_fno = constraints is not None and "is_fno" in constraints.model_fields_set
        is_fno_market = plan.market.strip().lower() == "india_fno"

        if constraints is not None and explicit_is_fno and not constraints.is_fno and is_fno_market:
            return _reject(
                "Contradictory market constraints: is_fno=False cannot bypass F&O lot validation "
                "for market='india_fno'",
                "market_constraints",
            )

        eff_constraints = (
            constraints.model_copy()
            if constraints is not None
            else MarketConstraints(
                market=plan.market,
                is_fno=is_fno_market,
                lot_size=cost_profile.quantity_step if cost_profile is not None else 1.0,
                minimum_quantity=cost_profile.minimum_quantity if cost_profile is not None else 1.0,
            )
        )
        if is_fno_market and not eff_constraints.is_fno:
            eff_constraints = eff_constraints.model_copy(update={"is_fno": True})
        elif not explicit_is_fno and market_data and bool(market_data.get("is_fno", False)):
            eff_constraints = eff_constraints.model_copy(update={"is_fno": True})

        if eff_constraints.is_fno:
            sym_upper_raw = plan.symbol.strip().upper()
            base_sym = sym_upper_raw.split(".")[0]
            lot_map = {str(k).strip().upper(): v for k, v in self._india_rules.lot_sizes.items()}
            configured_lot = lot_map.get(sym_upper_raw)
            if configured_lot is None:
                configured_lot = lot_map.get(base_sym)

            if not explicit_lot:
                if configured_lot is None or float(configured_lot) <= 0.0:
                    return _reject(
                        f"F&O lot size is not configured for {plan.symbol}; refusing to guess or "
                        "assume equity lot_size=1",
                        "market_constraints",
                    )
                eff_constraints = eff_constraints.model_copy(
                    update={
                        "lot_size": float(configured_lot),
                        "minimum_quantity": (
                            float(eff_constraints.minimum_quantity)
                            if explicit_min
                            else float(configured_lot)
                        ),
                    }
                )
            else:
                if configured_lot is not None and float(configured_lot) > 0.0:
                    cfg_lot_f = float(configured_lot)
                    req_lot_f = float(eff_constraints.lot_size)
                    if req_lot_f < cfg_lot_f or not math.isclose(
                        req_lot_f % cfg_lot_f, 0.0, abs_tol=1e-6
                    ):
                        return _reject(
                            f"Explicit lot_size ({req_lot_f}) violates configured F&O lot_size "
                            f"({cfg_lot_f}) for {plan.symbol}",
                            "market_constraints",
                        )
                if not explicit_min or eff_constraints.minimum_quantity < eff_constraints.lot_size:
                    eff_constraints = eff_constraints.model_copy(
                        update={"minimum_quantity": float(eff_constraints.lot_size)}
                    )

        if plan.direction == "SHORT" and not eff_constraints.shortable:
            return _reject(
                f"Short selling is disabled for {plan.symbol} in market '{plan.market}'",
                "shortability",
            )

        entry_px = float(plan.entry_price)
        stop_px = float(plan.stop_loss.stop_loss_price)
        stop_dist = float(plan.stop_loss.distance)

        if eff_constraints.tick_size is not None and cfg.enforce_tick_size:
            tick = eff_constraints.tick_size
            if not _is_aligned_to_tick(entry_px, tick) or not _is_aligned_to_tick(stop_px, tick):
                return _reject(
                    f"Entry ({entry_px}) or stop ({stop_px}) violates tick_size={tick}",
                    "tick_size",
                )

        if plan.market.strip().lower() in {"india_equity", "india_fno"} and market_data:
            cb_ind_ok, cb_ind_msg = self._india_rules.check_circuit_limits(
                plan.symbol, entry_px, dict(market_data)
            )
            if not cb_ind_ok:
                return _reject(cb_ind_msg or "India circuit limit breached", "india_circuit_limits")

        # 4. Max Open Positions Check
        sym_upper = plan.symbol.strip().upper()
        is_existing_symbol = sym_upper in existing_pos_notionals
        if not is_existing_symbol and len(portfolio.positions) >= cfg.max_open_positions:
            return _reject(
                f"Open positions ({len(portfolio.positions)}) reached limit "
                f"({cfg.max_open_positions})",
                "max_open_positions",
            )

        # 5. Baseline Risk-Based Position Sizing (NEVER exceed requested risk!)
        rpct = (
            float(risk_per_trade_pct) if risk_per_trade_pct is not None else cfg.risk_per_trade_pct
        )
        if not math.isfinite(rpct) or rpct <= 0.0:
            return _reject("risk_per_trade_pct must be finite and > 0", "risk_sizing")
        if rpct > cfg.risk_per_trade_pct:
            reductions.append(
                f"Requested risk_per_trade_pct ({rpct:.2%}) capped at configured limit "
                f"({cfg.risk_per_trade_pct:.2%})"
            )
            rpct = cfg.risk_per_trade_pct

        risk_budget = portfolio.total_value * rpct
        ideal_qty = risk_budget / stop_dist
        lot = eff_constraints.lot_size
        min_qty = eff_constraints.minimum_quantity
        ideal_floored = math.floor(ideal_qty / lot) * lot

        # 6. Portfolio / Symbol / Total Exposure / Open Risk / Correlation Limits (Cap Strictly
        # Downwards!)
        cap_qty = ideal_qty

        # 6a. Cash coverage
        if cfg.require_cash_coverage:
            cash_max_qty = portfolio.cash / entry_px
            if cash_max_qty < cap_qty:
                cap_qty = cash_max_qty
                reductions.append(f"Reduced to fit available cash ({portfolio.cash:.2f})")

        # 6b. Max single-trade position size %
        max_pos_notional = portfolio.total_value * cfg.max_position_pct
        pos_cap_qty = max_pos_notional / entry_px
        if pos_cap_qty < cap_qty:
            cap_qty = pos_cap_qty
            reductions.append(
                f"Reduced to max_position_pct ({cfg.max_position_pct:.1%}, notional <= "
                f"{max_pos_notional:.2f})"
            )

        # 6c. Per-symbol exposure (existing + proposed <= max_symbol_exposure_pct)
        existing_sym_notional = existing_pos_notionals.get(sym_upper, 0.0)
        existing_sym_pct = existing_sym_notional / portfolio.total_value
        rem_sym_notional = (
            portfolio.total_value * cfg.max_symbol_exposure_pct - existing_sym_notional
        )
        if rem_sym_notional <= 0.0:
            return _reject(
                f"Existing {plan.symbol} exposure ({existing_sym_pct:.1%}) already at/above max "
                f"({cfg.max_symbol_exposure_pct:.1%})",
                "per_symbol_exposure",
            )
        sym_cap_qty = rem_sym_notional / entry_px
        if sym_cap_qty < cap_qty:
            cap_qty = sym_cap_qty
            reductions.append(
                f"Reduced to honor max_symbol_exposure_pct ({cfg.max_symbol_exposure_pct:.1%})"
            )

        # 6d. Total portfolio exposure (existing + proposed <= max_total_exposure_pct)
        total_existing_notional = sum(existing_pos_notionals.values())
        rem_total_notional = (
            portfolio.total_value * cfg.max_total_exposure_pct - total_existing_notional
        )
        if rem_total_notional <= 0.0:
            return _reject(
                f"Total portfolio exposure ({total_existing_notional / portfolio.total_value:.1%}) "
                f"already at/above max ({cfg.max_total_exposure_pct:.1%})",
                "total_exposure",
            )
        total_cap_qty = rem_total_notional / entry_px
        if total_cap_qty < cap_qty:
            cap_qty = total_cap_qty
            reductions.append(
                f"Reduced to honor max_total_exposure_pct ({cfg.max_total_exposure_pct:.1%})"
            )

        # 6e. Open portfolio stop-risk budget (existing open risks + new risk <=
        # max_portfolio_risk_pct)
        existing_open_risk = 0.0
        for sym_u, pos_not in existing_pos_notionals.items():
            if open_position_risks is not None and sym_u in open_position_risks:
                r_val = float(open_position_risks[sym_u])
                if not math.isfinite(r_val) or r_val < 0.0:
                    return _reject(
                        f"Invalid open_position_risks[{sym_u!r}]={r_val}", "portfolio_risk"
                    )
                existing_open_risk += r_val
            else:
                # Try position stop metadata if attached, else conservative risk_per_trade_pct proxy
                matching_pos = next(
                    (p for p in portfolio.positions if p.symbol.strip().upper() == sym_u), None
                )
                pos_meta = (
                    getattr(matching_pos, "metadata", None) if matching_pos is not None else None
                )
                meta_sl = pos_meta.get("stop_loss_price") if isinstance(pos_meta, Mapping) else None
                if (
                    matching_pos is not None
                    and isinstance(meta_sl, (int, float))
                    and math.isfinite(float(meta_sl))
                    and float(meta_sl) > 0.0
                ):
                    existing_open_risk += abs(matching_pos.quantity) * abs(
                        matching_pos.current_price - float(meta_sl)
                    )
                else:
                    existing_open_risk += portfolio.total_value * cfg.risk_per_trade_pct
                    warnings.append(
                        f"Open stop-loss unknown for existing position {sym_u}; using conservative "
                        f"{cfg.risk_per_trade_pct:.1%} risk allowance"
                    )

        rem_port_risk = portfolio.total_value * cfg.max_portfolio_risk_pct - existing_open_risk
        if rem_port_risk <= 0.0:
            return _reject(
                f"Existing portfolio risk ({existing_open_risk / portfolio.total_value:.2%}) "
                f"already at/above max ({cfg.max_portfolio_risk_pct:.2%})",
                "portfolio_risk",
            )
        risk_cap_qty = rem_port_risk / stop_dist
        if risk_cap_qty < cap_qty:
            cap_qty = risk_cap_qty
            reductions.append(
                f"Reduced to honor max_portfolio_risk_pct ({cfg.max_portfolio_risk_pct:.2%})"
            )

        # 6f. Correlation / concentration check where reliable correlation or group data exists
        projected_corr_pct: float | None = None
        if portfolio.positions:
            corr_existing_notional = 0.0
            corr_data_found = False
            for pos_sym_u, pos_not in existing_pos_notionals.items():
                if pos_sym_u == sym_upper:
                    corr_existing_notional += pos_not
                    corr_data_found = True
                    continue
                pair_corr: float | None = None
                if correlation_matrix is not None:
                    if isinstance(correlation_matrix, Mapping):
                        if (sym_upper, pos_sym_u) in correlation_matrix:
                            pair_corr = float(correlation_matrix[(sym_upper, pos_sym_u)])  # type: ignore[index]
                        elif (pos_sym_u, sym_upper) in correlation_matrix:
                            pair_corr = float(correlation_matrix[(pos_sym_u, sym_upper)])  # type: ignore[index]
                        elif sym_upper in correlation_matrix and isinstance(
                            correlation_matrix[sym_upper], Mapping
                        ):
                            raw_c = correlation_matrix[sym_upper].get(pos_sym_u)  # type: ignore[union-attr]
                            if raw_c is not None:
                                pair_corr = float(raw_c)
                if pair_corr is not None and math.isfinite(pair_corr):
                    corr_data_found = True
                    if pair_corr >= cfg.correlation_threshold:
                        corr_existing_notional += pos_not
                elif correlation_groups is not None:
                    g_new = correlation_groups.get(sym_upper) or correlation_groups.get(plan.symbol)
                    g_old = correlation_groups.get(pos_sym_u)
                    if g_new is not None and g_old is not None:
                        corr_data_found = True
                        if g_new == g_old:
                            corr_existing_notional += pos_not

            if corr_data_found:
                rem_corr = (
                    portfolio.total_value * cfg.max_correlated_exposure_pct - corr_existing_notional
                )
                if rem_corr <= 0.0:
                    return _reject(
                        "Correlated exposure "
                        f"({corr_existing_notional / portfolio.total_value:.1%}) already at/above "
                        f"max ({cfg.max_correlated_exposure_pct:.1%})",
                        "correlation_concentration",
                    )
                corr_cap_qty = rem_corr / entry_px
                if corr_cap_qty < cap_qty:
                    cap_qty = corr_cap_qty
                    reductions.append(
                        "Reduced to honor max_correlated_exposure_pct "
                        f"({cfg.max_correlated_exposure_pct:.1%})"
                    )
                checks.append(
                    RiskCheckRecord(
                        check_name="correlation_concentration",
                        outcome=RiskCheckOutcome.REDUCED
                        if corr_cap_qty < ideal_qty
                        else RiskCheckOutcome.PASS,
                        detail=(
                            "Evaluated correlated cluster exposure ceiling "
                            f"({cfg.max_correlated_exposure_pct:.1%})."
                        ),
                    )
                )
            else:
                checks.append(
                    RiskCheckRecord(
                        check_name="correlation_concentration",
                        outcome=RiskCheckOutcome.WARNING,
                        detail=(
                            "Correlation data unavailable for open positions; concentration "
                            "checked via symbol and total exposure limits."
                        ),
                    )
                )
                warnings.append(
                    "Correlation matrix/group data unavailable; not assuming zero correlation."
                )

        # 7. Final Lot-Size Quantization (Strictly floor — NEVER round up!)
        final_qty = math.floor(cap_qty / lot) * lot
        final_qty = round(final_qty, 8)
        if lot > 1.0 and final_qty < math.floor(cap_qty):
            reductions.append(
                f"Reduced from {math.floor(cap_qty)} to {final_qty} due to lot_size={lot} "
                "constraint"
            )
        if final_qty < min_qty or final_qty <= 0.0:
            return _reject(
                f"Risk/exposure-constrained quantity ({final_qty}) is below minimum_quantity "
                f"({min_qty}); trade rejected rather than forcing size",
                "minimum_quantity",
            )
        requested_qty = round(float(math.floor(ideal_qty)) if lot >= 1.0 else ideal_floored, 6)

        approved_notional = round(final_qty * entry_px, 4)
        approved_risk_amt = round(final_qty * stop_dist, 4)
        approved_risk_pct = round(approved_risk_amt / portfolio.total_value, 6)
        proj_sym_pct = round((existing_sym_notional + approved_notional) / portfolio.total_value, 6)
        proj_tot_pct = round(
            (total_existing_notional + approved_notional) / portfolio.total_value, 6
        )
        proj_port_risk_pct = round(
            (existing_open_risk + approved_risk_amt) / portfolio.total_value, 6
        )

        if portfolio.positions and correlation_matrix is not None:
            # Estimate post-trade correlated cluster ratio when available
            c_base = 0.0
            for pos_sym_u, pos_not in existing_pos_notionals.items():
                pair_corr = None
                if (sym_upper, pos_sym_u) in correlation_matrix:  # type: ignore[operator]
                    pair_corr = float(correlation_matrix[(sym_upper, pos_sym_u)])  # type: ignore[index]
                elif sym_upper in correlation_matrix and isinstance(
                    correlation_matrix[sym_upper], Mapping
                ):  # type: ignore[operator]
                    val = correlation_matrix[sym_upper].get(pos_sym_u)  # type: ignore[union-attr]
                    if val is not None:
                        pair_corr = float(val)
                if pos_sym_u == sym_upper or (
                    pair_corr is not None and pair_corr >= cfg.correlation_threshold
                ):
                    c_base += pos_not
            projected_corr_pct = round((c_base + approved_notional) / portfolio.total_value, 6)

        # 8. Determine Final Verdict
        needs_review_reasons: list[str] = (
            list(plan.warnings) if plan.status == SetupValidationStatus.NEEDS_REVIEW else []
        )
        if (
            plan.status == SetupValidationStatus.NEEDS_REVIEW
            and not cfg.allow_review_plan_auto_approval
        ):
            checks.append(
                RiskCheckRecord(
                    check_name="trade_plan_status",
                    outcome=RiskCheckOutcome.WARNING,
                    detail="Phase 8 trade plan has status NEEDS_REVIEW; requires human review.",
                )
            )
            verdict = RiskVerdict.NEEDS_REVIEW
            warnings.extend(needs_review_reasons)
            summary = (
                f"NEEDS_REVIEW {plan.direction} {plan.symbol}: capped qty={final_qty}, "
                f"plan requires review ({'; '.join(needs_review_reasons[:2])})."
            )
        elif final_qty < requested_qty or reductions:
            verdict = RiskVerdict.REDUCED
            summary = (
                f"REDUCED {plan.direction} {plan.symbol}: qty={final_qty} "
                f"(from risk ideal {requested_qty}), reason: {reductions[0] if reductions else (
                    'lot/cap adjustment'
                )}."
            )
        else:
            verdict = RiskVerdict.APPROVED
            summary = (
                f"APPROVED {plan.direction} {plan.symbol}: qty={final_qty}, "
                f"risk={approved_risk_amt:.2f} ({approved_risk_pct:.2%}), "
                f"exposure={proj_sym_pct:.2%}."
            )

        checks.append(
            RiskCheckRecord(
                check_name="final_sizing",
                outcome=RiskCheckOutcome.REDUCED
                if verdict == RiskVerdict.REDUCED
                else RiskCheckOutcome.PASS,
                detail=summary,
                evidence={
                    "ideal_qty": requested_qty,
                    "approved_qty": final_qty,
                    "approved_risk_pct": approved_risk_pct,
                },
            )
        )

        return self._finalize(
            PortfolioRiskDecision(
                decision_id=decision_id,
                plan_id=plan.plan_id,
                decided_at=now_utc,
                symbol=plan.symbol,
                market=plan.market,
                direction=plan.direction,
                timeframe=plan.timeframe,
                verdict=verdict,
                entry_price=round(entry_px, 6),
                stop_loss_price=round(stop_px, 6),
                requested_risk_quantity=requested_qty,
                approved_quantity=final_qty,
                estimated_notional=approved_notional,
                estimated_risk_amount=approved_risk_amt,
                estimated_risk_pct=approved_risk_pct,
                portfolio_value=portfolio.total_value,
                available_cash=portfolio.cash,
                open_positions_count=len(portfolio.positions),
                existing_symbol_exposure_pct=round(existing_sym_pct, 6),
                projected_symbol_exposure_pct=proj_sym_pct,
                projected_total_exposure_pct=proj_tot_pct,
                projected_portfolio_risk_pct=proj_port_risk_pct,
                projected_correlated_exposure_pct=projected_corr_pct,
                reduction_reasons=list(dict.fromkeys(reductions)),
                rejection_reasons=[],
                warnings=list(dict.fromkeys(warnings)),
                checks=checks,
                constraints=eff_constraints,
                requested_risk_per_trade_pct=risk_per_trade_pct,
                summary=summary,
                paper_only=True,
                manual_approval_required=True,
                risk_engine_final_veto=True,
                orders_created=0,
            )
        )

    def evaluate_order_proposal(
        self,
        *,
        symbol: str,
        market: str,
        direction: Literal["LONG", "SHORT"],
        entry_price: float | None,
        stop_loss_price: float | None,
        portfolio: PortfolioState | None,
        take_profit_price: float | None = None,
        strategy_name: str | None = None,
        timeframe: str = "1d",
        plan_id: str | None = None,
        constraints: MarketConstraints | None = None,
        cost_profile: MarketCostProfile | None = None,
        open_position_risks: Mapping[str, float] | None = None,
        correlation_matrix: Mapping[tuple[str, str], float]
        | Mapping[str, Mapping[str, float]]
        | None = None,
        correlation_groups: Mapping[str, str] | None = None,
        recent_trade_pnls: Sequence[float] | None = None,
        market_data: Mapping[str, Any] | None = None,
        risk_per_trade_pct: float | None = None,
    ) -> PortfolioRiskDecision:
        """Fail-closed Phase 9 check for strategy/manual orders with explicit structural stops.

        Never invents missing stop-loss prices or risk parameters.
        """
        now_utc = datetime.now(UTC)
        sym = (symbol or "").strip()
        if not sym:
            raise ValueError("symbol must be non-empty")

        def _reject_order(
            reason: str, check_name: str = "structural_stop"
        ) -> PortfolioRiskDecision:
            return self._finalize(
                PortfolioRiskDecision(
                    decision_id=uuid.uuid4().hex[:16],
                    plan_id=plan_id or f"order_{uuid.uuid4().hex[:10]}",
                    decided_at=now_utc,
                    symbol=sym,
                    market=market,
                    direction=direction,
                    timeframe=timeframe,
                    verdict=RiskVerdict.REJECTED,
                    entry_price=entry_price
                    if isinstance(entry_price, (int, float)) and math.isfinite(float(entry_price))
                    else None,
                    stop_loss_price=stop_loss_price
                    if isinstance(stop_loss_price, (int, float))
                    and math.isfinite(float(stop_loss_price))
                    else None,
                    portfolio_value=(
                        portfolio.total_value
                        if portfolio is not None and math.isfinite(float(portfolio.total_value))
                        else None
                    ),
                    available_cash=(
                        portfolio.cash
                        if portfolio is not None and math.isfinite(float(portfolio.cash))
                        else None
                    ),
                    open_positions_count=len(portfolio.positions) if portfolio is not None else 0,
                    rejection_reasons=[reason],
                    checks=[
                        RiskCheckRecord(
                            check_name=check_name,
                            outcome=RiskCheckOutcome.FAIL,
                            detail=reason,
                        )
                    ],
                    constraints=constraints,
                    requested_risk_per_trade_pct=risk_per_trade_pct,
                    summary=f"REJECTED {direction} {sym}: {reason}",
                    paper_only=True,
                    manual_approval_required=True,
                    risk_engine_final_veto=True,
                    orders_created=0,
                )
            )

        if (
            entry_price is None
            or isinstance(entry_price, bool)
            or not math.isfinite(float(entry_price))
            or float(entry_price) <= 0.0
        ):
            return _reject_order(
                "Valid positive entry_price is required for deterministic risk sizing",
                "trade_plan_entry",
            )

        if (
            stop_loss_price is None
            or isinstance(stop_loss_price, bool)
            or not math.isfinite(float(stop_loss_price))
            or float(stop_loss_price) <= 0.0
        ):
            return _reject_order(
                "Valid structural stop_loss_price or validated trade plan is required; will not "
                "invent stop-loss risk",
                "structural_stop",
            )

        entry_f = float(entry_price)
        stop_f = float(stop_loss_price)
        if direction == "LONG" and stop_f >= entry_f:
            return _reject_order(
                f"LONG structural stop_loss ({stop_f}) must be strictly below entry_price "
                f"({entry_f})",
                "structural_stop",
            )
        if direction == "SHORT" and stop_f <= entry_f:
            return _reject_order(
                f"SHORT structural stop_loss ({stop_f}) must be strictly above entry_price "
                f"({entry_f})",
                "structural_stop",
            )

        stop_dist = abs(entry_f - stop_f)
        targets: list[ProfitTarget] = []
        if (
            take_profit_price is not None
            and not isinstance(take_profit_price, bool)
            and math.isfinite(float(take_profit_price))
            and float(take_profit_price) > 0.0
        ):
            tp_f = float(take_profit_price)
            reward = (tp_f - entry_f) if direction == "LONG" else (entry_f - tp_f)
            if reward > 0.0:
                targets.append(
                    ProfitTarget(
                        label="TP1",
                        price=tp_f,
                        partial_exit_pct=1.0,
                        source="explicit_take_profit",
                        gross_reward=reward,
                        gross_rr=reward / stop_dist,
                    )
                )

        synthetic_plan = ValidatedTradePlan(
            plan_id=plan_id or f"order_{uuid.uuid4().hex[:12]}",
            validated_at=now_utc,
            as_of=now_utc,
            status=SetupValidationStatus.VALID,
            symbol=sym,
            market=market,
            direction=direction,
            timeframe=timeframe,
            strategy_name=strategy_name or "direct_order",
            entry_price=entry_f,
            stop_loss=StructuralStopPlan(
                stop_loss_price=stop_f,
                structure_anchor=stop_f,
                structure_source="explicit_order_stop",
                volatility_buffer=0.0,
                distance=stop_dist,
                risk_pct=stop_dist / entry_f,
                explanation="Explicit structural stop-loss supplied for deterministic sizing.",
            ),
            targets=targets,
        )
        return self.evaluate(
            synthetic_plan,
            portfolio,
            constraints=constraints,
            cost_profile=cost_profile,
            open_position_risks=open_position_risks,
            correlation_matrix=correlation_matrix,
            correlation_groups=correlation_groups,
            recent_trade_pnls=recent_trade_pnls,
            market_data=market_data,
            risk_per_trade_pct=risk_per_trade_pct,
        )


def decision_to_pending_approval_payload(
    decision: PortfolioRiskDecision,
    plan: ValidatedTradePlan,
) -> tuple[Order, CompositeSignal]:
    """Convert an APPROVED/REDUCED risk decision into an unexecuted manual approval Order.

    Never submits directly to any broker; strictly enters manual approval queue.
    """
    if decision.verdict not in {RiskVerdict.APPROVED, RiskVerdict.REDUCED}:
        raise ValueError(
            "Only APPROVED or REDUCED risk decisions may be queued for approval (got "
            f"{decision.verdict.value})"
        )
    if decision.approved_quantity <= 0.0 or decision.entry_price is None:
        raise ValueError("Cannot queue decision without positive approved_quantity and entry_price")

    side = OrderSide.BUY if decision.direction == "LONG" else OrderSide.SELL
    sig_dir = SignalDirection.BUY if decision.direction == "LONG" else SignalDirection.SELL

    order = Order(
        symbol=decision.symbol,
        side=side,
        order_type=OrderType.MARKET,
        quantity=decision.approved_quantity,
        price=decision.entry_price,
        stop_loss=decision.stop_loss_price,
        take_profit=plan.targets[0].price if plan.targets else None,
        strategy_name=plan.strategy_name or "validated_plan",
        metadata={
            "plan_id": plan.plan_id,
            "risk_decision_id": decision.decision_id,
            "risk_verdict": decision.verdict.value,
            "market": decision.market,
            "is_fno": bool(decision.constraints.is_fno) if decision.constraints else False,
            "lot_size": float(decision.constraints.lot_size) if decision.constraints else 1.0,
            "paper_only": True,
            "manual_approval_required": True,
        },
    )
    composite = CompositeSignal(
        symbol=decision.symbol,
        direction=sig_dir,
        confidence=1.0,
        contributing_signals=[],
        aggregation_mode="phase9_portfolio_risk",
        reasoning=decision.summary,
        timestamp=decision.decided_at,
    )
    return order, composite
