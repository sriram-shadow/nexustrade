"""Unified portfolio-level risk coordinator for V2.3 sleeves + News Trading.

Design principles:
  - NEVER silently discards independent V2.3 sleeve signals merely because
    another sleeve holds or signals the same symbol.
  - Explicitly detects and surfaces opposing sleeves, news-vs-sleeve conflicts,
    multi-news stacking on the same instrument, instrument/sector concentration,
    correlated clusters, and gross/net exposure caps.
  - Hard portfolio limits cannot be overridden by the AI committee.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime

from nexustrade.integrated_paper.models import (
    ConflictFinding,
    IntegratedPaperConfig,
    OriginType,
    RiskAssessmentRecord,
)

# Deterministic sector/cluster mapping for the NexusTrade equity/macro universe.
SECTOR_MAP: dict[str, str] = {
    # US indices
    "SPY": "us_index",
    "QQQ": "us_index",
    "IWM": "us_index",
    "DIA": "us_index",
    # US mega-cap tech
    "AAPL": "us_tech",
    "MSFT": "us_tech",
    "NVDA": "us_tech",
    "AMZN": "us_tech",
    "GOOGL": "us_tech",
    "META": "us_tech",
    "TSLA": "us_tech",
    "AMD": "us_tech",
    "NFLX": "us_tech",
    # US financials
    "JPM": "us_financials",
    "BAC": "us_financials",
    "GS": "us_financials",
    "MS": "us_financials",
    "WFC": "us_financials",
    # US energy / defensive
    "XOM": "us_energy",
    "CVX": "us_energy",
    "JNJ": "us_healthcare",
    "UNH": "us_healthcare",
    "PFE": "us_healthcare",
    "LLY": "us_healthcare",
    "PG": "us_consumer",
    "KO": "us_consumer",
    "PEP": "us_consumer",
    "WMT": "us_consumer",
    # India indices
    "^NSEI": "india_index",
    "^BSESN": "india_index",
    # India IT
    "TCS.NS": "india_it",
    "INFY.NS": "india_it",
    "WIPRO.NS": "india_it",
    "HCLTECH.NS": "india_it",
    "TECHM.NS": "india_it",
    # India banks/financials
    "HDFCBANK.NS": "india_banks",
    "ICICIBANK.NS": "india_banks",
    "SBIN.NS": "india_banks",
    "KOTAKBANK.NS": "india_banks",
    "AXISBANK.NS": "india_banks",
    "BAJFINANCE.NS": "india_banks",
    # India industrial / conglomerate
    "RELIANCE.NS": "india_conglomerate",
    "LT.NS": "india_conglomerate",
    "TATAMOTORS.NS": "india_conglomerate",
    "MARUTI.NS": "india_conglomerate",
    "ITC.NS": "india_consumer",
    "HINDUNILVR.NS": "india_consumer",
    # Metals / FX
    "GC=F": "precious_metals",
    "XAUUSD": "precious_metals",
    "SI=F": "precious_metals",
    "EURUSD=X": "forex",
    "GBPUSD=X": "forex",
    "USDJPY=X": "forex",
}

CORRELATED_CLUSTERS: dict[str, str] = {
    "us_index": "us_equities_risk",
    "us_tech": "us_equities_risk",
    "us_financials": "us_equities_risk",
    "us_consumer": "us_equities_risk",
    "us_healthcare": "us_equities_risk",
    "india_index": "india_equities_risk",
    "india_it": "india_equities_risk",
    "india_banks": "india_equities_risk",
    "india_conglomerate": "india_equities_risk",
    "india_consumer": "india_equities_risk",
    "us_energy": "commodities_energy",
    "precious_metals": "metals_macro",
    "forex": "fx_macro",
}


def classify_sector(symbol: str) -> str:
    """Classify a symbol into a sector/asset-class bucket."""
    sym = symbol.upper().strip()
    if sym in SECTOR_MAP:
        return SECTOR_MAP[sym]
    if sym.endswith(".NS") or sym.endswith(".BO"):
        return "india_other"
    if sym.endswith("=X"):
        return "forex"
    if sym.endswith("=F"):
        return "commodities"
    return "other"


def classify_cluster(symbol: str) -> str:
    """Map symbol to broader correlated macro cluster."""
    return CORRELATED_CLUSTERS.get(classify_sector(symbol), "other_cluster")


def compute_return_correlation(returns_a: list[float], returns_b: list[float]) -> float | None:
    """Compute Pearson correlation between two aligned return series (None if insufficient)."""
    n = min(len(returns_a), len(returns_b))
    if n < 10:
        return None
    a = returns_a[-n:]
    b = returns_b[-n:]
    if not all(math.isfinite(x) for x in a) or not all(math.isfinite(x) for x in b):
        return None
    ma = sum(a) / n
    mb = sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 1e-18 or vb <= 1e-18:
        return None
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    return max(min(cov / math.sqrt(va * vb), 1.0), -1.0)


class ExposureLeg:
    """Lightweight representation of an open position or active pending entry."""

    __slots__ = ("origin_type", "origin_id", "symbol", "side", "notional", "is_pending", "event_id")

    def __init__(
        self,
        *,
        origin_type: OriginType,
        origin_id: str,
        symbol: str,
        side: str,
        notional: float,
        is_pending: bool = False,
        event_id: str | None = None,
    ) -> None:
        self.origin_type = origin_type
        self.origin_id = origin_id
        self.symbol = symbol.upper().strip()
        self.side = side  # "long" | "short"
        self.notional = max(float(notional), 0.0)
        self.is_pending = is_pending
        self.event_id = event_id


class PortfolioRiskCoordinator:
    """Evaluates candidate V2.3 and News Trading entries against unified portfolio limits."""

    def __init__(self, config: IntegratedPaperConfig) -> None:
        self._config = config

    @property
    def config(self) -> IntegratedPaperConfig:
        return self._config

    def evaluate_candidate(
        self,
        *,
        origin_type: OriginType,
        origin_id: str,
        symbol: str,
        market: str,
        intent: str,
        qty: float,
        reference_price: float,
        stop_loss: float | None,
        portfolio_equity: float,
        existing_legs: list[ExposureLeg],
        bucket_available_cash: float,
        bucket_reserved_usd: float = 0.0,
        bucket_min_reserve_usd: float = 0.0,
        news_open_positions_count: int = 0,
        event_id: str | None = None,
        kill_switch_active: bool = False,
        paused: bool = False,
        return_series_by_symbol: dict[str, list[float]] | None = None,
        ai_committee_override_attempted: bool = False,
        now: datetime | None = None,
    ) -> RiskAssessmentRecord:
        """Evaluate a candidate entry or exit without suppressing independent sleeves.

        Exits (``exit_long`` / ``exit_short``) are risk-reducing and never blocked by
        exposure concentration caps or pause state (only malformed inputs are blocked).
        """
        ts = (now or datetime.now(UTC)).astimezone(UTC)
        sym = symbol.upper().strip()
        is_entry = intent in ("enter_long", "enter_short")
        side = "long" if intent in ("enter_long", "exit_long") else "short"
        findings: list[ConflictFinding] = []
        sector = classify_sector(sym)
        cluster = classify_cluster(sym)

        if not math.isfinite(qty) or qty <= 0 or not math.isfinite(reference_price) or (
            reference_price <= 0
        ):
            findings.append(
                ConflictFinding(
                    conflict_type="invalid_market_data",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=f"Invalid qty ({qty}) or reference_price ({reference_price}).",
                    blocking=True,
                )
            )
            return RiskAssessmentRecord(
                assessment_id=f"rsk_{uuid.uuid4().hex[:12]}",
                timestamp=ts,
                origin_type=origin_type,
                origin_id=origin_id,
                symbol=sym,
                market=market,
                intent=intent,
                proposed_notional=0.0,
                allowed=False,
                findings=findings,
                sector=sector,
                ai_committee_override_attempted=ai_committee_override_attempted,
            )

        notional = qty * reference_price

        # Risk-reducing exits are always allowed once structurally valid.
        if not is_entry:
            return RiskAssessmentRecord(
                assessment_id=f"rsk_{uuid.uuid4().hex[:12]}",
                timestamp=ts,
                origin_type=origin_type,
                origin_id=origin_id,
                symbol=sym,
                market=market,
                intent=intent,
                proposed_notional=round(notional, 4),
                allowed=True,
                findings=findings,
                sector=sector,
                ai_committee_override_attempted=ai_committee_override_attempted,
            )

        # 1. Non-overridable operational safety locks
        if kill_switch_active:
            findings.append(
                ConflictFinding(
                    conflict_type="safety_lock",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail="Kill switch is active; all new entries are blocked.",
                    blocking=True,
                )
            )
        elif paused:
            findings.append(
                ConflictFinding(
                    conflict_type="safety_lock",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail="Integrated portfolio is paused; manual resume required for entries.",
                    blocking=True,
                )
            )

        if ai_committee_override_attempted:
            findings.append(
                ConflictFinding(
                    conflict_type="safety_lock",
                    severity="warning",
                    symbol=sym,
                    participants=[origin_id],
                    detail="AI committee cannot override hard portfolio risk controls.",
                    blocking=False,
                )
            )

        # 2. Stop-loss sanity (mandatory for News Trading; validated when present for sleeves)
        if origin_type == "news_trading" and (
            stop_loss is None or not math.isfinite(stop_loss) or stop_loss <= 0
        ):
            findings.append(
                ConflictFinding(
                    conflict_type="invalid_stop_loss",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail="News Trading entry requires a valid positive finite stop-loss.",
                    blocking=True,
                )
            )
        elif stop_loss is not None:
            bad_sl = (
                not math.isfinite(stop_loss)
                or stop_loss <= 0
                or (intent == "enter_long" and stop_loss >= reference_price)
                or (intent == "enter_short" and stop_loss <= reference_price)
            )
            if bad_sl:
                findings.append(
                    ConflictFinding(
                        conflict_type="invalid_stop_loss",
                        severity="block",
                        symbol=sym,
                        participants=[origin_id],
                        detail=(
                            f"Stop-loss {stop_loss} is invalid for {intent} "
                            f"@ {reference_price}."
                        ),
                        blocking=True,
                    )
                )

        # 3. Bucket cash & atomic reservation capacity (no cross-sleeve borrowing!)
        spendable = bucket_available_cash - bucket_reserved_usd - bucket_min_reserve_usd
        if notional > spendable + 1e-6:
            findings.append(
                ConflictFinding(
                    conflict_type="capital_insufficient",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=(
                        f"Origin {origin_id} spendable cash ${max(spendable, 0.0):,.2f} "
                        f"< proposed notional ${notional:,.2f} "
                        "(cross-sleeve borrowing prohibited)."
                    ),
                    blocking=True,
                    metric_value=round(notional, 2),
                    limit_value=round(max(spendable, 0.0), 2),
                )
            )

        # 4. News Trading specific position count & single-event cap
        if origin_type == "news_trading":
            if news_open_positions_count >= self._config.max_news_open_positions:
                findings.append(
                    ConflictFinding(
                        conflict_type="news_position_limit",
                        severity="block",
                        symbol=sym,
                        participants=[origin_id],
                        detail=(
                            f"News Trading open positions {news_open_positions_count} "
                            f">= limit {self._config.max_news_open_positions}."
                        ),
                        blocking=True,
                        metric_value=float(news_open_positions_count),
                        limit_value=float(self._config.max_news_open_positions),
                    )
                )
            news_cap = (
                self._config.capital_policy.effective_news_capital
                * (self._config.max_news_position_pct_of_news / 100.0)
            )
            if notional > news_cap + 1e-6:
                findings.append(
                    ConflictFinding(
                        conflict_type="instrument_concentration",
                        severity="block",
                        symbol=sym,
                        participants=[origin_id],
                        detail=(
                            f"News position ${notional:,.2f} exceeds "
                            f"{self._config.max_news_position_pct_of_news:.1f}% "
                            f"of News bucket (${news_cap:,.2f})."
                        ),
                        blocking=True,
                        metric_value=round(notional, 2),
                        limit_value=round(news_cap, 2),
                    )
                )

        # 5. Cross-sleeve & News-vs-Sleeve conflict detection (DO NOT suppress sleeves!)
        same_sym_legs = [leg for leg in existing_legs if leg.symbol == sym]
        same_sleeve_dup = [
            leg
            for leg in same_sym_legs
            if leg.origin_type == origin_type and leg.origin_id == origin_id
        ]
        if same_sleeve_dup and origin_type == "virtual_sleeve":
            findings.append(
                ConflictFinding(
                    conflict_type="duplicate_order",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=f"Sleeve {origin_id} already has an open/pending position on {sym}.",
                    blocking=True,
                )
            )

        other_sleeve_same_dir = [
            leg
            for leg in same_sym_legs
            if leg.origin_type == "virtual_sleeve"
            and leg.origin_id != origin_id
            and leg.side == side
        ]
        if other_sleeve_same_dir and origin_type == "virtual_sleeve":
            findings.append(
                ConflictFinding(
                    conflict_type="same_symbol_same_dir",
                    severity="info",
                    symbol=sym,
                    participants=sorted({origin_id, *[x.origin_id for x in other_sleeve_same_dir]}),
                    detail=(
                        f"Independent sleeve overlap on {sym} ({side}); preserved per "
                        "V2.3 zero cross-strategy duplicate suppression policy."
                    ),
                    blocking=False,
                )
            )

        other_sleeve_opp_dir = [
            leg
            for leg in same_sym_legs
            if leg.origin_type == "virtual_sleeve"
            and leg.origin_id != origin_id
            and leg.side != side
        ]
        if other_sleeve_opp_dir and origin_type == "virtual_sleeve":
            findings.append(
                ConflictFinding(
                    conflict_type="opposing_sleeves",
                    severity="warning",
                    symbol=sym,
                    participants=sorted({origin_id, *[x.origin_id for x in other_sleeve_opp_dir]}),
                    detail=(
                        f"Opposing virtual sleeve legs on {sym}: {origin_id} ({side}) vs "
                        f"{sorted({x.origin_id for x in other_sleeve_opp_dir})}. "
                        "Both preserved un-netted in virtual ledgers."
                    ),
                    blocking=False,
                )
            )

        # News vs Sleeve conflict visibility
        if origin_type == "news_trading":
            opp_sleeves = [
                leg.origin_id
                for leg in same_sym_legs
                if leg.origin_type == "virtual_sleeve" and leg.side != side
            ]
            if opp_sleeves:
                findings.append(
                    ConflictFinding(
                        conflict_type="news_vs_sleeve",
                        severity="warning",
                        symbol=sym,
                        participants=sorted(set(opp_sleeves + ["news_trading"])),
                        detail=(
                            f"News thesis ({side}) opposes virtual sleeve(s) "
                            f"{sorted(set(opp_sleeves))} on {sym}; flagged for manual review."
                        ),
                        blocking=False,
                    )
                )
            existing_news_same_sym = [
                leg for leg in same_sym_legs if leg.origin_type == "news_trading"
            ]
            if existing_news_same_sym:
                block_multi = self._config.block_duplicate_news_same_symbol
                ev_ids = sorted(
                    {x.event_id for x in existing_news_same_sym if x.event_id}
                    | ({event_id} if event_id else set())
                )
                findings.append(
                    ConflictFinding(
                        conflict_type="multi_news_same_symbol",
                        severity="block" if block_multi else "warning",
                        symbol=sym,
                        participants=ev_ids or ["news_trading"],
                        detail=(
                            f"Active news position/proposal already exists on {sym} "
                            f"(events={ev_ids})."
                        ),
                        blocking=block_multi,
                    )
                )
        else:
            opp_news = [
                leg
                for leg in same_sym_legs
                if leg.origin_type == "news_trading" and leg.side != side
            ]
            if opp_news:
                findings.append(
                    ConflictFinding(
                        conflict_type="news_vs_sleeve",
                        severity="warning",
                        symbol=sym,
                        participants=[origin_id, "news_trading"],
                        detail=(
                            f"Sleeve {origin_id} ({side}) opposes active news position on {sym}; "
                            "flagged for manual review without suppressing the sleeve."
                        ),
                        blocking=False,
                    )
                )

        # 6. Portfolio-wide gross, net, instrument, sector & correlated cluster caps
        eq = max(portfolio_equity, 1.0)
        long_total = sum(leg.notional for leg in existing_legs if leg.side == "long")
        short_total = sum(leg.notional for leg in existing_legs if leg.side == "short")
        if side == "long":
            long_total += notional
        else:
            short_total += notional

        gross_pct = (long_total + short_total) / eq * 100.0
        net_pct = abs(long_total - short_total) / eq * 100.0

        inst_gross_pct = (
            sum(leg.notional for leg in same_sym_legs) + notional
        ) / eq * 100.0
        sec_gross_pct = (
            sum(leg.notional for leg in existing_legs if classify_sector(leg.symbol) == sector)
            + notional
        ) / eq * 100.0
        clu_gross_pct = (
            sum(leg.notional for leg in existing_legs if classify_cluster(leg.symbol) == cluster)
            + notional
        ) / eq * 100.0

        if gross_pct > self._config.max_portfolio_gross_exposure_pct + 1e-6:
            findings.append(
                ConflictFinding(
                    conflict_type="gross_exposure",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=(
                        f"Portfolio gross exposure {gross_pct:.1f}% > "
                        f"cap {self._config.max_portfolio_gross_exposure_pct:.1f}%."
                    ),
                    blocking=True,
                    metric_value=round(gross_pct, 2),
                    limit_value=self._config.max_portfolio_gross_exposure_pct,
                )
            )

        if net_pct > self._config.max_portfolio_net_exposure_pct + 1e-6:
            findings.append(
                ConflictFinding(
                    conflict_type="net_exposure",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=(
                        f"Portfolio |net| exposure {net_pct:.1f}% > "
                        f"cap {self._config.max_portfolio_net_exposure_pct:.1f}%."
                    ),
                    blocking=True,
                    metric_value=round(net_pct, 2),
                    limit_value=self._config.max_portfolio_net_exposure_pct,
                )
            )

        if inst_gross_pct > self._config.max_instrument_gross_pct + 1e-6:
            findings.append(
                ConflictFinding(
                    conflict_type="instrument_concentration",
                    severity="block",
                    symbol=sym,
                    participants=sorted({origin_id, *[x.origin_id for x in same_sym_legs]}),
                    detail=(
                        f"Combined instrument gross exposure on {sym} ({inst_gross_pct:.1f}%) > "
                        f"cap {self._config.max_instrument_gross_pct:.1f}%."
                    ),
                    blocking=True,
                    metric_value=round(inst_gross_pct, 2),
                    limit_value=self._config.max_instrument_gross_pct,
                )
            )

        if sec_gross_pct > self._config.max_sector_gross_pct + 1e-6:
            findings.append(
                ConflictFinding(
                    conflict_type="sector_concentration",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=(
                        f"Sector '{sector}' gross exposure {sec_gross_pct:.1f}% > "
                        f"cap {self._config.max_sector_gross_pct:.1f}%."
                    ),
                    blocking=True,
                    metric_value=round(sec_gross_pct, 2),
                    limit_value=self._config.max_sector_gross_pct,
                )
            )

        if clu_gross_pct > self._config.max_correlated_cluster_gross_pct + 1e-6:
            findings.append(
                ConflictFinding(
                    conflict_type="correlated_cluster",
                    severity="block",
                    symbol=sym,
                    participants=[origin_id],
                    detail=(
                        f"Correlated cluster '{cluster}' gross exposure {clu_gross_pct:.1f}% > "
                        f"cap {self._config.max_correlated_cluster_gross_pct:.1f}%."
                    ),
                    blocking=True,
                    metric_value=round(clu_gross_pct, 2),
                    limit_value=self._config.max_correlated_cluster_gross_pct,
                )
            )

        # 7. Optional empirical pairwise return correlation warning
        if return_series_by_symbol and sym in return_series_by_symbol:
            cand_rets = return_series_by_symbol[sym]
            seen_syms: set[str] = set()
            for leg in existing_legs:
                if leg.symbol == sym or leg.symbol in seen_syms:
                    continue
                seen_syms.add(leg.symbol)
                if leg.symbol in return_series_by_symbol:
                    corr = compute_return_correlation(
                        cand_rets, return_series_by_symbol[leg.symbol]
                    )
                    if (
                        corr is not None
                        and abs(corr) >= self._config.max_correlation_threshold
                        and leg.side == side
                    ):
                        findings.append(
                            ConflictFinding(
                                conflict_type="correlated_cluster",
                                severity="warning",
                                symbol=sym,
                                participants=[origin_id, leg.origin_id],
                                detail=(
                                    f"High return correlation ({corr:+.2f}) between {sym} "
                                    f"and existing {leg.symbol} ({leg.side})."
                                ),
                                blocking=False,
                                metric_value=round(corr, 3),
                                limit_value=self._config.max_correlation_threshold,
                            )
                        )

        allowed = not any(f.blocking for f in findings)
        return RiskAssessmentRecord(
            assessment_id=f"rsk_{uuid.uuid4().hex[:12]}",
            timestamp=ts,
            origin_type=origin_type,
            origin_id=origin_id,
            symbol=sym,
            market=market,
            intent=intent,
            proposed_notional=round(notional, 4),
            allowed=allowed,
            findings=findings,
            portfolio_gross_pct_after=round(gross_pct, 4),
            portfolio_net_pct_after=round(net_pct, 4),
            instrument_gross_pct_after=round(inst_gross_pct, 4),
            sector=sector,
            sector_gross_pct_after=round(sec_gross_pct, 4),
            ai_committee_override_attempted=ai_committee_override_attempted,
        )
