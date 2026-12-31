"""Portfolio-level risk coordination, conflict detection, and correlation tests."""

from __future__ import annotations

import pytest

from nexustrade.integrated_paper.models import IntegratedPaperConfig
from nexustrade.integrated_paper.risk import (
    ExposureLeg,
    PortfolioRiskCoordinator,
    classify_sector,
    compute_return_correlation,
)

pytestmark = pytest.mark.unit


def _coord() -> PortfolioRiskCoordinator:
    return PortfolioRiskCoordinator(IntegratedPaperConfig())


def test_independent_sleeves_same_symbol_same_direction_not_suppressed() -> None:
    rsk = _coord()
    legs = [
        ExposureLeg(
            origin_type="virtual_sleeve",
            origin_id="ibs_1d",
            symbol="AAPL",
            side="long",
            notional=2_000.0,
        )
    ]
    res = rsk.evaluate_candidate(
        origin_type="virtual_sleeve",
        origin_id="connors_rsi2_1d",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=10,
        reference_price=200.0,
        stop_loss=190.0,
        portfolio_equity=111_111.11,
        existing_legs=legs,
        bucket_available_cash=14_285.71,
        bucket_min_reserve_usd=714.29,
    )
    assert res.allowed is True
    assert any(f.conflict_type == "same_symbol_same_dir" and not f.blocking for f in res.findings)


def test_opposing_sleeves_preserved_with_warning() -> None:
    rsk = _coord()
    legs = [
        ExposureLeg(
            origin_type="virtual_sleeve",
            origin_id="ibs_1d",
            symbol="MSFT",
            side="long",
            notional=2_000.0,
        )
    ]
    res = rsk.evaluate_candidate(
        origin_type="virtual_sleeve",
        origin_id="nt_supertrend_1d",
        symbol="MSFT",
        market="us_equity",
        intent="enter_short",
        qty=5,
        reference_price=400.0,
        stop_loss=420.0,
        portfolio_equity=111_111.11,
        existing_legs=legs,
        bucket_available_cash=14_285.71,
        bucket_min_reserve_usd=714.29,
    )
    assert res.allowed is True
    assert any(
        f.conflict_type == "opposing_sleeves" and f.severity == "warning" for f in res.findings
    )


def test_news_vs_sleeve_conflict_flagged_for_manual_review() -> None:
    rsk = _coord()
    legs = [
        ExposureLeg(
            origin_type="virtual_sleeve",
            origin_id="connors_double7_1d",
            symbol="NVDA",
            side="long",
            notional=2_500.0,
        )
    ]
    res = rsk.evaluate_candidate(
        origin_type="news_trading",
        origin_id="news_trading",
        symbol="NVDA",
        market="us_equity",
        intent="enter_short",
        qty=10,
        reference_price=120.0,
        stop_loss=132.0,
        portfolio_equity=111_111.11,
        existing_legs=legs,
        bucket_available_cash=11_111.11,
        bucket_min_reserve_usd=1_111.11,
        event_id="ev_nvda_1",
    )
    assert res.allowed is True
    assert any(
        f.conflict_type == "news_vs_sleeve" and f.severity == "warning" for f in res.findings
    )


def test_multi_news_same_symbol_blocked_by_default() -> None:
    rsk = _coord()
    legs = [
        ExposureLeg(
            origin_type="news_trading",
            origin_id="news_trading",
            symbol="AAPL",
            side="long",
            notional=1_200.0,
            event_id="ev_1",
        )
    ]
    res = rsk.evaluate_candidate(
        origin_type="news_trading",
        origin_id="news_trading",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=200.0,
        stop_loss=185.0,
        portfolio_equity=111_111.11,
        existing_legs=legs,
        bucket_available_cash=9_900.0,
        bucket_min_reserve_usd=990.0,
        event_id="ev_2",
    )
    assert res.allowed is False
    assert any(f.conflict_type == "multi_news_same_symbol" and f.blocking for f in res.findings)


def test_instrument_concentration_and_ai_override_cannot_bypass() -> None:
    cfg = IntegratedPaperConfig(max_instrument_gross_pct=15.0)
    rsk = PortfolioRiskCoordinator(cfg)
    legs = [
        ExposureLeg(
            origin_type="virtual_sleeve",
            origin_id="ibs_1d",
            symbol="AAPL",
            side="long",
            notional=15_500.0,
        )
    ]
    res = rsk.evaluate_candidate(
        origin_type="news_trading",
        origin_id="news_trading",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=8,
        reference_price=200.0,
        stop_loss=185.0,
        portfolio_equity=111_111.11,
        existing_legs=legs,
        bucket_available_cash=11_111.11,
        bucket_min_reserve_usd=1_111.11,
        ai_committee_override_attempted=True,
    )
    assert res.allowed is False
    assert any(f.conflict_type == "instrument_concentration" and f.blocking for f in res.findings)
    assert any("AI committee cannot override" in f.detail for f in res.findings)


def test_empirical_return_correlation_warning() -> None:
    rsk = _coord()
    rets = [0.01, -0.02, 0.015, 0.005, -0.01, 0.02, -0.005, 0.012, -0.018, 0.009, 0.014, -0.007]
    corr = compute_return_correlation(rets, rets)
    assert corr is not None and corr > 0.99
    assert classify_sector("RELIANCE.NS") == "india_conglomerate"
    legs = [
        ExposureLeg(
            origin_type="virtual_sleeve",
            origin_id="ibs_1d",
            symbol="MSFT",
            side="long",
            notional=2_000.0,
        )
    ]
    res = rsk.evaluate_candidate(
        origin_type="virtual_sleeve",
        origin_id="connors_rsi2_1d",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=10,
        reference_price=200.0,
        stop_loss=190.0,
        portfolio_equity=111_111.11,
        existing_legs=legs,
        bucket_available_cash=14_285.71,
        bucket_min_reserve_usd=714.29,
        return_series_by_symbol={"AAPL": rets, "MSFT": rets},
    )
    assert res.allowed is True
    assert any(
        f.conflict_type == "correlated_cluster" and f.severity == "warning" for f in res.findings
    )


def test_invalid_stop_loss_and_stale_price_blocked() -> None:
    rsk = _coord()
    res_bad_px = rsk.evaluate_candidate(
        origin_type="news_trading",
        origin_id="news_trading",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=float("nan"),
        stop_loss=180.0,
        portfolio_equity=111_111.11,
        existing_legs=[],
        bucket_available_cash=11_111.11,
    )
    assert res_bad_px.allowed is False
    assert any(f.conflict_type == "invalid_market_data" for f in res_bad_px.findings)

    res_no_sl = rsk.evaluate_candidate(
        origin_type="news_trading",
        origin_id="news_trading",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=5,
        reference_price=200.0,
        stop_loss=None,
        portfolio_equity=111_111.11,
        existing_legs=[],
        bucket_available_cash=11_111.11,
    )
    assert res_no_sl.allowed is False
    assert any(f.conflict_type == "invalid_stop_loss" for f in res_no_sl.findings)
