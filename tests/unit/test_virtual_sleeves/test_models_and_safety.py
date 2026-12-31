"""Safety locks, V2.2.1 baseline constants, and configuration validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nexustrade.virtual_sleeves.models import (
    SEVEN_SLEEVES,
    V221_INITIAL_CAPITAL,
    V221_SLEEVE_CAPITAL,
    VirtualSleeveConfig,
    VirtualSleeveCostModel,
)

pytestmark = pytest.mark.unit


def test_frozen_v221_b1_baseline_defaults() -> None:
    cfg = VirtualSleeveConfig()
    assert cfg.initial_capital == V221_INITIAL_CAPITAL == 100_000.0
    assert cfg.sleeve_initial_capital == V221_SLEEVE_CAPITAL == 14_285.71
    assert cfg.sleeve_ids == SEVEN_SLEEVES
    assert len(cfg.sleeve_ids) == 7
    assert cfg.rounding_reserve_cash() == pytest.approx(0.03, abs=1e-6)
    assert (
        cfg.sleeve_initial_capital * 7 + cfg.rounding_reserve_cash()
        == pytest.approx(100_000.0, abs=1e-6)
    )
    assert cfg.short_cap_limit_pct == 100.0
    assert cfg.short_cap_trim_target_pct == 99.5
    assert cfg.min_free_cash_reserve_usd == 250.0
    assert cfg.min_free_cash_reserve_pct == 5.0
    assert cfg.default_portfolio_paused is True
    assert cfg.default_signal_processing_active is False


def test_non_overridable_safety_locks() -> None:
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(paper_only=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(manual_approval_required=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(live_execution_enabled=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(cross_strategy_duplicate_suppression=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(allow_cross_sleeve_borrowing=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(allow_negative_cash=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(permanent_drawdown_liquidation=True)  # type: ignore[arg-type]


def test_rejects_trivial_cash_buffer_and_invalid_caps() -> None:
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(min_free_cash_reserve_usd=0.01)
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(min_free_cash_reserve_pct=0.1)
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(short_cap_limit_pct=120.0)
    with pytest.raises(ValidationError):
        VirtualSleeveConfig(cost_model=VirtualSleeveCostModel(cost_multiplier=-1.0))


def test_v221_cost_model_rates_match_baseline() -> None:
    cm = VirtualSleeveCostModel()
    comm, hs, slip, stt, fx, borrow = cm.scaled_rates("india_equity")
    assert comm == pytest.approx(0.0003)
    assert hs == pytest.approx(0.0002)
    assert slip == pytest.approx(0.00025)
    assert stt == pytest.approx(0.0008)
    assert fx == pytest.approx(0.0005)
    assert borrow == pytest.approx(0.0075)

    us = cm.scaled_rates("us_equity")
    assert us[3] == 0.0 and us[4] == 0.0 and us[5] == pytest.approx(0.0075)
    gc = cm.scaled_rates("precious_metals")
    assert gc[5] == pytest.approx(0.0050)
    fx_pair = cm.scaled_rates("forex")
    assert fx_pair[5] == pytest.approx(0.0100)
