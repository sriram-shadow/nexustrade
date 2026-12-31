"""Capital policy, safety lock, and cross-engine control tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from nexustrade.integrated_paper.coordinator import IntegratedPaperCoordinator
from nexustrade.integrated_paper.models import (
    AllocationMode,
    IntegratedCapitalPolicy,
    IntegratedPaperConfig,
    IntegratedProposalStatus,
    ReservationStatus,
)
from nexustrade.virtual_sleeves.models import SEVEN_SLEEVES, V221_INITIAL_CAPITAL

pytestmark = pytest.mark.unit


def _make_coord(tmp_path: Path, cfg: IntegratedPaperConfig | None = None) -> (
    IntegratedPaperCoordinator
):
    return IntegratedPaperCoordinator(
        integrated_db_path=tmp_path / "int.sqlite3",
        v23_db_path=tmp_path / "v23.sqlite3",
        news_db_path=tmp_path / "news.sqlite3",
        config=cfg,
    )


def test_default_additive_policy_preserves_v23_exact_allocation() -> None:
    pol = IntegratedCapitalPolicy()
    assert pol.mode == AllocationMode.ADDITIVE
    assert len(pol.sleeve_ids) == 7
    assert pol.effective_v23_sleeve_capital == 14_285.71
    assert pol.effective_v23_capital == V221_INITIAL_CAPITAL
    assert pol.effective_news_capital == 11_111.11
    assert pol.portfolio_initial_capital == 111_111.11
    assert round(pol.rounding_reserve_cash, 2) == 0.03
    assert round(pol.news_allocation_pct(), 1) == 10.0
    total_alloc = (
        pol.effective_v23_sleeve_capital * 7
        + pol.effective_news_capital
        + pol.rounding_reserve_cash
    )
    assert abs(total_alloc - pol.portfolio_initial_capital) < 1e-4


def test_fixed_cap_policy_never_exceeds_portfolio_capital() -> None:
    pol = IntegratedCapitalPolicy(
        mode=AllocationMode.FIXED_CAP,
        fixed_portfolio_capital=100_000.0,
        fixed_news_capital_pct=0.10,
    )
    assert pol.effective_news_capital == 10_000.0
    assert pol.effective_v23_capital == 90_000.0
    total_alloc = (
        pol.effective_v23_sleeve_capital * 7
        + pol.effective_news_capital
        + pol.rounding_reserve_cash
    )
    assert abs(total_alloc - 100_000.0) < 1e-4


def test_policy_rejects_excessive_news_allocation() -> None:
    with pytest.raises(ValidationError):
        IntegratedCapitalPolicy(news_initial_capital=90_000.0)


def test_safety_locks_are_non_overridable() -> None:
    with pytest.raises(ValidationError):
        IntegratedPaperConfig(paper_only=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        IntegratedPaperConfig(manual_approval_required=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        IntegratedPaperConfig(live_execution_enabled=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        IntegratedPaperConfig(cross_strategy_duplicate_suppression=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        IntegratedPaperConfig(allow_cross_sleeve_borrowing=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        IntegratedPaperConfig(allow_routine_strategy_committee=True)  # type: ignore[arg-type]


def test_cross_sleeve_and_cross_bucket_transfers_blocked(tmp_path: Path) -> None:
    coord = _make_coord(tmp_path)
    with pytest.raises(PermissionError):
        coord.attempt_cross_sleeve_transfer(SEVEN_SLEEVES[0], "news_trading", 500.0)
    with pytest.raises(PermissionError):
        coord.v23.attempt_cross_sleeve_transfer(SEVEN_SLEEVES[0], SEVEN_SLEEVES[1], 100.0)


def test_default_paused_and_kill_switch_cascades(tmp_path: Path) -> None:
    coord = _make_coord(tmp_path)
    assert coord.state.paused is True
    assert coord.v23.portfolio_state.portfolio_paused is True
    assert coord.news_paper.state.paused is True

    with pytest.raises(ValueError):
        coord.resume_all(confirm=False)

    coord.resume_all(actor="tester", confirm=True)
    assert coord.state.paused is False
    assert coord.v23.portfolio_state.portfolio_paused is False
    assert coord.news_paper.state.paused is False

    # Activate kill switch -> cascades to all three engines & blocks resume
    res = coord.activate_kill_switch("test emergency", actor="tester")
    assert res["cancelled_proposals"] == 0
    assert coord.state.kill_switch_active is True
    assert coord.v23.portfolio_state.kill_switch_active is True
    assert coord.news_paper.state.kill_switch_active is True
    with pytest.raises(PermissionError):
        coord.resume_all(actor="tester", confirm=True)

    # Reset keeps everything paused until deliberate resume
    coord.reset_kill_switch(actor="tester", confirm=True)
    assert coord.state.kill_switch_active is False
    assert coord.state.paused is True
    assert coord.v23.portfolio_state.portfolio_paused is True
    assert coord.news_paper.state.paused is True

    rec = coord.reconcile()
    assert rec.all_ok is True
    assert rec.checks["paper_only_enforced"] is True
    assert rec.checks["manual_approval_enforced"] is True
    assert rec.checks["live_execution_disabled"] is True
    assert rec.checks["no_routine_strategy_committee"] is True


def test_initial_reservation_and_proposal_status_enums() -> None:
    assert ReservationStatus.RESERVED.value == "reserved"
    assert IntegratedProposalStatus.PENDING_APPROVAL.value == "pending_approval"
