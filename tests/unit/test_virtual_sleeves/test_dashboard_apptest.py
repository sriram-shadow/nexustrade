"""Headless Streamlit AppTest verification for the isolated V2.3 monitoring dashboard."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import VirtualSleeveConfig
import pytest

pytestmark = pytest.mark.unit

APP_PATH = str(
    Path(__file__).resolve().parents[3] / "src" / "nexustrade" / "web" / "virtual_sleeves_app.py"
)


def test_dashboard_renders_uninitialized_state(tmp_path: Path, monkeypatch: object) -> None:
    db_str = str(tmp_path / "new.sqlite3")
    monkeypatch.setenv("NEXUSTRADE_VIRTUAL_SLEEVES_DB", db_str)  # type: ignore[attr-defined]
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert any("Virtual seven-sleeve paper ledger" in t.value for t in at.title)


def test_dashboard_renders_populated_ledger_across_all_views(
    tmp_path: Path, monkeypatch: object
) -> None:
    db = tmp_path / "populated.sqlite3"
    t0 = datetime(2026, 3, 1, 21, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=12)
    t2 = t1 + timedelta(days=1)

    eng = VirtualSevenSleeveEngine(db, VirtualSleeveConfig(), auto_initialize=True)
    eng.resume_portfolio(actor="test", confirm=True, now=t0)

    o_l = eng.submit_signal_order(
        sleeve_id="ibs_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_long",
        qty=4,
        reference_price=500.0,
        signal_time=t0,
    )
    o_s = eng.submit_signal_order(
        sleeve_id="nt_supertrend_1d",
        symbol="SPY",
        market="us_equity",
        intent="enter_short",
        qty=3,
        reference_price=500.0,
        signal_time=t0,
    )
    eng.submit_signal_order(
        sleeve_id="connors_double7_1d",
        symbol="AAPL",
        market="us_equity",
        intent="enter_long",
        qty=2,
        reference_price=200.0,
        signal_time=t0,
    )
    eng.approve_order(o_l.order_id, approved_by="test", now=t0)
    eng.approve_order(o_s.order_id, approved_by="test", now=t0)
    eng.execute_order_fill(o_l.order_id, market_price=500.0, fill_time=t1)
    eng.execute_order_fill(o_s.order_id, market_price=500.0, fill_time=t1)
    eng.mark_to_market({"SPY": 502.0}, as_of=t2, tbill_annual_rate=0.045)

    monkeypatch.setenv("NEXUSTRADE_VIRTUAL_SLEEVES_DB", str(db))  # type: ignore[attr-defined]
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) == 8

    # Exercise every single view in segmented_control cleanly with zero exceptions.
    for view in [
        "Sleeve detail",
        "Positions & netting",
        "Orders & approvals",
        "Short cap & trims",
        "Costs & interest",
        "Reconciliation & audit",
        "Controls",
        "Overview & sleeves",
    ]:
        at.segmented_control[0].set_value(view).run()
        assert not at.exception, f"Exception rendering view {view!r}: {at.exception}"
