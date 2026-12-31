"""NexusTrade 2.0 — Consolidated Integrated Paper Evaluation Dashboard.

Preserves both standalone dashboards (`virtual_sleeves_app.py` and `news_trading_app.py`)
untouched while providing a single unified view across:
  - Combined portfolio equity, allocations & reconciliation
  - All seven V2.3 independent strategy sleeves
  - News Trading funnel, events, theses, confirmation states & 4-AI committee decisions
  - Pending manual approvals (with conflict/risk badges) & atomic approve/reject controls
  - Capital reservations, risk coordination assessments & append-only audit trail
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from nexustrade.integrated_paper.coordinator import IntegratedPaperCoordinator
from nexustrade.integrated_paper.models import (
    DEFAULT_INTEGRATED_DB_PATH,
    IntegratedPaperConfig,
    IntegratedProposalStatus,
)
from nexustrade.integrated_paper.store import IntegratedPaperStore

st.set_page_config(
    page_title="NexusTrade 2.0 — Integrated paper evaluation",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

INT_DB = Path(os.environ.get("NEXUSTRADE_INTEGRATED_DB", str(DEFAULT_INTEGRATED_DB_PATH)))
V23_DB = Path(
    os.environ.get(
        "NEXUSTRADE_INTEGRATED_V23_DB",
        ".nexustrade/integrated_paper/v2_3_sleeves.sqlite3",
    )
)
NEWS_DB = Path(
    os.environ.get(
        "NEXUSTRADE_INTEGRATED_NEWS_DB",
        ".nexustrade/integrated_paper/news_trading.sqlite3",
    )
)


def _fmt_usd(val: float) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val):,.2f}"


with st.sidebar:
    st.subheader(":material/hub: Integrated evaluation")
    st.caption(f"Coordinator DB:\n`{INT_DB}`")
    st.caption(f"V2.3 sleeves DB:\n`{V23_DB}`")
    st.caption(f"News trading DB:\n`{NEWS_DB}`")
    st.badge("Paper only", icon=":material/science:", color="blue")
    st.badge("Manual approval required", icon=":material/verified_user:", color="orange")
    st.badge("Live execution disabled", icon=":material/block:", color="green")
    st.divider()
    if st.button("Refresh view", icon=":material/refresh:", width="stretch"):
        st.rerun()

st.title("Integrated paper evaluation")
st.caption(
    "NexusTrade V2.3 seven independent strategy sleeves + Intelligence-Led News Trading · "
    "shared risk coordination · atomic SQLite reservations · no live execution"
)

probe = IntegratedPaperStore(INT_DB)
if not probe.is_initialized():
    st.info(
        "No integrated paper ledger exists yet at this path. Initializing creates a paused "
        "$111,111.11 paper portfolio (7 V2.3 sleeves × $14,285.71 + $0.03 rounding reserve "
        "+ $11,111.11 News Trading bucket) with live execution disabled.",
        title="Integrated ledger not initialized",
        icon=":material/info:",
    )
    if st.button(
        "Initialize paused integrated ledger",
        icon=":material/add_circle:",
        type="primary",
    ):
        IntegratedPaperCoordinator(
            integrated_db_path=INT_DB,
            v23_db_path=V23_DB,
            news_db_path=NEWS_DB,
            config=IntegratedPaperConfig(),
        )
        st.rerun()
    st.stop()

coord = IntegratedPaperCoordinator(
    integrated_db_path=INT_DB,
    v23_db_path=V23_DB,
    news_db_path=NEWS_DB,
)
summary = coord.consolidated_summary()
reconcile = coord.reconcile()
sleeves = coord.v23.sleeve_summaries()
v23_positions = coord.v23.store.load_positions()
news_positions = coord.news_store.load_paper_positions()
news_events = coord.news_store.load_events(include_duplicates=False, limit=200)
news_theses = coord.news_store.load_event_theses(limit=200)
news_reviews = coord.news_store.load_committee_reviews(limit=200)
proposals = coord.store.load_proposals(limit=250)
reservations = coord.store.load_reservations()
risk_assessments = coord.store.load_risk_assessments(limit=200)
audit_log = coord.store.load_audit_log(limit=200)

# Safety posture banner
if summary["kill_switch_active"]:
    st.error(
        f"Kill switch is active: {coord.state.kill_switch_reason or 'engaged'}. "
        "All entries and manual approvals are blocked across V2.3 and News Trading.",
        title="Kill switch active",
        icon=":material/emergency:",
    )
elif summary["paused"]:
    st.warning(
        f"Portfolio is paused: {coord.state.pause_reason} "
        "New entries are blocked; exits, mark-to-market, and reconciliation remain active.",
        title="Portfolio paused — no automatic execution",
        icon=":material/pause_circle:",
    )
else:
    st.success(
        "Portfolio is manually active for paper evaluation. "
        "Every trade proposal still requires explicit operator approval.",
        title="Paper-only manual approval mode",
        icon=":material/check_circle:",
    )

# Top KPI row
with st.grid(4, gap="small"):
    st.metric(
        "Combined trading equity",
        _fmt_usd(summary["combined_trading_equity"]),
        f"{summary['combined_return_pct']:+.2f}%",
        delta_description="trading only",
        border=True,
        height="stretch",
    )
    st.metric(
        "V2.3 seven sleeves",
        _fmt_usd(summary["v23_trading_equity"]),
        _fmt_usd(summary["allocated_v23_capital"]),
        delta_description="allocated capital",
        border=True,
        height="stretch",
    )
    st.metric(
        "News trading bucket",
        _fmt_usd(summary["news_trading_equity"]),
        f"{summary['news_allocation_pct']:.1f}%",
        delta_description="of portfolio capital",
        border=True,
        height="stretch",
    )
    st.metric(
        "Pending approvals",
        f"{summary['pending_approvals']}",
        _fmt_usd(summary["active_reserved_total"]),
        delta_description="actively reserved",
        border=True,
        height="stretch",
    )

# Controls row
with st.container(border=True):
    st.subheader(":material/tune: Safety & operational controls")
    c1, c2, c3 = st.columns(3)
    with c1:
        if summary["paused"]:
            resume_ok = st.checkbox(
                "Confirm manual resume (paper only)", key="confirm_int_resume"
            )
            if st.button(
                "Resume all",
                icon=":material/play_arrow:",
                disabled=not resume_ok or summary["kill_switch_active"],
                width="stretch",
            ):
                coord.resume_all(actor="dashboard_operator", confirm=True)
                st.rerun()
        else:
            if st.button("Pause all", icon=":material/pause:", width="stretch"):
                coord.pause_all("Paused via integrated dashboard", actor="dashboard_operator")
                st.rerun()
    with c2:
        if not summary["kill_switch_active"]:
            if st.button(
                "Activate kill switch",
                icon=":material/emergency:",
                type="primary",
                width="stretch",
            ):
                coord.activate_kill_switch(
                    "Activated via integrated dashboard", actor="dashboard_operator"
                )
                st.rerun()
        else:
            ks_ok = st.checkbox("Confirm clear kill switch", key="confirm_int_ks_reset")
            if st.button(
                "Reset kill switch",
                icon=":material/restart_alt:",
                disabled=not ks_ok,
                width="stretch",
            ):
                coord.reset_kill_switch(actor="dashboard_operator", confirm=True)
                st.rerun()
    with c3:
        if reconcile.all_ok:
            st.badge(
                "Ledger status: Reconciled",
                icon=":material/verified:",
                color="green",
            )
        else:
            st.badge(
                "Ledger status: Check failed",
                icon=":material/error:",
                color="red",
            )
        st.caption(
            f"Open positions: {summary['open_positions_v23']} V2.3 · "
            f"{summary['open_positions_news']} News · "
            f"Blocked by risk: {summary['blocked_by_risk']}"
        )

# Navigation using segmented control so only active section runs heavy tables
section = st.segmented_control(
    "Workspace view",
    options=[
        "Overview & sleeves",
        "Approvals & conflicts",
        "News & committee",
        "Reservations & risk",
        "Reconciliation & audit",
    ],
    default="Overview & sleeves",
    label_visibility="collapsed",
)

if section == "Overview & sleeves":
    st.subheader("Capital allocation")
    alloc_df = pd.DataFrame(
        [
            {
                "Bucket": s["sleeve_id"],
                "Strategy": s["strategy_name"],
                "Direction": s["direction"],
                "Initial ($)": round(s["initial_capital"], 2),
                "Trading equity ($)": round(s["trading_equity"], 2),
                "P&L ($)": round(s["trading_pnl"], 2),
                "Return (%)": round(s["return_pct"], 2),
                "Free cash ($)": round(s["free_cash"], 2),
                "Short (%)": round(s["short_exposure_pct"], 2),
                "Open pos": s["open_positions"],
                "Trades": s["trades"],
            }
            for s in sleeves
        ]
        + [
            {
                "Bucket": "news_trading",
                "Strategy": "Intelligence-Led News Trading",
                "Direction": "long_short",
                "Initial ($)": round(summary["allocated_news_capital"], 2),
                "Trading equity ($)": round(summary["news_trading_equity"], 2),
                "P&L ($)": round(
                    summary["news_trading_equity"] - summary["allocated_news_capital"], 2
                ),
                "Return (%)": round(
                    (summary["news_trading_equity"] - summary["allocated_news_capital"])
                    / max(summary["allocated_news_capital"], 1.0)
                    * 100.0,
                    2,
                ),
                "Free cash ($)": round(coord.news_paper.state.free_cash, 2),
                "Short (%)": 0.0,
                "Open pos": summary["open_positions_news"],
                "Trades": 0,
            }
        ]
    )
    st.dataframe(
        alloc_df,
        width="stretch",
        hide_index=True,
        alt="Seven V2.3 strategy sleeves and News Trading capital allocation table",
    )

    snaps = coord.store.load_snapshots()
    if snaps:
        st.subheader("Combined equity curve")
        eq_df = pd.DataFrame(
            [
                {
                    "timestamp": s.timestamp,
                    "Combined": s.combined_trading_equity,
                    "V2.3 sleeves": s.v23_trading_equity,
                    "News trading": s.news_trading_equity,
                }
                for s in snaps
            ]
        ).set_index("timestamp")
        st.line_chart(
            eq_df,
            width="stretch",
            alt="Combined, V2.3 sleeves, and News Trading paper equity curve over time",
        )

    st.subheader("Open positions")
    pos_rows = [
        {
            "Origin": p.sleeve_id,
            "Type": "virtual_sleeve",
            "Symbol": p.symbol,
            "Side": p.side,
            "Qty": p.qty,
            "Avg entry": round(p.avg_entry_price, 4),
            "Current": round(p.current_price, 4),
            "Unrealized P&L ($)": round(p.unrealized_pnl, 2),
        }
        for p in v23_positions
    ] + [
        {
            "Origin": f"news:{p.event_id}",
            "Type": "news_trading",
            "Symbol": p.symbol,
            "Side": p.side,
            "Qty": p.qty,
            "Avg entry": round(p.avg_entry_price, 4),
            "Current": round(p.current_price, 4),
            "Unrealized P&L ($)": round(
                (p.current_price - p.avg_entry_price) * p.qty
                if p.side == "long"
                else (p.avg_entry_price - p.current_price) * p.qty,
                2,
            ),
        }
        for p in news_positions
    ]
    if pos_rows:
        st.dataframe(
            pd.DataFrame(pos_rows),
            width="stretch",
            hide_index=True,
            alt="Combined open virtual sleeve and News Trading positions",
        )
    else:
        st.caption("No open paper positions across V2.3 sleeves or News Trading.")

elif section == "Approvals & conflicts":
    st.subheader("Pending manual approvals")
    pending = [p for p in proposals if p.status == IntegratedProposalStatus.PENDING_APPROVAL]
    if not pending:
        st.caption("No proposals are currently awaiting manual approval.")
    for p in pending:
        with st.container(border=True):
            top_l, top_r = st.columns([3, 1])
            with top_l:
                st.markdown(
                    f"**{p.symbol}** · `{p.intent}` · qty `{p.qty:g}` @ "
                    f"`${p.reference_price:,.4f}` · origin `{p.origin_id}` (`{p.origin_type}`)"
                )
                if p.event_id or p.thesis_id:
                    st.caption(
                        f"Event: `{p.event_id}` · Thesis: `{p.thesis_id}` · "
                        f"Committee: `{p.committee_review_id}`"
                    )
                for f in p.conflict_findings:
                    if f.severity == "warning":
                        st.warning(f.detail, title=f.conflict_type, icon=":material/warning:")
                    elif f.severity == "info":
                        st.info(f.detail, title=f.conflict_type, icon=":material/info:")
            with top_r:
                approve_disabled = summary["paused"] or summary["kill_switch_active"]
                if st.button(
                    "Approve",
                    key=f"approve_{p.proposal_id}",
                    type="primary",
                    disabled=approve_disabled,
                    width="stretch",
                ):
                    coord.approve_proposal(p.proposal_id, approved_by="dashboard_operator")
                    st.rerun()
                if st.button(
                    "Reject",
                    key=f"reject_{p.proposal_id}",
                    width="stretch",
                ):
                    coord.reject_proposal(
                        p.proposal_id,
                        reason="Rejected via integrated dashboard",
                        actor="dashboard_operator",
                    )
                    st.rerun()

    st.subheader("All proposals")
    if proposals:
        prop_df = pd.DataFrame(
            [
                {
                    "ID": p.proposal_id,
                    "Origin": p.origin_id,
                    "Symbol": p.symbol,
                    "Intent": p.intent,
                    "Qty": p.qty,
                    "Notional ($)": round(p.estimated_notional, 2),
                    "Status": p.status.value,
                    "Conflicts": len(p.conflict_findings),
                    "Reason": (p.rejection_reason or "")[:100],
                }
                for p in proposals
            ]
        )
        st.dataframe(
            prop_df,
            width="stretch",
            hide_index=True,
            alt="All integrated paper trade proposals and statuses",
        )
    else:
        st.caption("No integrated proposals recorded yet.")

elif section == "News & committee":
    st.subheader("News discovery events")
    if news_events:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Published": e.published_at.isoformat(),
                        "Source": e.source_name,
                        "Symbol": e.primary_symbol or "",
                        "Category": e.category.value,
                        "Materiality": round(e.materiality_score, 2),
                        "Title": e.title[:90],
                    }
                    for e in news_events
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Discovered news events from multi-source adapters",
        )
    else:
        st.caption("No news events stored in the integrated news DB yet.")

    st.subheader("Event theses & entry states")
    if news_theses:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Thesis": t.thesis_id,
                        "Event": t.event_id,
                        "Symbol": t.symbol or "",
                        "Entry rec": t.entry_recommendation,
                        "Direction": t.direction_decision,
                        "Confidence": round(t.confidence, 2),
                        "Parent": t.parent_thesis_id or "",
                    }
                    for t in news_theses
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Generated news event trade theses and entry state machine statuses",
        )
    else:
        st.caption("No event theses recorded yet.")

    st.subheader("Four-AI committee decisions")
    if news_reviews:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Review": r.review_id,
                        "Thesis": r.thesis_id,
                        "Symbol": r.symbol,
                        "Verdict": r.verdict,
                        "Recommendation": r.recommendation,
                        "Confidence": round(r.confidence, 2),
                        "Valid agents": r.valid_agents,
                        "Latency (ms)": round(r.latency_ms, 1),
                    }
                    for r in news_reviews
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Selective four-AI committee reviews on news theses",
        )
    else:
        st.caption("No committee reviews recorded yet.")

elif section == "Reservations & risk":
    st.subheader("Atomic capital reservations")
    if reservations:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": r.reservation_id,
                        "Origin": r.origin_id,
                        "Symbol": r.symbol,
                        "Status": r.status.value,
                        "Reserved ($)": round(r.reserved_usd, 2),
                        "Committed ($)": round(r.committed_usd, 2),
                        "Updated": r.updated_at.isoformat(),
                    }
                    for r in reservations
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Atomic SQLite capital reservations by sleeve and News Trading",
        )
    else:
        st.caption("No capital reservations recorded yet.")

    st.subheader("Portfolio risk assessments")
    if risk_assessments:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": a.timestamp.isoformat(),
                        "Origin": a.origin_id,
                        "Symbol": a.symbol,
                        "Intent": a.intent,
                        "Allowed": a.allowed,
                        "Inst gross (%)": round(a.instrument_gross_pct_after, 2),
                        "Sector": a.sector,
                        "Findings": len(a.findings),
                    }
                    for a in risk_assessments
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Unified portfolio-level risk assessments",
        )
    else:
        st.caption("No portfolio risk assessments recorded yet.")

elif section == "Reconciliation & audit":
    st.subheader("Cross-ledger reconciliation checks")
    chk_df = pd.DataFrame(
        [{"Check": k, "Passed": v} for k, v in reconcile.checks.items()]
    )
    st.dataframe(
        chk_df,
        width="stretch",
        hide_index=True,
        alt="Integrated cross-ledger invariant and safety reconciliation checks",
    )
    if reconcile.warnings:
        for w in reconcile.warnings:
            st.warning(w, title="Reconciliation warning", icon=":material/warning:")

    st.subheader("Append-only audit trail")
    if audit_log:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": a.timestamp.isoformat(),
                        "Type": a.event_type,
                        "Severity": a.severity,
                        "Origin": a.origin_id or "",
                        "Symbol": a.symbol or "",
                        "Message": a.message,
                    }
                    for a in audit_log
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Integrated coordinator append-only audit log",
        )
    else:
        st.caption("No audit events recorded yet.")
