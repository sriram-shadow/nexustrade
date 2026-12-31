"""NexusTrade V2.3 — Isolated Virtual Seven-Sleeve Paper Ledger Dashboard.

Standalone monitoring UI reading strictly from the isolated SQLite ledger.
Never touches production databases, live brokers, or autonomous trading loops.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import (
    DEFAULT_DB_PATH,
    VirtualOrderStatus,
    VirtualSleeveConfig,
)
from nexustrade.virtual_sleeves.poller import ControlledSignalPoller
from nexustrade.virtual_sleeves.store import VirtualSleeveStore

st.set_page_config(
    page_title="NexusTrade V2.3 — Virtual seven-sleeve ledger",
    page_icon=":material/account_balance_wallet:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = Path(os.environ.get("NEXUSTRADE_VIRTUAL_SLEEVES_DB", str(DEFAULT_DB_PATH)))


def _fmt_usd(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


# ---------------------------------------------------------------------------
# Sidebar — isolated ledger status & safety lock indicators
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader(":material/shield: Virtual ledger controls")
    st.caption(f"Isolated SQLite DB:\n`{DB_PATH}`")
    st.badge("Paper only", icon=":material/science:", color="blue")
    st.badge("Manual approval required", icon=":material/verified_user:", color="orange")
    st.badge("Live execution disabled", icon=":material/block:", color="green")
    st.divider()
    if st.button("Refresh view", icon=":material/refresh:", width="stretch"):
        st.rerun()

# ---------------------------------------------------------------------------
# Header & uninitialized safe guard
# ---------------------------------------------------------------------------

st.title("Virtual seven-sleeve paper ledger")
st.caption(
    "NexusTrade V2.3 — frozen V2.2.1 configuration B1 · simulated paper fills only "
    "(no real broker orders, no cross-strategy suppression, no cross-sleeve borrowing)"
)

store_probe = VirtualSleeveStore(DB_PATH)
if not store_probe.is_initialized():
    st.info(
        "No isolated virtual sleeve ledger exists yet at this path. "
        "Initializing creates a paused $100,000 paper ledger "
        "(7 independent sleeves × $14,285.71 + $0.03 rounding reserve) "
        "with signal processing disabled.",
        title="Ledger not initialized",
        icon=":material/info:",
    )
    if st.button(
        "Initialize paused paper ledger",
        icon=":material/add_circle:",
        type="primary",
    ):
        VirtualSevenSleeveEngine(DB_PATH, VirtualSleeveConfig(), auto_initialize=True)
        st.rerun()
    st.stop()

engine = VirtualSevenSleeveEngine(DB_PATH, auto_initialize=False)
port = engine.portfolio_summary()
sleeves = engine.sleeve_summaries()
reconcile = engine.reconcile()
positions = engine.store.load_positions()
orders = engine.store.load_orders()
fills = engine.store.load_executions()
trades = engine.store.load_closed_trades()
trims = engine.store.load_trim_events()
snapshots = engine.store.load_snapshots()
netted_rows = engine.broker_netted_exposure()
audit_log = engine.store.load_audit_log(limit=200)
interest_log = engine.store.load_cash_interest_log()

# ---------------------------------------------------------------------------
# Operational safety banner
# ---------------------------------------------------------------------------

if port["kill_switch_active"]:
    st.error(
        f"Kill switch is active: {engine.portfolio_state.kill_switch_reason or 'engaged'}. "
        "All new entries and approvals are blocked. Reset explicitly before manual resume.",
        title="Kill switch active",
        icon=":material/emergency:",
    )
elif port["portfolio_paused"]:
    st.warning(
        f"Portfolio is paused: {port['pause_reason']} "
        "New entries are blocked; protective exits, mark-to-market, and short-cap trims "
        "remain available.",
        title="Portfolio paused — no automatic trading",
        icon=":material/pause_circle:",
    )
else:
    st.success(
        "Portfolio is manually active for approved paper orders. "
        f"Signal processing active: {port['signal_processing_active']}. "
        "All fills are simulated paper executions.",
        title="Paper-only manual approval mode",
        icon=":material/check_circle:",
    )

# ---------------------------------------------------------------------------
# Portfolio KPI row (trading P&L strictly separate from cash interest)
# ---------------------------------------------------------------------------

with st.grid(4, gap="small"):
    st.metric(
        "Trading equity",
        _fmt_usd(port["trading_equity"]),
        f"{port['trading_return_pct']:+.2f}%",
        delta_description="trading only",
        border=True,
        height="stretch",
    )
    st.metric(
        "Total free cash",
        _fmt_usd(port["total_free_cash"]),
        _fmt_usd(port["total_locked_collateral"]),
        delta_description="locked short collateral",
        border=True,
        height="stretch",
    )
    st.metric(
        "Cash interest (separate)",
        _fmt_usd(port["total_cash_interest_separate"]),
        f"{port['last_tbill_annual_rate_pct']:.2f}%",
        delta_description="T-bill annualized rate",
        border=True,
        height="stretch",
    )
    st.metric(
        "Total costs (all-in)",
        _fmt_usd(port["cost_total"]),
        f"{port['trim_events']} trims",
        delta_description="short-cap auto-trims",
        border=True,
        height="stretch",
    )

with st.grid(4, gap="small"):
    st.metric(
        "Max drawdown",
        f"{port['max_dd_pct']:.2f}%",
        f"{port['current_dd_pct']:.2f}%",
        delta_description="current drawdown",
        delta_color="inverse",
        border=True,
        height="stretch",
    )
    st.metric(
        "Max sleeve short %",
        f"{port['max_sleeve_short_pct']:.2f}%",
        f"{engine.config.short_cap_limit_pct:.0f}% cap",
        delta_description="continuous MTM limit",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Open positions / orders",
        f"{port['open_positions']} pos",
        f"{port['pending_approval_orders']} pending · {port['open_or_partial_orders']} open",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Reconciliation",
        "OK" if reconcile.all_ok else "CHECK",
        f"${port['reconcile_error']:.6f}",
        delta_description="max ledger error",
        delta_color="off",
        border=True,
        height="stretch",
    )

# ---------------------------------------------------------------------------
# Workspace selector
# ---------------------------------------------------------------------------

section = st.segmented_control(
    "View",
    options=[
        "Overview & sleeves",
        "Sleeve detail",
        "Positions & netting",
        "Orders & approvals",
        "Short cap & trims",
        "Costs & interest",
        "Reconciliation & audit",
        "Controls",
    ],
    default="Overview & sleeves",
    label_visibility="collapsed",
)

if section == "Overview & sleeves":
    sleeve_df = pd.DataFrame(
        [
            {
                "Sleeve": s["strategy_name"],
                "ID": s["sleeve_id"],
                "Mode": s["direction"],
                "Equity ($)": round(s["trading_equity"], 2),
                "Trading P&L ($)": round(s["trading_pnl"], 2),
                "Return (%)": round(s["return_pct"], 2),
                "Drawdown (%)": round(s["current_dd_pct"], 2),
                "Max DD (%)": round(s["max_dd_pct"], 2),
                "Free cash ($)": round(s["free_cash"], 2),
                "Reserve floor ($)": round(s["min_reserve_required"], 2),
                "Long (%)": round(s["long_exposure_pct"], 1),
                "Short (%)": round(s["short_exposure_pct"], 1),
                "Costs ($)": round(s["cost_total"], 2),
                "Interest sep. ($)": round(s["cash_interest_separate"], 2),
                "Trades": s["trades"],
                "Trims": s["trims"],
                "Status": "Paused" if s["entry_paused"] else "Ready",
            }
            for s in sleeves
        ]
    )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("Portfolio equity curve")
            if snapshots:
                snap_df = pd.DataFrame(
                    [
                        {
                            "Time": s.timestamp.isoformat(),
                            "Trading equity": round(s.trading_equity, 2),
                            "Free cash": round(s.total_free_cash, 2),
                        }
                        for s in snapshots
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                        "legend": {},
                        "dataset": {"source": snap_df},
                        "xAxis": {"type": "time"},
                        "yAxis": {"type": "value", "scale": True},
                        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                        "series": [
                            {
                                "name": "Trading equity",
                                "type": "line",
                                "showSymbol": False,
                                "encode": {"x": "Time", "y": "Trading equity"},
                            },
                            {
                                "name": "Free cash",
                                "type": "line",
                                "showSymbol": False,
                                "encode": {"x": "Time", "y": "Free cash"},
                            },
                        ],
                    },
                    alt="Portfolio trading equity and free cash over time",
                )
            else:
                st.caption("No mark-to-market snapshots recorded yet.")

    with col_right:
        with st.container(border=True):
            st.subheader("Per-sleeve trading equity")
            chart_df = sleeve_df[["Sleeve", "Equity ($)", "Trading P&L ($)"]].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
                    "yAxis": {"type": "value", "scale": True},
                    "series": [
                        {
                            "name": "Equity ($)",
                            "type": "bar",
                            "encode": {"x": "Sleeve", "y": "Equity ($)"},
                        }
                    ],
                },
                alt="Trading equity for each of the seven independent sleeves",
            )

    with st.container(border=True):
        st.subheader("Seven independent virtual sleeves")
        st.dataframe(
            sleeve_df,
            hide_index=True,
            alt="Performance, exposure, costs, reserve, and status for all seven sleeves",
        )

elif section == "Sleeve detail":
    sleeve_labels = {s["sleeve_id"]: f"{s['strategy_name']} ({s['sleeve_id']})" for s in sleeves}
    chosen_id = st.selectbox(
        "Select sleeve",
        options=list(sleeve_labels.keys()),
        format_func=lambda k: sleeve_labels[k],
    )
    sl_row = next(s for s in sleeves if s["sleeve_id"] == chosen_id)
    with st.grid(4, gap="small"):
        st.metric(
            "Sleeve equity",
            _fmt_usd(sl_row["trading_equity"]),
            f"{sl_row['return_pct']:+.2f}%",
            delta_description="trading only",
            border=True,
            height="stretch",
        )
        st.metric(
            "Free cash / reserve",
            _fmt_usd(sl_row["free_cash"]),
            _fmt_usd(sl_row["reserve_headroom"]),
            delta_description="headroom above reserve",
            border=True,
            height="stretch",
        )
        st.metric(
            "Short exposure / cap",
            f"{sl_row['short_exposure_pct']:.2f}%",
            f"{sl_row['max_short_post_trim_pct']:.2f}%",
            delta_description="max post-trim %",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Cash interest (sep.)",
            _fmt_usd(sl_row["cash_interest_separate"]),
            _fmt_usd(sl_row["cost_total"]),
            delta_description="all-in costs",
            delta_color="off",
            border=True,
            height="stretch",
        )
    sl_pos = [p for p in positions if p.sleeve_id == chosen_id]
    sl_ord = [o for o in orders if o.sleeve_id == chosen_id]
    sl_trd = [t for t in trades if t.sleeve_id == chosen_id]
    c_l, c_r = st.columns(2)
    with c_l:
        with st.container(border=True):
            st.subheader("Sleeve open positions")
            if sl_pos:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Symbol": p.symbol,
                                "Side": p.side.upper(),
                                "Qty": p.qty,
                                "Entry": round(p.avg_entry_price, 4),
                                "Mark": round(p.current_price, 4),
                                "Unrealized ($)": round(p.unrealized_pnl, 2),
                                "Borrow ($)": round(p.accrued_borrow, 4),
                            }
                            for p in sl_pos
                        ]
                    ),
                    hide_index=True,
                    alt=f"Open positions for {chosen_id}",
                )
            else:
                st.caption("No open positions in this sleeve.")
    with c_r:
        with st.container(border=True):
            st.subheader("Sleeve orders")
            if sl_ord:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Order": o.order_id,
                                "Symbol": o.symbol,
                                "Intent": o.intent,
                                "Qty": o.requested_qty,
                                "Status": o.status.value,
                                "Reason": o.rejection_reason or o.cancel_reason or "—",
                            }
                            for o in sl_ord
                        ]
                    ),
                    hide_index=True,
                    alt=f"Orders for {chosen_id}",
                )
            else:
                st.caption("No orders in this sleeve.")
    with st.container(border=True):
        st.subheader("Sleeve closed trades")
        if sl_trd:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Symbol": t.symbol,
                            "Side": t.side,
                            "Qty": t.qty,
                            "Gross ($)": round(t.gross_pnl, 2),
                            "Cost ($)": round(t.total_cost, 2),
                            "Net ($)": round(t.net_pnl, 2),
                            "Reason": t.exit_reason,
                            "Exit": t.exit_fill_time.isoformat(),
                        }
                        for t in sl_trd
                    ]
                ),
                hide_index=True,
                alt=f"Closed trades for {chosen_id}",
            )
        else:
            st.caption("No closed trades in this sleeve yet.")

elif section == "Positions & netting":
    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.subheader("Virtual sleeve positions (un-netted)")
            if positions:
                pos_df = pd.DataFrame(
                    [
                        {
                            "Sleeve": p.sleeve_id,
                            "Symbol": p.symbol,
                            "Side": p.side.upper(),
                            "Qty": p.qty,
                            "Avg entry": round(p.avg_entry_price, 4),
                            "Mark": round(p.current_price, 4),
                            "Notional ($)": round(p.market_notional, 2),
                            "Unrealized ($)": round(p.unrealized_pnl, 2),
                            "Collateral ($)": round(p.collateral_locked, 2),
                            "Borrow ($)": round(p.accrued_borrow, 4),
                            "Fill time": p.entry_fill_time.isoformat(),
                        }
                        for p in positions
                    ]
                )
                st.dataframe(
                    pos_df,
                    hide_index=True,
                    alt="Open virtual positions grouped by sleeve and side",
                )
            else:
                st.caption("No open virtual positions.")

    with col_b:
        with st.container(border=True):
            st.subheader("Aggregate broker-netted exposure")
            if netted_rows:
                net_df = pd.DataFrame(
                    [
                        {
                            "Symbol": r.symbol,
                            "Virtual long qty": r.virtual_long_qty,
                            "Virtual short qty": r.virtual_short_qty,
                            "Broker net qty": r.broker_net_qty,
                            "Opposing legs": (
                                "Yes (preserved)" if r.has_opposing_virtual_legs else "No"
                            ),
                            "Long sleeves": ", ".join(r.long_sleeves) or "—",
                            "Short sleeves": ", ".join(r.short_sleeves) or "—",
                            "Gross virtual ($)": round(r.gross_virtual_notional, 2),
                            "Net broker ($)": round(r.net_broker_notional, 2),
                        }
                        for r in netted_rows
                    ]
                )
                st.dataframe(
                    net_df,
                    hide_index=True,
                    alt="Broker-netted symbol exposure showing preserved opposing virtual legs",
                )
            else:
                st.caption("No aggregate symbol exposure.")

elif section == "Orders & approvals":
    with st.container(border=True):
        st.subheader("Simulated orders (manual approval required)")
        if orders:
            ord_df = pd.DataFrame(
                [
                    {
                        "Order ID": o.order_id,
                        "Sleeve": o.sleeve_id,
                        "Symbol": o.symbol,
                        "Intent": o.intent,
                        "Type": o.order_type,
                        "Status": o.status.value,
                        "Req qty": o.requested_qty,
                        "Filled": o.filled_qty,
                        "Remaining": o.remaining_qty,
                        "Avg fill": round(o.avg_fill_price, 4) if o.avg_fill_price else None,
                        "Tx cost ($)": round(o.total_tx_cost, 2),
                        "Signal time": o.signal_time.isoformat(),
                        "Order time": o.order_time.isoformat(),
                        "First fill": o.first_fill_time.isoformat() if o.first_fill_time else "—",
                        "Reason": o.rejection_reason or o.cancel_reason or "—",
                        "Source": o.execution_source,
                    }
                    for o in orders
                ]
            )
            st.dataframe(
                ord_df,
                hide_index=True,
                alt="All simulated paper orders with timestamps and approval status",
            )

            pending = [o for o in orders if o.status == VirtualOrderStatus.PENDING_APPROVAL]
            if pending:
                st.markdown("**Pending manual approval**")
                for o in pending:
                    c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
                    with c1:
                        st.text(
                            f"{o.order_id} · {o.sleeve_id} · {o.intent} "
                            f"{o.requested_qty:g} {o.symbol} ({o.order_type})"
                        )
                    with c2:
                        if st.button(
                            "Approve",
                            key=f"approve_{o.order_id}",
                            width="stretch",
                            disabled=port["portfolio_paused"] or port["kill_switch_active"],
                        ):
                            engine.approve_order(o.order_id, approved_by="dashboard_operator")
                            st.rerun()
                    with c3:
                        if st.button(
                            "Reject",
                            key=f"reject_{o.order_id}",
                            width="stretch",
                        ):
                            engine.reject_order(o.order_id, actor="dashboard_operator")
                            st.rerun()
        else:
            st.caption("No simulated orders submitted yet.")

    with st.container(border=True):
        st.subheader("Simulated fill audit (not live broker executions)")
        if fills:
            fill_df = pd.DataFrame(
                [
                    {
                        "Fill ID": f.fill_id,
                        "Order ID": f.order_id,
                        "Sleeve": f.sleeve_id,
                        "Symbol": f.symbol,
                        "Intent": f.intent,
                        "Qty": f.qty,
                        "Ref px": round(f.reference_price, 4),
                        "Fill px": round(f.fill_price, 4),
                        "Partial": f.is_partial,
                        "Gap": f.gap_applied,
                        "Tx cost ($)": round(f.total_tx_cost, 2),
                        "Fill time": f.fill_time.isoformat(),
                        "Source": f.execution_source,
                    }
                    for f in fills
                ]
            )
            st.dataframe(fill_df, hide_index=True, alt="Simulated fill execution history")
        else:
            st.caption("No simulated fills recorded yet.")

elif section == "Short cap & trims":
    short_df = pd.DataFrame(
        [
            {
                "Sleeve": s["strategy_name"],
                "Current short (%)": round(s["short_exposure_pct"], 2),
                "Max pre-trim (%)": round(s["max_short_pre_trim_pct"], 2),
                "Max post-trim (%)": round(s["max_short_post_trim_pct"], 2),
                "Trims": s["trims"],
                "Short-cap blocks": s["short_cap_blocks"],
            }
            for s in sleeves
        ]
    )
    with st.container(border=True):
        st.subheader("Short-notional cap usage (100% hard limit)")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {},
                "dataset": {"source": short_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
                "yAxis": {"type": "value", "max": 115},
                "series": [
                    {
                        "name": "Current short (%)",
                        "type": "bar",
                        "encode": {"x": "Sleeve", "y": "Current short (%)"},
                    },
                    {
                        "name": "Max post-trim (%)",
                        "type": "bar",
                        "encode": {"x": "Sleeve", "y": "Max post-trim (%)"},
                    },
                ],
            },
            alt="Current and maximum post-trim short exposure percentage by sleeve",
        )
        st.dataframe(short_df, hide_index=True, alt="Short-cap telemetry per sleeve")

    with st.container(border=True):
        st.subheader("Automatic short-cap trim events")
        if trims:
            trim_df = pd.DataFrame(
                [
                    {
                        "Timestamp": t.timestamp.isoformat(),
                        "Sleeve": t.sleeve_id,
                        "Symbol": t.symbol,
                        "Trigger": t.trigger_reason,
                        "Trim qty": t.trim_qty,
                        "Ref px": round(t.reference_price, 4),
                        "Fill px": round(t.fill_price, 4),
                        "Tx cost ($)": round(t.tx_cost, 2),
                        "Pre short (%)": round(t.pre_short_pct, 2),
                        "Post short (%)": round(t.post_short_pct, 2),
                        "Pre free ($)": round(t.pre_free_cash, 2),
                        "Post free ($)": round(t.post_free_cash, 2),
                    }
                    for t in trims
                ]
            )
            st.dataframe(trim_df, hide_index=True, alt="Automatic short-cap trim event log")
        else:
            st.caption("No automatic short-cap trims have been triggered.")

elif section == "Costs & interest":
    cost_df = pd.DataFrame(
        [
            {
                "Component": "Base (comm + spread + slip)",
                "Amount ($)": round(port["cost_base"], 2),
            },
            {
                "Component": "India STT / statutory",
                "Amount ($)": round(port["cost_india_stt"], 2),
            },
            {"Component": "India FX conversion", "Amount ($)": round(port["cost_fx"], 2)},
            {
                "Component": "Short borrow / funding",
                "Amount ($)": round(port["cost_short_borrow"], 2),
            },
        ]
    )
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.subheader("Itemized trading costs (included in trading P&L)")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                    "dataset": {"source": cost_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 15}},
                    "yAxis": {"type": "value"},
                    "series": [
                        {
                            "name": "Amount ($)",
                            "type": "bar",
                            "encode": {"x": "Component", "y": "Amount ($)"},
                        }
                    ],
                },
                alt="Breakdown of all-in transaction and borrow costs",
            )
            st.dataframe(cost_df, hide_index=True, alt="Itemized trading costs")
    with col_r:
        with st.container(border=True):
            st.subheader("Unencumbered cash interest (excluded from trading P&L)")
            st.metric(
                "Separate cash interest earned",
                _fmt_usd(port["total_cash_interest_separate"]),
                f"{port['last_tbill_annual_rate_pct']:.2f}% annualized",
                border=True,
            )
            if interest_log:
                st.dataframe(
                    pd.DataFrame(interest_log[:100]),
                    hide_index=True,
                    alt="Recent separate cash interest accruals on unencumbered free cash",
                )
            else:
                st.caption("No cash interest accruals recorded yet.")

    with st.container(border=True):
        st.subheader("Closed simulated trades")
        if trades:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Trade ID": t.trade_id,
                            "Sleeve": t.sleeve_id,
                            "Symbol": t.symbol,
                            "Side": t.side,
                            "Qty": t.qty,
                            "Gross ($)": round(t.gross_pnl, 2),
                            "Total cost ($)": round(t.total_cost, 2),
                            "Net P&L ($)": round(t.net_pnl, 2),
                            "Exit reason": t.exit_reason,
                            "Exit time": t.exit_fill_time.isoformat(),
                        }
                        for t in trades[:200]
                    ]
                ),
                hide_index=True,
                alt="Closed simulated paper trades with gross, cost, and net P&L",
            )
        else:
            st.caption("No closed trades yet.")

elif section == "Reconciliation & audit":
    with st.container(border=True):
        st.subheader("Risk invariant & reconciliation checks")
        checks_df = pd.DataFrame(
            [
                {"Invariant": name, "Status": "PASS" if ok else "FAIL"}
                for name, ok in reconcile.checks.items()
            ]
        )
        st.dataframe(checks_df, hide_index=True, alt="Ledger safety and reconciliation invariants")
        st.caption(
            f"Trading equity error: ${reconcile.trading_equity_reconcile_err:.6f} · "
            f"Trade ledger error: ${reconcile.trade_ledger_reconcile_err:.6f} · "
            f"Rounding reserve: ${reconcile.rounding_reserve_cash:.2f} · "
            f"Opposing virtual symbols: {reconcile.opposing_virtual_symbols or 'None'}"
        )
        if reconcile.reserve_warning_sleeves:
            st.warning(
                f"Sleeves below minimum free-cash operating reserve: "
                f"{', '.join(reconcile.reserve_warning_sleeves)}",
                title="Operating cash reserve warning",
                icon=":material/warning:",
            )

    with st.container(border=True):
        st.subheader("Append-only audit log")
        if audit_log:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Time": e.timestamp.isoformat(),
                            "Severity": e.severity,
                            "Type": e.event_type,
                            "Sleeve": e.sleeve_id or "portfolio",
                            "Symbol": e.symbol or "—",
                            "Message": e.message,
                        }
                        for e in audit_log
                    ]
                ),
                hide_index=True,
                alt="Append-only operational and safety audit events",
            )
        else:
            st.caption("No audit events logged.")

elif section == "Controls":
    st.caption(
        "Emergency pause blocks new entries and approvals while preserving open positions "
        "and allowing protective exits and short-cap trims. Temporary drawdowns never "
        "permanently liquidate all strategies."
    )
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Portfolio emergency controls")
            pause_reason = st.text_input(
                "Pause / kill-switch reason",
                value="Manual operator check",
                key="vs_pause_reason",
            )
            if st.button(
                "Emergency pause portfolio",
                icon=":material/pause_circle:",
                width="stretch",
            ):
                engine.pause_portfolio(pause_reason, actor="dashboard_operator")
                st.rerun()
            confirm_resume = st.checkbox(
                "I confirm manual resume (paper orders only; signal loop remains off)",
                key="vs_confirm_resume",
            )
            if st.button(
                "Manual resume portfolio",
                icon=":material/play_arrow:",
                width="stretch",
                disabled=not confirm_resume or port["kill_switch_active"],
            ):
                engine.resume_portfolio(actor="dashboard_operator", confirm=True)
                st.rerun()
            st.divider()
            if not port["kill_switch_active"]:
                if st.button(
                    "Activate kill switch",
                    icon=":material/emergency:",
                    width="stretch",
                ):
                    engine.activate_kill_switch(pause_reason, actor="dashboard_operator")
                    st.rerun()
            else:
                confirm_ks = st.checkbox(
                    "Confirm kill-switch reset (portfolio stays paused)",
                    key="vs_confirm_ks_reset",
                )
                if st.button(
                    "Reset kill switch",
                    icon=":material/restart_alt:",
                    width="stretch",
                    disabled=not confirm_ks,
                ):
                    engine.reset_kill_switch(actor="dashboard_operator", confirm=True)
                    st.rerun()

    with c2:
        with st.container(border=True):
            st.subheader("Per-sleeve entry pause (positions preserved)")
            for s in sleeves:
                sid = s["sleeve_id"]
                sc1, sc2 = st.columns([3, 2], vertical_alignment="center")
                with sc1:
                    label = "PAUSED" if s["entry_paused"] else "READY"
                    st.text(f"{s['strategy_name']} ({sid}) — {label}")
                with sc2:
                    if not s["entry_paused"]:
                        if st.button("Pause entries", key=f"psl_{sid}", width="stretch"):
                            engine.pause_sleeve_entries(
                                sid, "Paused from dashboard", actor="dashboard_operator"
                            )
                            st.rerun()
                    else:
                        if st.button("Resume entries", key=f"rsl_{sid}", width="stretch"):
                            engine.resume_sleeve_entries(sid, actor="dashboard_operator")
                            st.rerun()

    with st.container(border=True):
        st.subheader("Controlled one-shot closed-candle signal poll")
        st.caption(
            "Manual single-cycle scan only (no permanent daemon). Dry-run inspects closed "
            "daily candles across all 7 sleeves without submitting orders. Submitting "
            "creates PENDING_APPROVAL orders only — never auto-approves or fills."
        )
        pc1, pc2 = st.columns([2, 3], vertical_alignment="center")
        with pc1:
            if st.button(
                "Run dry-run signal scan",
                icon=":material/radar:",
                width="stretch",
                key="vs_poll_dry_run",
            ):
                poller = ControlledSignalPoller(engine)
                with st.spinner("Fetching closed daily candles (read-only)..."):
                    st.session_state["vs_last_poll"] = poller.poll_once(
                        submit_proposals=False,
                        run_mtm=False,
                    )
        with pc2:
            if st.button(
                "Submit signals as pending approvals",
                icon=":material/playlist_add_check:",
                width="stretch",
                key="vs_poll_submit",
                disabled=port["portfolio_paused"] or port["kill_switch_active"],
            ):
                poller = ControlledSignalPoller(engine)
                with st.spinner("Scanning & submitting PENDING_APPROVAL orders..."):
                    st.session_state["vs_last_poll"] = poller.poll_once(
                        submit_proposals=True,
                        run_mtm=True,
                    )
                st.rerun()
        last_poll = st.session_state.get("vs_last_poll")
        if last_poll is not None:
            st.caption(
                f"Last poll ({last_poll.mode}) at {last_poll.polled_at.isoformat()} · "
                f"symbols {last_poll.symbols_loaded}/{last_poll.symbols_requested} · "
                f"signals {last_poll.signals_total} · "
                f"submitted {last_poll.proposals_submitted} · "
                f"dups skipped {last_poll.proposals_skipped_duplicate}"
            )
            if last_poll.candidate_signals:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Sleeve": cs.sleeve_id,
                                "Symbol": cs.symbol,
                                "Action": cs.action,
                                "Close": round(cs.reference_close, 4),
                                "Signal time": cs.signal_time.isoformat(),
                                "Reason": cs.reason,
                                "Auto-submitted": cs.auto_submitted,
                            }
                            for cs in last_poll.candidate_signals
                        ]
                    ),
                    hide_index=True,
                    alt="Candidate closed-candle signals from the last controlled scan",
                )
