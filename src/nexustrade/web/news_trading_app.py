"""NexusTrade News Trading System — Standalone Integrated Streamlit Dashboard.

Displays real historical news events, market reactions & analogues, selective AI
assessments & audit logs, zero-leakage backtest / OOS / walk-forward results,
supervised manual-approval paper orders, and data health / safety controls.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from nexustrade.news_trading.models import DEFAULT_NEWS_DB_PATH, NewsPaperOrderStatus
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.store import NewsTradingStore

st.set_page_config(
    page_title="NexusTrade — News trading system",
    page_icon=":material/newspaper:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = Path(os.environ.get("NEXUSTRADE_NEWS_DB", str(DEFAULT_NEWS_DB_PATH)))
store = NewsTradingStore(DB_PATH)
paper = NewsPaperTradingEngine(store)

with st.sidebar:
    st.subheader(":material/newspaper: News trading")
    st.caption(f"Isolated SQLite DB:\n`{DB_PATH}`")
    st.badge("Paper only", icon=":material/science:", color="blue")
    st.badge("Manual approval required", icon=":material/verified_user:", color="orange")
    st.badge("Live execution disabled", icon=":material/block:", color="green")
    st.divider()
    if st.button("Refresh view", icon=":material/refresh:", width="stretch"):
        st.rerun()

st.title("News trading system")
st.caption(
    "Historical news ingestion · reaction analysis · zero-leakage event backtesting · "
    "selective AI intelligence · supervised paper trading (no live orders)"
)

events = store.load_events(limit=1000)
reactions = store.load_reactions()
assessments = store.load_ai_assessments()
theses = store.load_event_theses(limit=200)
committee_reviews = store.load_committee_reviews(limit=200)
queue_items = store.load_queue_items(limit=200)
forecast_evals = store.load_forecast_evals(limit=200)
reliability = store.load_source_reliability()
ai_audit = store.load_ai_audit(limit=200)
health = store.load_data_health()
bt_runs = store.load_backtest_runs()
p_state = paper.state
p_orders = store.load_paper_orders()
p_positions = store.load_paper_positions()
p_audit = store.load_paper_audit(limit=200)

if p_state.kill_switch_active:
    st.error(
        f"Kill switch active: {p_state.kill_switch_reason or 'engaged'}. "
        "All pending proposals/orders cancelled and new approvals blocked.",
        title="Kill switch active",
        icon=":material/emergency:",
    )
elif p_state.paused:
    st.warning(
        f"Supervised paper account paused: {p_state.pause_reason}",
        title="Paper trading paused — no automatic execution",
        icon=":material/pause_circle:",
    )
else:
    st.success(
        "Supervised paper account manually active. Every order still requires explicit approval.",
        title="Paper-only manual approval mode",
        icon=":material/check_circle:",
    )

unique_events = [e for e in events if not e.is_duplicate_alias]
pending_approvals = sum(1 for o in p_orders if o.status == NewsPaperOrderStatus.PENDING_APPROVAL)
ok_sources = sum(1 for h in health if h.status == "ok")

with st.grid(4, gap="small"):
    st.metric(
        "Stored news events",
        f"{len(unique_events):,}",
        f"{len(events) - len(unique_events)} dup aliases",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Measured reactions",
        f"{len(reactions):,}",
        f"{len(assessments):,} AI assessments",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Backtest runs",
        f"{len(bt_runs)}",
        f"{ok_sources}/{len(health)} sources ok",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Supervised paper cash",
        f"${p_state.free_cash:,.2f}",
        f"{pending_approvals} pending approvals",
        delta_color="off",
        border=True,
        height="stretch",
    )

section = st.segmented_control(
    "View",
    options=[
        "News feed & events",
        "Event analysis",
        "AI intelligence",
        "Backtest & OOS",
        "Paper trading & approvals",
        "Data health & controls",
    ],
    default="News feed & events",
    label_visibility="collapsed",
)

if section == "News feed & events":
    c1, c2 = st.columns(2)
    with c1:
        mkt_filter = st.selectbox(
            "Market filter",
            options=["all", "india_equity", "us_equity", "precious_metals", "forex"],
            index=0,
        )
    with c2:
        cat_filter = st.selectbox(
            "Category filter",
            options=["all"] + sorted({e.category.value for e in unique_events}),
            index=0,
        )
    filtered = [
        e
        for e in unique_events
        if (mkt_filter == "all" or e.primary_market.value == mkt_filter)
        and (cat_filter == "all" or e.category.value == cat_filter)
    ]
    if filtered:
        df = pd.DataFrame(
            [
                {
                    "Published (UTC)": e.published_at.isoformat(),
                    "Market": e.primary_market.value,
                    "Symbol": e.primary_symbol or "—",
                    "Category": e.category.value,
                    "Surprise (%)": (
                        round(e.numeric_surprise_pct, 2)
                        if e.numeric_surprise_pct is not None
                        else None
                    ),
                    "Source": e.source_name,
                    "TS quality": e.timestamp_quality,
                    "Title": e.title,
                    "Affected": ", ".join(e.affected_symbols[:4]),
                }
                for e in filtered[:300]
            ]
        )
        with st.container(border=True):
            st.subheader(f"Real news & corporate events ({len(filtered)})")
            st.dataframe(df, hide_index=True, alt="Filtered historical and recent news events")
    else:
        st.info(
            "No news events match the current filter. Run `scripts/run_news_research.py` "
            "to populate the isolated database with real historical data.",
            title="No events yet",
        )

elif section == "Event analysis":
    if reactions:
        rxn_df = pd.DataFrame(
            [
                {
                    "Event date": r.event_bar_date,
                    "Symbol": r.symbol,
                    "Market": r.market.value,
                    "Type": r.reaction_type,
                    "Pre 5d (%)": r.pre_event_drift_5d_pct,
                    "Immediate (%)": r.immediate_return_pct,
                    "EOD (%)": r.end_of_session_return_pct,
                    "Next (%)": r.next_session_return_pct,
                    "5d (%)": r.ret_5d_pct,
                    "Abnormal 5d (%)": r.abnormal_ret_5d_pct,
                    "Vol ratio 20d": r.volume_ratio_20d,
                    "Volatility ratio": r.volatility_ratio,
                }
                for r in reactions
            ]
        )
        counts_df = (
            rxn_df.groupby("Type", as_index=False)
            .size()
            .rename(columns={"size": "Count"})
            .sort_values("Count", ascending=False)
        )
        col_l, col_r = st.columns(2)
        with col_l:
            with st.container(border=True):
                st.subheader("Reaction classification breakdown")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": counts_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "Type", "y": "Count"},
                            }
                        ],
                    },
                    alt="Counts of continuation, reversal, priced-in, muted, and mixed reactions",
                )
        with col_r:
            with st.container(border=True):
                st.subheader("Average 5-day return by reaction type")
                avg_df = (
                    rxn_df.dropna(subset=["5d (%)"])
                    .groupby("Type", as_index=False)["5d (%)"]
                    .mean()
                    .round(2)
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": avg_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value"},
                        "series": [{"type": "bar", "encode": {"x": "Type", "y": "5d (%)"}}],
                    },
                    alt="Average 5-day return grouped by reaction classification",
                )
        with st.container(border=True):
            st.subheader("Event reactions (correlation, not causation)")
            st.caption(reactions[0].correlation_note)
            st.dataframe(rxn_df.head(300), hide_index=True, alt="Measured event market reactions")
    else:
        st.caption("No event reactions computed yet.")

elif section == "AI intelligence":
    with st.container(border=True):
        st.subheader("Structured event theses (v2)")
        if theses:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Thesis": t.thesis_id,
                            "Ver": t.thesis_version,
                            "Parent": t.parent_thesis_id or "—",
                            "Event": t.event_id,
                            "Symbol": t.symbol or "—",
                            "Tier": t.tier_used,
                            "Model": t.model_used,
                            "Entry": t.entry_recommendation,
                            "Direction": t.direction_decision,
                            "Conf": t.confidence,
                            "Uncert": t.uncertainty,
                            "Priced-in": t.already_priced_in_prob,
                            "Explanation": t.causal_explanation[:120],
                        }
                        for t in theses
                    ]
                ),
                hide_index=True,
                alt="Structured intelligent event theses with entry timing and uncertainty",
            )
        else:
            st.caption("No structured EventTradeThesis records generated yet.")

    with st.container(border=True):
        st.subheader("Four-AI committee reviews")
        if committee_reviews:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Review": r.review_id,
                            "Thesis": r.thesis_id,
                            "Symbol": r.symbol,
                            "Verdict": r.verdict,
                            "Gate": r.recommendation,
                            "Conf": r.confidence,
                            "Valid/Failed": f"{r.valid_agents}/{r.failed_agents}",
                            "Disagreements": "; ".join(r.disagreements) or "—",
                        }
                        for r in committee_reviews
                    ]
                ),
                hide_index=True,
                alt="Four-AI committee challenge reviews and recommendations",
            )
        else:
            st.caption("No Four-AI committee reviews recorded yet.")

    with st.container(border=True):
        st.subheader(
            f"Analysis queue ({len(queue_items)}) & forecast evaluation ({len(forecast_evals)})"
        )
        if queue_items:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Queue ID": q.queue_id,
                            "Event": q.event_id,
                            "Status": q.status,
                            "Priority": q.priority,
                            "Attempts": f"{q.attempts}/{q.max_attempts}",
                            "Worker": q.worker_id or "—",
                            "Last error": q.last_error or "—",
                        }
                        for q in queue_items[:100]
                    ]
                ),
                hide_index=True,
                alt="Non-blocking pending-analysis queue state",
            )
        if forecast_evals:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Eval": f.eval_id,
                            "Symbol": f.symbol,
                            "Bucket": f.outcome_bucket,
                            "Pred Dir": f.predicted_direction,
                            "Correct": f.direction_correct,
                            "Brier": f.brier_score,
                            "Abn 5d (%)": f.realized_abnormal_5d_pct,
                        }
                        for f in forecast_evals[:100]
                    ]
                ),
                hide_index=True,
                alt="Post-event forecast evaluation and Brier scores",
            )

    if assessments:
        adf = pd.DataFrame(
            [
                {
                    "Symbol": a.symbol or "—",
                    "Category": a.category.value,
                    "Tier": a.tier_used,
                    "Model": a.model_used,
                    "Impact": a.likely_impact,
                    "Decision": a.direction_decision,
                    "Confidence": a.confidence,
                    "Novelty": a.novelty_score,
                    "Surprise": a.surprise_score,
                    "Analogues": len(a.historical_analogue_ids),
                    "Latency (ms)": a.latency_ms,
                    "Abstain reason": a.abstain_reason or "—",
                    "Explanation": a.explanation,
                }
                for a in assessments
            ]
        )
        tier_df = adf.groupby("Tier", as_index=False).size().rename(columns={"size": "Count"})
        with st.container(border=True):
            st.subheader("Selective AI routing tiers")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": tier_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [{"type": "bar", "encode": {"x": "Tier", "y": "Count"}}],
                },
                alt="Count of events routed to fast rule, fast LLM, deep LLM, or abstained",
            )
        with st.container(border=True):
            st.subheader("Assessments & evidence-linked explanations")
            st.dataframe(adf.head(300), hide_index=True, alt="AI and rule event assessments")
    else:
        st.caption("No AI assessments recorded yet.")

    with st.container(border=True):
        st.subheader("LLM inference audit log")
        if ai_audit:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Time": a.timestamp.isoformat(),
                            "Event": a.event_id,
                            "Tier": a.tier,
                            "Model": a.model,
                            "Parsed OK": a.parsed_ok,
                            "Latency (ms)": a.latency_ms,
                            "Error": a.error or "—",
                        }
                        for a in ai_audit
                    ]
                ),
                hide_index=True,
                alt="Audit log of LLM calls, latency, parsing status, and errors",
            )
        else:
            st.caption("No external LLM calls recorded yet (rule-based tier only or pending run).")

elif section == "Backtest & OOS":
    if bt_runs:
        summary_df = pd.DataFrame(
            [
                {
                    "Label": r.label,
                    "Strategy": r.strategy_name,
                    "Start": r.period_start or "—",
                    "End": r.period_end or "—",
                    "Cost ×": r.cost_multiplier,
                    "Events": r.events_seen,
                    "Trades": r.trades,
                    "Abstained": r.abstained,
                    "Net P&L ($)": r.net_pnl,
                    "Return (%)": r.net_return_pct,
                    "WR (%)": r.win_rate_pct,
                    "PF": r.profit_factor,
                    "Expectancy ($)": r.expectancy,
                    "Max DD (%)": r.max_drawdown_pct,
                    "Sharpe": r.sharpe_ratio,
                    "Sortino": r.sortino_ratio,
                    "Calmar": r.calmar_ratio,
                    "Costs ($)": r.total_costs,
                }
                for r in bt_runs
            ]
        )
        with st.container(border=True):
            st.subheader("Backtest, baseline, OOS & cost-sensitivity comparison")
            st.dataframe(
                summary_df, hide_index=True, alt="Summary metrics across all news backtest runs"
            )

        pick_label = st.selectbox("Inspect equity curve", [r.label for r in bt_runs])
        chosen = next(r for r in bt_runs if r.label == pick_label)
        if chosen.equity_curve:
            eq_df = pd.DataFrame(chosen.equity_curve)
            with st.container(border=True):
                st.subheader(f"Equity curve — {chosen.label}")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                        "dataset": {"source": eq_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "scale": True},
                        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                        "series": [
                            {
                                "type": "line",
                                "showSymbol": False,
                                "encode": {"x": "date", "y": "equity"},
                            }
                        ],
                    },
                    alt=f"Equity curve for {chosen.label}",
                )
        if chosen.walk_forward_folds:
            with st.container(border=True):
                st.subheader("Walk-forward out-of-sample folds")
                st.dataframe(
                    pd.DataFrame([f.model_dump() for f in chosen.walk_forward_folds]),
                    hide_index=True,
                    alt="Chronological walk-forward out-of-sample folds",
                )
    else:
        st.caption("No backtest runs stored yet.")

elif section == "Paper trading & approvals":
    with st.container(border=True):
        st.subheader("Event-linked paper orders (manual approval mandatory)")
        if p_orders:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Order": o.order_id,
                            "Event": o.event_id,
                            "Thesis": o.thesis_id or "—",
                            "Committee": o.committee_review_id or "—",
                            "Symbol": o.symbol,
                            "Intent": o.intent,
                            "Qty": o.qty,
                            "Ref px": o.reference_price,
                            "Fill px": o.fill_price,
                            "Confidence": o.confidence,
                            "Status": o.status.value,
                            "Event time": o.event_published_at.isoformat(),
                            "Reason": o.rejection_reason or o.reason,
                            "Source": o.execution_source,
                        }
                        for o in p_orders
                    ]
                ),
                hide_index=True,
                alt="Supervised news paper orders linked to events and assessments",
            )
            pending = [o for o in p_orders if o.status == NewsPaperOrderStatus.PENDING_APPROVAL]
            thesis_by_id = {t.thesis_id: t for t in theses}
            for o in pending:
                linked_th = thesis_by_id.get(o.thesis_id) if o.thesis_id else None
                eligible_enter = (
                    linked_th is not None
                    and linked_th.entry_recommendation == "ENTER_NOW"
                    and linked_th.valid_for_evaluation
                )
                c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
                with c1:
                    badge = "ENTER_NOW" if eligible_enter else "BLOCKED (thesis gate)"
                    st.text(
                        f"{o.order_id} · {o.intent} {o.qty:g} {o.symbol} "
                        f"(conf={o.confidence:.2f} · {badge})"
                    )
                with c2:
                    if st.button(
                        "Approve",
                        key=f"n_app_{o.order_id}",
                        width="stretch",
                        disabled=(
                            p_state.paused or p_state.kill_switch_active or not eligible_enter
                        ),
                    ):
                        paper.approve_order(o.order_id, approved_by="news_dashboard_operator")
                        st.rerun()
                with c3:
                    if st.button("Reject", key=f"n_rej_{o.order_id}", width="stretch"):
                        paper.reject_order(o.order_id, reason="Rejected from dashboard")
                        st.rerun()
        else:
            st.caption("No proposed news paper orders yet.")

    with st.container(border=True):
        st.subheader("Open paper positions")
        if p_positions:
            st.dataframe(
                pd.DataFrame([p.model_dump() for p in p_positions]),
                hide_index=True,
                alt="Open supervised news paper positions",
            )
        else:
            st.caption("No open news paper positions.")

    with st.container(border=True):
        st.subheader("Event → assessment → order audit trail")
        if p_audit:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Time": a.timestamp.isoformat(),
                            "Type": a.event_type,
                            "Event": a.event_id or "—",
                            "Order": a.order_id or "—",
                            "Symbol": a.symbol or "—",
                            "Severity": a.severity,
                            "Message": a.message,
                        }
                        for a in p_audit
                    ]
                ),
                hide_index=True,
                alt="Append-only event-to-order audit trail",
            )
        else:
            st.caption("No paper audit events yet.")

elif section == "Data health & controls":
    with st.container(border=True):
        st.subheader("News source health, coverage & licensing")
        if health:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Source": h.source_name,
                            "Status": h.status,
                            "Fetched": h.items_fetched,
                            "Inserted": h.items_inserted,
                            "Deduped": h.duplicates_skipped,
                            "Missing TS": h.missing_timestamps,
                            "Earliest": h.earliest_utc or "—",
                            "Latest": h.latest_utc or "—",
                            "TS quality": h.timestamp_quality,
                            "Error": h.error or "—",
                            "License note": h.license_note,
                        }
                        for h in health
                    ]
                ),
                hide_index=True,
                alt="Per-source news ingestion health, deduplication, and licensing",
            )
        else:
            st.caption("No ingestion health reports recorded yet.")
        if reliability:
            st.subheader("Source reliability telemetry")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Source": r.source_name,
                            "Score": r.reliability_score,
                            "Runs (ok/deg/un)": (
                                f"{r.ok_runs}/{r.degraded_runs}/{r.unavailable_runs}"
                            ),
                            "Fetched": r.total_fetched,
                            "Inserted": r.total_inserted,
                            "Missing TS": r.total_missing_ts,
                        }
                        for r in reliability
                    ]
                ),
                hide_index=True,
                alt="Rolling provider reliability telemetry",
            )

    with st.container(border=True):
        st.subheader("Supervised paper-trading controls")
        reason = st.text_input("Pause / kill-switch reason", value="Operator review")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Pause paper account", icon=":material/pause_circle:", width="stretch"):
                paper.pause(reason, actor="news_dashboard_operator")
                st.rerun()
            confirm_r = st.checkbox("Confirm manual resume (manual approvals still mandatory)")
            if st.button(
                "Manual resume",
                icon=":material/play_arrow:",
                width="stretch",
                disabled=not confirm_r or p_state.kill_switch_active,
            ):
                paper.resume(actor="news_dashboard_operator", confirm=True)
                st.rerun()
        with col2:
            if not p_state.kill_switch_active:
                if st.button("Activate kill switch", icon=":material/emergency:", width="stretch"):
                    paper.activate_kill_switch(reason, actor="news_dashboard_operator")
                    st.rerun()
            else:
                confirm_k = st.checkbox("Confirm kill-switch reset (account stays paused)")
                if st.button(
                    "Reset kill switch",
                    icon=":material/restart_alt:",
                    width="stretch",
                    disabled=not confirm_k,
                ):
                    paper.reset_kill_switch(actor="news_dashboard_operator", confirm=True)
                    st.rerun()
