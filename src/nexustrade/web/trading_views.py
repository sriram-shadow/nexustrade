"""Phase 13 Trading Dashboard views integrated into the NexusTrade Streamlit app.

All views read live data from the FastAPI backend (Phases 1-12) and display
explicit unavailable/stale/error states rather than fabricated or mock data.
Every order action strictly enforces paper-only mode, mandatory manual approval,
trusted provider quotes, and Phase 9 deterministic risk controls.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import streamlit as st

from nexustrade.web.trading_helpers import (
    SUPPORTED_OSCILLATORS,
    SUPPORTED_OVERLAY_INDICATORS,
    build_candlestick_option,
    build_paper_order_payload,
    classify_quote_freshness,
    compute_equity_and_drawdown,
    compute_indicator_frame,
    extract_configured_watchlist,
    filter_audit_records,
    format_optional_metric,
    parse_bars_to_ohlcv,
    safe_float,
)

ApiGet = Callable[..., Any]
ApiPost = Callable[..., Any]

_STATUS_BADGE_COLORS = {
    "live": "green",
    "delayed": "orange",
    "stale": "orange",
    "historical": "blue",
    "unavailable": "red",
}


def _is_error(payload: Any) -> bool:
    return isinstance(payload, dict) and "_error" in payload


def _render_api_error(payload: Any, *, title: str = "Request failed") -> bool:
    if _is_error(payload):
        st.error(payload["_error"], title=title)
        return True
    return False


def _now_utc_label() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _status_badge(status: str) -> str:
    color = _STATUS_BADGE_COLORS.get(status, "gray")
    return f":{color}-badge[{status.upper()}]"


# ---------------------------------------------------------------------------
# 1. Market Overview
# ---------------------------------------------------------------------------


def render_market_overview(api_get: ApiGet, api_post: ApiPost) -> None:
    """Watchlist with quote freshness + interactive ECharts candlestick & indicators."""
    st.title(":material/monitoring: Market overview")
    st.caption(
        "Watchlist quotes and closed-candle technical charts sourced from the "
        "configured NexusTrade market-data router. Paper-only workstation."
    )

    cfg = api_get("/config")
    watchlist = extract_configured_watchlist(cfg)
    if _is_error(cfg):
        st.warning(
            f"Could not load configured watchlist from backend: {cfg['_error']}",
            title="Watchlist unavailable",
        )
        return

    if not watchlist:
        st.info(
            "No enabled instruments found in backend configuration. "
            "Initialize the runtime or configure markets in Configuration.",
            title="Empty watchlist",
        )
        return

    market_labels = sorted({item["market_label"] for item in watchlist})
    selected_markets = st.pills(
        "Markets",
        options=market_labels,
        default=market_labels,
        selection_mode="multi",
        key="p13_mkt_filter",
    )
    filtered_watchlist = [
        item
        for item in watchlist
        if not selected_markets or item["market_label"] in selected_markets
    ]

    with st.container(horizontal=True, vertical_alignment="bottom"):
        max_quotes = st.number_input(
            "Max watchlist quotes to fetch",
            min_value=1,
            max_value=min(30, max(1, len(filtered_watchlist))),
            value=min(8, max(1, len(filtered_watchlist))),
            step=1,
            key="p13_max_quotes",
        )
        load_quotes = st.button(
            ":material/refresh: Refresh watchlist quotes",
            type="primary",
            key="p13_refresh_quotes",
        )

    if load_quotes or "p13_watchlist_rows" not in st.session_state:
        rows: list[dict[str, Any]] = []
        for item in filtered_watchlist[: int(max_quotes)]:
            sym = item["symbol"]
            quote = api_get(f"/markets/{sym}/quote")
            freshness, age_s = classify_quote_freshness(quote)
            if _is_error(quote) or freshness == "unavailable":
                detail_msg = (
                    str(quote["_error"])[:120]
                    if _is_error(quote)
                    else "Invalid, missing, or future-dated quote"
                )
                rows.append(
                    {
                        "Symbol": sym,
                        "Market": item["market_label"],
                        "Last": "Unavailable",
                        "Bid": "—",
                        "Ask": "—",
                        "Volume": "—",
                        "Source": "—",
                        "Age (s)": None,
                        "Status": freshness,
                        "Detail": detail_msg,
                    }
                )
            else:
                rows.append(
                    {
                        "Symbol": sym,
                        "Market": item["market_label"],
                        "Last": format_optional_metric(
                            quote.get("last"), kind="number", decimals=4
                        ),
                        "Bid": format_optional_metric(quote.get("bid"), kind="number", decimals=4),
                        "Ask": format_optional_metric(quote.get("ask"), kind="number", decimals=4),
                        "Volume": format_optional_metric(quote.get("volume"), kind="int"),
                        "Source": str(quote.get("source") or "unknown"),
                        "Age (s)": age_s,
                        "Status": freshness,
                        "Detail": str(quote.get("timestamp") or "—"),
                    }
                )
        st.session_state["p13_watchlist_rows"] = rows
        st.session_state["p13_watchlist_updated_at"] = _now_utc_label()

    rows = st.session_state.get("p13_watchlist_rows", [])
    if rows:
        st.caption(f"Last watchlist update: {st.session_state.get((
            'p13_watchlist_updated_at'
        ), '—')}")
        df_wl = pd.DataFrame(rows)
        st.dataframe(
            df_wl,
            width="stretch",
            hide_index=True,
            alt="Configured watchlist quotes and data-source freshness",
        )
        if any(r["Status"] == "unavailable" for r in rows):
            st.warning(
                "One or more watchlist quotes are unavailable. Initialize the runtime "
                "or check provider health in Audit & system status.",
                title="Incomplete market quotes",
            )
        if any(
            r["Status"] in ("last_known_closed", "closed", "stale", "historical")
            for r in rows
        ):
            st.warning(
                "One or more watchlist prices are stale or last-known closed-market "
                "quotes. Treat them as reference-only prices, not current executable quotes.",
                title="Stale or closed-market quotes",
            )

    st.divider()
    st.subheader("Interactive candlestick chart")
    symbol_options = [item["symbol"] for item in filtered_watchlist]
    if not symbol_options:
        st.info("Select at least one market to view charts.")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        selected_symbol = c1.selectbox(
            "Instrument", options=symbol_options, key="p13_chart_symbol"
        )
        timeframe = c2.segmented_control(
            "Timeframe",
            options=["15m", "1h", "4h", "1d"],
            default="1h",
            key="p13_chart_tf",
        ) or "1h"
        lookback_days = c3.number_input(
            "Days",
            min_value=5,
            max_value=730,
            value=30 if timeframe in {"15m", "1h"} else 120,
            step=5,
            key="p13_chart_days",
        )

        overlays = st.pills(
            "Price overlays (Phase 3 IndicatorEngine)",
            options=list(SUPPORTED_OVERLAY_INDICATORS),
            default=["SMA 20", "EMA 21"],
            selection_mode="multi",
            key="p13_chart_overlays",
        ) or []
        oscillators = st.pills(
            "Oscillators",
            options=list(SUPPORTED_OSCILLATORS),
            default=[],
            selection_mode="multi",
            key="p13_chart_osc",
        ) or []

        raw_bars = api_get(
            f"/markets/{selected_symbol}/bars",
            timeframe=timeframe,
            days=int(lookback_days),
        )
        if _render_api_error(raw_bars, title="Historical bars unavailable"):
            return

        bars = parse_bars_to_ohlcv(raw_bars, symbol=selected_symbol, timeframe=timeframe)
        if not bars:
            st.info(
                f"No valid OHLCV candles returned for {selected_symbol} ({timeframe}).",
                title="No chart data",
            )
            return

        df_chart = compute_indicator_frame(bars, overlays=overlays, oscillators=oscillators)
        last_bar = bars[-1]
        prev_close = bars[-2].close if len(bars) >= 2 else None
        pct_change = (
            ((last_bar.close - prev_close) / prev_close) * 100.0
            if prev_close and prev_close > 0
            else None
        )
        age_sec = max(0.0, (datetime.now(UTC) - last_bar.timestamp).total_seconds())
        bar_status, _ = classify_quote_freshness(
            {"last": last_bar.close, "age_seconds": age_sec},
            live_max_seconds=900.0 if timeframe == "15m" else 3600.0,
            delayed_max_seconds=14_400.0,
            stale_max_seconds=172_800.0,
        )

        with st.container(horizontal=True):
            st.metric(
                f"{selected_symbol} last close",
                format_optional_metric(last_bar.close, decimals=4),
                delta=(f"{pct_change:+.2f}%" if pct_change is not None else None),
                border=True,
            )
            st.metric("Candles", f"{len(bars):,}", border=True)
            st.metric("Volume", format_optional_metric(last_bar.volume, kind="int"), border=True)
            st.metric("Data source", last_bar.source, border=True)

        st.markdown(
            f"Feed status: {_status_badge(bar_status)} · Latest candle: "
            f"`{last_bar.timestamp.isoformat()}`"
        )

        option = build_candlestick_option(
            df_chart,
            symbol=selected_symbol,
            timeframe=timeframe,
            overlays=overlays,
        )
        st.echarts_chart(
            option,
            height=460,
            alt=(
                f"Candlestick chart with volume and technical indicators for {selected_symbol} "
                f"{timeframe}"
            ),
        )

        if "RSI 14" in oscillators and "rsi_14" in df_chart.columns:
            st.caption("RSI (14)")
            rsi_df = df_chart[["timestamp", "rsi_14"]].dropna().copy()
            rsi_df["timestamp"] = pd.to_datetime(rsi_df["timestamp"], utc=True)
            if not rsi_df.empty:
                st.line_chart(
                    rsi_df,
                    x="timestamp",
                    y="rsi_14",
                    alt=f"RSI 14 indicator for {selected_symbol}",
                )
            else:
                st.info("Insufficient history to compute RSI 14.")

        if "MACD" in oscillators and "macd" in df_chart.columns:
            st.caption("MACD")
            macd_cols = [c for c in ("macd", "macd_signal", (
                "macd_histogram"
            )) if c in df_chart.columns]
            macd_df = df_chart[["timestamp", *macd_cols]].dropna(how="all", subset=macd_cols).copy()
            macd_df["timestamp"] = pd.to_datetime(macd_df["timestamp"], utc=True)
            if not macd_df.empty:
                st.line_chart(
                    macd_df,
                    x="timestamp",
                    y=macd_cols,
                    alt=f"MACD indicator for {selected_symbol}",
                )
            else:
                st.info("Insufficient history to compute MACD.")


# ---------------------------------------------------------------------------
# 2. Opportunity Scanner
# ---------------------------------------------------------------------------


def render_opportunity_scanner(api_get: ApiGet, api_post: ApiPost) -> None:
    """Phase 5 deterministic multi-instrument strategy scanner and inspector."""
    st.title(":material/radar: Opportunity scanner")
    st.caption(
        "Closed-candle strategy screening across configured markets. "
        "Opportunities are research candidates only and never auto-execute."
    )

    cfg = api_get("/config")
    watchlist = extract_configured_watchlist(cfg)
    symbol_opts = [item["symbol"] for item in watchlist]

    with st.form("p13_scanner_form", border=True):
        c1, c2 = st.columns(2)
        selected_syms = c1.multiselect(
            "Symbols (empty scans full configured watchlist)",
            options=symbol_opts,
            key="p13_scan_syms",
        )
        selected_tfs = c2.multiselect(
            "Timeframes",
            options=["15m", "1h", "4h", "1d"],
            default=["1h", "4h", "1d"],
            key="p13_scan_tfs",
        )
        c3, c4, c5 = st.columns(3)
        min_score = c3.slider("Minimum quality score", 0.0, 100.0, 40.0, 5.0)
        min_rr_raw = c4.number_input("Min R:R (0 = no filter)", min_value=0.0, value=0.0, step=0.25)
        max_cands = c5.number_input("Max candidates", min_value=1, max_value=100, value=20, step=1)
        run_scan = st.form_submit_button(":material/search: Run strategy scan", type="primary")

    if run_scan:
        if not selected_tfs:
            st.warning("Select at least one timeframe before scanning.")
        else:
            payload: dict[str, Any] = {
                "symbols": selected_syms,
                "timeframes": selected_tfs,
                "min_quality_score": float(min_score),
                "max_candidates": int(max_cands),
            }
            if min_rr_raw > 0:
                payload["min_reward_risk"] = float(min_rr_raw)
            with st.spinner("Scanning configured markets using closed candles…"):
                res = api_post("/opportunities/scan-strategies", payload)
            if not _render_api_error(res, title="Strategy scan failed"):
                st.session_state["p13_last_scan"] = res
                st.session_state["p13_last_scan_at"] = _now_utc_label()

    scan = st.session_state.get("p13_last_scan")
    if not isinstance(scan, dict):
        st.info(
            "Run a strategy scan to discover ranked candidates and view rejection reasons.",
            title="No scan results yet",
        )
        return

    st.caption(f"Last scan: {st.session_state.get('p13_last_scan_at', '—')}")
    candidates = scan.get("candidates") or []
    rejected = scan.get("rejected") or scan.get("rejected_candidates") or []

    with st.container(horizontal=True):
        st.metric("Qualified candidates", f"{len(candidates):,}", border=True)
        st.metric("Rejected setups", f"{len(rejected):,}", border=True)
        st.metric((
            "Symbols scanned"
        ), format_optional_metric(scan.get("symbols_scanned"), kind="int"), border=True)

    if candidates:
        rows = [
            {
                "Rank": i + 1,
                "Symbol": c.get("symbol"),
                "Market": c.get("market"),
                "Direction": str(c.get("direction") or "").upper(),
                "Strategy": c.get("strategy_name") or c.get("strategy"),
                "Timeframe": c.get("timeframe"),
                "Regime": c.get("regime") or c.get("market_trend") or "Unknown",
                "Score": format_optional_metric(c.get("score") or c.get("quality_score")),
                "Entry": format_optional_metric(c.get("entry_price"), decimals=4),
                "Stop": format_optional_metric(c.get("stop_loss"), decimals=4),
                "Status": c.get("status") or "qualified",
            }
            for i, c in enumerate(candidates)
        ]
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            alt="Ranked strategy scanner opportunities",
        )

        st.subheader("Inspect opportunity")
        labels = [
            f"#{i + 1} · {c.get('symbol')} {str(c.get('direction') or '').upper()} ({c.get(
                'strategy_name'
            ) or c.get('strategy')} · {c.get('timeframe')})"
            for i, c in enumerate(candidates)
        ]
        idx = st.selectbox(
            "Select candidate",
            options=list(range(len(candidates))),
            format_func=lambda i: labels[i],
            key="p13_inspect_cand_idx",
        )
        chosen = candidates[idx]
        with st.container(border=True):
            st.json(chosen)
            if st.button(
                ":material/fact_check: Stage for trade setup validation & AI review",
                key="p13_stage_opp",
            ):
                st.session_state["selected_opportunity"] = chosen
                st.success(
                    f"Staged {chosen.get('symbol')} ({chosen.get('timeframe')}). "
                    "Open Trade setup or AI committee to continue."
                )
    else:
        st.info("No opportunities met the configured quality filters.")

    if rejected:
        exp = st.expander(f"Rejected candidates ({len(rejected)})", on_change="rerun")
        if exp.open:
            rej_rows = [
                {
                    "Symbol": r.get("symbol"),
                    "Strategy": r.get("strategy_name") or r.get("strategy"),
                    "Timeframe": r.get("timeframe"),
                    "Reason": r.get("reason") or r.get("rejection_reason") or "Filtered",
                }
                for r in rejected
            ]
            st.dataframe(
                pd.DataFrame(rej_rows),
                width="stretch",
                hide_index=True,
                alt="Rejected scanner candidates with reasons",
            )


# ---------------------------------------------------------------------------
# 3. AI Committee
# ---------------------------------------------------------------------------


def render_ai_committee(api_get: ApiGet, api_post: ApiPost) -> None:
    """Four-agent AI committee opinions, disagreements, provider errors, and fallbacks."""
    st.title(":material/groups: AI committee")
    st.caption(
        "Advisory-only four-agent evaluation. Model-reported confidence is self-assessed, "
        "not calibrated. Deterministic risk controls retain final veto."
    )

    staged = st.session_state.get("selected_opportunity")
    if isinstance(staged, dict):
        with st.container(border=True):
            st.markdown(
                f"**Staged opportunity:** `{staged.get('symbol')}` · "
                f"`{str(staged.get('direction') or '').upper()}` · `{staged.get('timeframe')}`"
            )
            if st.button(
                ":material/psychology: Run advisory 4-agent review on staged opportunity",
                type="primary",
                key="p13_run_comm_staged",
            ):
                with st.spinner("Running validated trade setup with advisory AI committee…"):
                    plan = api_post(
                        "/trade-plans/validate",
                        {
                            "symbol": staged.get("symbol"),
                            "market": staged.get("market") or "us_equity",
                            "direction": str(staged.get("direction") or "LONG").upper(),
                            "timeframe": staged.get("timeframe") or "1h",
                            "strategy_name": staged.get("strategy_name") or staged.get("strategy"),
                            "entry_price": safe_float(staged.get("entry_price")),
                            "stop_loss_price": safe_float(staged.get("stop_loss")),
                            "run_committee": True,
                        },
                    )
                if not _render_api_error(plan, title="Committee review failed"):
                    st.session_state["p13_latest_validated_plan"] = plan
                    st.success("Advisory review completed and saved to trade setup history.")

    latest_plan = st.session_state.get("p13_latest_validated_plan")
    if isinstance(latest_plan, dict) and isinstance(latest_plan.get("committee"), dict):
        comm = latest_plan["committee"]
        st.subheader(f"Latest committee decision · {latest_plan.get('symbol', '—')}")
        with st.container(horizontal=True):
            st.metric("Combined verdict", str(comm.get("verdict") or "Unavailable"), border=True)
            st.metric(
                "Self-assessed confidence",
                format_optional_metric(comm.get("confidence"), decimals=2),
                border=True,
            )
            st.metric(
                "Valid agents",
                format_optional_metric(comm.get("valid_agent_count"), kind="int"),
                border=True,
            )
            st.metric("Failed agents", format_optional_metric(comm.get(
                "failed_agent_count"
            ), kind="int"), border=True)

        if comm.get("disagreement_detected"):
            st.warning(
                str(comm.get("disagreement_summary") or "Agents disagree on direction."),
                title="Disagreement detected",
            )
        if comm.get("failed_agents"):
            st.error(
                f"Unavailable / failed agents: {', '.join(str(a) for a in comm['failed_agents'])}",
                title="Provider errors",
            )

        opinions = comm.get("opinions") or []
        if opinions:
            cols = st.columns(min(4, len(opinions)))
            for idx, op in enumerate(opinions):
                with cols[idx % len(cols)]:
                    with st.container(border=True):
                        st.markdown(f"**{op.get(
                            'agent_name'
                        ) or op.get('role') or f'Agent {idx + 1}'}**")
                        verdict = str(op.get("verdict") or "INSUFFICIENT_DATA")
                        st.markdown(f"Verdict: `{verdict}`")
                        st.caption(
                            f"Confidence (self-assessed): {format_optional_metric(op.get(
                                'confidence'
                            ), decimals=2)}"
                        )
                        provider = op.get("provider_used") or op.get("provider") or "unavailable"
                        model = op.get("model_used") or op.get("model") or "unavailable"
                        st.caption(f"Model: `{provider}` / `{model}`")
                        if op.get("used_fallback") or op.get("fallback_used"):
                            st.warning("Fallback model used")
                        if op.get("error"):
                            st.error(str(op["error"]))
                        else:
                            st.write(str(op.get("reasoning") or "No reasoning provided."))

    st.divider()
    st.subheader("Persisted committee evaluations")
    evals = api_get("/agents/committee/evaluations", limit=15)
    if not _render_api_error(evals, title="Committee evaluations unavailable"):
        if isinstance(evals, list) and evals:
            eval_rows = [
                {
                    "Profile": e.get("profile_name"),
                    "Origin": e.get("data_origin"),
                    "Cases": e.get("cases_evaluated") or len(e.get("case_results") or []),
                    "Agreement": format_optional_metric(e.get("agreement_rate"), kind="percent"),
                    "Failures": format_optional_metric(e.get("total_errors"), kind="int"),
                    "Created": e.get("created_at") or e.get("evaluated_at") or "—",
                }
                for e in evals
            ]
            st.dataframe(
                pd.DataFrame(eval_rows),
                width="stretch",
                hide_index=True,
                alt="Persisted four-agent committee benchmark reports",
            )
        else:
            st.info("No persisted committee benchmark evaluations yet.")

    st.subheader("Recent live agent reasoning traces")
    traces = api_get("/agents/reasoning", limit=20)
    if not _render_api_error(traces, title="Agent reasoning unavailable"):
        if isinstance(traces, list) and traces:
            trace_rows = [
                {
                    "Symbol": t.get("symbol"),
                    "Agent": t.get("agent_name"),
                    "Direction": t.get("direction"),
                    "Confidence": format_optional_metric(t.get("confidence"), decimals=2),
                    "Reasoning": str(t.get("reasoning") or "")[:140],
                    "Timestamp": t.get("timestamp") or "—",
                }
                for t in traces
            ]
            st.dataframe(
                pd.DataFrame(trace_rows),
                width="stretch",
                hide_index=True,
                alt="Recent agent reasoning traces",
            )
        else:
            st.info("No live agent reasoning traces recorded yet.")


# ---------------------------------------------------------------------------
# 4. Trade Setup
# ---------------------------------------------------------------------------


def render_trade_setup(api_get: ApiGet, api_post: ApiPost) -> None:
    """Phase 8 validated trade setup plans and Phase 9 deterministic risk preview."""
    st.title(":material/fact_check: Trade setup")
    st.caption(
        "Validated entry, structural stop-loss, targets, costs, invalidation conditions, "
        "and Phase 9 risk preview. Unvalidated setups are never presented as approved trades."
    )

    staged = st.session_state.get("selected_opportunity") or {}
    with st.form("p13_validate_plan_form", border=True):
        st.markdown("**Validate a trade setup**")
        c1, c2, c3, c4 = st.columns(4)
        sym = c1.text_input("Symbol", value=str(staged.get("symbol") or "AAPL"))
        market = c2.selectbox(
            "Market",
            options=[
                "us_equity",
                "india_equity",
                "india_fno",
                "forex",
                "precious_metals",
                "crypto",
            ],
            index=0,
        )
        direction = c3.segmented_control(
            "Direction",
            options=["LONG", "SHORT"],
            default="SHORT" if str(staged.get("direction") or "").upper() == "SHORT" else "LONG",
        ) or "LONG"
        timeframe = c4.selectbox(
            "Timeframe",
            options=["15m", "1h", "4h", "1d"],
            index=3,
        )
        c5, c6, c7 = st.columns(3)
        entry_px = c5.number_input(
            "Entry price (0 = use latest close)", min_value=0.0, value=0.0, step=0.5
        )
        stop_px = c6.number_input(
            "Stop-loss price (0 = derive from structure)", min_value=0.0, value=0.0, step=0.5
        )
        port_val = c7.number_input((
            "Portfolio equity for sizing (0 = omit)"
        ), min_value=0.0, value=0.0, step=1000.0)
        run_comm = st.checkbox("Include advisory 4-agent AI committee review", value=False)
        submit_val = st.form_submit_button(":material/verified: Validate setup", type="primary")

    if submit_val:
        payload: dict[str, Any] = {
            "symbol": sym.strip().upper(),
            "market": market,
            "direction": direction,
            "timeframe": timeframe,
            "run_committee": run_comm,
        }
        if entry_px > 0:
            payload["entry_price"] = float(entry_px)
        if stop_px > 0:
            payload["stop_loss_price"] = float(stop_px)
        if port_val > 0:
            payload["portfolio_value"] = float(port_val)
        with st.spinner("Validating setup against closed candles and market structure…"):
            res = api_post("/trade-plans/validate", payload)
        if not _render_api_error(res, title="Setup validation failed"):
            st.session_state["p13_latest_validated_plan"] = res

    st.divider()
    plans = api_get("/trade-plans/validations", limit=30)
    if _render_api_error(plans, title="Validated trade plans unavailable"):
        return

    if not isinstance(plans, list) or not plans:
        st.info("No validated trade plans stored yet.")
        return

    plan_labels = [
        f"{p.get('plan_id')} · {p.get('status')} · {p.get(
            'direction'
        )} {p.get('symbol')} ({p.get('timeframe')})"
        for p in plans
    ]
    selected_idx = st.selectbox(
        "Inspect validated setup",
        options=list(range(len(plans))),
        format_func=lambda i: plan_labels[i],
        key="p13_select_plan_idx",
    )
    plan = plans[selected_idx]
    status = str(plan.get("status") or "INVALID")
    if status == "VALID":
        st.success(f"Validation status: {status}", title="Deterministic validation passed")
    elif status == "NEEDS_REVIEW":
        st.warning(f"Validation status: {status}", title="Manual review required")
    else:
        st.error(f"Validation status: {status}", title="Setup rejected — do not trade")

    stop_info = plan.get("stop_loss") or {}
    cost_info = plan.get("cost_estimate") or {}
    sizing = plan.get("position_sizing") or {}

    with st.container(horizontal=True):
        st.metric("Entry", format_optional_metric(plan.get("entry_price"), decimals=4), border=True)
        st.metric(
            "Stop-loss",
            format_optional_metric(stop_info.get("stop_loss_price"), decimals=4),
            border=True,
        )
        st.metric(
            "Quantity",
            format_optional_metric(sizing.get("estimated_quantity"), decimals=4),
            border=True,
        )
        st.metric(
            "Capital required",
            format_optional_metric(sizing.get("estimated_notional"), kind="money"),
            border=True,
        )
        st.metric("Est. costs", format_optional_metric(cost_info.get(
            "estimated_total_cost"
        ), kind="money"), border=True)

    targets = plan.get("targets") or []
    if targets:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Target": t.get("label"),
                        "Price": format_optional_metric(t.get("price"), decimals=4),
                        "Exit %": format_optional_metric(
                            exit_pct * 100.0
                            if (exit_pct := safe_float(t.get("partial_exit_pct"))) is not None
                            else None,
                            kind="percent",
                        ),
                        "Gross R:R": format_optional_metric(t.get("gross_rr"), decimals=2),
                        "Net R:R": format_optional_metric(t.get("net_rr"), decimals=2),
                        "Source": t.get("source") or "—",
                    }
                    for t in targets
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Validated trade setup profit targets and reward-to-risk ratios",
        )
    else:
        st.info("Target evidence unavailable — no targets fabricated.")

    with st.container(border=True):
        st.markdown(f"**Stop-loss basis:** {stop_info.get('explanation') or 'Unavailable'}")
        inval = plan.get("invalidation_conditions") or []
        if inval:
            st.markdown("**Invalidation conditions:** " + "; ".join(str(x) for x in inval))
        warns = plan.get("warnings") or []
        if warns:
            st.warning("; ".join(str(w) for w in warns), title="Warnings")
        if not cost_info.get("cost_data_available"):
            st.caption(
                "Cost data unavailable — costs are explicitly left unestimated rather than assumed "
                "zero."
            )

    if st.button(
        ":material/shield: Evaluate Phase 9 portfolio risk",
        key=f"p13_eval_risk_{plan.get('plan_id')}",
    ):
        r_dec = api_post("/risk/evaluate-plan", {"plan_id": plan.get("plan_id")})
        if not _render_api_error(r_dec, title="Phase 9 risk evaluation failed"):
            st.session_state["p13_last_risk_decision"] = r_dec

    last_dec = st.session_state.get("p13_last_risk_decision")
    if isinstance(last_dec, dict) and last_dec.get("plan_id") == plan.get("plan_id"):
        st.info(
            f"Verdict: **{str(last_dec.get('verdict')).upper()}** · "
            f"Approved qty: `{last_dec.get('approved_quantity')}` · "
            f"{last_dec.get('summary') or ''}",
            title="Phase 9 deterministic risk decision",
        )

    # Task 5: Direct Trade Setup -> Pending Paper Order handoff (NEVER approves or executes!)
    if status == "VALID":
        if st.button(
            ":material/playlist_add_check: Stage pending paper order (requires manual approval)",
            type="primary",
            key=f"p13_stage_plan_{plan.get('plan_id')}",
        ):
            side = "buy" if str(plan.get("direction") or "LONG").upper() == "LONG" else "sell"
            stage_payload: dict[str, Any] = {
                "symbol": str(plan.get("symbol") or "").strip().upper(),
                "side": side,
                "order_type": "market",
                "market": str(plan.get("market") or "us_equity"),
                "timeframe": str(plan.get("timeframe") or "1d"),
                "plan_id": str(plan.get("plan_id")),
                "client_order_id": f"plan:{plan.get('plan_id')}",
            }
            if safe_float(plan.get("entry_price")) is not None:
                stage_payload["reference_price"] = float(plan["entry_price"])
            if safe_float(stop_info.get("stop_loss_price")) is not None:
                stage_payload["stop_loss"] = float(stop_info["stop_loss_price"])
            staged_order = api_post("/paper-trading/orders", stage_payload)
            if not _render_api_error(staged_order, title="Could not stage pending paper order"):
                o_status = str(staged_order.get("status") or "unknown")
                o_id = staged_order.get("order_id")
                if o_status == "pending_approval":
                    st.success(
                        f"Staged order `{o_id}` with status **{o_status}**. "
                        "Open **Paper Trading** to explicitly review and approve.",
                        title="Pending manual approval created",
                    )
                else:
                    st.warning(
                        f"Order `{o_id}` status: **{o_status}** — "
                        f"{staged_order.get('rejection_reason') or 'Blocked by risk controls.'}",
                        title="Order not queued for approval",
                    )
    else:
        st.caption(
            "Only setups with status VALID can be staged as pending paper orders."
        )


# ---------------------------------------------------------------------------
# 5. Paper Trading (Phase 12)
# ---------------------------------------------------------------------------


def render_paper_trading(api_get: ApiGet, api_post: ApiPost) -> None:
    """Realistic paper trading workstation: approvals, orders, fills, positions, and ledger."""
    st.title(":material/receipt_long: Paper trading")
    st.warning(
        "Simulated paper trading only. Every new order requires explicit manual approval "
        "and fresh Phase 9 deterministic risk revalidation using trusted provider quotes.",
        title="Paper-only safeguard active",
    )

    port = api_get("/paper-trading/portfolio")
    perf = api_get("/paper-trading/performance")
    if _render_api_error(port, title="Paper portfolio unavailable"):
        return

    exposure = sum(
        abs((safe_float(p.get("quantity")) or 0.0) * (safe_float(p.get("current_price")) or 0.0))
        for p in (port.get("positions") or [])
    )
    with st.container(horizontal=True):
        st.metric("Cash", format_optional_metric(port.get("cash"), kind="money"), border=True)
        st.metric(
            "Total equity",
            format_optional_metric(port.get("total_value"), kind="money"),
            border=True,
        )
        st.metric("Gross exposure", format_optional_metric(exposure, kind="money"), border=True)
        st.metric(
            "Daily P&L", format_optional_metric(port.get("daily_pnl"), kind="money"), border=True
        )
        st.metric(
            "Realized P&L",
            format_optional_metric(
                perf.get("realized_pnl") if not _is_error(perf) else None, kind="money"
            ),
            border=True,
        )
        st.metric(
            "Unrealized P&L",
            format_optional_metric(
                perf.get("unrealized_pnl") if not _is_error(perf) else None, kind="money"
            ),
            border=True,
        )

    if port.get("circuit_breaker_active"):
        st.error((
            "Circuit breaker is ACTIVE — new entry orders will be blocked."
        ), title="Circuit breaker")

    # Quick operational actions (trusted provider ONLY — zero caller-supplied prices)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        proc_sym = st.text_input((
            "Process trusted quote for symbol"
        ), value="AAPL", key="p13_proc_sym")
        if st.button(":material/sync: Process trusted quote", key="p13_proc_btn"):
            res = api_post("/paper-trading/process-quote", {"symbol": proc_sym.strip().upper()})
            if not _render_api_error(res, title="Quote processing failed"):
                st.success(
                    f"Processed {res.get('symbol')} from {res.get('source')} · "
                    f"{len(res.get('executions') or [])} execution(s)."
                )
        if st.button(":material/balance: Reconcile ledger", key="p13_recon_btn"):
            rec = api_post("/paper-trading/reconcile")
            if not _render_api_error(rec, title="Reconciliation failed"):
                if rec.get("reconciled"):
                    st.success(
                        f"Ledger reconciled · Discrepancy: {rec.get('equity_discrepancy')}",
                        title="Reconciled",
                    )
                else:
                    st.error(
                        f"Discrepancy: {rec.get('equity_discrepancy')} · Mismatches: {rec.get(
                            'order_fill_mismatches'
                        )}",
                        title="Reconciliation mismatch",
                    )

    # Pending manual approvals
    pending = api_get("/paper-trading/orders", status="pending_approval")
    st.subheader("Pending manual approvals")
    if not _render_api_error(pending, title="Pending orders unavailable"):
        if isinstance(pending, list) and pending:
            for order in pending:
                oid = str(order.get("order_id"))
                with st.container(border=True):
                    c1, c2, c3 = st.columns([4, 1, 1])
                    reapp = " · RE-APPROVAL REQUIRED" if order.get("reapproval_required") else ""
                    c1.markdown(
                        f"**{str(order.get('side')).upper()} {order.get(
                            'remaining_qty'
                        )} {order.get('symbol')}** "
                        f"(`{order.get('order_type')}` · SL: `{order.get('stop_loss')}`){reapp}"
                    )
                    c1.caption(
                        f"Order `{oid}` · Plan: `{order.get('plan_id') or 'direct'}` · "
                        f"Risk decision: `{order.get('risk_decision_id') or '—'}`"
                    )
                    if c2.button(
                        ":material/check_circle: Approve", key=f"p13_apr_{oid}", type="primary"
                    ):
                        res = api_post(f"/paper-trading/orders/{oid}/approve", {})
                        if not _render_api_error(res, title="Approval blocked"):
                            st.success(
                                f"Approved {oid} · status: {res.get('order', {}).get('status')}"
                            )
                    if c3.button(":material/cancel: Cancel", key=f"p13_can_{oid}"):
                        res = api_post(f"/paper-trading/orders/{oid}/cancel", {"reason": (
                            "Cancelled from dashboard"
                        )})
                        if not _render_api_error(res, title="Cancel failed"):
                            st.info(f"Cancelled {oid}.")
        else:
            st.info("No pending manual approvals.")

    # Submit new paper order (always enters pending_approval)
    with st.expander("Submit paper order for manual approval", expanded=False):
        with st.form("p13_submit_paper_form"):
            c1, c2, c3, c4 = st.columns(4)
            s_sym = c1.text_input("Symbol", value="AAPL", key="p13_ord_sym")
            s_side = (
                c2.segmented_control(
                    "Side", options=["buy", "sell"], default="buy", key="p13_ord_side"
                )
                or "buy"
            )
            s_type = c3.selectbox(
                "Order type", ["market", "limit", "stop", "stop_limit"], key="p13_ord_type"
            )
            s_mkt = c4.selectbox(
                "Market",
                ["us_equity", "india_equity", "india_fno", "forex", "precious_metals", "crypto"],
                key="p13_ord_mkt",
            )
            c5, c6, c7, c8 = st.columns(4)
            s_qty = c5.number_input("Quantity (0 = risk-sized)", min_value=0.0, value=0.0, step=1.0)
            s_ref = c6.number_input((
                "Reference price (0 = omit)"
            ), min_value=0.0, value=0.0, step=0.5)
            s_lim = c7.number_input("Limit price (0 = omit)", min_value=0.0, value=0.0, step=0.5)
            s_stp = c8.number_input("Stop trigger (0 = omit)", min_value=0.0, value=0.0, step=0.5)
            c9, c10, c11 = st.columns(3)
            s_sl = c9.number_input("Protective stop-loss", min_value=0.0, value=0.0, step=0.5)
            s_tp = c10.number_input("Take-profit (optional)", min_value=0.0, value=0.0, step=0.5)
            s_plan = c11.text_input("Validated plan ID (optional)", value="")
            submitted = st.form_submit_button((
                ":material/send: Submit for manual approval"
            ), type="primary")
        if submitted:
            payload, err = build_paper_order_payload(
                symbol=s_sym,
                side=s_side,
                order_type=s_type,
                market=s_mkt,
                quantity=s_qty if s_qty > 0 else None,
                reference_price=s_ref if s_ref > 0 else None,
                limit_price=s_lim if s_lim > 0 else None,
                stop_price=s_stp if s_stp > 0 else None,
                stop_loss=s_sl if s_sl > 0 else None,
                take_profit=s_tp if s_tp > 0 else None,
                plan_id=s_plan or None,
            )
            if err:
                st.error(err, title="Invalid order input")
            else:
                res = api_post("/paper-trading/orders", payload)
                if not _render_api_error(res, title="Order submission failed"):
                    st.info(
                        f"Order `{res.get('order_id')}` status: **{res.get('status')}**"
                        + (
                            f" — {res.get('rejection_reason')}"
                            if res.get("rejection_reason")
                            else ""
                        )
                    )

    section = st.segmented_control(
        "Paper trading ledger",
        options=["Orders", "Positions", "Executions", "Closed trades"],
        default="Orders",
        key="p13_pt_tab",
    ) or "Orders"

    if section == "Orders":
        orders = api_get("/paper-trading/orders", limit=200)
        if not _render_api_error(orders) and isinstance(orders, list) and orders:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Order ID": o.get("order_id"),
                            "Symbol": o.get("symbol"),
                            "Side": o.get("side"),
                            "Type": o.get("order_type"),
                            "Status": o.get("status"),
                            "Requested": o.get("requested_qty"),
                            "Filled": o.get("filled_qty"),
                            "Remaining": o.get("remaining_qty"),
                            "Avg fill": format_optional_metric(o.get("avg_fill_price"), decimals=4),
                            "Fees": format_optional_metric(o.get("total_fees"), kind="money"),
                            "Slippage": format_optional_metric(
                                o.get("total_slippage"), kind="money"
                            ),
                            "Spread": format_optional_metric(
                                o.get("total_spread_cost"), kind="money"
                            ),
                            "Reason": o.get("rejection_reason") or o.get("cancel_reason") or "—",
                        }
                        for o in orders
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Paper trading orders and rejection explanations",
            )
        elif isinstance(orders, list):
            st.info("No paper orders recorded yet.")
    elif section == "Positions":
        positions = api_get("/paper-trading/positions", include_closed=False)
        if not _render_api_error(positions) and isinstance(positions, list) and positions:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Symbol": p.get("symbol"),
                            "Side": p.get("side"),
                            "Qty": p.get("quantity"),
                            "Avg entry": format_optional_metric(
                                p.get("avg_entry_price"), decimals=4
                            ),
                            "Current": format_optional_metric(p.get("current_price"), decimals=4),
                            "Unrealized P&L": format_optional_metric(
                                p.get("unrealized_pnl"), kind="money"
                            ),
                            "Realized P&L": format_optional_metric(
                                p.get("realized_pnl"), kind="money"
                            ),
                            "Costs": format_optional_metric(
                                p.get("accumulated_costs"), kind="money"
                            ),
                            "Stop": format_optional_metric(p.get("stop_loss"), decimals=4),
                            "Target": format_optional_metric(p.get("take_profit"), decimals=4),
                            "Source": p.get("provider_source") or "—",
                        }
                        for p in positions
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Open paper positions",
            )
        elif isinstance(positions, list):
            st.info("No open paper positions.")
    elif section == "Executions":
        execs = api_get("/paper-trading/executions", limit=200)
        if not _render_api_error(execs) and isinstance(execs, list) and execs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Exec ID": e.get("execution_id"),
                            "Order": e.get("order_id"),
                            "Symbol": e.get("symbol"),
                            "Side": e.get("side"),
                            "Qty": e.get("filled_qty"),
                            "Fill price": format_optional_metric(e.get("fill_price"), decimals=4),
                            "Ref price": format_optional_metric(
                                e.get("reference_price"), decimals=4
                            ),
                            "Spread": format_optional_metric(e.get("spread_cost"), kind="money"),
                            "Slippage": format_optional_metric(
                                e.get("slippage_cost"), kind="money"
                            ),
                            "Brokerage": format_optional_metric(
                                e.get("brokerage_fee"), kind="money"
                            ),
                            "Exchange": format_optional_metric(e.get("exchange_fee"), kind="money"),
                            "Tax": format_optional_metric(e.get("tax_fee"), kind="money"),
                            "Latency (ms)": e.get("latency_ms"),
                            "Source": e.get("provider_source") or "—",
                            "Quote time": e.get("quote_timestamp") or "—",
                        }
                        for e in execs
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Simulated paper execution history with costs and provenance",
            )
        elif isinstance(execs, list):
            st.info("No paper executions recorded yet.")
    else:
        trades = api_get("/paper-trading/trades", limit=200)
        if not _render_api_error(trades) and isinstance(trades, list) and trades:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Trade ID": t.get("trade_id"),
                            "Symbol": t.get("symbol"),
                            "Side": t.get("side"),
                            "Qty": t.get("quantity"),
                            "Entry": format_optional_metric(t.get("entry_price"), decimals=4),
                            "Exit": format_optional_metric(t.get("exit_price"), decimals=4),
                            "Gross P&L": format_optional_metric(t.get("gross_pnl"), kind="money"),
                            "Costs": format_optional_metric(t.get("total_costs"), kind="money"),
                            "Net P&L": format_optional_metric(t.get("net_pnl"), kind="money"),
                            "Exit reason": t.get("exit_reason") or "—",
                            "Closed": t.get("closed_at") or "—",
                        }
                        for t in trades
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Closed paper trade history",
            )
        elif isinstance(trades, list):
            st.info("No closed paper trades yet.")


# ---------------------------------------------------------------------------
# 6. Performance & Risk
# ---------------------------------------------------------------------------


def render_performance_and_risk(api_get: ApiGet, api_post: ApiPost) -> None:
    """Equity curve, drawdown, paper performance metrics, risk limits, and circuit breaker."""
    st.title(":material/analytics: Performance & risk")
    st.caption(
        "Undefined metrics are displayed explicitly as 'Unavailable' rather than misleading zeroes."
    )

    perf = api_get("/paper-trading/performance")
    risk = api_get("/risk")
    if not _render_api_error(perf, title="Performance summary unavailable"):
        with st.container(horizontal=True):
            st.metric(
                "Total return",
                format_optional_metric(perf.get("total_return_pct"), kind="percent"),
                border=True,
            )
            st.metric(
                "Win rate",
                format_optional_metric(perf.get("win_rate_pct"), kind="percent"),
                border=True,
            )
            st.metric(
                "Profit factor",
                format_optional_metric(perf.get("profit_factor"), decimals=2),
                border=True,
            )
            st.metric(
                "Expectancy / trade",
                format_optional_metric(perf.get("expectancy_per_trade"), kind="money"),
                border=True,
            )
            st.metric(
                "Total costs",
                format_optional_metric(perf.get("total_costs_paid"), kind="money"),
                border=True,
            )
            st.metric((
                "Closed trades"
            ), format_optional_metric(perf.get("closed_trades"), kind="int"), border=True)

        with st.container(horizontal=True):
            st.metric(
                "Avg win", format_optional_metric(perf.get("avg_win"), kind="money"), border=True
            )
            st.metric(
                "Avg loss", format_optional_metric(perf.get("avg_loss"), kind="money"), border=True
            )
            st.metric(
                "Brokerage",
                format_optional_metric(perf.get("total_brokerage_fees"), kind="money"),
                border=True,
            )
            st.metric(
                "Slippage",
                format_optional_metric(perf.get("total_slippage_cost"), kind="money"),
                border=True,
            )
            st.metric(
                "Spread",
                format_optional_metric(perf.get("total_spread_cost"), kind="money"),
                border=True,
            )
            st.metric("Provider errors", format_optional_metric(perf.get(
                "provider_failures_count"
            ), kind="int"), border=True)

    st.subheader("Equity curve & drawdown")
    equity_pts = api_get("/audit/equity", limit=2000)
    if _is_error(equity_pts) or not equity_pts:
        equity_pts = api_get("/portfolio/equity", limit=2000)
    df_eq = compute_equity_and_drawdown(equity_pts)
    if not df_eq.empty:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.caption("Equity curve")
                st.line_chart(df_eq, x="timestamp", y="equity", alt="Portfolio equity curve")
        with c2:
            with st.container(border=True):
                st.caption("Drawdown (%)")
                st.area_chart(df_eq, x="timestamp", y="drawdown_pct", alt=(
                    "Portfolio drawdown percentage"
                ))
    else:
        st.info("No historical equity snapshots recorded yet.")

    st.divider()
    st.subheader("Risk status & circuit breaker")
    if not _render_api_error(risk, title="Risk status unavailable"):
        cb_active = bool(risk.get("circuit_breaker_engaged") or risk.get("kill_switch_engaged"))
        if cb_active:
            st.error("Risk circuit breaker / kill switch is ACTIVE.", title="Trading halted")
        else:
            st.success("Risk engine operational and monitoring all entry fills.", title="Normal")

        c1, c2 = st.columns(2)
        if c1.button(":material/block: Engage kill switch", type="primary", key="p13_kill_on"):
            r = api_post("/runtime/kill-switch", {"reason": "Engaged from Phase 13 dashboard"})
            if not _render_api_error(r):
                st.warning("Kill switch engaged.")
        if c2.button(":material/lock_open: Release kill switch", key="p13_kill_off"):
            r = api_post("/runtime/kill-switch/release")
            if not _render_api_error(r):
                st.success("Kill switch released.")

        with st.container(border=True):
            st.json(risk)

    decisions = api_get("/risk/decisions", limit=50)
    if not _render_api_error(decisions) and isinstance(decisions, list) and decisions:
        st.subheader("Recent Phase 9 risk decisions")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Decision ID": d.get("decision_id"),
                        "Symbol": d.get("symbol"),
                        "Direction": d.get("direction"),
                        "Verdict": d.get("verdict"),
                        "Approved qty": d.get("approved_quantity"),
                        "Est. risk %": format_optional_metric(
                            (safe_float(d.get("estimated_risk_pct")) or 0) * 100.0
                            if safe_float(d.get("estimated_risk_pct")) is not None
                            else None,
                            kind="percent",
                        ),
                        "Portfolio risk %": format_optional_metric(
                            (safe_float(d.get("projected_portfolio_risk_pct")) or 0) * 100.0
                            if safe_float(d.get("projected_portfolio_risk_pct")) is not None
                            else None,
                            kind="percent",
                        ),
                        "Summary": d.get("summary") or "—",
                        "Decided": d.get("decided_at") or "—",
                    }
                    for d in decisions
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Recent Phase 9 deterministic risk decisions",
        )


# ---------------------------------------------------------------------------
# 7. Audit & System Status
# ---------------------------------------------------------------------------


def render_audit_and_status(api_get: ApiGet, api_post: ApiPost) -> None:
    """Searchable audit history and live provider/LLM/Redis/runtime health."""
    st.title(":material/health_and_safety: Audit & system status")
    st.caption(f"Snapshot checked at: {_now_utc_label()}")

    health = api_get("/health")
    prov_health = api_get("/health/providers")
    broker_health = api_get("/health/brokers")
    llm_health = api_get("/health/llm")
    readiness = api_get("/runtime/readiness")

    with st.container(horizontal=True):
        st.metric("API health", str(health.get("status") if not _is_error(health) else (
            "unreachable"
        )), border=True)
        services = health.get("services") if isinstance(health, dict) else {}
        redis_status = (
            str((services or {}).get("redis", "unavailable"))
            if not _is_error(health)
            else "unavailable"
        )
        st.metric(
            "Redis",
            redis_status,
            border=True,
            help=(
                "Optional in single-process mode when REDIS_URL is unset "
                "(neutral 'disabled' status)."
            ),
        )
        st.metric("LLM", str(llm_health.get("llm") if not _is_error(llm_health) else (
            "unavailable"
        )), border=True)
        st.metric(
            "Data providers",
            str(prov_health.get("status") if not _is_error(prov_health) else "unavailable"),
            border=True,
        )

    if isinstance(llm_health, dict) and llm_health.get("error"):
        st.warning(str(llm_health["error"]), title="LLM health notice")

    if (
        not _is_error(prov_health)
        and isinstance(prov_health.get("providers"), dict)
        and prov_health["providers"]
    ):
        st.subheader("Market-data provider health")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Provider": name,
                        "Status": details.get("status", "unknown"),
                        "Feed": details.get("feed") or "—",
                        "Entitled": (
                            "yes"
                            if details.get("feed_entitled") is True
                            else ("no" if details.get("feed_entitled") is False else "—")
                        ),
                        "Failures": details.get(
                            "consecutive_failures", details.get("failures", "—")
                        ),
                        "Cooldown until": details.get("cooldown_until") or "—",
                        "Last error": details.get("last_error") or "—",
                    }
                    for name, details in prov_health["providers"].items()
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Registered market-data provider health status",
        )

    if (
        not _is_error(broker_health)
        and isinstance(broker_health.get("brokers"), dict)
        and broker_health["brokers"]
    ):
        st.subheader("Broker & paper-account status")
        st.caption(
            f"Authoritative internal ledger: {broker_health.get('authoritative_ledger', (
                'realistic_paper_engine'
            ))} "
            "(paper-only, manual approval mandatory)"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Broker": name,
                        "Mode": "paper_only" if details.get("paper", True) else "blocked",
                        "Authoritative": "yes"
                        if details.get("authoritative")
                        else "external_adapter",
                        "Configured": "yes" if details.get("configured", True) else "no",
                        "Endpoint": details.get("endpoint") or "internal_sqlite",
                        "Last error": details.get("last_error") or "—",
                    }
                    for name, details in broker_health["brokers"].items()
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Configured broker and paper account status",
        )

    if not _is_error(readiness):
        exp_r = st.expander("Runtime readiness details", on_change="rerun")
        if exp_r.open:
            st.json(readiness)

    st.divider()
    st.subheader("Searchable order, risk & system audit log")
    combined: list[dict[str, Any]] = []

    pt_audit = api_get("/paper-trading/audit", limit=200)
    if isinstance(pt_audit, list):
        for ev in pt_audit:
            combined.append(
                {
                    "timestamp": ev.get("timestamp"),
                    "source": "paper_trading",
                    "level": ev.get("level", "info"),
                    "event_type": ev.get("event_type"),
                    "symbol": ev.get("symbol"),
                    "order_id": ev.get("order_id"),
                    "detail": ev.get("detail"),
                }
            )

    sys_audit = api_get("/audit/log", limit=200)
    if isinstance(sys_audit, list):
        for ev in sys_audit:
            combined.append(
                {
                    "timestamp": ev.get("timestamp"),
                    "source": "runtime",
                    "level": ev.get("level", "info"),
                    "event_type": ev.get("category"),
                    "symbol": (ev.get("metadata") or {}).get("symbol")
                    if isinstance(ev.get("metadata"), dict)
                    else None,
                    "order_id": (ev.get("metadata") or {}).get("order_id")
                    if isinstance(ev.get("metadata"), dict)
                    else None,
                    "detail": ev.get("message") or ev.get("detail"),
                }
            )

    risk_decs = api_get("/risk/decisions", limit=100)
    if isinstance(risk_decs, list):
        for d in risk_decs:
            combined.append(
                {
                    "timestamp": d.get("decided_at"),
                    "source": "risk_engine",
                    "level": "warn" if d.get("verdict") in ("rejected", "needs_review") else "info",
                    "event_type": f"risk_{d.get('verdict')}",
                    "symbol": d.get("symbol"),
                    "order_id": d.get("plan_id"),
                    "detail": d.get("summary"),
                }
            )

    c1, c2, c3 = st.columns([3, 1, 1])
    search_q = c1.text_input("Search symbol, event, order ID, or message", key="p13_audit_q")
    lvl_filter = c2.selectbox("Level", ["all", "info", "warn", "error"], key="p13_audit_lvl")
    src_filter = c3.selectbox("Source", ["all", (
        "paper_trading"
    ), "risk_engine", "runtime"], key="p13_audit_src")

    filtered = filter_audit_records(combined, query=search_q, level=lvl_filter, source=src_filter)
    filtered.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)
    if filtered:
        st.dataframe(
            pd.DataFrame(filtered),
            width="stretch",
            hide_index=True,
            alt="Combined searchable audit log across paper trading, risk engine, and runtime",
        )
    else:
        st.info("No audit entries match the current filters.")


# ---------------------------------------------------------------------------
# 8. Strategy Lab (Task 4)
# ---------------------------------------------------------------------------


def render_strategy_lab(
    api_get: ApiGet,
    api_post: ApiPost,
    api_delete: Callable[..., Any] | None = None,
) -> None:
    """Browse, configure, validate, import/export YAML, and save Phase 4 strategies."""
    st.title(":material/science: Strategy lab")
    st.caption(
        "Backed directly by Phase 4 StrategyRegistry. Configure parameters, "
        "validate constraints, import/export YAML, and enable/disable saved configurations."
    )

    strategies = api_get("/strategies")
    if _render_api_error(strategies, title="Strategy registry unavailable"):
        return
    if not isinstance(strategies, list) or not strategies:
        st.info("No registered strategies returned by backend.")
        return

    by_type = {str(s.get("strategy_type")): s for s in strategies}
    selected_type = st.selectbox(
        "Built-in strategy",
        options=sorted(by_type.keys()),
        format_func=lambda k: (
            f"{k} — {by_type[k].get('description') or by_type[k].get('class_name')}"
        ),
        key="p16_strat_select",
    )
    meta = by_type[selected_type]
    defaults = dict(meta.get("default_params") or {})
    schema = dict(meta.get("parameter_schema") or {})

    with st.container(border=True):
        st.markdown(f"**{meta.get('class_name')}** (`{selected_type}`)")
        st.write(meta.get("description") or "No description provided.")

    st.subheader("Configure parameters")
    edited_params: dict[str, Any] = {}
    with st.form("p16_strat_form", border=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        cfg_name = c1.text_input("Configuration name", value=f"{selected_type}_custom")
        cfg_tf = c2.selectbox("Timeframe", ["15m", "1h", "4h", "1d"], index=3)
        cfg_htf = c3.selectbox("Higher timeframe (optional)", ["", "1h", "4h", "1d", "1w"], index=0)
        c4, c5, c6 = st.columns(3)
        allow_long = c4.checkbox("Allow long", value=True)
        allow_short = c5.checkbox("Allow short", value=True)
        cfg_enabled = c6.checkbox("Enabled", value=True)

        p_cols = st.columns(3)
        for idx, (pname, default_val) in enumerate(defaults.items()):
            col = p_cols[idx % 3]
            ptype = (schema.get(pname) or {}).get("type", "string")
            if ptype == "boolean":
                edited_params[pname] = col.checkbox(pname, value=bool(default_val), key=(
                    f"p16_p_{selected_type}_{pname}"
                ))
            elif ptype == "integer":
                edited_params[pname] = int(
                    col.number_input(
                        pname, value=int(default_val), step=1, key=f"p16_p_{selected_type}_{pname}"
                    )
                )
            elif ptype == "number":
                edited_params[pname] = float(
                    col.number_input(
                        pname,
                        value=float(default_val),
                        step=0.1,
                        format="%.4f",
                        key=f"p16_p_{selected_type}_{pname}",
                    )
                )
            else:
                edited_params[pname] = col.text_input(pname, value=str(default_val), key=(
                    f"p16_p_{selected_type}_{pname}"
                ))

        b1, b2, b3 = st.columns(3)
        btn_validate = b1.form_submit_button(":material/check: Validate parameters")
        btn_export = b2.form_submit_button(":material/download: Export YAML")
        btn_save = b3.form_submit_button(":material/save: Save configuration", type="primary")

    if btn_validate:
        v = api_post((
            "/strategies/validate"
        ), {"strategy_type": selected_type, "params": edited_params})
        if not _render_api_error(v, title="Validation failed"):
            if v.get("valid"):
                st.success("Configuration is valid.", title="Valid")
            else:
                st.error("; ".join(str(e) for e in (v.get("errors") or [])), title=(
                    "Invalid parameters"
                ))

    if btn_export:
        exp = api_post(
            "/strategies/yaml/export",
            {
                "name": cfg_name,
                "strategy_type": selected_type,
                "timeframe": cfg_tf,
                "higher_timeframe": cfg_htf or None,
                "allow_long": allow_long,
                "allow_short": allow_short,
                "params": edited_params,
            },
        )
        if not _render_api_error(exp, title="YAML export failed"):
            st.code(str(exp.get("yaml") or ""), language="yaml")

    if btn_save:
        saved = api_post(
            "/strategies/configs",
            {
                "name": cfg_name,
                "strategy_type": selected_type,
                "timeframe": cfg_tf,
                "higher_timeframe": cfg_htf or None,
                "allow_long": allow_long,
                "allow_short": allow_short,
                "params": edited_params,
                "enabled": cfg_enabled,
            },
        )
        if not _render_api_error(saved, title="Could not save configuration"):
            st.success(f"Saved strategy config `{saved.get('config_id')}` ({saved.get('name')}).")

    st.divider()
    st.subheader("Import & validate custom YAML")
    yaml_text = st.text_area("Paste strategy YAML", height=160, key="p16_yaml_in")
    if st.button(":material/upload: Validate YAML", key="p16_yaml_btn"):
        res = api_post("/strategies/yaml/import", {"yaml_content": yaml_text})
        if not _render_api_error(res, title="YAML validation failed"):
            st.success(f"Valid YAML strategy: {res.get('name')} ({res.get('strategy_type')})")
            st.json(res)

    st.divider()
    st.subheader("Saved configurations")
    configs = api_get("/strategies/configs")
    if not _render_api_error(configs) and isinstance(configs, list) and configs:
        for rec in configs:
            cid = str(rec.get("config_id"))
            with st.container(border=True):
                c1, c2, c3 = st.columns([4, 1, 1])
                c1.markdown(
                    f"**{rec.get('name')}** · `{rec.get('strategy_type')}` · "
                    f"`{rec.get('timeframe')}` · "
                    f"{'ENABLED' if rec.get('enabled') else 'DISABLED'}"
                )
                c1.caption(f"ID: `{cid}` · Params: `{rec.get('params')}`")
                next_state = not bool(rec.get("enabled"))
                label = "Disable" if rec.get("enabled") else "Enable"
                if c2.button(label, key=f"p16_tog_{cid}"):
                    r_tog = api_post(f"/strategies/configs/{cid}/toggle", {"enabled": next_state})
                    if not _render_api_error(r_tog):
                        st.info(f"Updated `{cid}` enabled={next_state}.")
                if api_delete is not None and c3.button("Delete", key=f"p16_del_{cid}"):
                    r_del = api_delete(f"/strategies/configs/{cid}")
                    if not _render_api_error(r_del):
                        st.warning(f"Deleted `{cid}`.")
    elif isinstance(configs, list):
        st.info("No saved strategy configurations yet.")
