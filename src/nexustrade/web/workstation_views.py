"""NexusTrade 2.0 — Redesigned Trading Workstation Views.

Nine cohesive, dark-themed, chart-first workspaces built directly on top of the
existing FastAPI endpoints (Phases 1–15, Core Integration, and Alpaca Paper).
Contains zero mock/placeholder data and preserves every safety boundary:
- Paper trading only (no live order execution).
- Mandatory explicit manual approval for every new order.
- Fresh deterministic Phase 9 risk revalidation with trusted provider quotes.
- Historical charts work read-only even when the trading runtime is stopped.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import streamlit as st

from nexustrade.web.trading_helpers import (
    SUPPORTED_OSCILLATORS,
    SUPPORTED_OVERLAY_INDICATORS,
    add_volume_direction_columns,
    build_candlestick_option,
    build_committee_votes_option,
    build_daily_pnl_option,
    build_equity_drawdown_option,
    build_exposure_breakdown_option,
    build_paper_order_payload,
    build_series_comparison_option,
    build_trade_distribution_option,
    classify_quote_freshness,
    classify_system_state,
    compute_daily_pnl_series,
    compute_equity_and_drawdown,
    compute_indicator_frame,
    compute_position_exposure,
    estimate_market_session_status,
    extract_configured_watchlist,
    extract_ohlcv_summary,
    filter_audit_records,
    format_optional_metric,
    parse_bars_to_ohlcv,
    safe_float,
)

ApiGet = Callable[..., Any]
ApiPost = Callable[..., Any]
ApiPut = Callable[..., Any]
ApiDelete = Callable[..., Any]
NavigateFn = Callable[[str], None]

TIMEFRAME_OPTIONS: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "1d")
TIMEFRAME_DEFAULT_DAYS: dict[str, int] = {
    "1m": 5,
    "5m": 14,
    "15m": 30,
    "1h": 45,
    "4h": 60,
    "1d": 180,
}
TIMEFRAME_MAX_DAYS: dict[str, int] = {
    "1m": 7,
    "5m": 59,
    "15m": 59,
    "1h": 729,
    "4h": 729,
    "1d": 3650,
}
DEFAULT_CONFIG_PATH = os.environ.get("NEXUSTRADE_CONFIG", "config/demo.yaml")

_STATUS_BADGE_COLORS = {
    "live": "green",
    "delayed": "orange",
    "stale": "orange",
    "historical": "blue",
    "unavailable": "red",
    "open": "green",
    "24/7 open": "green",
    "pre-open": "orange",
    "extended": "orange",
    "closed": "gray",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_error(payload: Any) -> bool:
    return isinstance(payload, dict) and "_error" in payload


def _is_runtime_stopped_error(payload: Any) -> bool:
    if not _is_error(payload):
        return False
    msg = str(payload.get("_error") or "")
    return msg.startswith("503") or "not initialized" in msg.lower()


def _render_error(payload: Any, *, title: str = "Request failed") -> bool:
    if _is_error(payload):
        st.error(str(payload["_error"]), title=title, icon=":material/error:")
        return True
    return False


def _now_utc_label() -> str:
    return datetime.now(UTC).strftime("%H:%M:%S UTC")


def _ts_short(ts: str | None) -> str:
    if not ts:
        return "—"
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def _badge(label: str, color: str | None = None) -> str:
    c = color or _STATUS_BADGE_COLORS.get(label.strip().lower(), "gray")
    return f":{c}-badge[{label}]"


def _fmt_pct_signed(val: Any, decimals: int = 2) -> str | None:
    parsed = safe_float(val)
    if parsed is None:
        return None
    return f"{parsed:+.{decimals}f}%"


def _fmt_price(val: Any) -> str:
    """Smart precision so equity prices fit cleanly while FX keeps 4 decimals."""
    parsed = safe_float(val)
    if parsed is None:
        return "Unavailable"
    decimals = 2 if abs(parsed) >= 10.0 else 4
    return f"{parsed:,.{decimals}f}"


def _fmt_compact_vol(val: Any) -> str:
    """Format volume compactly (e.g. 12.9M, 840K) to prevent KPI truncation."""
    parsed = safe_float(val)
    if parsed is None:
        return "Unavailable"
    abs_v = abs(parsed)
    if abs_v >= 1_000_000_000:
        return f"{parsed / 1_000_000_000:.2f}B"
    if abs_v >= 1_000_000:
        return f"{parsed / 1_000_000:.2f}M"
    if abs_v >= 1_000:
        return f"{parsed / 1_000:.1f}K"
    return f"{parsed:,.0f}"


def _fmt_metric_plain(val: Any, suffix: str = "", decimals: int = 2) -> str:
    parsed = safe_float(val)
    if parsed is None:
        return "Unavailable"
    return f"{parsed:,.{decimals}f}{suffix}"


def _fetch_bars_with_standalone_fallback(
    api_get: ApiGet,
    symbol: str,
    timeframe: str,
    days: int,
    *,
    runtime_initialized: bool,
) -> tuple[Any, bool]:
    """Fetch OHLCV bars from runtime router; fall back to read-only standalone if stopped.

    Returns ``(payload, is_standalone)``. Never starts the trading runtime.
    """
    if runtime_initialized:
        res = api_get(f"/markets/{symbol}/bars", timeframe=timeframe, days=int(days))
        if not _is_runtime_stopped_error(res):
            return res, False
    res = api_get(
        f"/markets/{symbol}/bars",
        timeframe=timeframe,
        days=int(days),
        standalone="true",
    )
    return res, True


def _fetch_quote_with_standalone_fallback(
    api_get: ApiGet,
    symbol: str,
    *,
    runtime_initialized: bool,
) -> tuple[Any, bool]:
    """Fetch quote from runtime router; fall back to read-only standalone if stopped."""
    if runtime_initialized:
        res = api_get(f"/markets/{symbol}/quote")
        if not _is_runtime_stopped_error(res):
            return res, False
    res = api_get(f"/markets/{symbol}/quote", standalone="true")
    return res, True


def _is_runtime_initialized(prov_health: Any) -> bool:
    if not isinstance(prov_health, dict) or _is_error(prov_health):
        return False
    return str(prov_health.get("status") or "") != "not_started"


def _section_header(title: str, subtitle: str | None = None, icon: str | None = None) -> None:
    st.subheader(title, icon=icon)
    if subtitle:
        st.caption(subtitle)


def _render_backtest_metrics_panel(result: dict[str, Any], *, title_prefix: str = "") -> None:
    """Render standardized backtest metrics, equity curve, drawdown, and trade distribution."""
    metrics = result.get("metrics") or {}
    if not isinstance(metrics, dict):
        metrics = {}

    if title_prefix:
        st.markdown(f"**{title_prefix}**")

    with st.container(horizontal=True):
        st.metric(
            "Total return", _fmt_metric_plain(metrics.get("total_return_pct"), "%"), border=True
        )
        st.metric(
            "Annualized", _fmt_metric_plain(metrics.get("annualized_return_pct"), "%"), border=True
        )
        st.metric("Max drawdown", _fmt_metric_plain(metrics.get(
            "max_drawdown_pct"
        ), "%"), border=True)
        st.metric("Sharpe", _fmt_metric_plain(metrics.get("sharpe_ratio")), border=True)
        st.metric("Sortino", _fmt_metric_plain(metrics.get("sortino_ratio")), border=True)
        st.metric("Profit factor", _fmt_metric_plain(metrics.get("profit_factor")), border=True)

    with st.container(horizontal=True):
        st.metric("Win rate", _fmt_metric_plain(metrics.get("win_rate_pct"), "%", 1), border=True)
        exp_val = metrics.get("expectancy")
        st.metric(
            "Expectancy",
            format_optional_metric(exp_val, kind="money") if exp_val is not None else "Unavailable",
            border=True,
        )
        st.metric(
            "Trades", str(metrics.get("total_trades", metrics.get("num_trades", 0))), border=True
        )
        st.metric("Calmar", _fmt_metric_plain(metrics.get("calmar_ratio")), border=True)
        st.metric(
            "Freq / yr",
            _fmt_metric_plain(metrics.get("trade_frequency_per_year"), "", 1),
            border=True,
        )
        st.metric("Excess vs B&H", _fmt_metric_plain(metrics.get(
            "excess_return_pct"
        ), "%"), border=True)

    periods = metrics.get("periods_per_year")
    if periods is not None:
        rf = safe_float(metrics.get("risk_free_rate"))
        rf_str = f"{rf * 100.0:.2f}%" if rf is not None else "N/A"
        st.caption(
            f"Timeframe: `{metrics.get('timeframe', '1d')}` · "
            f"Market: `{metrics.get('market') or 'unspecified (252d)'}` · "
            f"Annualization: `{float(periods):g}` periods/yr · Rf: `{rf_str}` · "
            f"Avg trade: `{_fmt_metric_plain(metrics.get('avg_trade_pct'), '%')}`"
        )

    eq = result.get("equity_curve") or []
    trades = result.get("trades") or []
    if eq:
        eq_vals = [v for raw_v in eq if (v := safe_float(raw_v)) is not None]
        if eq_vals:
            c1, c2 = st.columns([3, 2])
            with c1:
                with st.container(border=True):
                    st.caption("Equity curve & drawdown")
                    rows = []
                    peak = eq_vals[0]
                    for i, v in enumerate(eq_vals):
                        if v > peak:
                            peak = v
                        dd = ((v - peak) / peak * 100.0) if peak > 0 else 0.0
                        rows.append(
                            {
                                "timestamp": "2000-01-01",
                                "idx": str(i),
                                "equity": v,
                                "drawdown_pct": round(dd, 2),
                            }
                        )
                    df_bt = pd.DataFrame(rows)
                    opt = {
                        "animation": False,
                        "backgroundColor": "transparent",
                        "tooltip": {
                            "trigger": "axis",
                            "axisPointer": {"type": "cross"},
                            "backgroundColor": "#111827",
                            "borderColor": "#2D3B52",
                            "textStyle": {"color": "#E6EDF5"},
                        },
                        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
                        "legend": {"top": 0, "textStyle": {"color": "#94A3B8", "fontSize": 11}},
                        "grid": [
                            {"left": 64, "right": 18, "top": 28, "height": "48%"},
                            {"left": 64, "right": 18, "top": "66%", "height": "22%"},
                        ],
                        "xAxis": [
                            {"type": "category", "gridIndex": 0, "axisLabel": {"show": False}},
                            {
                                "type": "category",
                                "gridIndex": 1,
                                "axisLabel": {
                                    "hideOverlap": True,
                                    "color": "#94A3B8",
                                    "fontSize": 10,
                                },
                            },
                        ],
                        "yAxis": [
                            {
                                "scale": True,
                                "gridIndex": 0,
                                "splitLine": {"lineStyle": {"color": "#1E293B"}},
                                "axisLabel": {"color": "#94A3B8"},
                            },
                            {
                                "scale": True,
                                "gridIndex": 1,
                                "splitNumber": 2,
                                "splitLine": {"lineStyle": {"color": "#1E293B"}},
                                "axisLabel": {"color": "#94A3B8", "formatter": "{value}%"},
                            },
                        ],
                        "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1]}],
                        "dataset": {"source": df_bt[["idx", "equity", "drawdown_pct"]]},
                        "series": [
                            {
                                "name": "Equity",
                                "type": "line",
                                "xAxisIndex": 0,
                                "yAxisIndex": 0,
                                "encode": {"x": "idx", "y": "equity"},
                                "showSymbol": False,
                                "lineStyle": {"color": "#3B82F6", "width": 2},
                                "areaStyle": {"color": "rgba(59,130,246,0.12)"},
                            },
                            {
                                "name": "Drawdown %",
                                "type": "line",
                                "xAxisIndex": 1,
                                "yAxisIndex": 1,
                                "encode": {"x": "idx", "y": "drawdown_pct"},
                                "showSymbol": False,
                                "lineStyle": {"color": "#EF4444", "width": 1.4},
                                "areaStyle": {"color": "rgba(239,68,68,0.16)"},
                            },
                        ],
                    }
                    st.echarts_chart(opt, height=310, alt=(
                        "Backtest equity curve and drawdown percentage"
                    ))
            with c2:
                with st.container(border=True):
                    st.caption("Trade P&L distribution")
                    dist_opt = build_trade_distribution_option(trades)
                    if dist_opt:
                        st.echarts_chart(dist_opt, height=310, alt=(
                            "Distribution of backtest trade profit and loss"
                        ))
                    else:
                        st.info("No closed trades to visualize distribution.")

    if trades:
        exp = st.expander(
            f"Trade ledger ({len(trades)} trades)", icon=":material/list_alt:", on_change="rerun"
        )
        if exp.open:
            st.dataframe(pd.DataFrame(trades), width="stretch", hide_index=True, alt=(
                "Backtest trade ledger"
            ))


# ---------------------------------------------------------------------------
# A. Trading Dashboard (Main Landing Page)
# ---------------------------------------------------------------------------


def render_trading_dashboard(
    api_get: ApiGet,
    api_post: ApiPost,
    navigate_to: NavigateFn | None = None,
) -> None:
    """Executive landing workstation summarizing portfolio, markets, opportunities, and health."""
    port = api_get("/paper-trading/portfolio")
    perf = api_get("/paper-trading/performance")
    snap = api_get("/runtime")
    health = api_get("/health")
    prov_health = api_get("/health/providers")
    llm_health = api_get("/health/llm")
    cfg = api_get("/config")

    state_label, state_color, state_detail = classify_system_state(health, snap)
    rt_init = _is_runtime_initialized(prov_health)

    # Clear system-state banner when backend unreachable, kill switch engaged, or paused
    if state_label == "BACKEND UNREACHABLE":
        st.error(state_detail, title=state_label, icon=":material/cloud_off:")
    elif state_label == "KILL SWITCH ENGAGED":
        st.error(state_detail, title=state_label, icon=":material/block:")
    elif state_label in ("RUNTIME PAUSED", "AUTH / RUNTIME ERROR"):
        st.warning(state_detail, title=state_label, icon=":material/warning:")
    elif state_label == "RUNTIME STOPPED":
        st.caption(f"{_badge(state_label, state_color)}  {state_detail}")

    # Primary KPI row (6 core portfolio metrics from authoritative SQLite ledger)
    positions = port.get("positions") if isinstance(port, dict) and not _is_error(port) else []
    exp_info = compute_position_exposure(positions)
    total_eq = (
        safe_float(port.get("total_value"))
        if isinstance(port, dict) and not _is_error(port)
        else None
    )
    cash_val = (
        safe_float(port.get("cash")) if isinstance(port, dict) and not _is_error(port) else None
    )
    daily_pnl = (
        safe_float(port.get("daily_pnl"))
        if isinstance(port, dict) and not _is_error(port)
        else None
    )
    realized = (
        safe_float(perf.get("realized_pnl"))
        if isinstance(perf, dict) and not _is_error(perf)
        else None
    )
    unrealized = safe_float(perf.get(
        "unrealized_pnl"
    )) if isinstance(perf, dict) and not _is_error(perf) else None
    gross_exp = exp_info["gross_exposure"]
    exp_pct = (gross_exp / total_eq * 100.0) if (total_eq and total_eq > 0) else None

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Portfolio equity", format_optional_metric(total_eq, kind="money"), border=True)
    k2.metric("Available cash", format_optional_metric(cash_val, kind="money"), border=True)
    k3.metric("Daily P&L", format_optional_metric(daily_pnl, kind="money"), border=True)
    k4.metric("Realized P&L", format_optional_metric(realized, kind="money"), border=True)
    k5.metric("Unrealized P&L", format_optional_metric(unrealized, kind="money"), border=True)
    k6.metric(
        "Gross exposure",
        format_optional_metric(gross_exp, kind="money"),
        delta=(
            f"{exp_pct:.1f}% of eq"
            if exp_pct is not None and gross_exp > 0
            else f"{len(positions or [])} open"
        ),
        delta_color="off",
        border=True,
    )

    # Row 2: Equity curve + Daily P&L / Allocation
    equity_pts = api_get("/audit/equity", limit=1000)
    if _is_error(equity_pts) or not equity_pts:
        equity_pts = api_get("/portfolio/equity", limit=1000)
    df_eq = compute_equity_and_drawdown(equity_pts)
    closed_trades = api_get("/paper-trading/trades", limit=200)
    daily_df = compute_daily_pnl_series(closed_trades, df_eq)

    c_eq, c_pnl, c_alloc = st.columns([2.2, 1.5, 1.3])
    with c_eq:
        with st.container(border=True, height="stretch"):
            _section_header("Equity & drawdown", (
                "Authoritative paper ledger snapshots"
            ), icon=":material/show_chart:")
            if not df_eq.empty:
                st.echarts_chart(
                    build_equity_drawdown_option(df_eq),
                    height=265,
                    alt="Portfolio equity curve and drawdown percentage",
                )
            else:
                st.info(
                    "No historical equity snapshots recorded yet. Run a tick or approve a paper "
                    "trade to build history.",
                    icon=":material/timeline:",
                )
    with c_pnl:
        with st.container(border=True, height="stretch"):
            _section_header("Daily P&L", (
                "Closed-trade net P&L or daily equity deltas"
            ), icon=":material/bar_chart:")
            if not daily_df.empty:
                st.echarts_chart(
                    build_daily_pnl_option(daily_df),
                    height=265,
                    alt="Daily profit and loss with cumulative curve",
                )
            else:
                st.info("No closed trades or multi-day snapshots yet.", icon=":material/bar_chart:")
    with c_alloc:
        with st.container(border=True, height="stretch"):
            _section_header("Allocation", (
                "Cash vs open position exposure"
            ), icon=":material/donut_large:")
            alloc_opt = build_exposure_breakdown_option(positions, cash=cash_val)
            if alloc_opt:
                st.echarts_chart(alloc_opt, height=265, alt=(
                    "Portfolio cash and position allocation"
                ))
            else:
                st.info("Portfolio balance unavailable.", icon=":material/donut_large:")

    # Row 3: Quick Market Chart + Active Watchlist
    watchlist = extract_configured_watchlist(cfg)
    c_chart, c_wl = st.columns([1.65, 1.35])
    with c_chart:
        with st.container(border=True, height="stretch"):
            sym_opts = [w["symbol"] for w in watchlist] or ["AAPL"]
            h1, h2, h3 = st.columns([2, 1.3, 1.2], vertical_alignment="center")
            h1.markdown("**:material/candlestick_chart: Market snapshot**")
            quick_sym = h2.selectbox(
                "Symbol",
                options=sym_opts,
                key="ws_dash_sym",
                label_visibility="collapsed",
            )
            quick_tf = h3.segmented_control(
                "TF",
                options=["15m", "1h", "4h", "1d"],
                default="1d",
                key="ws_dash_tf",
                label_visibility="collapsed",
            ) or "1d"
            raw_bars, is_standalone = _fetch_bars_with_standalone_fallback(
                api_get,
                quick_sym,
                quick_tf,
                TIMEFRAME_DEFAULT_DAYS.get(quick_tf, 90),
                runtime_initialized=rt_init,
            )
            bars = (
                parse_bars_to_ohlcv(raw_bars, symbol=quick_sym, timeframe=quick_tf)
                if not _is_error(raw_bars)
                else []
            )
            if bars:
                summary = extract_ohlcv_summary(bars)
                mode_tag = "STANDALONE READ-ONLY" if is_standalone else "RUNTIME ROUTER"
                st.caption(
                    f"**{quick_sym}** · Close `{format_optional_metric(summary[(
                        'close'
                    )], decimals=4)}` · "
                    f"Bar {_fmt_pct_signed(summary['bar_change_pct']) or '—'} · "
                    f"Period {_fmt_pct_signed(summary['period_change_pct']) or '—'} · "
                    f"{_badge(summary['source'].upper(), 'blue')} {_badge(mode_tag, 'gray')}"
                )
                df_q = add_volume_direction_columns(
                    compute_indicator_frame(bars, overlays=("EMA 21",))
                )
                st.echarts_chart(
                    build_candlestick_option(
                        df_q, symbol=quick_sym, timeframe=quick_tf, overlays=("EMA 21",)
                    ),
                    height=300,
                    alt=f"Quick candlestick chart for {quick_sym} {quick_tf}",
                )
                if navigate_to is not None:
                    if st.button(
                        ":material/open_in_new: Open in Market Terminal",
                        key="ws_dash_open_term",
                        width="content",
                    ):
                        st.session_state["ws_term_symbol"] = quick_sym
                        st.session_state["ws_term_tf"] = quick_tf
                        navigate_to("Market Terminal")
            else:
                err_txt = raw_bars["_error"] if _is_error(raw_bars) else (
                    f"No OHLCV bars returned for {quick_sym} ({quick_tf})."
                )
                st.warning(str(err_txt), title="Market snapshot unavailable")

    with c_wl:
        with st.container(border=True, height="stretch"):
            wh1, wh2 = st.columns([2, 1], vertical_alignment="center")
            wh1.markdown("**:material/visibility: Active watchlist**")
            refresh_wl = wh2.button((
                ":material/refresh: Quotes"
            ), key="ws_dash_refresh_wl", width="stretch")
            if refresh_wl:
                st.session_state.pop("ws_dash_wl_rows", None)
            if watchlist:
                if "ws_dash_wl_rows" not in st.session_state:
                    wl_rows: list[dict[str, Any]] = []
                    for item in watchlist[:8]:
                        sym = item["symbol"]
                        q, standalone_q = _fetch_quote_with_standalone_fallback(
                            api_get, sym, runtime_initialized=rt_init
                        )
                        fresh, _ = classify_quote_freshness(q)
                        sess, _ = estimate_market_session_status(item["market"])
                        if _is_error(q) or fresh == "unavailable":
                            wl_rows.append(
                                {
                                    "Symbol": sym,
                                    "Price": "Unavailable",
                                    "Status": "unavailable",
                                    "Session": sess,
                                    "As of (UTC)": "—",
                                }
                            )
                        else:
                            api_sess = str(q.get("market_status") or "").strip().lower()
                            display_sess = (
                                api_sess if api_sess in {"open", "closed"} else sess
                            )
                            if fresh == "last_known_closed":
                                status_label = (
                                    "last close (stale, RO)"
                                    if standalone_q
                                    else "last close (stale)"
                                )
                            else:
                                status_label = (
                                    f"{fresh} (RO)" if standalone_q else fresh
                                )
                            as_of_raw = str(q.get("timestamp") or "").strip()
                            as_of_disp = "—"
                            if as_of_raw:
                                try:
                                    parsed_ts = datetime.fromisoformat(
                                        as_of_raw.replace("Z", "+00:00")
                                    )
                                    if parsed_ts.tzinfo is None:
                                        parsed_ts = parsed_ts.replace(tzinfo=UTC)
                                    else:
                                        parsed_ts = parsed_ts.astimezone(UTC)
                                    as_of_disp = parsed_ts.strftime("%Y-%m-%d %H:%M:%S")
                                except ValueError:
                                    as_of_disp = "—"
                            wl_rows.append(
                                {
                                    "Symbol": sym,
                                    "Price": _fmt_price(q.get("last")),
                                    "Status": status_label,
                                    "Session": display_sess,
                                    "As of (UTC)": as_of_disp,
                                }
                            )
                    st.session_state["ws_dash_wl_rows"] = wl_rows
                wl_display_rows = st.session_state["ws_dash_wl_rows"]
                st.dataframe(
                    pd.DataFrame(wl_display_rows),
                    width="stretch",
                    hide_index=True,
                    height=290,
                    alt="Active watchlist quotes and session status",
                )
                if any(
                    any(
                        tok in str(r.get("Status") or "")
                        for tok in ("last close", "closed", "stale", "historical")
                    )
                    for r in wl_display_rows
                ):
                    st.warning(
                        "One or more watchlist prices are stale or last-known closed-market "
                        "quotes. They are read-only reference prices, not current executable "
                        "market quotes.",
                        title="Stale or closed-market quotes",
                    )
            else:
                st.info("No enabled instruments in backend configuration.")

    # Row 4: Opportunities, Recent Decisions/Signals, Open Positions, Health Strip
    c_opp, c_sig = st.columns(2)
    with c_opp:
        with st.container(border=True, height="stretch"):
            _section_header("Latest trading opportunities", (
                "Most recent deterministic scanner output"
            ), icon=":material/radar:")
            scan = st.session_state.get("p13_last_scan")
            cands = scan.get("candidates") if isinstance(scan, dict) else []
            if cands:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Symbol": c.get("symbol"),
                                "Dir": str(c.get("direction") or "").upper(),
                                "Strategy": c.get("strategy_name") or c.get("strategy"),
                                "TF": c.get("timeframe"),
                                "Score": format_optional_metric(
                                    c.get("score") or c.get("quality_score"), decimals=1
                                ),
                            }
                            for c in cands[:8]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Latest scanner opportunities",
                )
            else:
                st.caption("No scan run in this session yet.")
                if navigate_to is not None and st.button(
                    ":material/radar: Open Opportunity Scanner", key="ws_dash_go_scan"
                ):
                    navigate_to("Opportunity Scanner")

    with c_sig:
        with st.container(border=True, height="stretch"):
            _section_header("Recent signals & risk decisions", (
                "Latest committee composites and Phase 9 risk verdicts"
            ), icon=":material/history:")
            decisions = api_get("/risk/decisions", limit=8)
            composites = api_get("/agents/composites", limit=8)
            activity_rows: list[dict[str, Any]] = []
            if isinstance(decisions, list):
                for d in decisions[:5]:
                    activity_rows.append(
                        {
                            "Time": _ts_short(d.get("decided_at")),
                            "Type": "Risk",
                            "Symbol": d.get("symbol"),
                            "Result": str(d.get("verdict") or "").upper(),
                            "Note": str(d.get("summary") or "")[:60],
                        }
                    )
            if isinstance(composites, list):
                for c in composites[:5]:
                    activity_rows.append(
                        {
                            "Time": _ts_short(c.get("timestamp")),
                            "Type": "Signal",
                            "Symbol": c.get("symbol"),
                            "Result": str(c.get("direction") or "").upper(),
                            "Note": str(c.get("reasoning") or "")[:60],
                        }
                    )
            if activity_rows:
                st.dataframe(
                    pd.DataFrame(activity_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Recent trading signals and risk decisions",
                )
            else:
                st.info("No signals or risk decisions recorded yet.")

    # Compact Open Positions & Health Strip
    c_pos, c_hlth = st.columns([1.6, 1.4])
    with c_pos:
        with st.container(border=True, height="stretch"):
            _section_header("Open positions", (
                "Current paper positions (authoritative SQLite ledger)"
            ), icon=":material/work:")
            if positions:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Symbol": p.get("symbol"),
                                "Qty": p.get("quantity"),
                                "Avg entry": format_optional_metric(
                                    p.get("avg_entry_price"), decimals=4
                                ),
                                "Current": format_optional_metric(
                                    p.get("current_price"), decimals=4
                                ),
                                "Unrealized P&L": format_optional_metric(
                                    p.get("unrealized_pnl"), kind="money"
                                ),
                                "Market": p.get("market"),
                            }
                            for p in positions
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Open paper positions",
                )
            else:
                st.info("No open paper positions.")
    with c_hlth:
        with st.container(border=True, height="stretch"):
            _section_header("Market & system status", (
                "Backend, runtime, providers, and LLM at a glance"
            ), icon=":material/monitor_heart:")
            services = health.get("services") if isinstance(health, dict) else {}
            redis_s = str((services or {}).get("redis", "unavailable"))
            llm_s = str(
                llm_health.get("llm")
                if isinstance(llm_health, dict) and not _is_error(llm_health)
                else "unavailable"
            )
            prov_s = str(
                prov_health.get("status")
                if isinstance(prov_health, dict) and not _is_error(prov_health)
                else "unavailable"
            )
            us_sess, us_det = estimate_market_session_status("us_equity")
            in_sess, in_det = estimate_market_session_status("india_equity")
            fx_sess, _ = estimate_market_session_status("forex")
            backend_lbl = "OK" if not _is_error(health) else "DOWN"
            backend_col = "green" if not _is_error(health) else "red"
            prov_col = (
                "green" if prov_s == "ok" else ("blue" if prov_s == "not_started" else "orange")
            )
            llm_col = "green" if llm_s == "ok" else "orange"
            redis_col = (
                "green" if redis_s == "ok" else ("gray" if redis_s == "disabled" else "orange")
            )
            st.markdown(
                f"Backend: {_badge(backend_lbl, backend_col)} · "
                f"Runtime: {_badge(state_label, state_color)}  \n"
                f"Providers: {_badge(prov_s.upper(), prov_col)} · "
                f"LLM: {_badge(llm_s.upper(), llm_col)} · "
                f"Redis: {_badge(redis_s.upper(), redis_col)}  \n"
                f"US: {_badge(us_sess)} · NSE: {_badge(in_sess)} · FX: {_badge(fx_sess)}"
            )
            st.caption(f"{us_det} · {in_det}")


# ---------------------------------------------------------------------------
# B. Market Terminal (Chart-Focused Workspace)
# ---------------------------------------------------------------------------


def render_market_terminal(
    api_get: ApiGet,
    api_post: ApiPost,
    navigate_to: NavigateFn | None = None,
) -> None:
    """Professional interactive candlestick terminal with search, watchlist, and overlays."""
    cfg = api_get("/config")
    prov_health = api_get("/health/providers")
    rt_init = _is_runtime_initialized(prov_health)
    watchlist = extract_configured_watchlist(cfg)

    left_col, main_col = st.columns([1.0, 3.6])
    with left_col:
        with st.container(border=True):
            st.markdown("**:material/search: Instrument search**")
            custom_sym = st.text_input(
                "Ticker symbol",
                value=st.session_state.get("ws_term_symbol", ""),
                placeholder="e.g. AAPL, RELIANCE.NS, EURUSD=X",
                key="ws_term_search",
            ).strip().upper()
            load_custom = st.button((
                ":material/candlestick_chart: Load symbol"
            ), width="stretch", key="ws_term_load_btn")
            if load_custom and custom_sym:
                st.session_state["ws_term_symbol"] = custom_sym

            st.caption("Watchlist")
            if watchlist:
                mkt_labels = sorted({w["market_label"] for w in watchlist})
                sel_mkts = st.pills(
                    "Filter markets",
                    options=mkt_labels,
                    default=mkt_labels,
                    selection_mode="multi",
                    key="ws_term_mkts",
                    label_visibility="collapsed",
                )
                filtered = [w for w in watchlist if not sel_mkts or w["market_label"] in sel_mkts]
                sym_opts = [w["symbol"] for w in filtered]
                if custom_sym and custom_sym not in sym_opts:
                    sym_opts.insert(0, custom_sym)
                default_sym = st.session_state.get(
                    "ws_term_symbol"
                ) or (sym_opts[0] if sym_opts else "AAPL")
                if default_sym not in sym_opts and sym_opts:
                    default_sym = sym_opts[0]
                chosen_sym = st.radio(
                    "Instruments",
                    options=sym_opts,
                    index=sym_opts.index(default_sym) if default_sym in sym_opts else 0,
                    key="ws_term_wl_radio",
                    label_visibility="collapsed",
                )
                st.session_state["ws_term_symbol"] = chosen_sym
            else:
                chosen_sym = custom_sym or st.session_state.get("ws_term_symbol") or "AAPL"
                st.session_state["ws_term_symbol"] = chosen_sym
                st.caption("Enter any Yahoo/CCXT ticker above.")

    active_sym = st.session_state.get("ws_term_symbol") or "AAPL"
    # Infer market label from watchlist or ticker convention
    wl_match = next((w for w in watchlist if w["symbol"] == active_sym), None)
    if wl_match:
        active_market = wl_match["market"]
    elif active_sym.endswith((".NS", ".BO")):
        active_market = "india_equity"
    elif "/" in active_sym:
        active_market = "crypto"
    elif active_sym.startswith("XAU"):
        active_market = "precious_metals"
    elif active_sym.endswith("=X"):
        active_market = "forex"
    else:
        active_market = "us_equity"

    sess_status, sess_detail = estimate_market_session_status(active_market)

    with main_col:
        with st.container(border=True):
            # Controls bar
            t1, t2, t3, t4 = st.columns([2.2, 1.0, 1.0, 1.0], vertical_alignment="bottom")
            tf_default = st.session_state.get("ws_term_tf", "1h")
            if tf_default not in TIMEFRAME_OPTIONS:
                tf_default = "1h"
            timeframe = t1.segmented_control(
                "Timeframe",
                options=list(TIMEFRAME_OPTIONS),
                default=tf_default,
                key="ws_term_tf_ctrl",
            ) or tf_default
            st.session_state["ws_term_tf"] = timeframe

            max_days = TIMEFRAME_MAX_DAYS.get(timeframe, 365)
            def_days = min(TIMEFRAME_DEFAULT_DAYS.get(timeframe, 60), max_days)
            days = t2.number_input(
                "History (days)",
                min_value=1,
                max_value=max_days,
                value=def_days,
                step=1 if max_days <= 14 else 5,
                key=f"ws_term_days_{timeframe}",
            )
            refresh_chart = t3.button(
                ":material/refresh: Refresh", width="stretch", key="ws_term_refresh"
            )
            if navigate_to is not None and t4.button(
                ":material/fact_check: Trade setup", width="stretch", key="ws_term_to_setup"
            ):
                st.session_state["selected_opportunity"] = {
                    "symbol": active_sym,
                    "market": active_market,
                    "timeframe": timeframe,
                    "direction": "LONG",
                }
                navigate_to("Trade Setup")

            oc1, oc2 = st.columns([1.4, 1.0])
            overlays = oc1.pills(
                "Price overlays",
                options=list(SUPPORTED_OVERLAY_INDICATORS),
                default=["EMA 21", "EMA 50"],
                selection_mode="multi",
                key="ws_term_overlays",
            ) or []
            oscillators = oc2.pills(
                "Oscillator sub-panels",
                options=list(SUPPORTED_OSCILLATORS),
                default=["RSI 14"],
                selection_mode="multi",
                key="ws_term_osc",
            ) or []

            if refresh_chart:
                st.toast(f"Refreshing {active_sym} ({timeframe})…")

            raw_bars, is_standalone = _fetch_bars_with_standalone_fallback(
                api_get,
                active_sym,
                timeframe,
                int(days),
                runtime_initialized=rt_init,
            )

            if _is_error(raw_bars):
                st.error(
                    f"Provider error for {active_sym} ({timeframe}): {raw_bars['_error']}",
                    title="Chart data unavailable",
                    icon=":material/error:",
                )
                if timeframe in ("1m", "5m"):
                    st.caption(
                        "Intraday 1m/5m bars have limited lookback on public feeds (Yahoo: 1m ≤ "
                        "7d, 5m ≤ 60d). "
                        "Try reducing history days or switching to 1h / 1d."
                    )
                return

            bars = parse_bars_to_ohlcv(raw_bars, symbol=active_sym, timeframe=timeframe)
            if not bars:
                st.info(
                    f"No valid OHLCV candles were returned for {active_sym} ({timeframe}, "
                    f"{int(days)}d). "
                    "The market or timeframe may be unsupported by the current provider.",
                    title="No candle data",
                )
                return

            summary = extract_ohlcv_summary(bars)
            age_sec = max(0.0, (datetime.now(UTC) - bars[-1].timestamp).total_seconds())
            feed_status, _ = classify_quote_freshness(
                {"last": bars[-1].close, "age_seconds": age_sec},
                live_max_seconds=180.0 if timeframe in ("1m", "5m") else 3600.0,
                delayed_max_seconds=14_400.0,
                stale_max_seconds=172_800.0,
            )
            mode_label = "STANDALONE READ-ONLY" if is_standalone else "RUNTIME DATA ROUTER"

            # Instrument headline strip
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric(
                active_sym,
                _fmt_price(summary["close"]),
                delta=_fmt_pct_signed(summary["bar_change_pct"]),
                border=True,
            )
            m2.metric("Period Δ", _fmt_pct_signed(summary[(
                "period_change_pct"
            )]) or "Unavailable", border=True)
            m3.metric("Period high", _fmt_price(summary["high"]), border=True)
            m4.metric("Period low", _fmt_price(summary["low"]), border=True)
            m5.metric("Last vol", _fmt_compact_vol(summary["volume"]), border=True)
            m6.metric("Candles", f"{summary['count']:,}", border=True)

            st.markdown(
                f"{_badge(sess_status)} {_badge(feed_status.upper())} "
                f"{_badge(summary['source'].upper(), 'blue')} {_badge(mode_label, 'gray')}  "
                f"Latest bar: `{summary['last_timestamp']}` · {sess_detail}"
            )
            if is_standalone:
                st.caption(
                    "Trading runtime is stopped. Showing validated read-only historical candles "
                    "directly from the "
                    "public market-data adapter; paper-trading execution remains disabled until "
                    "runtime initializes."
                )

            df_chart = add_volume_direction_columns(
                compute_indicator_frame(bars, overlays=overlays, oscillators=oscillators)
            )
            chart_height = 520 if len(oscillators) == 0 else (600 if len(oscillators) == 1 else 680)
            st.echarts_chart(
                build_candlestick_option(
                    df_chart,
                    symbol=active_sym,
                    timeframe=timeframe,
                    overlays=overlays,
                    oscillators=oscillators,
                ),
                height=chart_height,
                alt=(
                    f"Interactive candlestick chart for {active_sym} on {timeframe} timeframe with "
                    "volume and indicators"
                ),
            )

            ohlcv_exp = st.expander(
                "OHLCV candle table", icon=":material/table_rows:", on_change="rerun"
            )
            if ohlcv_exp.open:
                display_cols = [c for c in ((
                    "timestamp"
                ), "open", "high", "low", "close", "volume", "source") if c in df_chart.columns]
                st.dataframe(
                    df_chart[display_cols].sort_values("timestamp", ascending=False).head(200),
                    width="stretch",
                    hide_index=True,
                    alt=f"Recent OHLCV bars for {active_sym}",
                )


# ---------------------------------------------------------------------------
# C. Opportunity Scanner
# ---------------------------------------------------------------------------


def render_opportunity_scanner_ws(
    api_get: ApiGet,
    api_post: ApiPost,
    navigate_to: NavigateFn | None = None,
) -> None:
    """Ranked deterministic opportunity discovery with visual inspector and rejection audit."""
    prov_health = api_get("/health/providers")
    rt_init = _is_runtime_initialized(prov_health)
    if not rt_init:
        st.warning(
            "The trading runtime is not initialized yet. Strategy scanning uses the configured "
            "DataRouter; click **Initialize runtime** below (does NOT start automated trading) "
            "or start from the sidebar.",
            title="Runtime required for live scanning",
            icon=":material/power_settings_new:",
        )
        if st.button(
            ":material/power_settings_new: Initialize runtime (read-only/manual mode)",
            key="ws_scan_init",
        ):
            r = api_post("/runtime/initialize", {"config_path": DEFAULT_CONFIG_PATH})
            if not _render_error(r, title="Initialization failed"):
                st.success("Runtime initialized without starting the automated scheduler.")
                st.rerun()

    cfg = api_get("/config")
    watchlist = extract_configured_watchlist(cfg)
    symbol_opts = [item["symbol"] for item in watchlist]

    with st.form("ws_scanner_form", border=True):
        c1, c2 = st.columns([2, 1.5])
        selected_syms = c1.multiselect(
            "Symbols (leave empty to scan full configured watchlist)",
            options=symbol_opts,
            key="ws_scan_syms",
        )
        selected_tfs = c2.multiselect(
            "Timeframes",
            options=["15m", "1h", "4h", "1d"],
            default=["1h", "4h", "1d"],
            key="ws_scan_tfs",
        )
        c3, c4, c5 = st.columns(3)
        min_score = c3.slider("Min deterministic score (0–100)", 0.0, 100.0, 40.0, 5.0)
        min_rr_raw = c4.number_input(
            "Min reward:risk (0 = no filter)", min_value=0.0, value=0.0, step=0.25
        )
        max_cands = c5.number_input("Max candidates", min_value=1, max_value=100, value=20, step=1)
        run_scan = st.form_submit_button((
            ":material/search: Scan markets (closed candles)"
        ), type="primary")

    st.caption(
        "Quality score (0–100) is a deterministic heuristic derived from strategy signal strength, "
        "market-regime alignment, and indicator confluence — not a calibrated probability of "
        "profit."
    )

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
            with st.spinner("Scanning configured markets on closed candles…"):
                res = api_post("/opportunities/scan-strategies", payload)
            if not _render_error(res, title="Strategy scan failed"):
                st.session_state["p13_last_scan"] = res
                st.session_state["p13_last_scan_at"] = _now_utc_label()

    scan = st.session_state.get("p13_last_scan")
    if not isinstance(scan, dict):
        st.info(
            "Run a closed-candle scan above to rank opportunities across configured markets "
            "and inspect full evidence and rejection reasons.",
            title="Ready to scan",
            icon=":material/radar:",
        )
        return

    candidates = scan.get("candidates") or []
    rejected = scan.get("rejected") or scan.get("rejected_candidates") or []

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Qualified", f"{len(candidates):,}", border=True)
    k2.metric("Rejected", f"{len(rejected):,}", border=True)
    k3.metric((
        "Symbols scanned"
    ), format_optional_metric(scan.get("symbols_scanned"), kind="int"), border=True)
    k4.metric("Last scan", st.session_state.get("p13_last_scan_at", "—"), border=True)

    tab_qual, tab_rej = st.tabs([f"Qualified ({len(candidates)})", f"Rejected ({len(rejected)})"])

    with tab_qual:
        if not candidates:
            st.info("No opportunities met the configured quality filters.")
        else:
            rows = []
            for i, c in enumerate(candidates):
                targets = c.get("targets") or c.get("take_profit_levels") or []
                t1_px = (
                    targets[0].get("price")
                    if (targets and isinstance(targets[0], dict))
                    else (targets[0] if targets else c.get("take_profit"))
                )
                rows.append(
                    {
                        "Rank": i + 1,
                        "Symbol": c.get("symbol"),
                        "Market": c.get("market"),
                        "Direction": str(c.get("direction") or "").upper(),
                        "Strategy": c.get("strategy_name") or c.get("strategy"),
                        "TF": c.get("timeframe"),
                        "Entry": format_optional_metric(c.get("entry_price"), decimals=4),
                        "Stop": format_optional_metric(
                            c.get("stop_loss_price") or c.get("stop_loss"), decimals=4
                        ),
                        "Target 1": format_optional_metric(t1_px, decimals=4),
                        "R:R": format_optional_metric(
                            c.get("reward_risk") or c.get("risk_reward"), decimals=2
                        ),
                        "Score": format_optional_metric(
                            c.get("score") or c.get("quality_score"), decimals=1
                        ),
                        "Regime": c.get("regime") or c.get("market_trend") or "Unknown",
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                alt="Ranked qualified opportunities",
            )

            labels = [
                f"#{i + 1} · {c.get('symbol')} {str(c.get('direction') or '').upper()} · "
                f"{c.get('strategy_name') or c.get('strategy')} ({c.get('timeframe')})"
                for i, c in enumerate(candidates)
            ]
            idx = st.selectbox(
                "Inspect opportunity",
                options=list(range(len(candidates))),
                format_func=lambda i: labels[i],
                key="ws_scan_inspect_idx",
            )
            chosen = candidates[idx]
            with st.container(border=True):
                direction = str(chosen.get("direction") or "").upper()
                dir_color = "green" if "LONG" in direction or "BUY" in direction else "red"
                st.markdown(
                    f"### {chosen.get('symbol')}  {_badge(direction, dir_color)}  "
                    f"{_badge(str(chosen.get('timeframe') or ''), 'blue')}  "
                    f"{_badge(str(chosen.get(
                        'strategy_name'
                    ) or chosen.get('strategy') or ''), 'gray')}"
                )
                entry_zone = chosen.get("entry_zone")
                entry_txt = (
                    f"{entry_zone}"
                    if entry_zone
                    else format_optional_metric(chosen.get("entry_price"), decimals=4)
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Entry / zone", entry_txt, border=True)
                m2.metric(
                    "Stop-loss",
                    format_optional_metric(
                        chosen.get("stop_loss_price") or chosen.get("stop_loss"), decimals=4
                    ),
                    border=True,
                )
                m3.metric(
                    "R:R",
                    format_optional_metric(
                        chosen.get("reward_risk") or chosen.get("risk_reward"), decimals=2
                    ),
                    border=True,
                )
                m4.metric(
                    "Score (0–100)",
                    format_optional_metric(
                        chosen.get("score") or chosen.get("quality_score"), decimals=1
                    ),
                    border=True,
                )

                ev = chosen.get("evidence") or chosen.get("reasons") or []
                if ev:
                    st.markdown("**Supporting evidence**")
                    if isinstance(ev, list):
                        for item in ev:
                            st.markdown(f"- {item}")
                    else:
                        st.write(ev)

                warns = chosen.get("warnings") or chosen.get("risk_warnings") or []
                if warns:
                    st.warning("; ".join(str(w) for w in warns), title="Risk warnings")

                a1, a2, a3 = st.columns(3)
                if a1.button(
                    ":material/fact_check: Stage to Trade Setup",
                    type="primary",
                    width="stretch",
                    key="ws_scan_to_setup",
                ):
                    st.session_state["selected_opportunity"] = chosen
                    if navigate_to:
                        navigate_to("Trade Setup")
                    else:
                        st.success("Staged for Trade Setup.")
                if a2.button(
                    ":material/groups: Send to AI Committee", width="stretch", key="ws_scan_to_ai"
                ):
                    st.session_state["selected_opportunity"] = chosen
                    if navigate_to:
                        navigate_to("AI Committee")
                    else:
                        st.success("Staged for AI Committee.")
                if a3.button(
                    ":material/candlestick_chart: View chart",
                    width="stretch",
                    key="ws_scan_to_chart",
                ):
                    st.session_state["ws_term_symbol"] = chosen.get("symbol")
                    st.session_state["ws_term_tf"] = chosen.get("timeframe") or "1h"
                    if navigate_to:
                        navigate_to("Market Terminal")

                raw_exp = st.expander("Raw candidate payload", on_change="rerun")
                if raw_exp.open:
                    st.json(chosen)

    with tab_rej:
        if not rejected:
            st.info("No rejected candidates in this scan.")
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Symbol": r.get("symbol"),
                            "Strategy": r.get("strategy_name") or r.get("strategy"),
                            "Timeframe": r.get("timeframe"),
                            "Reason": r.get("reason") or r.get("rejection_reason") or "Filtered",
                        }
                        for r in rejected
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Rejected scanner candidates with reasons",
            )


# ---------------------------------------------------------------------------
# D. AI Committee
# ---------------------------------------------------------------------------


def render_ai_committee_ws(
    api_get: ApiGet,
    api_post: ApiPost,
    navigate_to: NavigateFn | None = None,
) -> None:
    """Multi-agent advisory analysis with visual vote breakdown and expandable reasoning."""
    st.caption(
        "Advisory four-agent review only. Model-reported confidence is **self-assessed** (not "
        "calibrated). "
        "Missing or failed agents are never silently treated as HOLD. Deterministic risk retains "
        "final veto."
    )

    tab_review, tab_traces, tab_bench = st.tabs(
        ["Committee decision", "Agent reasoning traces", "Persisted benchmarks"]
    )

    with tab_review:
        staged = st.session_state.get("selected_opportunity")
        if isinstance(staged, dict) and staged.get("symbol"):
            with st.container(border=True):
                c1, c2 = st.columns([3, 1.5], vertical_alignment="center")
                c1.markdown(
                    f"**Staged opportunity:** `{staged.get('symbol')}` · "
                    f"{_badge(str(staged.get('direction') or 'LONG').upper(), 'blue')} · "
                    f"`{staged.get('timeframe') or '1d'}`"
                )
                if c2.button(
                    ":material/psychology: Run 4-agent review",
                    type="primary",
                    width="stretch",
                    key="ws_ai_run",
                ):
                    with st.spinner("Querying four advisory AI agents…"):
                        plan = api_post(
                            "/trade-plans/validate",
                            {
                                "symbol": staged.get("symbol"),
                                "market": staged.get("market") or "us_equity",
                                "direction": str(staged.get("direction") or "LONG").upper(),
                                "timeframe": staged.get("timeframe") or "1h",
                                "strategy_name": staged.get("strategy_name")
                                or staged.get("strategy"),
                                "entry_price": safe_float(staged.get("entry_price")),
                                "stop_loss_price": safe_float(
                                    staged.get("stop_loss_price") or staged.get("stop_loss")
                                ),
                                "run_committee": True,
                            },
                        )
                    if not _render_error(plan, title="Committee review failed"):
                        st.session_state["p13_latest_validated_plan"] = plan
                        st.success("Advisory committee review completed.")

        latest_plan = st.session_state.get("p13_latest_validated_plan")
        comm = latest_plan.get("committee") if isinstance(latest_plan, dict) else None

        if not isinstance(comm, dict):
            st.info(
                "Stage an opportunity from **Opportunity Scanner** (or run validation with AI "
                "committee enabled "
                "in **Trade Setup**) to view individual agent opinions, disagreements, and voting "
                "charts.",
                title="No active committee review",
                icon=":material/groups:",
            )
        else:
            verdict = str(comm.get("verdict") or "INSUFFICIENT_DATA").upper()
            v_color = "green" if "BUY" in verdict else ("red" if "SELL" in verdict else "orange")
            plan_sym = latest_plan.get("symbol", "—") if isinstance(latest_plan, dict) else "—"
            st.markdown(
                f"### {plan_sym}  {_badge(verdict, v_color)}  "
                f"{_badge('ADVISORY ONLY', 'gray')}"
            )
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Combined verdict", verdict, border=True)
            k2.metric(
                "Self-assessed conf.",
                format_optional_metric(comm.get("confidence"), decimals=2),
                border=True,
            )
            k3.metric(
                "Valid agents",
                format_optional_metric(comm.get("valid_agent_count"), kind="int"),
                border=True,
            )
            k4.metric("Failed agents", format_optional_metric(comm.get(
                "failed_agent_count"
            ), kind="int"), border=True)

            if comm.get("disagreement_detected"):
                st.warning(
                    str(
                        comm.get("disagreement_summary")
                        or "Agents expressed conflicting directional views."
                    ),
                    title="Agent disagreement",
                    icon=":material/compare_arrows:",
                )
            if comm.get("failed_agents"):
                st.error(
                    f"Unavailable / failed agents: {', '.join(str(a) for a in comm[(
                        'failed_agents'
                    )])}",
                    title="Provider errors",
                )

            opinions = comm.get("opinions") or []
            if opinions:
                vote_opt = build_committee_votes_option(opinions)
                if vote_opt:
                    with st.container(border=True):
                        st.caption("Directional votes & self-assessed confidence (%)")
                        st.echarts_chart(
                            vote_opt,
                            height=220,
                            alt="Committee agent directional votes and self-assessed confidence",
                        )

                cols = st.columns(min(4, max(1, len(opinions))))
                for idx, op in enumerate(opinions):
                    with cols[idx % len(cols)]:
                        with st.container(border=True, height="stretch"):
                            name = str(op.get("agent_name") or op.get("role") or f"Agent {idx + 1}")
                            op_v = str(op.get("verdict") or "INSUFFICIENT_DATA").upper()
                            oc = "green" if "BUY" in op_v else ("red" if "SELL" in op_v else (
                                "orange"
                            ))
                            st.markdown(f"**{name}**")
                            st.markdown(_badge(op_v, oc))
                            st.caption(
                                f"Conf (self-assessed): `{format_optional_metric(op.get(
                                    'confidence'
                                ), decimals=2)}`  \n"
                                f"Provider: `{op.get(
                                    'provider_used'
                                ) or op.get('provider') or 'unavailable'}` / "
                                f"`{op.get('model_used') or op.get('model') or 'unavailable'}`"
                            )
                            if op.get("used_fallback") or op.get("fallback_used"):
                                st.badge("Fallback model", color="orange")
                            if op.get("error"):
                                st.error(str(op["error"]))
                            else:
                                exp = st.expander("Reasoning & risks", on_change="rerun")
                                if exp.open:
                                    st.write(str(op.get("reasoning") or "No reasoning provided."))
                                    ev = op.get("evidence") or op.get("supporting_evidence") or []
                                    if ev:
                                        st.markdown((
                                            "**Evidence:** "
                                        ) + "; ".join(str(x) for x in ev))
                                    risks = op.get("risks") or op.get("risk_factors") or []
                                    if risks:
                                        st.markdown((
                                            "**Risks:** "
                                        ) + "; ".join(str(x) for x in risks))

            if navigate_to is not None:
                if st.button(":material/fact_check: Review in Trade Setup", key="ws_ai_to_setup"):
                    navigate_to("Trade Setup")

    with tab_traces:
        agents = api_get("/agents")
        if isinstance(agents, list) and agents:
            st.caption(f"{len(agents)} registered agent(s)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Agent": a.get("name"),
                            "Type": a.get("type"),
                            "Channel": (a.get("capabilities") or {}).get("llm_channel", "—"),
                            "Enabled": "Yes" if a.get("enabled") else "No",
                        }
                        for a in agents
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Registered AI agents",
            )
        f1, f2, f3 = st.columns([2, 2, 1])
        sym_f = f1.text_input("Filter symbol", "", key="ws_ai_sym_f").strip().upper()
        agent_names = sorted({a.get(
            "name"
        ) for a in (agents if isinstance(agents, list) else []) if a.get("name")})
        ag_f = f2.selectbox("Filter agent", ["(all)", *agent_names], key="ws_ai_ag_f")
        lim = f3.slider("Limit", 10, 200, 50, 10, key="ws_ai_lim")
        params: dict[str, Any] = {"limit": lim}
        if sym_f:
            params["symbol"] = sym_f
        if ag_f != "(all)":
            params["agent"] = ag_f
        traces = api_get("/agents/reasoning", **params)
        if not _render_error(traces, title="Reasoning traces unavailable"):
            if isinstance(traces, list) and traces:
                counts = Counter(str(t.get("direction") or "unknown") for t in traces)
                df_dist = pd.DataFrame(
                    {"direction": list(counts.keys()), "count": list(counts.values())}
                )
                st.echarts_chart(
                    {
                        "animation": False,
                        "backgroundColor": "transparent",
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 48, "right": 16, "top": 20, "bottom": 28},
                        "xAxis": {"type": "category", "axisLabel": {"color": "#94A3B8"}},
                        "yAxis": {
                            "type": "value",
                            "splitLine": {"lineStyle": {"color": "#1E293B"}},
                            "axisLabel": {"color": "#94A3B8"},
                        },
                        "dataset": {"source": df_dist},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "direction", "y": "count"},
                                "itemStyle": {"color": "#3B82F6"},
                            }
                        ],
                    },
                    height=180,
                    alt="Distribution of agent signal directions",
                )
                for entry in reversed(traces[-lim:]):
                    d_str = str(entry.get("direction") or "hold").upper()
                    d_col = "green" if "BUY" in d_str else ("red" if "SELL" in d_str else "gray")
                    exp_t = st.expander(
                        f"{_ts_short(entry.get('timestamp'))} · {entry.get('symbol')} · {d_str} · "
                        f"{entry.get('agent_name')} (conf "
                        f"{format_optional_metric(entry.get('confidence'), decimals=2)})",
                        on_change="rerun",
                    )
                    if exp_t.open:
                        st.markdown(_badge(d_str, d_col))
                        st.write(entry.get("reasoning", "(no reasoning recorded)"))
            else:
                st.info("No agent reasoning traces recorded yet.")

    with tab_bench:
        evals = api_get("/agents/committee/evaluations", limit=20)
        if not _render_error(evals, title="Committee benchmarks unavailable"):
            if isinstance(evals, list) and evals:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Profile": e.get("profile_name"),
                                "Data origin": e.get("data_origin"),
                                "Cases": e.get("cases_evaluated")
                                or len(e.get("case_results") or []),
                                "Agreement": format_optional_metric(
                                    e.get("agreement_rate"), kind="percent"
                                ),
                                "Errors": format_optional_metric(e.get("total_errors"), kind="int"),
                                "Created": _ts_short(e.get("created_at") or e.get("evaluated_at")),
                            }
                            for e in evals
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Persisted AI committee benchmark evaluations",
                )
            else:
                st.info("No persisted committee benchmarks yet.")


# ---------------------------------------------------------------------------
# E. Strategy Lab (Backtest, Compare, Robustness/OOS/WF, Strategy Configs)
# ---------------------------------------------------------------------------


def render_strategy_lab_ws(
    api_get: ApiGet,
    api_post: ApiPost,
    api_delete: ApiDelete | None = None,
) -> None:
    """Unified strategy research lab: Backtesting, Comparisons, Robustness/OOS/WF, and Configs."""
    tab_bt, tab_cmp, tab_rob, tab_cfg = st.tabs(
        ["Backtest lab", "Compare strategies", "Robustness & OOS", "Strategy configs"]
    )

    strategies = api_get("/strategies")
    strat_list = strategies if isinstance(strategies, list) else []
    strat_types = sorted({str(s.get(
        "strategy_type"
    )) for s in strat_list if s.get("strategy_type")})

    # --- Backtest Lab ---
    with tab_bt:
        with st.form("ws_bt_form", border=True):
            c1, c2, c3, c4 = st.columns(4)
            bt_sym = c1.text_input("Symbol", "AAPL", key="ws_bt_sym")
            bt_tf = c2.selectbox("Timeframe", ["1d", "4h", "1h", "1wk"], key="ws_bt_tf")
            bt_days = c3.number_input(
                "Days back", min_value=30, max_value=3650, value=365, step=30, key="ws_bt_days"
            )
            bt_cap = c4.number_input((
                "Initial capital ($)"
            ), min_value=1000.0, value=100_000.0, step=5000.0, key="ws_bt_cap")
            c5, c6, c7 = st.columns(3)
            comm_bps = c5.slider("Commission (bps)", 0, 200, 10, key="ws_bt_comm")
            slip_bps = c6.slider("Slippage (bps)", 0, 200, 10, key="ws_bt_slip")
            bt_yaml = c7.text_input("Strategy YAML path (optional)", "", key="ws_bt_yaml")
            run_bt = st.form_submit_button(":material/play_arrow: Run backtest", type="primary")

        if run_bt:
            with st.spinner(f"Running backtest for {bt_sym.upper()} ({bt_tf})…"):
                res = api_post(
                    "/backtest/run",
                    {
                        "symbol": bt_sym.strip().upper(),
                        "timeframe": bt_tf,
                        "days": int(bt_days),
                        "initial_capital": float(bt_cap),
                        "commission_pct": comm_bps / 10_000.0,
                        "slippage_pct": slip_bps / 10_000.0,
                        "strategy_yaml": bt_yaml.strip() or None,
                    },
                )
            if not _render_error(res, title="Backtest failed"):
                st.session_state["ws_bt_last"] = res

        bt_last = st.session_state.get("ws_bt_last")
        if isinstance(bt_last, dict):
            _render_backtest_metrics_panel(bt_last, title_prefix=(
                "Latest backtest result (historical simulation)"
            ))

        saved_bt = api_get("/backtest")
        if isinstance(saved_bt, dict) and saved_bt:
            st.caption(f"{len(saved_bt)} saved backtest run(s)")
            for name in saved_bt:
                exp_b = st.expander(f"Saved: {name}", on_change="rerun")
                if exp_b.open:
                    _render_backtest_metrics_panel(saved_bt[name])

    # --- Compare Strategies (Phase 10 /evaluations) ---
    with tab_cmp:
        st.caption(
            "Evaluates multiple Phase 4 strategies on identical historical data, timeframe, and "
            "cost assumptions."
        )
        if not strat_types:
            st.info("No registered Phase 4 strategies returned by backend.")
        else:
            with st.form("ws_cmp_form", border=True):
                c1, c2, c3 = st.columns([2, 1, 1])
                cmp_strats = c1.multiselect((
                    "Strategies to compare"
                ), options=strat_types, default=strat_types[:2])
                cmp_sym = c2.text_input("Instrument", "AAPL", key="ws_cmp_sym")
                cmp_tf = c3.selectbox("Timeframe", ["1d", "1h", "4h"], key="ws_cmp_tf")
                c4, c5 = st.columns(2)
                cmp_days = c4.number_input(
                    "Lookback days",
                    min_value=60,
                    max_value=3650,
                    value=365,
                    step=30,
                    key="ws_cmp_days",
                )
                cmp_cap = c5.number_input(
                    "Starting capital ($)",
                    min_value=1000.0,
                    value=100_000.0,
                    step=5000.0,
                    key="ws_cmp_cap",
                )
                run_cmp = st.form_submit_button((
                    ":material/compare: Run strategy comparison"
                ), type="primary")

            if run_cmp:
                if len(cmp_strats) < 2:
                    st.warning("Select at least two strategies to compare.")
                else:
                    payload = {
                        "strategies": [
                            {"strategy_type": st_name, "name": st_name, "timeframe": cmp_tf}
                            for st_name in cmp_strats
                        ],
                        "instruments": [cmp_sym.strip().upper()],
                        "timeframes": [cmp_tf],
                        "days": int(cmp_days),
                        "cost_config": {"initial_capital": float(cmp_cap)},
                    }
                    with st.spinner("Comparing strategies on identical dataset…"):
                        cmp_res = api_post("/evaluations/compare", payload)
                    if not _render_error(cmp_res, title="Comparison failed"):
                        st.session_state["ws_cmp_last"] = cmp_res

        cmp_last = st.session_state.get("ws_cmp_last")
        if isinstance(cmp_last, dict):
            entries = cmp_last.get("rankings") or cmp_last.get("evaluations") or []
            if entries:
                rows = []
                eq_map: dict[str, list[float]] = {}
                for e in entries:
                    m = e.get("metrics") or {}
                    label = str(e.get("strategy_name") or e.get("strategy_type") or "?")
                    rows.append(
                        {
                            "Rank": e.get("rank"),
                            "Strategy": label,
                            "Return %": _fmt_metric_plain(m.get("total_return_pct"), "%"),
                            "Sharpe": _fmt_metric_plain(m.get("sharpe_ratio")),
                            "Profit factor": _fmt_metric_plain(m.get("profit_factor")),
                            "Max DD %": _fmt_metric_plain(m.get("max_drawdown_pct"), "%"),
                            "Win rate": _fmt_metric_plain(m.get("win_rate_pct"), "%", 1),
                            "Trades": m.get("total_trades"),
                            "Sample OK": "Yes" if e.get("sample_size_sufficient", True) else "Low",
                        }
                    )
                    eq_curve = e.get("equity_curve") or []
                    if eq_curve:
                        eq_map[label] = eq_curve
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, alt=(
                    "Multi-strategy comparison ranking"
                ))
                if eq_map:
                    st.echarts_chart(
                        build_series_comparison_option(eq_map),
                        height=300,
                        alt="Strategy comparison equity curves",
                    )

        persisted_cmp = api_get("/evaluations/comparisons", limit=15)
        if isinstance(persisted_cmp, list) and persisted_cmp:
            st.caption(f"{len(persisted_cmp)} persisted comparison report(s)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": r.get("comparison_id"),
                            "Created": _ts_short(r.get("created_at")),
                            "Winner": r.get("top_strategy") or r.get("winner") or "—",
                            "Strategies": len(r.get("evaluations") or r.get("rankings") or []),
                        }
                        for r in persisted_cmp
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Persisted strategy comparisons",
            )

    # --- Robustness & Out-of-Sample / Walk-Forward (Phase 11 /robustness) ---
    with tab_rob:
        st.caption(
            "Clearly distinguishes **In-Sample (IS)**, **Out-of-Sample (OOS)**, and **Walk-Forward "
            "(WF)** results "
            "to surface overfitting and cost fragility."
        )
        if not strat_types:
            st.info("No registered strategies available.")
        else:
            with st.form("ws_rob_form", border=True):
                c1, c2, c3, c4 = st.columns(4)
                r_strat = c1.selectbox("Strategy", options=strat_types, key="ws_rob_strat")
                r_sym = c2.text_input("Symbol", "AAPL", key="ws_rob_sym")
                r_tf = c3.selectbox("Timeframe", ["1d", "1h", "4h"], key="ws_rob_tf")
                r_days = c4.number_input(
                    "Days back",
                    min_value=120,
                    max_value=3650,
                    value=730,
                    step=30,
                    key="ws_rob_days",
                )
                b1, b2 = st.columns(2)
                btn_isoos = b1.form_submit_button(
                    ":material/verified: Run IS/OOS robustness check", type="primary"
                )
                btn_wf = b2.form_submit_button(
                    ":material/view_timeline: Run walk-forward validation"
                )

            req_base = {
                "strategy": {"strategy_type": r_strat, "name": r_strat, "timeframe": r_tf},
                "symbol": r_sym.strip().upper(),
                "timeframe": r_tf,
                "days": int(r_days),
            }
            if btn_isoos:
                with st.spinner(
                    "Running chronological IS/OOS robustness & cost-stress evaluation…"
                ):
                    rr = api_post("/robustness/evaluate", req_base)
                if not _render_error(rr, title="Robustness evaluation failed"):
                    st.session_state["ws_rob_last"] = rr
            if btn_wf:
                with st.spinner("Running chronological walk-forward windows…"):
                    rr = api_post("/robustness/walk-forward", req_base)
                if not _render_error(rr, title="Walk-forward failed"):
                    st.session_state["ws_rob_last"] = rr

        rob = st.session_state.get("ws_rob_last")
        if isinstance(rob, dict):
            verdict = str(rob.get("verdict") or "insufficient_data").upper()
            v_col = (
                "green" if verdict == "ROBUST" else ("orange" if verdict == "MODERATE" else "red")
            )
            st.markdown(f"### Verdict: {_badge(verdict, v_col)}  `{rob.get(
                'strategy_name'
            )}` on `{rob.get('symbol')}` (`{rob.get('timeframe')}`)")
            for reason in (rob.get("verdict_reasons") or []):
                st.caption(f"- {reason}")

            # Separate IS vs OOS clearly
            is_oos = rob.get("in_sample_out_of_sample") or rob.get("is_oos")
            if isinstance(is_oos, dict):
                is_m = (is_oos.get("in_sample") or {}).get("metrics") or {}
                oos_m = (is_oos.get("out_of_sample") or {}).get("metrics") or {}
                col_is, col_oos = st.columns(2)
                with col_is:
                    with st.container(border=True):
                        st.markdown(
                            f"{_badge('IN-SAMPLE (IS)', 'blue')}  "
                            f"`{is_oos.get('is_start', '')[:10]} → {is_oos.get('is_end', '')[:10]}`"
                        )
                        st.metric("IS return", _fmt_metric_plain(is_m.get("total_return_pct"), "%"))
                        st.metric("IS Sharpe", _fmt_metric_plain(is_m.get("sharpe_ratio")))
                        st.metric("IS Profit factor", _fmt_metric_plain(is_m.get("profit_factor")))
                        st.metric("IS Trades", str(is_m.get("total_trades", "—")))
                with col_oos:
                    with st.container(border=True):
                        st.markdown(
                            f"{_badge('OUT-OF-SAMPLE (OOS)', 'green')}  "
                            f"`{is_oos.get('oos_start', '')[:10]} → "
                            f"{is_oos.get('oos_end', '')[:10]}`"
                        )
                        st.metric(
                            "OOS return", _fmt_metric_plain(oos_m.get("total_return_pct"), "%")
                        )
                        st.metric("OOS Sharpe", _fmt_metric_plain(oos_m.get("sharpe_ratio")))
                        st.metric((
                            "OOS Profit factor"
                        ), _fmt_metric_plain(oos_m.get("profit_factor")))
                        st.metric("OOS Trades", str(oos_m.get("total_trades", "—")))

            wf = rob.get("walk_forward")
            if isinstance(wf, dict) and wf.get("windows"):
                st.markdown(
                    f"**{_badge('WALK-FORWARD (WF)', 'violet')}  {wf.get('completed_windows', 0)} "
                    f"window(s) · consistency: `{wf.get('window_consistency_label', '—')}`**"
                )
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Window": i + 1,
                                "Train": f"{str(w.get((
                                    'train_start'
                                ), ''))[:10]} → {str(w.get('train_end', ''))[:10]}",
                                "Test (OOS)": (
                                    f"{str(w.get('test_start', ''))[:10]} → "
                                    f"{str(w.get('test_end', ''))[:10]}"
                                ),
                                "OOS Return %": _fmt_metric_plain(
                                    (w.get("test_metrics") or {}).get("total_return_pct"), "%"
                                ),
                                "OOS Trades": (w.get("test_metrics") or {}).get("total_trades"),
                            }
                            for i, w in enumerate(wf["windows"])
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Walk-forward validation windows",
                )

            if rob.get("warnings"):
                st.warning("; ".join(str(w) for w in rob["warnings"]), title="Statistical warnings")

        persisted_rob = api_get("/robustness", limit=15)
        if isinstance(persisted_rob, list) and persisted_rob:
            st.caption(f"{len(persisted_rob)} persisted robustness report(s)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": r.get("report_id"),
                            "Strategy": r.get("strategy_name"),
                            "Symbol": r.get("symbol"),
                            "TF": r.get("timeframe"),
                            "Verdict": r.get("verdict"),
                            "Created": _ts_short(r.get("created_at")),
                        }
                        for r in persisted_rob
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Persisted robustness reports",
            )

    # --- Strategy Configs (Phase 4 Registry) ---
    with tab_cfg:
        if not strat_list:
            st.info("No registered strategies returned by backend.")
            return
        by_type = {str(s.get("strategy_type")): s for s in strat_list}
        selected_type = st.selectbox(
            "Built-in strategy",
            options=sorted(by_type.keys()),
            format_func=lambda k: (
                f"{k} — {by_type[k].get('description') or by_type[k].get('class_name')}"
            ),
            key="ws_strat_select",
        )
        meta = by_type[selected_type]
        defaults = dict(meta.get("default_params") or {})
        schema = dict(meta.get("parameter_schema") or {})
        edited_params: dict[str, Any] = {}
        with st.form("ws_strat_cfg_form", border=True):
            c1, c2, c3 = st.columns([2, 1, 1])
            cfg_name = c1.text_input("Configuration name", value=f"{selected_type}_custom")
            cfg_tf = c2.selectbox("Timeframe", ["15m", "1h", "4h", "1d"], index=3)
            cfg_htf = c3.selectbox("Higher TF", ["", "1h", "4h", "1d", "1w"], index=0)
            c4, c5, c6 = st.columns(3)
            allow_long = c4.checkbox("Allow long", value=True)
            allow_short = c5.checkbox("Allow short", value=True)
            cfg_enabled = c6.checkbox("Enabled", value=True)

            p_cols = st.columns(3)
            for idx, (pname, default_val) in enumerate(defaults.items()):
                col = p_cols[idx % 3]
                ptype = (schema.get(pname) or {}).get("type", "string")
                if ptype == "boolean":
                    edited_params[pname] = col.checkbox(
                        pname, value=bool(default_val), key=f"ws_p_{selected_type}_{pname}"
                    )
                elif ptype == "integer":
                    edited_params[pname] = int(
                        col.number_input(
                            pname,
                            value=int(default_val),
                            step=1,
                            key=f"ws_p_{selected_type}_{pname}",
                        )
                    )
                elif ptype == "number":
                    edited_params[pname] = float(
                        col.number_input(
                            pname,
                            value=float(default_val),
                            step=0.1,
                            format="%.4f",
                            key=f"ws_p_{selected_type}_{pname}",
                        )
                    )
                else:
                    edited_params[pname] = col.text_input(pname, value=str(default_val), key=(
                        f"ws_p_{selected_type}_{pname}"
                    ))

            b1, b2, b3 = st.columns(3)
            btn_val = b1.form_submit_button(":material/check: Validate")
            btn_exp = b2.form_submit_button(":material/download: Export YAML")
            btn_save = b3.form_submit_button(":material/save: Save config", type="primary")

        if btn_val:
            v = api_post((
                "/strategies/validate"
            ), {"strategy_type": selected_type, "params": edited_params})
            if not _render_error(v):
                if v.get("valid"):
                    st.success("Parameters valid.")
                else:
                    st.error("; ".join(str(e) for e in (v.get("errors") or [])))
        if btn_exp:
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
            if not _render_error(exp):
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
            if not _render_error(saved):
                st.success(f"Saved `{saved.get('config_id')}` ({saved.get('name')}).")

        configs = api_get("/strategies/configs")
        if isinstance(configs, list) and configs:
            st.markdown("**Saved configurations**")
            for rec in configs:
                cid = str(rec.get("config_id"))
                with st.container(border=True):
                    c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
                    state_badge = (
                        _badge("ENABLED", "green")
                        if rec.get("enabled")
                        else _badge("DISABLED", "gray")
                    )
                    c1.markdown(f"**{rec.get('name')}** · `{rec.get(
                        'strategy_type'
                    )}` · `{rec.get('timeframe')}`  {state_badge}")
                    c1.caption(f"ID: `{cid}` · Params: `{rec.get('params')}`")
                    next_state = not bool(rec.get("enabled"))
                    if c2.button(
                        "Disable" if rec.get("enabled") else "Enable",
                        key=f"ws_tog_{cid}",
                        width="stretch",
                    ):
                        r_tog = api_post((
                            f"/strategies/configs/{cid}/toggle"
                        ), {"enabled": next_state})
                        if not _render_error(r_tog):
                            st.rerun()
                    if api_delete is not None and c3.button(
                        "Delete", key=f"ws_del_{cid}", width="stretch"
                    ):
                        r_del = api_delete(f"/strategies/configs/{cid}")
                        if not _render_error(r_del):
                            st.rerun()


# ---------------------------------------------------------------------------
# F. Trade Setup (Proposed Plan + Chart Levels + Deterministic Risk Preview)
# ---------------------------------------------------------------------------


def render_trade_setup_ws(
    api_get: ApiGet,
    api_post: ApiPost,
    navigate_to: NavigateFn | None = None,
) -> None:
    """Validated trade setup builder with Entry/SL/TP chart lines and manual approval handoff."""
    st.warning(
        "**PROPOSED TRADE SETUP — NOT AN EXECUTED ORDER.** "
        "Staging a valid plan creates a `pending_approval` ticket only; explicit manual approval "
        "and "
        "fresh Phase 9 risk revalidation are required in **Paper Trading**.",
        title="Proposed setup only",
        icon=":material/info:",
    )

    prov_health = api_get("/health/providers")
    rt_init = _is_runtime_initialized(prov_health)
    staged = st.session_state.get("selected_opportunity") or {}

    with st.form("ws_validate_plan_form", border=True):
        c1, c2, c3, c4 = st.columns(4)
        sym = c1.text_input("Symbol", value=str(staged.get("symbol") or "AAPL"))
        mkts = ["us_equity", "india_equity", "india_fno", "forex", "precious_metals", "crypto"]
        mkt_default = str(staged.get("market") or "us_equity")
        market = c2.selectbox((
            "Market"
        ), options=mkts, index=mkts.index(mkt_default) if mkt_default in mkts else 0)
        direction = c3.segmented_control(
            "Direction",
            options=["LONG", "SHORT"],
            default="SHORT" if str(staged.get("direction") or "").upper() == "SHORT" else "LONG",
        ) or "LONG"
        tfs = ["15m", "1h", "4h", "1d"]
        tf_default = str(staged.get("timeframe") or "1d")
        timeframe = c4.selectbox(
            "Timeframe", options=tfs, index=tfs.index(tf_default) if tf_default in tfs else 3
        )
        c5, c6, c7 = st.columns(3)
        entry_px = c5.number_input(
            "Entry price (0 = latest close)",
            min_value=0.0,
            value=float(safe_float(staged.get("entry_price")) or 0.0),
            step=0.5,
        )
        stop_px = c6.number_input(
            "Stop-loss price (0 = derive structurally)",
            min_value=0.0,
            value=float(
                safe_float(staged.get("stop_loss_price") or staged.get("stop_loss")) or 0.0
            ),
            step=0.5,
        )
        port_val = c7.number_input(
            "Portfolio equity override (0 = omit)", min_value=0.0, value=0.0, step=1000.0
        )
        run_comm = st.checkbox("Include advisory 4-agent AI committee review", value=False)
        submit_val = st.form_submit_button((
            ":material/verified: Validate trade setup"
        ), type="primary")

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
        with st.spinner("Validating setup against closed candles & market structure…"):
            res = api_post("/trade-plans/validate", payload)
        if not _render_error(res, title="Validation failed"):
            st.session_state["p13_latest_validated_plan"] = res

    plans = api_get("/trade-plans/validations", limit=30)
    if _render_error(plans, title="Validated setups unavailable"):
        return
    if not isinstance(plans, list) or not plans:
        st.info(
            "No validated trade plans stored yet. Validate a setup above to inspect levels on the "
            "chart."
        )
        return

    labels = [
        f"{p.get('plan_id')} · {p.get('status')} · {p.get(
            'direction'
        )} {p.get('symbol')} ({p.get('timeframe')})"
        for p in plans
    ]
    sel_idx = st.selectbox(
        "Select validated setup",
        options=list(range(len(plans))),
        format_func=lambda i: labels[i],
        key="ws_ts_plan_idx",
    )
    plan = plans[sel_idx]
    status = str(plan.get("status") or "INVALID").upper()
    s_color = "green" if status == "VALID" else ("orange" if status == "NEEDS_REVIEW" else "red")

    stop_info = plan.get("stop_loss") or {}
    cost_info = plan.get("cost_estimate") or {}
    sizing = plan.get("position_sizing") or {}
    targets = plan.get("targets") or []

    entry_val = safe_float(plan.get("entry_price"))
    stop_val = safe_float(stop_info.get("stop_loss_price"))
    est_qty = safe_float(sizing.get("estimated_quantity"))
    max_risk = (
        abs(entry_val - stop_val) * est_qty
        if (entry_val is not None and stop_val is not None and est_qty is not None)
        else None
    )
    best_rr = max(
        (
            safe_float(t.get("net_rr")) or safe_float(t.get("gross_rr")) or 0.0
            for t in targets
            if isinstance(t, dict)
        ),
        default=None,
    )

    st.markdown(
        f"### {plan.get('symbol')} · {plan.get('direction')} ({plan.get('timeframe')})  "
        f"{_badge(status, s_color)}  {_badge('NOT EXECUTED', 'gray')}"
    )
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Entry", format_optional_metric(entry_val, decimals=4), border=True)
    k2.metric("Stop-loss", format_optional_metric(stop_val, decimals=4), border=True)
    k3.metric("Best R:R", format_optional_metric(best_rr, decimals=2), border=True)
    k4.metric(
        "Est. quantity",
        format_optional_metric(sizing.get("estimated_quantity"), decimals=4),
        border=True,
    )
    k5.metric("Max risk (est.)", format_optional_metric(max_risk, kind="money"), border=True)
    k6.metric("Est. costs", format_optional_metric(cost_info.get(
        "estimated_total_cost"
    ), kind="money"), border=True)

    # Interactive supporting chart WITH Entry / Stop / Target lines!
    c_chart, c_det = st.columns([2.1, 1.3])
    with c_chart:
        with st.container(border=True):
            _section_header("Setup levels on chart", (
                "Entry, structural stop-loss, and targets overlaid on real OHLCV candles"
            ), icon=":material/candlestick_chart:")
            p_sym = str(plan.get("symbol") or "AAPL")
            p_tf = str(plan.get("timeframe") or "1d")
            raw_b, is_sa = _fetch_bars_with_standalone_fallback(
                api_get,
                p_sym,
                p_tf,
                TIMEFRAME_DEFAULT_DAYS.get(p_tf, 90),
                runtime_initialized=rt_init,
            )
            bars = (
                parse_bars_to_ohlcv(raw_b, symbol=p_sym, timeframe=p_tf)
                if not _is_error(raw_b)
                else []
            )
            if bars:
                price_lines: list[dict[str, Any]] = []
                if entry_val is not None:
                    price_lines.append(
                        {
                            "label": "Entry",
                            "price": entry_val,
                            "color": "#3B82F6",
                            "line_type": "solid",
                        }
                    )
                if stop_val is not None:
                    price_lines.append(
                        {
                            "label": "Stop",
                            "price": stop_val,
                            "color": "#EF4444",
                            "line_type": "dashed",
                        }
                    )
                for idx_t, t in enumerate(targets[:3]):
                    if isinstance(t, dict) and safe_float(t.get("price")) is not None:
                        price_lines.append(
                            {
                                "label": t.get("label") or f"TP{idx_t + 1}",
                                "price": float(t["price"]),
                                "color": "#10B981",
                                "line_type": "dashed",
                            }
                        )
                df_setup = add_volume_direction_columns(
                    compute_indicator_frame(bars, overlays=("EMA 21",))
                )
                st.echarts_chart(
                    build_candlestick_option(
                        df_setup,
                        symbol=p_sym,
                        timeframe=p_tf,
                        overlays=("EMA 21",),
                        price_lines=price_lines,
                    ),
                    height=390,
                    alt=f"Trade setup chart for {p_sym} showing entry, stop-loss, and targets",
                )
                if is_sa:
                    st.caption("Standalone read-only historical chart (runtime stopped).")
            else:
                st.info(f"Chart candles unavailable for {p_sym} ({p_tf}).")

    with c_det:
        with st.container(border=True, height="stretch"):
            _section_header("Evidence & validation", icon=":material/fact_check:")
            st.markdown(f"**Stop-loss basis:** {stop_info.get('explanation') or 'Unavailable'}")
            inval = plan.get("invalidation_conditions") or []
            if inval:
                st.markdown("**Invalidation:** " + "; ".join(str(x) for x in inval))
            if targets:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Target": t.get("label"),
                                "Price": format_optional_metric(t.get("price"), decimals=4),
                                "Net R:R": format_optional_metric(t.get("net_rr"), decimals=2),
                                "Gross R:R": format_optional_metric(t.get("gross_rr"), decimals=2),
                            }
                            for t in targets if isinstance(t, dict)
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Profit target levels",
                )
            comm = plan.get("committee")
            if isinstance(comm, dict):
                st.markdown(
                    "**AI Committee (advisory):** "
                    f"{_badge(str(comm.get('verdict') or 'INSUFFICIENT_DATA').upper(), 'blue')} · "
                    f"conf `{format_optional_metric(comm.get('confidence'), decimals=2)}`"
                )
            if plan.get("warnings"):
                st.warning("; ".join(str(w) for w in plan["warnings"]), title="Warnings")

            b1, b2 = st.columns(2)
            if b1.button(
                ":material/shield: Check Phase 9 risk",
                width="stretch",
                key=f"ws_ts_risk_{plan.get('plan_id')}",
            ):
                r_dec = api_post("/risk/evaluate-plan", {"plan_id": plan.get("plan_id")})
                if not _render_error(r_dec, title="Risk evaluation failed"):
                    st.session_state["p13_last_risk_decision"] = r_dec

            last_dec = st.session_state.get("p13_last_risk_decision")
            if isinstance(last_dec, dict) and last_dec.get("plan_id") == plan.get("plan_id"):
                st.info(
                    f"Phase 9 verdict: **{str(last_dec.get('verdict')).upper()}** · "
                    f"Approved qty: `{last_dec.get(
                        'approved_quantity'
                    )}` · {last_dec.get('summary') or ''}"
                )

            if status == "VALID":
                if b2.button(
                    ":material/playlist_add_check: Stage paper order",
                    type="primary",
                    width="stretch",
                    key=f"ws_ts_stage_{plan.get('plan_id')}",
                ):
                    side = "buy" if str(plan.get(
                        "direction"
                    ) or "LONG").upper() == "LONG" else "sell"
                    stage_payload: dict[str, Any] = {
                        "symbol": str(plan.get("symbol") or "").strip().upper(),
                        "side": side,
                        "order_type": "market",
                        "market": str(plan.get("market") or "us_equity"),
                        "timeframe": str(plan.get("timeframe") or "1d"),
                        "plan_id": str(plan.get("plan_id")),
                        "client_order_id": f"plan:{plan.get('plan_id')}",
                    }
                    if entry_val is not None:
                        stage_payload["reference_price"] = float(entry_val)
                    if stop_val is not None:
                        stage_payload["stop_loss"] = float(stop_val)
                    staged_order = api_post("/paper-trading/orders", stage_payload)
                    if not _render_error(staged_order, title="Could not stage order"):
                        st.success(f"Order `{staged_order.get(
                            'order_id'
                        )}` created with status `{staged_order.get('status')}`.")
                        if navigate_to:
                            st.caption("Open **Paper Trading** to explicitly review and approve.")
            else:
                b2.caption("Only VALID plans can be staged.")


# ---------------------------------------------------------------------------
# G. Paper Trading (Authoritative SQLite Ledger & Mandatory Manual Approval)
# ---------------------------------------------------------------------------


def render_paper_trading_ws(api_get: ApiGet, api_post: ApiPost) -> None:
    """Professional paper-trading terminal. Never sends caller-supplied quotes."""
    st.warning(
        "**Paper trading only.** Every new order enters `pending_approval` and requires explicit "
        "manual approval plus fresh Phase 9 deterministic risk revalidation using trusted provider "
        "quotes.",
        title="Paper-only safeguard active",
        icon=":material/shield:",
    )

    port = api_get("/paper-trading/portfolio")
    perf = api_get("/paper-trading/performance")
    if _render_error(port, title="Paper portfolio unavailable"):
        return

    positions = port.get("positions") or []
    exp_info = compute_position_exposure(positions)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Account equity", format_optional_metric(port.get("total_value"), kind="money"), border=True
    )
    k2.metric("Available cash", format_optional_metric(port.get("cash"), kind="money"), border=True)
    k3.metric(
        "Gross exposure",
        format_optional_metric(exp_info["gross_exposure"], kind="money"),
        border=True,
    )
    k4.metric("Daily P&L", format_optional_metric(port.get("daily_pnl"), kind="money"), border=True)
    k5.metric(
        "Realized P&L",
        format_optional_metric(
            perf.get("realized_pnl") if not _is_error(perf) else None, kind="money"
        ),
        border=True,
    )
    k6.metric(
        "Unrealized P&L",
        format_optional_metric(
            perf.get("unrealized_pnl") if not _is_error(perf) else None, kind="money"
        ),
        border=True,
    )

    if port.get("circuit_breaker_active"):
        st.error((
            "Circuit breaker ACTIVE — new entry orders will be blocked."
        ), title="Trading halted")

    # Pending approvals prominent above tabs so operators never miss them
    pending = api_get("/paper-trading/orders", status="pending_approval")
    if not _is_error(pending) and isinstance(pending, list) and pending:
        st.subheader(f"Pending manual approvals ({len(pending)})", icon=(
            ":material/pending_actions:"
        ))
        for order in pending:
            oid = str(order.get("order_id"))
            with st.container(border=True):
                c1, c2, c3 = st.columns([4, 1.1, 1.0], vertical_alignment="center")
                reapp = f" {_badge((
                    'RE-APPROVAL REQUIRED'
                ), 'orange')}" if order.get("reapproval_required") else ""
                side = str(order.get("side") or "").upper()
                side_col = "green" if side == "BUY" else "red"
                c1.markdown(
                    f"{_badge(side, side_col)} **{order.get(
                        'remaining_qty'
                    )} {order.get('symbol')}** "
                    f"· `{order.get('order_type')}` · SL: `{order.get('stop_loss')}`{reapp}"
                )
                c1.caption(
                    f"Order `{oid}` · Plan: `{order.get('plan_id') or 'direct'}` · "
                    f"Risk decision: `{order.get('risk_decision_id') or '—'}`"
                )
                if c2.button(
                    ":material/check_circle: Approve",
                    key=f"ws_apr_{oid}",
                    type="primary",
                    width="stretch",
                ):
                    res = api_post(f"/paper-trading/orders/{oid}/approve", {})
                    if not _render_error(res, title="Approval blocked"):
                        st.success(f"Approved {oid} · status: {res.get('order', {}).get('status')}")
                        st.rerun()
                if c3.button(":material/cancel: Cancel", key=f"ws_can_{oid}", width="stretch"):
                    res = api_post(f"/paper-trading/orders/{oid}/cancel", {"reason": (
                        "Cancelled from workstation"
                    )})
                    if not _render_error(res, title="Cancel failed"):
                        st.info(f"Cancelled {oid}.")
                        st.rerun()
    else:
        st.caption(":material/check_circle: No pending manual approvals.")

    # Operational actions (trusted runtime provider ONLY)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        proc_sym = st.text_input((
            "Process trusted quote for symbol"
        ), value="AAPL", key="ws_pt_proc_sym")
        if st.button(":material/sync: Process trusted quote", key="ws_pt_proc_btn"):
            res = api_post("/paper-trading/process-quote", {"symbol": proc_sym.strip().upper()})
            if not _render_error(res, title="Quote processing failed"):
                st.success(f"Processed {res.get('symbol')} from {res.get('source')} · {len(res.get(
                    'executions'
                ) or [])} execution(s).")
        if st.button(":material/balance: Reconcile ledger", key="ws_pt_recon_btn"):
            rec = api_post("/paper-trading/reconcile")
            if not _render_error(rec, title="Reconciliation failed"):
                if rec.get("reconciled"):
                    st.success(
                        f"Ledger reconciled · Equity discrepancy: {rec.get('equity_discrepancy')}"
                    )
                else:
                    st.error(f"Discrepancy: {rec.get('equity_discrepancy')} · Mismatches: {rec.get(
                        'order_fill_mismatches'
                    )}")

    t_pos, t_ord, t_new, t_exec, t_tr = st.tabs(
        ["Positions", "Orders", "New order ticket", "Executions & costs", "Closed trades"]
    )

    with t_pos:
        pos_list = api_get("/paper-trading/positions", include_closed=False)
        if not _render_error(pos_list) and isinstance(pos_list, list) and pos_list:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Symbol": p.get("symbol"),
                            "Side": str(p.get("side") or "").upper(),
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
                        for p in pos_list
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Open paper trading positions",
            )
        elif isinstance(pos_list, list):
            st.info("No open paper positions.")

    with t_ord:
        orders = api_get("/paper-trading/orders", limit=250)
        if not _render_error(orders) and isinstance(orders, list) and orders:
            df_o = pd.DataFrame(
                [
                    {
                        "Order ID": o.get("order_id"),
                        "Symbol": o.get("symbol"),
                        "Side": str(o.get("side") or "").upper(),
                        "Type": o.get("order_type"),
                        "Status": o.get("status"),
                        "Req": o.get("requested_qty"),
                        "Filled": o.get("filled_qty"),
                        "Rem": o.get("remaining_qty"),
                        "Avg fill": format_optional_metric(o.get("avg_fill_price"), decimals=4),
                        "Fees": format_optional_metric(o.get("total_fees"), kind="money"),
                        "Slippage": format_optional_metric(o.get("total_slippage"), kind="money"),
                        "Broker": (o.get("metadata") or {}).get("execution_broker") or "paper",
                        "Reason": o.get("rejection_reason") or o.get("cancel_reason") or "—",
                    }
                    for o in orders
                ]
            )
            st.dataframe(df_o, width="stretch", hide_index=True, alt="Paper trading order history")
        elif isinstance(orders, list):
            st.info("No paper orders recorded yet.")

    with t_new:
        st.caption("Submits a `pending_approval` ticket only — never executes automatically.")
        with st.form("ws_submit_paper_form", border=True):
            c1, c2, c3, c4 = st.columns(4)
            s_sym = c1.text_input("Symbol", value="AAPL", key="ws_ord_sym")
            s_side = (
                c2.segmented_control(
                    "Side", options=["buy", "sell"], default="buy", key="ws_ord_side"
                )
                or "buy"
            )
            s_type = c3.selectbox(
                "Order type", ["market", "limit", "stop", "stop_limit"], key="ws_ord_type"
            )
            s_mkt = c4.selectbox("Market", ["us_equity", "india_equity", "india_fno", "forex", (
                "precious_metals"
            ), "crypto"], key="ws_ord_mkt")
            c5, c6, c7, c8 = st.columns(4)
            s_qty = c5.number_input("Quantity (0 = risk-sized)", min_value=0.0, value=0.0, step=1.0)
            s_ref = c6.number_input((
                "Reference price (0 = omit)"
            ), min_value=0.0, value=0.0, step=0.5)
            s_lim = c7.number_input("Limit price (0 = omit)", min_value=0.0, value=0.0, step=0.5)
            s_stp = c8.number_input("Stop trigger (0 = omit)", min_value=0.0, value=0.0, step=0.5)
            c9, c10, c11 = st.columns(3)
            s_sl = c9.number_input((
                "Protective stop-loss (required w/o plan)"
            ), min_value=0.0, value=0.0, step=0.5)
            s_tp = c10.number_input("Take-profit (optional)", min_value=0.0, value=0.0, step=0.5)
            s_plan = c11.text_input("Validated plan ID (optional)", value="")
            ack = st.checkbox(
                "I confirm this is a simulated paper order requiring manual approval."
            )
            submitted = st.form_submit_button((
                ":material/send: Submit for manual approval"
            ), type="primary")
        if submitted:
            if not ack:
                st.error("Confirm the paper-trading checkbox before submitting.")
            else:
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
                    if not _render_error(res, title="Order submission failed"):
                        st.success(f"Order `{res.get('order_id')}` status: **{res.get('status')}**")

    with t_exec:
        execs = api_get("/paper-trading/executions", limit=250)
        if not _render_error(execs) and isinstance(execs, list) and execs:
            df_ex = pd.DataFrame(execs)
            st.dataframe(df_ex, width="stretch", hide_index=True, alt=(
                "Paper executions and transaction costs"
            ))
            st.download_button(
                ":material/download: Export executions CSV",
                df_ex.to_csv(index=False).encode("utf-8"),
                file_name="nexustrade_executions.csv",
                mime="text/csv",
            )
        elif isinstance(execs, list):
            st.info("No paper executions recorded yet.")

    with t_tr:
        trades = api_get("/paper-trading/trades", limit=250)
        if not _render_error(trades) and isinstance(trades, list) and trades:
            df_tr = pd.DataFrame(trades)
            st.dataframe(df_tr, width="stretch", hide_index=True, alt="Closed paper trades")
            st.download_button(
                ":material/download: Export closed trades CSV",
                df_tr.to_csv(index=False).encode("utf-8"),
                file_name="nexustrade_trades.csv",
                mime="text/csv",
            )
        elif isinstance(trades, list):
            st.info("No closed paper trades yet.")


# ---------------------------------------------------------------------------
# H. Performance & Risk
# ---------------------------------------------------------------------------


def render_performance_risk_ws(api_get: ApiGet, api_post: ApiPost) -> None:
    """Equity, drawdown, daily P&L, exposure concentration, risk utilization, and kill switch."""
    perf = api_get("/paper-trading/performance")
    risk = api_get("/risk")
    port = api_get("/paper-trading/portfolio")
    trades = api_get("/paper-trading/trades", limit=500)

    if not _render_error(perf, title="Performance unavailable"):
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
            st.metric("Consec. losses", format_optional_metric(risk.get(
                "consecutive_losses"
            ) if not _is_error(risk) else None, kind="int"), border=True)

    equity_pts = api_get("/audit/equity", limit=2000)
    if _is_error(equity_pts) or not equity_pts:
        equity_pts = api_get("/portfolio/equity", limit=2000)
    df_eq = compute_equity_and_drawdown(equity_pts)
    daily_df = compute_daily_pnl_series(trades, df_eq)

    c1, c2 = st.columns([1.6, 1.4])
    with c1:
        with st.container(border=True, height="stretch"):
            _section_header("Equity curve & drawdown", icon=":material/show_chart:")
            if not df_eq.empty:
                st.echarts_chart(build_equity_drawdown_option(df_eq), height=300, alt=(
                    "Portfolio equity and drawdown"
                ))
            else:
                st.info("No equity snapshots recorded yet.")
    with c2:
        with st.container(border=True, height="stretch"):
            _section_header("Daily & cumulative P&L", icon=":material/bar_chart:")
            if not daily_df.empty:
                st.echarts_chart(build_daily_pnl_option(daily_df), height=300, alt=(
                    "Daily and cumulative P&L"
                ))
            else:
                st.info("No daily P&L series available yet.")

    positions = port.get("positions") if isinstance(port, dict) and not _is_error(port) else []
    cash_val = safe_float(port.get(
        "cash"
    )) if isinstance(port, dict) and not _is_error(port) else None
    exp_info = compute_position_exposure(positions)

    c3, c4 = st.columns([1.2, 1.8])
    with c3:
        with st.container(border=True, height="stretch"):
            _section_header("Exposure & concentration", icon=":material/donut_large:")
            alloc_opt = build_exposure_breakdown_option(positions, cash=cash_val)
            if alloc_opt:
                st.echarts_chart(
                    alloc_opt, height=260, alt="Position concentration and cash allocation"
                )
            if exp_info["top_symbol"]:
                st.caption(f"Largest position: **{exp_info['top_symbol']}** ({exp_info[(
                    'top_weight_pct'
                )]:.1f}% of gross exposure)")

    with c4:
        with st.container(border=True, height="stretch"):
            _section_header("Risk utilization & kill switch", icon=":material/shield:")
            if not _render_error(risk, title="Risk status unavailable"):
                cb_active = bool(risk.get("circuit_breaker_active") or risk.get(
                    "circuit_breaker_engaged"
                ))
                ks_active = bool(risk.get("kill_switch_engaged"))
                daily_loss = max(0.0, float(safe_float(risk.get("daily_loss_pct")) or 0.0))
                max_daily_loss = max(0.0001, float(safe_float(risk.get(
                    "max_daily_loss_pct"
                )) or 0.03))
                util = min(1.0, daily_loss / max_daily_loss)

                if ks_active or cb_active:
                    st.error(
                        f"Kill switch: **{'ENGAGED' if ks_active else 'Released'}** · "
                        f"Circuit breaker: **{'ACTIVE' if cb_active else 'Normal'}**",
                        title="Trading halted",
                    )
                else:
                    st.success(
                        "Risk engine active and enforcing deterministic vetoes.",
                        title="Normal operation",
                    )

                st.progress(
                    util,
                    text=(
                        f"Daily loss limit utilization: {daily_loss * 100:.2f}% / "
                        f"{max_daily_loss * 100:.2f}%"
                    ),
                )
                b1, b2 = st.columns(2)
                if b1.button(
                    ":material/block: Engage kill", type="primary", width="stretch", key="ws_ks_on"
                ):
                    r = api_post("/runtime/kill-switch", params={"reason": (
                        "Engaged from Performance & Risk"
                    )})
                    if not _render_error(r):
                        st.warning("Kill switch engaged.")
                        st.rerun()
                if b2.button(":material/lock_open: Release", width="stretch", key="ws_ks_off"):
                    r = api_post("/runtime/kill-switch/release")
                    if not _render_error(r):
                        st.success("Kill switch released.")
                        st.rerun()

                exp_raw_risk = st.expander("Raw risk telemetry", on_change="rerun")
                if exp_raw_risk.open:
                    st.json(risk)

    # Breakdown by strategy/market from real closed trades
    if isinstance(trades, list) and trades:
        df_t = pd.DataFrame(trades)
        if "market" in df_t.columns and "net_pnl" in df_t.columns:
            st.subheader("Breakdown by market", icon=":material/pie_chart:")
            mkt_df = df_t.groupby("market", as_index=False).agg(
                trades=("net_pnl", "count"), net_pnl=("net_pnl", "sum")
            )
            st.dataframe(mkt_df, width="stretch", hide_index=True, alt=(
                "Closed trade performance breakdown by market"
            ))

    decisions = api_get("/risk/decisions", limit=50)
    if not _render_error(decisions) and isinstance(decisions, list) and decisions:
        st.subheader("Recent Phase 9 risk decisions", icon=":material/gavel:")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Decision ID": d.get("decision_id"),
                        "Symbol": d.get("symbol"),
                        "Dir": d.get("direction"),
                        "Verdict": str(d.get("verdict") or "").upper(),
                        "Approved qty": d.get("approved_quantity"),
                        "Est. risk %": format_optional_metric(
                            (safe_float(d.get("estimated_risk_pct")) or 0) * 100.0
                            if safe_float(d.get("estimated_risk_pct")) is not None
                            else None,
                            kind="percent",
                        ),
                        "Port. risk %": format_optional_metric(
                            (safe_float(d.get("projected_portfolio_risk_pct")) or 0) * 100.0
                            if safe_float(d.get("projected_portfolio_risk_pct")) is not None
                            else None,
                            kind="percent",
                        ),
                        "Summary": d.get("summary") or "—",
                        "Time": _ts_short(d.get("decided_at")),
                    }
                    for d in decisions
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Phase 9 deterministic risk decisions",
        )


# ---------------------------------------------------------------------------
# I. System Health (Overview, Providers, Audit, Configuration, Safety Guide)
# ---------------------------------------------------------------------------


def render_system_health_ws(
    api_get: ApiGet,
    api_post: ApiPost,
    api_put: ApiPut | None = None,
) -> None:
    """Distinguishes stopped runtime from backend failure; hosts audit, config, and safety guide."""
    health = api_get("/health")
    snap = api_get("/runtime")
    prov_health = api_get("/health/providers")
    broker_health = api_get("/health/brokers")
    llm_health = api_get("/health/llm")
    readiness = api_get("/runtime/readiness")

    state_label, state_color, state_detail = classify_system_state(health, snap)
    backend_ok = not _is_error(health)
    services = health.get("services") if isinstance(health, dict) else {}

    h1, h2, h3, h4, h5, h6 = st.columns(6)
    h1.metric("Backend API", "Reachable" if backend_ok else "Unreachable", border=True)
    h2.metric("Runtime", state_label.replace("RUNTIME ", ""), border=True)
    h3.metric(
        "Providers",
        str(
            prov_health.get("status")
            if isinstance(prov_health, dict) and not _is_error(prov_health)
            else "unavailable"
        ),
        border=True,
    )
    h4.metric(
        "LLM probe",
        str(
            llm_health.get("llm")
            if isinstance(llm_health, dict) and not _is_error(llm_health)
            else "unavailable"
        ),
        border=True,
    )
    h5.metric(
        "Redis",
        str((services or {}).get("redis", "unavailable")),
        border=True,
        help="Optional in single-process mode when REDIS_URL is unset (neutral 'disabled' status).",
    )
    h6.metric("Kill switch", "ENGAGED" if (isinstance(snap, dict) and snap.get(
        "kill_switch_engaged"
    )) else "Released", border=True)

    st.caption(f"{_badge(state_label, state_color)}  {state_detail} · Checked `{_now_utc_label()}`")

    tab_ov, tab_aud, tab_cfg, tab_guide = st.tabs(
        ["Providers & brokers", "Audit log & errors", "Configuration", "Safety & guide"]
    )

    with tab_ov:
        if isinstance(llm_health, dict) and llm_health.get("error"):
            st.warning(str(llm_health["error"]), title=f"LLM provider ({llm_health.get((
                'provider'
            ), 'unknown')})")

        st.markdown("**Market-data providers**")
        if isinstance(prov_health, dict) and not _is_error(prov_health):
            provs = prov_health.get("providers") or {}
            if provs:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Provider": name,
                                "Status": d.get("status", "unknown"),
                                "Feed": d.get("feed") or "—",
                                "Entitled": "yes"
                                if d.get("feed_entitled") is True
                                else ("no" if d.get("feed_entitled") is False else "—"),
                                "Failures": d.get("consecutive_failures", 0),
                                "Cooldown (s)": d.get("cooldown_remaining_seconds", 0),
                                "Last error": d.get("last_error") or "—",
                            }
                            for name, d in provs.items()
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Market-data provider health",
                )
            elif prov_health.get("status") == "not_started":
                st.info(
                    "Runtime is stopped (backend is healthy). Standalone read-only Yahoo/CCXT "
                    "charts still work; initialize the runtime to inspect all configured providers."
                )
        else:
            _render_error(prov_health, title="Provider health unavailable")

        st.markdown("**Brokers & authoritative paper ledger**")
        if isinstance(broker_health, dict) and not _is_error(broker_health):
            brokers = broker_health.get("brokers") or {}
            st.caption(f"Authoritative ledger: `{broker_health.get('authoritative_ledger', (
                'realistic_paper_engine'
            ))}` (paper-only, manual approval mandatory)")
            if brokers:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Broker": name,
                                "Mode": "paper_only" if d.get("paper", True) else "blocked",
                                "Role": "authoritative" if d.get("authoritative") else "adapter",
                                "Configured": "yes" if d.get("configured", True) else "no",
                                "Endpoint": d.get("endpoint") or "internal_sqlite",
                                "Last error": d.get("last_error") or "—",
                            }
                            for name, d in brokers.items()
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Broker connectivity status",
                )
            elif broker_health.get("status") == "not_started":
                st.info(
                    "Brokers will populate after runtime initialization. Paper trading remains "
                    "strictly paper-only."
                )

        agents = api_get("/agents")
        st.markdown("**Agent availability**")
        if isinstance(agents, list) and agents:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Agent": a.get("name"),
                            "Type": a.get("type"),
                            "Enabled": "Yes" if a.get("enabled") else "No",
                        }
                        for a in agents
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Registered agent availability",
            )
        else:
            st.caption("No agents currently registered (runtime stopped).")

        if not _is_error(readiness):
            exp_rd = st.expander("Raw readiness diagnostics", on_change="rerun")
            if exp_rd.open:
                st.json(readiness)

    with tab_aud:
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
                meta = ev.get("metadata") if isinstance(ev.get("metadata"), dict) else {}
                combined.append(
                    {
                        "timestamp": ev.get("timestamp"),
                        "source": "runtime",
                        "level": ev.get("level", "info"),
                        "event_type": ev.get("category"),
                        "symbol": meta.get("symbol"),
                        "order_id": meta.get("order_id"),
                        "detail": ev.get("message") or ev.get("detail"),
                    }
                )
        risk_decs = api_get("/risk/decisions", limit=100)
        if isinstance(risk_decs, list):
            for d in risk_decs:
                verdict = d.get("verdict")
                combined.append(
                    {
                        "timestamp": d.get("decided_at"),
                        "source": "risk_engine",
                        "level": "warn" if verdict in ("rejected", "needs_review") else "info",
                        "event_type": f"risk_{verdict}",
                        "symbol": d.get("symbol"),
                        "order_id": d.get("plan_id"),
                        "detail": d.get("summary"),
                    }
                )

        c1, c2, c3 = st.columns([3, 1, 1])
        q = c1.text_input("Search symbol, event, order ID, or message", key="ws_aud_q")
        lvl = c2.selectbox("Level", ["all", "info", "warn", "error"], key="ws_aud_lvl")
        src = c3.selectbox("Source", ["all", (
            "paper_trading"
        ), "risk_engine", "runtime"], key="ws_aud_src")
        filtered = filter_audit_records(combined, query=q, level=lvl, source=src)
        filtered.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)
        if filtered:
            st.dataframe(pd.DataFrame(filtered), width="stretch", hide_index=True, alt=(
                "Combined searchable audit log"
            ))
        else:
            st.info("No audit records match current filters.")

    with tab_cfg:
        config = api_get("/config")
        if not _render_error(config, title="Configuration unavailable"):
            llm = config.get("llm", {}) or {}
            risk_cfg = config.get("risk", {}) or {}
            exec_cfg = config.get("execution", {}) or {}
            c1, c2, c3 = st.columns(3)
            new_mode = c1.selectbox(
                "LLM mode",
                ["local", "cloud", "hybrid"],
                index=["local", "cloud", "hybrid"].index(llm.get("mode", "local"))
                if llm.get("mode") in ("local", "cloud", "hybrid")
                else 0,
                key="ws_cfg_llm",
            )
            new_exec = c2.selectbox(
                "Execution mode",
                ["python", "tradingview", "both"],
                index=["python", "tradingview", "both"].index(exec_cfg.get("mode", "python"))
                if exec_cfg.get("mode") in ("python", "tradingview", "both")
                else 0,
                key="ws_cfg_exec",
            )
            new_max_pos = c3.slider(
                "Max position %",
                0.0,
                0.5,
                float(risk_cfg.get("max_position_pct", 0.05)),
                step=0.005,
                key="ws_cfg_pos",
            )

            if api_put is not None and st.button(
                ":material/save: Apply safe settings", type="primary", key="ws_cfg_apply"
            ):
                r = api_put(
                    "/config",
                    {
                        "config": {
                            "llm": {"mode": new_mode},
                            "execution": {"mode": new_exec},
                            "risk": {"max_position_pct": float(new_max_pos)},
                        }
                    },
                )
                if not _render_error(r):
                    st.success("Configuration updated.")

            exp_json = st.expander("Raw configuration (secrets redacted)", on_change="rerun")
            if exp_json.open:
                st.json(config)

    with tab_guide:
        st.markdown(
            """
### Safety guarantees
- **Paper trading only:** All executions route through the authoritative SQLite paper ledger (or
  explicitly enabled paper-only broker adapters like Alpaca Paper).
- **Mandatory manual approval:** No automated or strategy order executes without explicit human
  approval.
- **Deterministic risk veto:** Phase 9 risk controls revalidate every order against a fresh
  portfolio snapshot and trusted provider quote immediately before filling.
- **Standalone charts:** Market Terminal and Dashboard charts work read-only when the automated
  runtime is stopped, without starting the trading loop.
- **Authentication:** API endpoints fail closed when `NEXUSTRADE_API_TOKEN` is unset unless explicit
  loopback-only local development mode is opted in.
"""
        )
