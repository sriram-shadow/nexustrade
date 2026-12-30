"""NexusTrade 2.0 — AI Command Center Streamlit Workspace (Phase 2).

Integrates directly with the authenticated ``/command-center/*`` FastAPI endpoints
implemented in Phases 1 and 1.1. Contains zero hardcoded assistant answers,
zero simulated approvals, zero duplicate LLM routers, and strictly preserves:
- Paper-only operation (no live broker execution).
- Mandatory explicit backend confirmation for config changes and paper proposals.
- Deterministic risk veto and kill-switch authority.
- Honest separation of measured facts, AI suggestions, unavailable metrics,
  partial results, and configured-vs-live-verified model availability.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

import pandas as pd
import streamlit as st

from nexustrade.web.trading_helpers import format_optional_metric, safe_float

ApiGet = Callable[..., Any]
ApiPost = Callable[..., Any]
NavigateFn = Callable[[str], None]

STARTER_COMMANDS: dict[str, str] = {
    ":material/schema: Discover strategies": (
        "List all available built-in trading strategies and summarize what each does."
    ),
    ":material/currency_rupee: NSE strategies": (
        "List available built-in strategies and explain which ones are compatible with NSE "
        "equities (india_equity). Use registered tools."
    ),
    ":material/science: Run backtest": (
        "Run a daily backtest of ema_crossover on AAPL for 180 days (market us_equity) using "
        "run_strategy_backtest, then summarize the actual metrics and sample sufficiency."
    ),
    ":material/compare_arrows: Compare strategies": (
        "Compare ema_crossover and sma_crossover on AAPL daily over 180 days using "
        "compare_strategies, focusing on profit factor, expectancy, and max drawdown."
    ),
    ":material/account_balance_wallet: Paper portfolio": (
        "Show my current paper portfolio, cash, equity, open positions, exposure, and pending "
        "approvals using get_paper_portfolio."
    ),
    ":material/groups: Committee decision": (
        "Check persisted AI committee evaluations or explain the latest committee decision without "
        "fabricating missing evidence."
    ),
    ":material/health_and_safety: System readiness": (
        "Check system health, runtime status, kill switch state, and available stores using "
        "get_system_health."
    ),
}

STATUS_META: dict[str, tuple[str, str, str]] = {
    "planning": ("Pending", "gray", ":material/hourglass_top:"),
    "pending": ("Pending", "gray", ":material/hourglass_top:"),
    "running": ("Running", "blue", ":material/progress_activity:"),
    "awaiting_confirmation": ("Awaiting confirmation", "orange", ":material/pending_actions:"),
    "completed": ("Completed", "green", ":material/check_circle:"),
    "partial": ("Partial", "orange", ":material/warning:"),
    "failed": ("Failed", "red", ":material/error:"),
    "cancelled": ("Cancelled", "gray", ":material/cancel:"),
}

PERMISSION_META: dict[str, tuple[str, str, str]] = {
    "read_only": ("Read-only", "blue", "Executes directly after authentication"),
    "analysis": ("Analysis", "violet", "Bounded timeout and resource limits"),
    "config_change": ("Config change", "orange", "Requires explicit user confirmation"),
    "paper_action": ("Paper action", "red", "Confirmation + risk veto + manual approval"),
    "prohibited": ("Prohibited", "gray", "Permanently blocked by backend policy"),
}

_MODE_OPTIONS: tuple[str, ...] = ("primary", "lightweight", "complex")
_VIEW_OPTIONS: tuple[str, ...] = ("Copilot", "History & tasks", "Audit log", "Tools & models")
_ACTIVE_TASK_STATUSES = frozenset({"planning", "pending", "running", "awaiting_confirmation"})


# ---------------------------------------------------------------------------
# Pure helper functions (directly unit-testable without Streamlit runtime)
# ---------------------------------------------------------------------------


def is_api_error(payload: Any) -> bool:
    return isinstance(payload, dict) and "_error" in payload


def classify_api_error(payload: Any) -> tuple[str, str]:
    """Classify backend API errors for clear, non-secret UI feedback."""
    if not is_api_error(payload):
        return "ok", ""
    raw = str(payload.get("_error") or "Unknown API error")
    low = raw.lower()
    if (
        raw.startswith("401")
        or raw.startswith("403")
        or "authentication" in low
        or "unauthorized" in low
    ):
        return "auth_error", raw
    if (
        "unreachable" in low
        or "connection" in low
        or "refused" in low
        or "timed out" in low
        or "timeout" in low
    ):
        return "unavailable", raw
    if raw.startswith("404"):
        return "not_found", raw
    if raw.startswith("409"):
        return "conflict", raw
    if raw.startswith("429"):
        return "rate_limited", raw
    if raw[:1] == "5":
        return "server_error", raw
    return "error", raw


def _ts_compact(ts: str | None) -> str:
    if not ts:
        return "—"
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)[:19]


def format_cc_metric(value: Any, kind: str = "number", decimals: int = 2) -> str:
    """Format an optional metric strictly preserving None/NaN as 'Unavailable'."""
    if value is None or isinstance(value, bool):
        return "Unavailable"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    if not math.isfinite(num):
        return "Unavailable"
    if kind == "pct":
        return f"{num:.{decimals}f}%"
    if kind == "money":
        return format_optional_metric(num, kind="money")
    if kind == "int":
        return f"{int(round(num))}"
    return f"{num:.{decimals}f}"


def status_badge_md(status: str | None) -> str:
    key = str(status or "planning").strip().lower()
    label, color, icon = STATUS_META.get(key, (key.replace("_", " ").title(), "gray", (
        ":material/info:"
    )))
    return f":{color}-badge[{icon} {label}]"


def permission_badge_md(permission: str | None) -> str:
    key = str(permission or "read_only").strip().lower()
    label, color, _ = PERMISSION_META.get(key, (key.replace("_", " ").title(), "gray", ""))
    return f":{color}-badge[{label}]"


def build_confirmation_key(task_id: str, confirmation_id: str) -> str:
    return f"{task_id}:{confirmation_id}"


def safe_json_preview(value: Any, *, max_chars: int = 1600) -> str:
    try:
        text = json.dumps(value, indent=2, ensure_ascii=True, default=str)
    except Exception:
        text = str(value)
    if len(text) > max_chars:
        return text[:max_chars] + "\n... [truncated]"
    return text


def extract_backtest_metrics_view(task: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract the most recent measured backtest/evaluation metrics from task tool outputs."""
    if not isinstance(task, dict):
        return None
    tool_results = task.get("tool_results") or []
    found: dict[str, Any] | None = None
    robustness: dict[str, Any] | None = None

    for tr in tool_results:
        if not isinstance(tr, dict) or tr.get("status") != "succeeded":
            continue
        tname = tr.get("tool_name")
        data = tr.get("data") or {}
        if not isinstance(data, dict):
            continue
        if tname == "run_strategy_backtest" and isinstance(data.get("metrics"), dict):
            found = {
                "source_tool": tname,
                "evaluation_id": data.get("evaluation_id"),
                "strategy_type": data.get("strategy_type"),
                "symbol": data.get("symbol"),
                "timeframe": data.get("timeframe"),
                "market": data.get("market"),
                "data_source": data.get("data_source"),
                "start_date": data.get("start_date"),
                "end_date": data.get("end_date"),
                "metrics": data["metrics"],
                "warnings": list(data.get("warnings") or []),
            }
        elif (
            tname == "get_strategy_evaluation"
            and data.get("found")
            and isinstance(data.get("evaluation"), dict)
        ):
            ev = data["evaluation"]
            if isinstance(ev.get("metrics"), dict):
                found = {
                    "source_tool": tname,
                    "evaluation_id": ev.get("evaluation_id"),
                    "strategy_type": ev.get("strategy_type"),
                    "symbol": ev.get("symbol"),
                    "timeframe": ev.get("timeframe"),
                    "market": ev.get("market"),
                    "data_source": "evaluation_store",
                    "start_date": ev.get("start_date"),
                    "end_date": ev.get("end_date"),
                    "metrics": ev["metrics"],
                    "warnings": list(ev.get("warnings") or []),
                }
        elif tname in {"run_robustness_check", "get_robustness_report"}:
            rep = data.get("report") if isinstance(data.get("report"), dict) else data
            if isinstance(rep, dict) and (
                rep.get("verdict") or rep.get("oos_metrics") or rep.get("walk_forward")
            ):
                robustness = rep

    if found is None:
        return None

    m = found["metrics"]
    trades = safe_float(m.get("total_trades"))
    win_rate = safe_float(m.get("win_rate_pct"))
    sample_ok = bool(m.get("sample_size_sufficient", False))
    warnings = list(found["warnings"])

    if not sample_ok:
        reason = m.get("insufficient_sample_reason") or (
            "Trade count is below minimum statistical threshold."
        )
        if reason not in warnings:
            warnings.append(str(reason))
    if win_rate is not None and win_rate >= 99.9 and trades is not None and trades < 5:
        warnings.append(
            f"Unreliable win rate: {win_rate:.1f}% across only {int(trades)} trade(s) is NOT "
            "statistical evidence of edge."
        )
    if m.get("profit_factor") is None:
        warnings.append(
            "Profit factor is unavailable (no losing trades or insufficient trades); never treated "
            "as zero."
        )

    found["sample_size_sufficient"] = sample_ok
    found["warnings"] = list(dict.fromkeys(warnings))
    found["robustness"] = robustness
    return found


def extract_comparison_rows(task: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract ranked strategy comparison rows if present in task tool outputs."""
    if not isinstance(task, dict):
        return []
    for tr in reversed(task.get("tool_results") or []):
        if (
            isinstance(tr, dict)
            and tr.get("status") == "succeeded"
            and tr.get("tool_name") == "compare_strategies"
        ):
            data = tr.get("data") or {}
            rows = data.get("ranked_strategies") or []
            if isinstance(rows, list):
                return [r for r in rows if isinstance(r, dict)]
    return []


def extract_portfolio_snapshot(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    for tr in reversed(task.get("tool_results") or []):
        if (
            isinstance(tr, dict)
            and tr.get("status") == "succeeded"
            and tr.get("tool_name") == "get_paper_portfolio"
        ):
            data = tr.get("data")
            if isinstance(data, dict):
                return data
    return None


def extract_scanner_snapshot(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    for tr in reversed(task.get("tool_results") or []):
        if (
            isinstance(tr, dict)
            and tr.get("status") == "succeeded"
            and tr.get("tool_name") in {"get_scanner_results", "run_opportunity_scan"}
        ):
            data = tr.get("data")
            if isinstance(data, dict):
                return data
    return None


def extract_committee_snapshot(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    for tr in reversed(task.get("tool_results") or []):
        if (
            isinstance(tr, dict)
            and tr.get("status") == "succeeded"
            and tr.get("tool_name") == "explain_committee_decision"
        ):
            data = tr.get("data")
            if isinstance(data, dict):
                return data
    return None


def extract_model_health_rows(
    tools_payload: Any,
    task: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build honest configured-vs-live-verified model status rows."""
    if not isinstance(tools_payload, dict) or is_api_error(tools_payload):
        return []
    models_cfg = tools_payload.get("models") or {}
    used_models = set((task or {}).get("result", {}).get(
        "models_used"
    ) or []) if isinstance((task or {}).get("result"), dict) else set()
    used_norm = {str(m).split(":", 1)[-1] for m in used_models}

    rows: list[dict[str, Any]] = []
    primary = models_cfg.get("primary")
    if primary:
        rows.append(
            {
                "Role": "Primary",
                "Model": str(primary),
                "Availability": "Used in active task"
                if primary in used_norm
                else "Configured (not live-probed)",
                "Response format": "json_object"
                if models_cfg.get("primary_use_response_format")
                else "strict prompt",
            }
        )
    for idx, cand in enumerate(models_cfg.get("fallback_candidates") or [], start=1):
        if not isinstance(cand, dict):
            continue
        mname = str(cand.get("model") or "")
        rows.append(
            {
                "Role": f"Fallback #{idx}",
                "Model": mname,
                "Availability": "Used in active task"
                if mname in used_norm
                else "Configured (not live-probed)",
                "Response format": "json_object"
                if cand.get("use_response_format")
                else "strict prompt",
            }
        )
    complex_m = models_cfg.get("complex")
    if complex_m:
        rows.append(
            {
                "Role": "Complex tier",
                "Model": str(complex_m),
                "Availability": "Used in active task"
                if complex_m in used_norm
                else "Configured (not live-probed)",
                "Response format": "configurable",
            }
        )
    return rows


def build_comparison_chart_option(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a dark ECharts comparison chart for strategy evaluation scores."""
    names = [
        str(r.get("strategy_type") or r.get("strategy_name") or f"#{i + 1}")
        for i, r in enumerate(rows)
    ]
    scores = [
        float(r["aggregate_score"]) if safe_float(r.get("aggregate_score")) is not None else 0.0
        for r in rows
    ]
    net_rets = [float(r[(
        "avg_net_return_pct"
    )]) if safe_float(r.get("avg_net_return_pct")) is not None else 0.0 for r in rows]
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"textStyle": {"color": "#94A3B8"}, "top": 0},
        "grid": {"left": "4%", "right": "4%", "top": "18%", "bottom": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": names, "axisLabel": {"color": "#CBD5E1"}},
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": "#94A3B8"},
            "splitLine": {"lineStyle": {"color": "#1E2839"}},
        },
        "series": [
            {
                "name": "Aggregate score",
                "type": "bar",
                "data": scores,
                "itemStyle": {"color": "#3B82F6"},
            },
            {
                "name": "Avg net return (%)",
                "type": "bar",
                "data": net_rets,
                "itemStyle": {"color": "#10B981"},
            },
        ],
    }


def _call_post(
    api_post: ApiPost, path: str, payload: Any | None = None, *, timeout: float | None = None
) -> Any:
    if timeout is None:
        return api_post(path, payload)
    try:
        return api_post(path, payload, timeout=timeout)
    except TypeError:
        # Backward-compatible with test fakes or callers accepting (path, payload) only.
        return api_post(path, payload)


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------


def _init_cc_state() -> None:
    st.session_state.setdefault("cc_active_task_id", None)
    st.session_state.setdefault("cc_active_task", None)
    st.session_state.setdefault("cc_last_submitted_sig", None)
    st.session_state.setdefault("cc_submitted_confirmations", {})
    st.session_state.setdefault("cc_new_task_mode", False)
    st.session_state.setdefault("cc_mode", "primary")
    st.session_state.setdefault("cc_last_feedback", None)
    st.session_state.setdefault("cc_pending_prompt", None)


def _load_active_task(api_get: ApiGet, task_id: str) -> dict[str, Any] | None:
    resp = api_get(f"/command-center/tasks/{task_id}")
    if is_api_error(resp):
        kind, msg = classify_api_error(resp)
        if kind == "not_found":
            st.session_state["cc_active_task_id"] = None
            st.session_state["cc_active_task"] = None
            st.warning(
                f"Task `{task_id}` is no longer available (backend may have restarted).",
                title="Task unavailable",
            )
        else:
            st.error(msg, title="Could not load task")
        return None
    if isinstance(resp, dict):
        st.session_state["cc_active_task_id"] = resp.get("task_id") or task_id
        st.session_state["cc_active_task"] = resp
        st.session_state["cc_new_task_mode"] = False
        return resp
    return None


def _submit_prompt(api_post: ApiPost, prompt: str, *, force_new: bool = False) -> None:
    clean = (prompt or "").strip()
    if not clean:
        return
    active_id = st.session_state.get("cc_active_task_id")
    use_new = force_new or st.session_state.get("cc_new_task_mode") or not active_id
    mode = st.session_state.get("cc_mode", "primary")

    # M3: Prevent accidental concurrent double-click submission while in-flight,
    # then clear the signature once the call finishes so legitimate identical
    # follow-up prompts (e.g. retrying after rate-limit reset) are never dropped.
    sig = f"{'new' if use_new else active_id}:{mode}:{clean}"
    if st.session_state.get("cc_last_submitted_sig") == sig:
        return
    st.session_state["cc_last_submitted_sig"] = sig

    try:
        with st.spinner("Running Command Center task via registered tools…"):
            if use_new:
                resp = _call_post(
                    api_post,
                    "/command-center/tasks",
                    {"objective": clean, "run_immediately": True, "mode": mode},
                    timeout=120.0,
                )
            else:
                resp = _call_post(
                    api_post,
                    f"/command-center/tasks/{active_id}/messages",
                    {"message": clean, "mode": mode},
                    timeout=120.0,
                )
    finally:
        st.session_state["cc_last_submitted_sig"] = None

    if is_api_error(resp):
        # Clear signature on failure so the user can retry cleanly.
        st.session_state["cc_last_submitted_sig"] = None
        kind, msg = classify_api_error(resp)
        title = {
            "auth_error": "Authentication required",
            "unavailable": "Command Center backend unreachable",
            "rate_limited": "Model rate limit reached",
            "conflict": "Task state conflict",
        }.get(kind, "Command Center request failed")
        st.session_state["cc_last_feedback"] = ("error", title, msg)
        return

    if isinstance(resp, dict) and resp.get("task_id"):
        st.session_state["cc_active_task_id"] = resp["task_id"]
        st.session_state["cc_active_task"] = resp
        st.session_state["cc_new_task_mode"] = False
        st.session_state["cc_last_feedback"] = None


# ---------------------------------------------------------------------------
# Sub-renderers
# ---------------------------------------------------------------------------


def _render_api_error_banner(payload: Any, *, context: str) -> None:
    kind, msg = classify_api_error(payload)
    if kind == "auth_error":
        st.error(
            f"{msg}\n\nCheck `NEXUSTRADE_API_TOKEN` or loopback development settings.",
            title=f"{context} — Authentication failed",
            icon=":material/lock:",
        )
    elif kind == "unavailable":
        st.error(
            f"{msg}\n\nVerify the NexusTrade FastAPI backend is running. No assistant responses "
            "are simulated.",
            title=f"{context} — Backend unavailable",
            icon=":material/cloud_off:",
        )
    else:
        st.error(msg, title=f"{context} failed", icon=":material/error:")


def _render_safety_header(tools_payload: Any) -> None:
    backend_ok = isinstance(tools_payload, dict) and not is_api_error(tools_payload)
    router_loaded = (
        bool(((tools_payload or {}).get("models") or {}).get("llm_router_loaded"))
        if backend_ok
        else False
    )
    router_badge = (
        ":blue-badge[LLM ROUTER LOADED]" if router_loaded else ":gray-badge[LLM ROUTER IDLE (LAZY)]"
    )
    api_badge = ":green-badge[COMMAND CENTER API OK]" if backend_ok else (
        ":red-badge[COMMAND CENTER API ERROR]"
    )

    with st.container(border=True):
        c1, c2 = st.columns([2.2, 1.8], vertical_alignment="center")
        with c1:
            st.markdown(
                f"{api_badge}  {router_badge}  :gray-badge[PAPER ONLY]  "
                ":orange-badge[MANUAL APPROVAL REQUIRED]  :red-badge[NO LIVE ORDERS]"
            )
        with c2:
            st.caption(
                "Deterministic risk engine holds final veto · Kill switch authoritative · UI is "
                "not a security boundary.",
                text_alignment="right",
            )


def _render_confirmation_card(
    action: dict[str, Any],
    task_id: str,
    api_post: ApiPost,
) -> None:
    cid = str(action.get("confirmation_id") or "")
    tool_name = str(action.get("tool_name") or "unknown")
    permission = str(action.get("permission") or "config_change")
    summary = str(action.get("summary") or f"Execute {tool_name}")
    rationale = str(action.get("rationale") or "")
    expires = _ts_compact(action.get("expires_at"))
    args = action.get("arguments") or {}
    conf_key = build_confirmation_key(task_id, cid)
    already_submitted = st.session_state["cc_submitted_confirmations"].get(conf_key)

    with st.container(border=True):
        st.markdown(
            "#### :material/pending_actions: Confirmation required · "
            f"{permission_badge_md(permission)}"
        )
        st.warning(
            "Explicit backend confirmation is required before this action can run. "
            "Paper-only rules, deterministic risk validation, and manual order approval remain "
            "enforced.",
            title=summary,
            icon=":material/shield:",
        )
        mc1, mc2, mc3 = st.columns(3)
        mc1.caption(f"Tool: `{tool_name}`")
        mc2.caption(f"Confirmation ID: `{cid}`")
        mc3.caption(f"Expires: `{expires}`")
        if rationale:
            st.caption(f"Rationale: {rationale}")
        with st.expander("Proposed validated arguments", expanded=True):
            st.code(safe_json_preview(args), language="json")

        if already_submitted:
            st.info(
                f"Confirmation already submitted (`{already_submitted}`). Refresh task status to "
                "inspect updates.",
                icon=":material/verified:",
            )
            return

        b1, b2 = st.columns(2)
        if b1.button(
            "Approve & execute",
            key=f"cc_approve_{conf_key}",
            type="primary",
            icon=":material/check_circle:",
            width="stretch",
        ):
            st.session_state["cc_submitted_confirmations"][conf_key] = "approving"
            resp = _call_post(
                api_post,
                f"/command-center/tasks/{task_id}/confirmations/{cid}",
                {"approved": True},
                timeout=60.0,
            )
            if is_api_error(resp):
                st.session_state["cc_submitted_confirmations"].pop(conf_key, None)
                _render_api_error_banner(resp, context="Confirmation approval")
            else:
                st.session_state["cc_submitted_confirmations"][conf_key] = "approved"
                if isinstance(resp, dict) and isinstance(resp.get("task"), dict):
                    st.session_state["cc_active_task"] = resp["task"]
                st.toast(f"Approved {tool_name}.")
                st.rerun()

        if b2.button(
            "Reject action",
            key=f"cc_reject_{conf_key}",
            icon=":material/cancel:",
            width="stretch",
        ):
            st.session_state["cc_submitted_confirmations"][conf_key] = "rejecting"
            resp = _call_post(
                api_post,
                f"/command-center/tasks/{task_id}/confirmations/{cid}",
                {"approved": False},
                timeout=30.0,
            )
            if is_api_error(resp):
                st.session_state["cc_submitted_confirmations"].pop(conf_key, None)
                _render_api_error_banner(resp, context="Confirmation rejection")
            else:
                st.session_state["cc_submitted_confirmations"][conf_key] = "rejected"
                if isinstance(resp, dict) and isinstance(resp.get("task"), dict):
                    st.session_state["cc_active_task"] = resp["task"]
                st.toast(f"Rejected {tool_name}.")
                st.rerun()


def _render_backtest_results_panel(bt_view: dict[str, Any]) -> None:
    m = bt_view["metrics"]
    st.markdown(
        f"**Measured backtest** · `{bt_view.get('strategy_type')}` on "
        f"`{bt_view.get('symbol')}` (`{bt_view.get('timeframe')}`) · "
        f"source: `{bt_view.get('data_source')}`"
    )
    if bt_view.get("start_date") and bt_view.get("end_date"):
        st.caption(
            f"Period: `{_ts_compact(bt_view[(
                'start_date'
            )])}` → `{_ts_compact(bt_view['end_date'])}` "
            f"· Eval ID: `{bt_view.get('evaluation_id')}`"
        )

    sample_ok = bool(bt_view.get("sample_size_sufficient"))
    if sample_ok:
        st.markdown(":green-badge[:material/verified: Sample sufficient]")
    else:
        st.warning(
            m.get("insufficient_sample_reason")
            or f"Only {format_cc_metric(m.get(
                'total_trades'
            ), 'int')} trade(s); insufficient statistical evidence.",
            title="Insufficient sample size",
            icon=":material/warning:",
        )

    cards = [
        ("Net return", format_cc_metric(m.get("net_return_pct"), "pct")),
        ("Gross return", format_cc_metric(m.get("gross_return_pct"), "pct")),
        ("Win rate", format_cc_metric(m.get("win_rate_pct"), "pct", 1)),
        ("Profit factor", format_cc_metric(m.get("profit_factor"))),
        ("Expectancy", format_cc_metric(m.get("expectancy_per_trade"), "money")),
        ("Max drawdown", format_cc_metric(m.get("max_drawdown_pct"), "pct")),
        ("Sharpe", format_cc_metric(m.get("sharpe_ratio"))),
        ("Sortino", format_cc_metric(m.get("sortino_ratio"))),
        ("Calmar", format_cc_metric(m.get("calmar_ratio"))),
        ("Trades", format_cc_metric(m.get("total_trades"), "int")),
        ("Trading costs", format_cc_metric(m.get("total_trading_costs"), "money")),
        ("Sample", "Sufficient" if sample_ok else "Insufficient"),
    ]
    for row_start in range(0, len(cards), 2):
        cols = st.columns(2)
        for col, (lbl, val) in zip(cols, cards[row_start : row_start + 2], strict=False):
            col.metric(lbl, val, border=True)

    for warn in bt_view.get("warnings") or []:
        st.caption(f":orange[:material/warning:] {warn}")

    rob = bt_view.get("robustness")
    if isinstance(rob, dict):
        with st.expander("Out-of-sample & walk-forward results", expanded=False):
            st.caption(f"Verdict: `{rob.get('verdict', 'unavailable')}`")
            oos = rob.get("oos_metrics")
            if isinstance(oos, dict):
                oc1, oc2, oc3 = st.columns(3)
                oc1.metric("OOS return", format_cc_metric(oos.get("net_return_pct"), "pct"))
                oc2.metric("OOS Sharpe", format_cc_metric(oos.get("sharpe_ratio")))
                oc3.metric("OOS max DD", format_cc_metric(oos.get("max_drawdown_pct"), "pct"))
            wf = rob.get("walk_forward")
            if isinstance(wf, dict):
                st.caption(
                    f"Walk-forward windows completed: `{wf.get('completed_windows', 0)}` · "
                    f"consistency: `{wf.get('window_consistency_label', 'unavailable')}`"
                )


def _render_results_panel(task: dict[str, Any] | None) -> None:
    with st.container(border=True):
        st.markdown("#### :material/fact_check: Structured results")
        if not task:
            st.caption(
                "Run a task to inspect measured facts, backtest metrics, AI suggestions, and "
                "limitations."
            )
            return

        status = str(task.get("status") or "").lower()
        res = task.get("result") if isinstance(task.get("result"), dict) else None
        if status == "partial":
            st.warning(
                "Some steps failed or were rate-limited. Only verified tool outputs below are "
                "measured.",
                title="Partial result",
                icon=":material/warning:",
            )
        elif status == "failed":
            st.error(
                str(task.get("error") or "Task failed before completing."),
                title="Task failed",
                icon=":material/error:",
            )

        bt_view = extract_backtest_metrics_view(task)
        if bt_view is not None:
            _render_backtest_results_panel(bt_view)
            st.divider()

        comp_rows = extract_comparison_rows(task)
        if comp_rows:
            st.markdown("**Strategy comparison**")
            df = pd.DataFrame(
                [
                    {
                        "Rank": r.get("rank"),
                        "Strategy": r.get("strategy_type"),
                        "Score": r.get("aggregate_score"),
                        "Net ret %": r.get("avg_net_return_pct"),
                        "PF": r.get("avg_profit_factor"),
                        "Expectancy": r.get("avg_expectancy_per_trade"),
                        "Max DD %": r.get("worst_max_drawdown_pct"),
                        "Trades": r.get("total_trades"),
                        "Sample OK": r.get("sample_size_sufficient"),
                    }
                    for r in comp_rows
                ]
            )
            st.dataframe(df, hide_index=True, alt="Strategy comparison metrics table")
            st.echarts_chart(
                build_comparison_chart_option(comp_rows),
                height=220,
                alt="Strategy comparison score and net return bar chart",
            )
            st.divider()

        port = extract_portfolio_snapshot(task)
        if port is not None:
            st.markdown("**Authoritative paper portfolio**")
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Equity", format_cc_metric(port.get("total_value"), "money"))
            pc2.metric("Cash", format_cc_metric(port.get("cash"), "money"))
            pc3.metric("Total P&L", format_cc_metric(port.get("total_pnl"), "money"))
            positions = port.get("positions") or []
            if positions:
                st.dataframe(pd.DataFrame(positions), hide_index=True, alt="Open paper positions")
            else:
                st.caption("No open paper positions.")
            st.divider()

        scan = extract_scanner_snapshot(task)
        if scan is not None:
            st.markdown("**Opportunity scanner results**")
            cands = scan.get("candidates") or []
            if cands:
                st.dataframe(pd.DataFrame(cands), hide_index=True, alt="Scanner candidates")
            else:
                st.caption(scan.get("note") or "No qualifying scanner candidates.")
            st.divider()

        comm = extract_committee_snapshot(task)
        if comm is not None:
            st.markdown("**AI committee evidence**")
            if not comm.get("found"):
                st.caption(comm.get("note") or (
                    "No committee decision found; missing evidence is never fabricated."
                ))
            else:
                if comm.get("correlated_provider_warning"):
                    st.warning(
                        str(comm["correlated_provider_warning"]),
                        title="Correlated provider warning",
                    )
                if comm.get("reviewer_opinions"):
                    st.dataframe(pd.DataFrame(comm["reviewer_opinions"]), hide_index=True, alt=(
                        "Committee opinions"
                    ))
                elif comm.get("committee_summary"):
                    st.code(safe_json_preview(comm["committee_summary"]), language="json")
            st.divider()

        if res:
            facts = res.get("measured_facts") or []
            sugs = res.get("suggestions") or []
            limits = res.get("limitations") or []
            unavail = res.get("unavailable_data") or []
            if facts:
                st.markdown("**:blue[:material/verified:] Measured facts**")
                for item in facts:
                    st.markdown(f"- {item}")
            if sugs:
                st.markdown("**:gray[:material/lightbulb:] AI suggestions (not measured)**")
                for item in sugs:
                    st.markdown(f"- {item}")
            if limits:
                st.markdown("**:orange[:material/warning:] Limitations**")
                for item in limits:
                    st.markdown(f"- {item}")
            if unavail:
                st.markdown("**:gray[:material/help:] Unavailable data**")
                for item in unavail:
                    st.markdown(f"- {item}")


def _render_execution_panel(
    task: dict[str, Any] | None,
    api_get: ApiGet,
    api_post: ApiPost,
) -> None:
    with st.container(border=True):
        h1, h2 = st.columns([3.0, 0.85], vertical_alignment="center")
        h1.markdown("#### :material/account_tree: Task execution")
        if task and h2.button(
            ":material/refresh:", key="cc_refresh_task", help="Refresh task status", width="stretch"
        ):
            _load_active_task(api_get, str(task["task_id"]))
            st.rerun()

        if not task:
            st.caption("No active task yet. Submit a prompt or pick a starter command.")
            return

        tid = str(task.get("task_id") or "")
        status = str(task.get("status") or "planning").lower()
        raw_res = task.get("result")
        res: dict[str, Any] = raw_res if isinstance(raw_res, dict) else {}
        steps = task.get("steps") or []
        tool_results = task.get("tool_results") or []

        st.markdown(f"{status_badge_md(status)}  `{tid}`")
        c1, c2, c3 = st.columns(3)
        c1.metric("Tool calls", str(task.get("tool_calls_used", 0)))
        c2.metric("Completed", str(len(res.get("tools_succeeded") or [])))
        c3.metric("Failed", str(len(res.get("tools_failed") or [])))

        models_used = res.get("models_used") or []
        if models_used:
            fb_label = (
                ":orange-badge[FALLBACK USED]"
            ) if res.get("fallback_used") else ":green-badge[PRIMARY]"
            st.caption(f"Models: `{'`, `'.join(str(m) for m in models_used)}`  {fb_label}")
        if steps:
            last_step = steps[-1]
            step_tool = last_step.get("tool_name")
            tool_part = f"({step_tool}) " if step_tool else ""
            st.caption(
                f"Latest step #{last_step.get('step_index', 0)}: `{last_step.get('action')}` "
                f"{tool_part}— `{last_step.get('status')}`"
            )

        if tool_results:
            # Compact 3-column summary avoids horizontal clipping at 1024x768;
            # full permission & confirmation metadata live in the step timeline & Audit tab.
            rows = [
                {
                    "Tool": tr.get("tool_name"),
                    "Status": tr.get("status"),
                    "Time": f"{round(float(tr.get('duration_ms') or 0.0))} ms",
                }
                for tr in tool_results
            ]
            st.table(pd.DataFrame(rows), alt="Invoked tools execution summary")

        if status in _ACTIVE_TASK_STATUSES:
            if st.button(
                "Cancel task",
                key=f"cc_cancel_{tid}",
                icon=":material/stop_circle:",
                width="stretch",
            ):
                resp = _call_post(api_post, f"/command-center/tasks/{tid}/cancel", timeout=15.0)
                if is_api_error(resp):
                    _render_api_error_banner(resp, context="Cancel task")
                elif isinstance(resp, dict):
                    st.session_state["cc_active_task"] = resp
                    st.toast("Task cancelled.")
                    st.rerun()


def _render_model_health_card(
    tools_payload: Any,
    task: dict[str, Any] | None,
    *,
    compact: bool = False,
) -> None:
    with st.container(border=True):
        st.markdown("#### :material/neurology: Models & provider status")
        if is_api_error(tools_payload):
            _render_api_error_banner(tools_payload, context="Model metadata")
            return
        rows = extract_model_health_rows(tools_payload, task)
        if rows:
            if compact:
                compact_rows = [
                    {
                        "Role": f"**{r['Role']}**",
                        "Model & status": (
                            f"`{r['Model']}`  \n"
                            + (
                                ":green-badge[Used in active task]"
                                if r["Availability"] == "Used in active task"
                                else ":gray-badge[Configured (not live-probed)]"
                            )
                            + f" · {r['Response format']}"
                        ),
                    }
                    for r in rows
                ]
                st.table(
                    pd.DataFrame(compact_rows),
                    hide_index=True,
                    border="horizontal",
                    alt="Configured Command Center models",
                )
            else:
                st.table(
                    pd.DataFrame(rows),
                    hide_index=True,
                    border="horizontal",
                    alt="Configured Command Center models",
                )
        router_loaded = bool(((tools_payload or {}).get("models") or {}).get("llm_router_loaded"))
        st.caption(
            f"LLM router: `{'initialized' if router_loaded else 'lazy / not yet initialized'}`. "
            "Configured models are NOT marked healthy unless verified live."
        )


def _render_conversation_panel(
    tools_payload: Any,
    api_get: ApiGet,
    api_post: ApiPost,
) -> None:
    task = st.session_state.get("cc_active_task")

    # Compact responsive task toolbar (prevents clipping at 1024px & 1440px)
    t1, t2 = st.columns(2, vertical_alignment="bottom")
    if t1.button(
        "New task",
        key="cc_new_task_btn",
        icon=":material/add_comment:",
        width="stretch",
    ):
        st.session_state["cc_active_task_id"] = None
        st.session_state["cc_active_task"] = None
        st.session_state["cc_new_task_mode"] = True
        st.session_state["cc_last_submitted_sig"] = None
        st.session_state["cc_last_feedback"] = None
        st.rerun()

    if task and t2.button(
        "Reload task",
        key="cc_reload_conv",
        icon=":material/sync:",
        width="stretch",
    ):
        _load_active_task(api_get, str(task["task_id"]))
        st.rerun()

    st.session_state["cc_mode"] = st.segmented_control(
        "Model tier",
        options=list(_MODE_OPTIONS),
        default=st.session_state.get("cc_mode", "primary"),
        key="cc_mode_selector",
        width="stretch",
    ) or "primary"

    fb = st.session_state.get("cc_last_feedback")
    if fb:
        level, title, msg = fb
        if level == "error":
            st.error(msg, title=title, icon=":material/error:")
        elif level == "warning":
            st.warning(msg, title=title, icon=":material/warning:")
        else:
            st.info(msg, title=title)

    # First-use introduction & starter commands when no active task
    if not task:
        with st.container(border=True):
            st.markdown("#### :material/smart_toy: NexusTrade AI Command Center")
            st.markdown(
                "Ask in natural language to inspect strategies, run bounded historical backtests, "
                "compare evaluations, check portfolio exposure, explain committee decisions, or "
                "propose validated changes through NexusTrade's controlled tool registry."
            )
            st.caption(
                ":blue-badge[Read-only] direct · :violet-badge[Analysis] bounded · "
                ":orange-badge[Config change] confirm required · "
                ":red-badge[Paper action] confirm + risk veto + approval · "
                ":gray-badge[Prohibited] blocked"
            )

        st.caption("Starter commands")
        starter_items = list(STARTER_COMMANDS.items())
        for row_idx in range(0, len(starter_items), 2):
            s_cols = st.columns(2)
            for col, (s_label, s_prompt) in zip(
                s_cols, starter_items[row_idx : row_idx + 2], strict=False
            ):
                # Strip markdown icon token from key cleanly while keeping icon in button label.
                btn_key = f"cc_starter_{row_idx}_{starter_items.index((s_label, s_prompt))}"
                if col.button(
                    s_label,
                    key=btn_key,
                    disabled=is_api_error(tools_payload),
                    width="stretch",
                ):
                    _submit_prompt(api_post, s_prompt, force_new=True)
                    st.rerun()
    else:
        # Conversation history
        messages = task.get("messages") or []
        tool_results = task.get("tool_results") or []
        for idx, msg in enumerate(messages):
            role = msg.get("role", "assistant")
            content = str(msg.get("content") or "")
            avatar = ":material/person:" if role == "user" else ":material/smart_toy:"
            with st.chat_message(role, avatar=avatar):
                # Show compact tool timeline on the last assistant message.
                if role == "assistant" and idx == len(messages) - 1 and tool_results:
                    t_state: Literal["running", "complete", "error"] = (
                        "error" if task.get("status") == "failed" else "complete"
                    )
                    with st.status(
                        f"Executed {len(tool_results)} tool call(s)",
                        type="compact",
                        state=t_state,
                    ):
                        for tr in tool_results:
                            s_state: Literal["running", "complete", "error"] = (
                                "complete" if tr.get("status") == "succeeded" else "error"
                            )
                            with st.status(
                                f"{tr.get('tool_name')} · {tr.get('status')} ({float(tr.get(
                                    'duration_ms'
                                ) or 0.0):.0f} ms)",
                                type="step",
                                state=s_state,
                            ):
                                st.caption(
                                    f"Permission: `{tr.get('permission')}` · "
                                    f"Confirmation: `{tr.get('confirmation_status')}`"
                                )
                                if tr.get("summary"):
                                    st.write(str(tr["summary"]))
                                if tr.get("error"):
                                    st.error(str(tr["error"]))
                st.markdown(content)

        # Pending confirmation cards (always prominent!)
        for conf in task.get("pending_confirmations") or []:
            if isinstance(conf, dict) and conf.get("status") == "pending":
                _render_confirmation_card(conf, str(task["task_id"]), api_post)

    # Chat input (disabled during submission and when backend API is unreachable)
    input_disabled = is_api_error(tools_payload)
    prompt = st.chat_input(
        "Ask NexusTrade to discover strategies, backtest, compare, inspect portfolio, or explain…",
        submit_mode="disable",
        disabled=input_disabled,
        key="cc_chat_input",
    )
    if prompt:
        _submit_prompt(api_post, prompt)
        st.rerun()


def _render_history_tab(api_get: ApiGet) -> None:
    c1, c2 = st.columns([1.4, 0.8], vertical_alignment="bottom")
    status_filter = c1.selectbox(
        "Filter by status",
        options=[
            "All",
            "completed",
            "partial",
            "awaiting_confirmation",
            "running",
            "failed",
            "cancelled",
        ],
        key="cc_hist_status",
    )
    if c2.button(":material/refresh: Refresh history", key="cc_hist_refresh", width="stretch"):
        st.rerun()

    params: dict[str, Any] = {"limit": 50}
    if status_filter != "All":
        params["status"] = status_filter
    tasks = api_get("/command-center/tasks", **params)
    if is_api_error(tasks):
        _render_api_error_banner(tasks, context="Task history")
        return
    if not tasks:
        st.info("No Command Center tasks recorded yet.")
        return

    df = pd.DataFrame(
        [
            {
                "Task ID": t.get("task_id"),
                "Status": t.get("status"),
                "Objective": str(t.get("objective") or "")[:90],
                "Tools": t.get("tool_calls_used", 0),
                "Actor": t.get("actor"),
                "Updated": _ts_compact(t.get("updated_at")),
            }
            for t in tasks
        ]
    )
    st.dataframe(df, hide_index=True, alt="Command Center task history table")

    ids = [str(t["task_id"]) for t in tasks if t.get("task_id")]
    if ids:
        s1, s2 = st.columns([2.0, 1.0], vertical_alignment="bottom")
        chosen = s1.selectbox("Open task in Copilot", options=ids, key="cc_hist_open_id")
        if s2.button("Load task", key="cc_hist_load_btn", type="primary", width="stretch"):
            _load_active_task(api_get, chosen)
            st.session_state["cc_pending_view"] = "Copilot"
            st.rerun()


def _render_audit_tab(api_get: ApiGet) -> None:
    active_id = st.session_state.get("cc_active_task_id")
    c1, c2 = st.columns([1.8, 0.8], vertical_alignment="bottom")
    scope = c1.segmented_control(
        "Scope",
        options=["All recent"] + ([f"Task {active_id}"] if active_id else []),
        default="All recent",
        key="cc_audit_scope",
    )
    if c2.button(":material/refresh: Refresh audit", key="cc_audit_refresh", width="stretch"):
        st.rerun()

    if scope and active_id and scope.startswith("Task "):
        audits = api_get(f"/command-center/tasks/{active_id}/audit", limit=200)
    else:
        audits = api_get("/command-center/audit", limit=100)

    if is_api_error(audits):
        _render_api_error_banner(audits, context="Audit log")
        return
    if not audits:
        st.info("No Command Center tool audit records yet.")
        return

    df = pd.DataFrame(
        [
            {
                "Timestamp": _ts_compact(a.get("started_at")),
                "Task ID": a.get("task_id"),
                "Tool": a.get("tool_name"),
                "Actor": a.get("actor"),
                "Permission": a.get("permission"),
                "Confirm": a.get("confirmation_status"),
                "Status": a.get("status"),
                "ms": round(float(a.get("duration_ms") or 0.0), 1),
                "Args (redacted)": safe_json_preview(
                    a.get("arguments_redacted") or {}, max_chars=180
                ),
                "Error": str(a.get("error") or "")[:140],
            }
            for a in audits
        ]
    )
    st.dataframe(df, hide_index=True, alt="Command Center redacted audit trail")


def _render_tools_tab(tools_payload: Any, task: dict[str, Any] | None) -> None:
    if is_api_error(tools_payload):
        _render_api_error_banner(tools_payload, context="Registered tools")
        return
    tools = tools_payload.get("tools") or []
    limits = tools_payload.get("limits") or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered tools", str(tools_payload.get("count", len(tools))), border=True)
    c2.metric("Max tool calls", str(limits.get("max_tool_calls", "—")), border=True)
    c3.metric("Max backtests", str(limits.get("max_backtests_per_task", "—")), border=True)
    c4.metric("Concurrency", str(limits.get("max_concurrency", "—")), border=True)

    _render_model_health_card(tools_payload, task)

    perm_filter = st.pills(
        "Filter by permission",
        options=list(PERMISSION_META.keys()),
        selection_mode="multi",
        key="cc_tools_perm_filter",
    )
    filtered = [
        t for t in tools if not perm_filter or str(t.get("permission")) in set(perm_filter)
    ]
    df = pd.DataFrame(
        [
            {
                "Tool": t.get("name"),
                "Category": t.get("category"),
                "Permission": t.get("permission"),
                "Confirm": bool(t.get("requires_confirmation")),
                "Timeout (s)": t.get("timeout_seconds"),
                "Description": str(t.get("description") or "")[:120],
            }
            for t in filtered
        ]
    )
    st.dataframe(df, hide_index=True, alt="Registered Command Center tools and permissions")


# ---------------------------------------------------------------------------
# Public workspace entry point
# ---------------------------------------------------------------------------


def render_command_center_ws(
    api_get: ApiGet,
    api_post: ApiPost,
    navigate_to: NavigateFn | None = None,
) -> None:
    """Render the dedicated NexusTrade 2.0 AI Command Center workspace."""
    _init_cc_state()

    tools_payload = api_get("/command-center/tools")
    _render_safety_header(tools_payload)

    if st.session_state.get("cc_pending_view"):
        st.session_state["cc_view_selector"] = st.session_state.pop("cc_pending_view")

    view = st.segmented_control(
        "Command Center view",
        options=list(_VIEW_OPTIONS),
        default="Copilot",
        key="cc_view_selector",
        label_visibility="collapsed",
    ) or "Copilot"

    active_task = st.session_state.get("cc_active_task")

    if view == "Copilot":
        # Balanced split gives right-hand KPI cards & execution table room at 1024x768
        # while keeping the conversation panel comfortable at 1440x900.
        left, right = st.columns([1.12, 1.0], gap="medium")
        with left:
            _render_conversation_panel(tools_payload, api_get, api_post)
        with right:
            _render_execution_panel(active_task, api_get, api_post)
            _render_results_panel(active_task)
            _render_model_health_card(tools_payload, active_task, compact=True)
    elif view == "History & tasks":
        _render_history_tab(api_get)
    elif view == "Audit log":
        _render_audit_tab(api_get)
    else:
        _render_tools_tab(tools_payload, active_task)
