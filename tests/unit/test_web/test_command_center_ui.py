"""Dedicated UI & helper tests for NexusTrade 2.0 AI Command Center workspace (Phase 2)."""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from nexustrade.web import command_center_view as ccv
from nexustrade.web.dashboard import WORKSPACES


def _sample_tools_payload(*, llm_loaded: bool = False) -> dict[str, Any]:
    return {
        "count": 35,
        "paper_only": True,
        "manual_approval_required": True,
        "live_execution_possible": False,
        "models": {
            "primary": "openai/gpt-oss-120b",
            "fallback": "openai/gemini-3.5-flash-lite",
            "lightweight": "openai/gpt-oss-20b",
            "complex": "openai/nemotron-3-nano-30b-reasoning",
            "primary_use_response_format": False,
            "llm_router_loaded": llm_loaded,
            "fallback_candidates": [
                {"provider": "openai", "model": "openai/gpt-oss-20b", "channel": "fast", "use_response_format": False},
                {"provider": "openai", "model": "openai/gemini-3.5-flash-lite", "channel": "fast", "use_response_format": True},
            ],
        },
        "limits": {
            "max_steps": 8,
            "max_tool_calls": 10,
            "max_backtests_per_task": 4,
            "max_concurrency": 1,
            "timeout_seconds": 20.0,
        },
        "tools": [
            {
                "name": "list_strategies",
                "category": "strategy",
                "description": "List built-in strategies.",
                "permission": "read_only",
                "requires_confirmation": False,
                "timeout_seconds": 10.0,
            },
            {
                "name": "apply_strategy_config",
                "category": "configuration",
                "description": "Persist strategy config.",
                "permission": "config_change",
                "requires_confirmation": True,
                "timeout_seconds": 10.0,
            },
            {
                "name": "execute_live_order",
                "category": "security",
                "description": "PROHIBITED live order.",
                "permission": "prohibited",
                "requires_confirmation": False,
                "timeout_seconds": 1.0,
            },
        ],
    }


def _make_task(
    *,
    task_id: str = "cct_ui_1",
    status: str = "completed",
    answer: str = "Listed 13 strategies.",
    tool_results: list[dict[str, Any]] | None = None,
    pending_confirmations: list[dict[str, Any]] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "actor": "local_loopback",
        "objective": "List strategies",
        "status": status,
        "updated_at": "2026-12-29T06:30:00+00:00",
        "tool_calls_used": len(tool_results or []),
        "error": error,
        "messages": [
            {"role": "user", "content": "List strategies"},
            {"role": "assistant", "content": answer},
        ],
        "steps": [
            {"step_index": 0, "action": "call_tool", "tool_name": "list_strategies", "status": "succeeded"},
        ],
        "tool_results": tool_results
        if tool_results is not None
        else [
            {
                "tool_name": "list_strategies",
                "permission": "read_only",
                "confirmation_status": "not_required",
                "status": "succeeded",
                "duration_ms": 4.2,
                "summary": "Listed 13 built-in strategies.",
                "data": {"count": 13},
            }
        ],
        "pending_confirmations": pending_confirmations or [],
        "result": {
            "answer": answer,
            "measured_facts": ["13 built-in strategies exist."],
            "suggestions": ["Backtest before paper testing."],
            "limitations": [],
            "unavailable_data": [],
            "tools_succeeded": ["list_strategies"],
            "tools_failed": [],
            "models_used": ["openai:openai/gpt-oss-120b"],
            "fallback_used": False,
        },
    }


def _cc_test_script(api_map, calls, post_handler=None):
    from typing import Any as _Any

    from nexustrade.web.command_center_view import render_command_center_ws

    def _get(path: str, **params: _Any) -> _Any:
        calls.append(("GET", path, params))
        return api_map.get(path, [])

    def _post(path: str, payload: _Any | None = None, timeout: float = 60.0) -> _Any:
        calls.append(("POST", path, payload))
        if post_handler is not None:
            return post_handler(path, payload)
        return {"_error": f"unmocked POST {path}"}

    render_command_center_ws(_get, _post)


def _run_cc_app(
    api_map: dict[str, Any],
    *,
    post_handler: Any | None = None,
    initial_state: dict[str, Any] | None = None,
) -> tuple[AppTest, list[tuple[str, str, Any]]]:
    calls: list[tuple[str, str, Any]] = []
    at = AppTest.from_function(
        _cc_test_script,
        kwargs={"api_map": api_map, "calls": calls, "post_handler": post_handler},
    )
    if initial_state:
        for k, v in initial_state.items():
            at.session_state[k] = v
    at.run(timeout=15)
    return at, calls


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------


def test_all_nine_existing_workspaces_preserved_plus_command_center() -> None:
    expected = {
        "Trading Dashboard",
        "Market Terminal",
        "Opportunity Scanner",
        "AI Committee",
        "Strategy Lab",
        "Trade Setup",
        "Paper Trading",
        "Performance & Risk",
        "System Health",
        "AI Command Center",
    }
    assert expected.issubset(set(WORKSPACES.keys()))


def test_format_cc_metric_never_turns_missing_into_zero() -> None:
    assert ccv.format_cc_metric(None) == "Unavailable"
    assert ccv.format_cc_metric(None, "pct") == "Unavailable"
    assert ccv.format_cc_metric(None, "money") == "Unavailable"
    assert ccv.format_cc_metric(float("nan")) == "Unavailable"
    assert ccv.format_cc_metric(True) == "Unavailable"
    assert ccv.format_cc_metric(6.0016, "pct") == "6.00%"
    assert ccv.format_cc_metric(1, "int") == "1"


def test_extract_backtest_metrics_flags_insufficient_sample_and_single_trade_win_rate() -> None:
    task = _make_task(
        tool_results=[
            {
                "tool_name": "run_strategy_backtest",
                "permission": "analysis",
                "confirmation_status": "not_required",
                "status": "succeeded",
                "duration_ms": 1200.0,
                "data": {
                    "evaluation_id": "eval_x",
                    "strategy_type": "ema_crossover",
                    "symbol": "AAPL",
                    "timeframe": "1d",
                    "data_source": "yahoo_readonly",
                    "start_date": "2026-07-01T00:00:00Z",
                    "end_date": "2026-12-28T00:00:00Z",
                    "metrics": {
                        "net_return_pct": 6.0,
                        "gross_return_pct": 6.4,
                        "win_rate_pct": 100.0,
                        "profit_factor": None,
                        "max_drawdown_pct": 3.7,
                        "total_trades": 1,
                        "sample_size_sufficient": False,
                        "insufficient_sample_reason": "trades=1 < 20",
                    },
                },
            }
        ]
    )
    view = ccv.extract_backtest_metrics_view(task)
    assert view is not None
    assert view["sample_size_sufficient"] is False
    joined = " | ".join(view["warnings"]).lower()
    assert "unreliable win rate" in joined
    assert "profit factor is unavailable" in joined


def test_model_health_distinguishes_configured_from_used() -> None:
    rows = ccv.extract_model_health_rows(_sample_tools_payload(), _make_task())
    by_role = {r["Role"]: r for r in rows}
    assert by_role["Primary"]["Availability"] == "Used in active task"
    assert by_role["Fallback #1"]["Availability"] == "Configured (not live-probed)"
    assert by_role["Fallback #2"]["Availability"] == "Configured (not live-probed)"


def test_classify_api_error_categories() -> None:
    assert ccv.classify_api_error({"_error": "401 Missing token"})[0] == "auth_error"
    assert ccv.classify_api_error({"_error": "403 Forbidden"})[0] == "auth_error"
    assert ccv.classify_api_error({"_error": "backend unreachable at http://x"})[0] == "unavailable"
    assert ccv.classify_api_error({"_error": "429 rate limit"})[0] == "rate_limited"
    assert ccv.classify_api_error({"_error": "404 not found"})[0] == "not_found"


# ---------------------------------------------------------------------------
# AppTest UI integration tests
# ---------------------------------------------------------------------------


def test_ui_loads_tools_and_shows_paper_only_safeguards() -> None:
    at, calls = _run_cc_app({"/command-center/tools": _sample_tools_payload()})
    assert not at.exception
    assert any(c[0] == "GET" and c[1] == "/command-center/tools" for c in calls)
    all_md = "\n".join(m.value for m in at.markdown)
    assert "PAPER ONLY" in all_md
    assert "MANUAL APPROVAL REQUIRED" in all_md
    assert "NO LIVE ORDERS" in all_md
    assert "LLM ROUTER IDLE (LAZY)" in all_md


def test_ui_api_unavailable_and_auth_failure_states() -> None:
    at_down, _ = _run_cc_app({"/command-center/tools": {"_error": "backend unreachable at http://127.0.0.1:8085"}})
    assert not at_down.exception
    assert any("Backend unavailable" in (e.value or "") or "unreachable" in (e.value or "").lower() for e in at_down.error)

    at_auth, _ = _run_cc_app({"/command-center/tools": {"_error": "401 Missing or invalid API authentication token."}})
    assert not at_auth.exception
    assert any("401" in (e.value or "") for e in at_auth.error)


def test_ui_completed_partial_and_failed_task_rendering() -> None:
    bt_res = [
        {
            "tool_name": "run_strategy_backtest",
            "permission": "analysis",
            "confirmation_status": "not_required",
            "status": "succeeded",
            "duration_ms": 2100.0,
            "data": {
                "evaluation_id": "eval_1",
                "strategy_type": "ema_crossover",
                "symbol": "AAPL",
                "timeframe": "1d",
                "data_source": "yahoo_readonly",
                "metrics": {
                    "net_return_pct": 6.0,
                    "gross_return_pct": 6.4,
                    "win_rate_pct": 100.0,
                    "profit_factor": None,
                    "expectancy_per_trade": None,
                    "max_drawdown_pct": 3.7,
                    "total_trades": 1,
                    "sample_size_sufficient": False,
                },
            },
        }
    ]
    # Partial task with backtest metrics
    at_p, _ = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        initial_state={"cc_active_task_id": "cct_p", "cc_active_task": _make_task(task_id="cct_p", status="partial", tool_results=bt_res)},
    )
    assert not at_p.exception
    warnings_text = " | ".join(w.value for w in at_p.warning)
    assert "only verified tool outputs" in warnings_text.lower() or "partial" in " ".join(m.value.lower() for m in at_p.markdown)
    metric_vals = {m.label: m.value for m in at_p.metric}
    assert metric_vals["Profit factor"] == "Unavailable"
    assert metric_vals["Expectancy"] == "Unavailable"
    assert metric_vals["Sample"] == "Insufficient"

    # Failed task
    at_f, _ = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        initial_state={"cc_active_task_id": "cct_f", "cc_active_task": _make_task(task_id="cct_f", status="failed", error="All models rate-limited")},
    )
    assert not at_f.exception
    assert any("rate-limited" in (e.value or "").lower() for e in at_f.error)


def test_ui_confirmation_approve_reject_and_duplicate_guard() -> None:
    pending_conf = [
        {
            "confirmation_id": "ccc_99",
            "tool_name": "apply_strategy_config",
            "permission": "config_change",
            "summary": "Save TestEMA config",
            "rationale": "Requested by user",
            "arguments": {"name": "TestEMA", "strategy_type": "ema_crossover"},
            "expires_at": "2026-12-29T07:00:00+00:00",
            "status": "pending",
        }
    ]
    task = _make_task(task_id="cct_c1", status="awaiting_confirmation", pending_confirmations=pending_conf)

    def _post_approve(path: str, payload: Any) -> Any:
        assert path == "/command-center/tasks/cct_c1/confirmations/ccc_99"
        assert payload == {"approved": True}
        updated = _make_task(task_id="cct_c1", status="completed", answer="Config saved.")
        return {"confirmation": {"status": "executed"}, "task": updated}

    at, calls = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        post_handler=_post_approve,
        initial_state={"cc_active_task_id": "cct_c1", "cc_active_task": task},
    )
    assert not at.exception
    approve_btn = next(b for b in at.button if b.key == "cc_approve_cct_c1:ccc_99")
    approve_btn.click().run(timeout=15)
    assert not at.exception
    assert any(c[0] == "POST" and c[1].endswith("/confirmations/ccc_99") and c[2] == {"approved": True} for c in calls)
    assert at.session_state["cc_submitted_confirmations"]["cct_c1:ccc_99"] == "approved"

    # Rejection flow
    def _post_reject(path: str, payload: Any) -> Any:
        assert payload == {"approved": False}
        return {"confirmation": {"status": "rejected"}, "task": _make_task(task_id="cct_c1", status="cancelled", answer="Rejected.")}

    at_r, calls_r = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        post_handler=_post_reject,
        initial_state={"cc_active_task_id": "cct_c1", "cc_active_task": task},
    )
    reject_btn = next(b for b in at_r.button if b.key == "cc_reject_cct_c1:ccc_99")
    reject_btn.click().run(timeout=15)
    assert not at_r.exception
    assert any(c[0] == "POST" and c[2] == {"approved": False} for c in calls_r)
    assert at_r.session_state["cc_active_task"]["status"] == "cancelled"

    # Duplicate submission guard hides buttons once already submitted.
    at_dup, _ = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        initial_state={
            "cc_active_task_id": "cct_c1",
            "cc_active_task": task,
            "cc_submitted_confirmations": {"cct_c1:ccc_99": "approved"},
        },
    )
    assert not any(b.key == "cc_approve_cct_c1:ccc_99" for b in at_dup.button)


def test_ui_cancel_refresh_and_submit_followup() -> None:
    task = _make_task(task_id="cct_run", status="awaiting_confirmation")

    def _post(path: str, payload: Any) -> Any:
        if path.endswith("/cancel"):
            return _make_task(task_id="cct_run", status="cancelled", answer="Cancelled.")
        if path.endswith("/messages"):
            return _make_task(task_id="cct_run", status="completed", answer="Follow-up done.")
        return {"_error": f"unexpected {path}"}

    at, calls = _run_cc_app(
        {
            "/command-center/tools": _sample_tools_payload(),
            "/command-center/tasks/cct_run": task,
        },
        post_handler=_post,
        initial_state={"cc_active_task_id": "cct_run", "cc_active_task": task},
    )
    refresh_btn = next(b for b in at.button if b.key == "cc_refresh_task")
    refresh_btn.click().run(timeout=15)
    assert any(c[0] == "GET" and c[1] == "/command-center/tasks/cct_run" for c in calls)

    cancel_btn = next(b for b in at.button if b.key == "cc_cancel_cct_run")
    cancel_btn.click().run(timeout=15)
    assert any(c[0] == "POST" and c[1] == "/command-center/tasks/cct_run/cancel" for c in calls)
    assert at.session_state["cc_active_task"]["status"] == "cancelled"


def test_ui_new_task_submission_and_followup_duplicate_guard() -> None:
    post_count = 0

    def _post(path: str, payload: Any) -> Any:
        nonlocal post_count
        post_count += 1
        return _make_task(task_id="cct_new", status="completed", answer="Created task response.")

    at, calls = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        post_handler=_post,
    )
    at.chat_input[0].set_value("List built-in strategies").run(timeout=15)
    assert not at.exception
    assert post_count == 1
    assert any(c[0] == "POST" and c[1] == "/command-center/tasks" for c in calls)
    assert at.session_state["cc_active_task_id"] == "cct_new"

    # Follow-up sends to /messages on active task ID.
    at.chat_input[0].set_value("Explain profit factor").run(timeout=15)
    assert not at.exception
    assert any(c[0] == "POST" and c[1] == "/command-center/tasks/cct_new/messages" for c in calls)

    # M3: identical follow-up prompt after completion MUST be accepted again (not silently dropped).
    before = post_count
    at.chat_input[0].set_value("Explain profit factor").run(timeout=15)
    assert not at.exception
    assert post_count == before + 1


def test_ui_audit_and_tools_tabs() -> None:
    api_map = {
        "/command-center/tools": _sample_tools_payload(llm_loaded=True),
        "/command-center/audit": [
            {
                "started_at": "2026-12-29T06:00:00Z",
                "task_id": "cct_a1",
                "tool_name": "list_strategies",
                "actor": "local_loopback",
                "permission": "read_only",
                "confirmation_status": "not_required",
                "status": "succeeded",
                "duration_ms": 3.1,
                "arguments_redacted": {},
                "error": None,
            }
        ],
    }
    at, calls = _run_cc_app(api_map, initial_state={"cc_view_selector": "Audit log"})
    assert not at.exception
    assert any(c[0] == "GET" and c[1] == "/command-center/audit" for c in calls)
    assert len(at.dataframe) >= 1

    at_t, _ = _run_cc_app(api_map, initial_state={"cc_view_selector": "Tools & models"})
    assert not at_t.exception
    assert len(at_t.table) >= 1  # models table
    assert list(at_t.table[0].value.columns) == ["Role", "Model", "Availability", "Response format"]
    assert len(at_t.dataframe) >= 1  # tools table


def test_ui_copilot_model_health_card_uses_compact_non_scrolling_table() -> None:
    at, _ = _run_cc_app(
        {"/command-center/tools": _sample_tools_payload()},
        initial_state={"cc_active_task_id": "cct_ui_1", "cc_active_task": _make_task()},
    )
    assert not at.exception
    model_tables = [t for t in at.table if list(t.value.columns) == ["Role", "Model & status"]]
    assert len(model_tables) == 1
    df = model_tables[0].value
    assert len(df) == 4
    joined = " | ".join(str(v) for v in df["Model & status"].tolist())
    assert "openai/gpt-oss-120b" in joined
    assert "openai/nemotron-3-nano-30b-reasoning" in joined
    assert "Used in active task" in joined
    assert "Configured (not live-probed)" in joined
    assert "strict prompt" in joined
    assert "json_object" in joined
