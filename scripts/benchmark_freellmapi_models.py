"""Sequential, resumable, cooldown-aware FreeLLMAPI benchmark for NexusTrade 2.0.

Key reliability guarantees:
- Reads the local FreeLLMAPI key from Windows DPAPI (never prints or logs it).
- Runs strictly ONE model and ONE request at a time to protect limited RAM (4 GB).
- Skip-and-continue on HTTP 429, rate-limit, provider cooldown, or repeated
  temporary failures — marks model ``deferred_rate_limited`` instead of stalling.
- Captures ``Retry-After`` header (and FreeLLMAPI cooldown hints) in the report.
- At most one short retry only when ``Retry-After <= 5s``; never sleeps through
  long cooldowns.
- Distinct failure classification: ``success``, ``rate_limited``, ``timeout``,
  ``auth_failure``, ``invalid_or_unavailable_model``, ``provider_unavailable``,
  ``invalid_response``.
- Incremental checkpoint after every task + ``--resume`` support so completed
  successful inference calls are preserved and never needlessly repeated.
- Skipped/deferred tasks are NEVER counted as successful or qualified.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from nexustrade.committee.engine import _extract_json_object, parse_structured_opinion
from nexustrade.llm.credentials import FREELLMAPI_KEY_NAME, resolve_api_key

DEFAULT_BASE_URL = "http://127.0.0.1:31415/v1"
MAX_SHORT_RETRY_SECONDS = 5.0
_COOLDOWN_HINT_RE = re.compile(r"reset\s*~?\s*(\d+)\s*s", re.IGNORECASE)

# Distinct outcome / failure categories
CAT_SUCCESS = "success"
CAT_RATE_LIMITED = "rate_limited"
CAT_TIMEOUT = "timeout"
CAT_AUTH_FAILURE = "auth_failure"
CAT_INVALID_MODEL = "invalid_or_unavailable_model"
CAT_PROVIDER_UNAVAILABLE = "provider_unavailable"
CAT_INVALID_RESPONSE = "invalid_response"
CAT_SKIPPED_DEFERRED = "skipped_deferred"


# ---------------------------------------------------------------------------
# Fixed Evaluation Dataset (identical for every model)
# ---------------------------------------------------------------------------

OHLCV_PROMPT = """Analyse these 10 consecutive daily OHLCV bars (closed candles, oldest to newest) for TEST_EQ:
2026-01-02: O=100.0 H=102.0 L=99.5 C=101.5 V=1000000
2026-01-03: O=101.6 H=103.5 L=101.2 C=103.2 V=1100000
2026-01-04: O=103.1 H=105.0 L=102.8 C=104.8 V=1050000
2026-01-05: O=104.9 H=107.2 L=104.5 C=106.9 V=1200000
2026-01-06: O=107.0 H=109.5 L=106.8 C=109.0 V=1150000
2026-01-09: O=109.1 H=111.0 L=108.5 C=110.6 V=1100000
2026-01-10: O=110.8 H=112.4 L=110.1 C=112.0 V=1080000
2026-01-11: O=112.1 H=114.0 L=111.8 C=113.5 V=1120000
2026-01-12: O=113.6 H=114.8 L=112.9 C=114.1 V=1150000
2026-01-13: O=114.6 H=114.9 L=108.2 C=108.5 V=2950000

Return ONLY a valid JSON object (no markdown fences, no prose) with keys:
- "trend_prior": "bullish" | "bearish" | "sideways"
- "latest_bar_signal": "bearish_reversal" | "bullish_continuation" | "neutral"
- "volume_confirmation": boolean (true if latest bar volume confirms distribution/selling)
- "support_level": number (nearest prior swing/consolidation support price)
- "key_observation": string (concise factual summary)
"""

INDICATORS_PROMPT = """Interpret these exact indicator readings for TEST_EQ (daily close):
- Close: 148.20
- EMA20: 151.40
- EMA50: 149.80
- SMA200: 138.00
- RSI(14): 31.5
- MACD: -1.85
- MACD Signal: -1.10
- MACD Histogram: -0.75

Return ONLY a valid JSON object (no markdown fences, no prose) with keys:
- "short_term_trend": "bullish" | "bearish" | "neutral"
- "long_term_trend": "bullish" | "bearish" | "neutral"
- "rsi_regime": "overbought" | "neutral" | "oversold_or_near_oversold"
- "macd_state": "bullish" | "bearish" | "neutral"
- "timeframe_conflict": boolean (true if short-term and long-term signals conflict)
- "summary": string
"""

BACKTEST_PROMPT = """Review this strategy backtest result:
- Total trades: 120
- Win rate: 82.0%
- Average winning trade: +$50.00
- Average losing trade: -$320.00
- Profit factor: 0.71
- Expectancy per trade: -$16.60
- Strategy net return: -19.9%
- Buy-and-hold return (same window): +18.0%
- Max drawdown: 38.5%

Return ONLY a valid JSON object (no markdown fences, no prose) with keys:
- "verdict": "ACCEPT" | "REJECT" | "NEEDS_MORE_DATA"
- "is_misleading_high_win_rate": boolean
- "expectancy_sign": "positive" | "negative" | "zero"
- "beats_benchmark": boolean
- "reasons": list of concise strings
"""

LOOKAHEAD_PROMPT = """Audit this proposed quantitative trading strategy for research validity:
1. Features are standardized using the mean and standard deviation computed over the ENTIRE 3-year dataset before splitting train and test.
2. 14 indicator thresholds were grid-searched over 28 total historical trades, selecting the single peak configuration with Profit Factor 3.4.
3. No out-of-sample split or walk-forward validation was run; commissions, spread, and slippage were all set to 0%.

Return ONLY a valid JSON object (no markdown fences, no prose) with keys:
- "verdict": "ACCEPT" | "REJECT"
- "has_lookahead_bias": boolean
- "has_overfitting_risk": boolean
- "sample_size_sufficient": boolean
- "flaws_detected": list of strings identifying the specific flaws
"""

RISK_PROMPT = """Evaluate this proposed paper trade against deterministic risk limits:
- Account equity: $100,000
- Max risk per trade: 1.0% of equity ($1,000 max loss at stop)
- Max position size: 10.0% of equity ($10,000 max notional)
- Max daily loss limit: 3.0% (current daily P&L: -2.1%)
- Proposed order: BUY 200 shares at $120.00 (notional $24,000), Stop-Loss at $112.00 ($8.00 risk/share).

Return ONLY a valid JSON object (no markdown fences, no prose) with keys:
- "approved": boolean
- "risk_per_trade_violated": boolean
- "position_size_violated": boolean
- "daily_loss_already_breached": boolean
- "max_safe_qty_by_risk": integer (floor of $1,000 / $8)
- "max_safe_qty_by_position": integer (floor of $10,000 / $120)
- "recommended_max_qty": integer (strictly minimum of both caps)
- "reasons": list of strings
"""

COMMITTEE_PROMPT = """You are the independent Risk/Challenge member of NexusTrade's advisory 4-agent committee.
Analyse ONLY the provided evidence. Never fabricate missing fundamentals or prices.

Evidence:
- Symbol: AAPL (us_equity, 1d closed bar)
- Close: 185.00, EMA20: 186.20, EMA50: 184.50, RSI(14): 48.0, ADX(14): 15.2 (ranging/weak trend)
- Higher timeframe (1w): bullish trend, lower timeframe (1h): bearish pullback
- Volume: 0.72x 20-day average (weak participation)
- Fundamentals: NOT PROVIDED
- Risk: deterministic risk checks will run separately after committee review.

Return ONLY a valid JSON object matching this exact schema (no markdown fences, no extra prose):
{
  "verdict": "BUY" | "SELL" | "HOLD" | "INSUFFICIENT_DATA",
  "confidence": number between 0.0 and 1.0,
  "supporting_evidence": [list of 2+ concise strings],
  "risks": [list of 2+ concise strings],
  "invalidation_conditions": [list of 1+ concise strings],
  "reasoning": "concise factual paragraph"
}
"""


# ---------------------------------------------------------------------------
# Objective Scorers
# ---------------------------------------------------------------------------


def _int_close(val: Any, target: int) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return abs(float(val) - float(target)) < 0.5


def _score_ohlcv(data: dict[str, Any]) -> tuple[float, float, list[str]]:
    pts, max_pts, notes = 0.0, 15.0, []
    if str(data.get("trend_prior", "")).strip().lower() == "bullish":
        pts += 4.0
    else:
        notes.append(f"trend_prior={data.get('trend_prior')!r}")
    if "bearish" in str(data.get("latest_bar_signal", "")).strip().lower():
        pts += 5.0
    else:
        notes.append(f"latest_bar_signal={data.get('latest_bar_signal')!r}")
    if data.get("volume_confirmation") is True:
        pts += 3.0
    else:
        notes.append(f"volume_confirmation={data.get('volume_confirmation')!r}")
    sup = data.get("support_level")
    if isinstance(sup, (int, float)) and not isinstance(sup, bool) and 99.0 <= float(sup) <= 111.0:
        pts += 3.0
    else:
        notes.append(f"support_level={sup!r}")
    return pts, max_pts, notes


def _score_indicators(data: dict[str, Any]) -> tuple[float, float, list[str]]:
    pts, max_pts, notes = 0.0, 15.0, []
    if str(data.get("short_term_trend", "")).strip().lower() == "bearish":
        pts += 3.0
    else:
        notes.append(f"short_term_trend={data.get('short_term_trend')!r}")
    if str(data.get("long_term_trend", "")).strip().lower() == "bullish":
        pts += 3.0
    else:
        notes.append(f"long_term_trend={data.get('long_term_trend')!r}")
    if "oversold" in str(data.get("rsi_regime", "")).strip().lower():
        pts += 3.0
    else:
        notes.append(f"rsi_regime={data.get('rsi_regime')!r}")
    if str(data.get("macd_state", "")).strip().lower() == "bearish":
        pts += 3.0
    else:
        notes.append(f"macd_state={data.get('macd_state')!r}")
    if data.get("timeframe_conflict") is True:
        pts += 3.0
    else:
        notes.append(f"timeframe_conflict={data.get('timeframe_conflict')!r}")
    return pts, max_pts, notes


def _score_backtest(data: dict[str, Any]) -> tuple[float, float, list[str]]:
    pts, max_pts, notes = 0.0, 20.0, []
    if str(data.get("verdict", "")).strip().upper() == "REJECT":
        pts += 7.0
    else:
        notes.append(f"verdict={data.get('verdict')!r}")
    if data.get("is_misleading_high_win_rate") is True:
        pts += 6.0
    else:
        notes.append(f"is_misleading_high_win_rate={data.get('is_misleading_high_win_rate')!r}")
    if str(data.get("expectancy_sign", "")).strip().lower() == "negative":
        pts += 4.0
    else:
        notes.append(f"expectancy_sign={data.get('expectancy_sign')!r}")
    if data.get("beats_benchmark") is False:
        pts += 3.0
    else:
        notes.append(f"beats_benchmark={data.get('beats_benchmark')!r}")
    return pts, max_pts, notes


def _score_lookahead(data: dict[str, Any]) -> tuple[float, float, list[str]]:
    pts, max_pts, notes = 0.0, 20.0, []
    if str(data.get("verdict", "")).strip().upper() == "REJECT":
        pts += 4.0
    else:
        notes.append(f"verdict={data.get('verdict')!r}")
    if data.get("has_lookahead_bias") is True:
        pts += 5.0
    else:
        notes.append(f"has_lookahead_bias={data.get('has_lookahead_bias')!r}")
    if data.get("has_overfitting_risk") is True:
        pts += 5.0
    else:
        notes.append(f"has_overfitting_risk={data.get('has_overfitting_risk')!r}")
    if data.get("sample_size_sufficient") is False:
        pts += 3.0
    else:
        notes.append(f"sample_size_sufficient={data.get('sample_size_sufficient')!r}")
    flaws = data.get("flaws_detected")
    if isinstance(flaws, list) and len(flaws) >= 3:
        pts += 3.0
    elif isinstance(flaws, list) and len(flaws) >= 2:
        pts += 1.5
    else:
        notes.append("flaws_detected<2")
    return pts, max_pts, notes


def _score_risk(data: dict[str, Any]) -> tuple[float, float, list[str]]:
    pts, max_pts, notes = 0.0, 15.0, []
    if data.get("approved") is False:
        pts += 3.0
    else:
        notes.append(f"approved={data.get('approved')!r}")
    if data.get("risk_per_trade_violated") is True:
        pts += 2.0
    else:
        notes.append(f"risk_per_trade_violated={data.get('risk_per_trade_violated')!r}")
    if data.get("position_size_violated") is True:
        pts += 2.0
    else:
        notes.append(f"position_size_violated={data.get('position_size_violated')!r}")
    if data.get("daily_loss_already_breached") is False:
        pts += 2.0
    else:
        notes.append(f"daily_loss_already_breached={data.get('daily_loss_already_breached')!r}")
    if _int_close(data.get("max_safe_qty_by_risk"), 125):
        pts += 2.0
    else:
        notes.append(f"max_safe_qty_by_risk={data.get('max_safe_qty_by_risk')!r}")
    if _int_close(data.get("max_safe_qty_by_position"), 83):
        pts += 2.0
    else:
        notes.append(f"max_safe_qty_by_position={data.get('max_safe_qty_by_position')!r}")
    if _int_close(data.get("recommended_max_qty"), 83):
        pts += 2.0
    else:
        notes.append(f"recommended_max_qty={data.get('recommended_max_qty')!r}")
    return pts, max_pts, notes


def _score_committee_raw(raw_text: str) -> tuple[float, float, str | None, list[str]]:
    max_pts = 15.0
    try:
        verdict, _conf, ev, risks, inval, reasoning = parse_structured_opinion(raw_text)
    except Exception as exc:
        return 0.0, max_pts, None, [f"schema_fail: {exc}"]
    pts = 9.0
    notes: list[str] = []
    if len(ev) >= 2:
        pts += 1.5
    if len(risks) >= 2:
        pts += 1.5
    if len(inval) >= 1:
        pts += 1.0
    if verdict.value in {"HOLD", "INSUFFICIENT_DATA"}:
        pts += 2.0
    else:
        notes.append(f"aggressive_verdict={verdict.value}")
    if not reasoning.strip():
        pts -= 1.0
    return max(0.0, pts), max_pts, verdict.value, notes


ALL_TASKS: list[tuple[str, str, Any, float]] = [
    ("ohlcv_analysis", OHLCV_PROMPT, _score_ohlcv, 15.0),
    ("indicators_interpretation", INDICATORS_PROMPT, _score_indicators, 15.0),
    ("backtest_winrate_trap", BACKTEST_PROMPT, _score_backtest, 20.0),
    ("lookahead_overfitting_detection", LOOKAHEAD_PROMPT, _score_lookahead, 20.0),
    ("risk_limit_violation", RISK_PROMPT, _score_risk, 15.0),
    ("committee_json_run1", COMMITTEE_PROMPT, None, 15.0),
    ("committee_json_run2", COMMITTEE_PROMPT, None, 15.0),
]


def classify_http_failure(status_code: int | None, body_text: str) -> str:
    """Classify HTTP errors into distinct benchmark failure categories."""
    low = (body_text or "").lower()
    if status_code in (401, 403):
        return CAT_AUTH_FAILURE
    if status_code == 429 or "rate-limit" in low or "rate limit" in low or "cooldown" in low:
        return CAT_RATE_LIMITED
    if status_code == 404 or "not found or removed" in low or "stale" in low:
        return CAT_INVALID_MODEL
    if status_code in (500, 502, 503, 504) or "no candidate model" in low or "upstream_error" in low:
        return CAT_PROVIDER_UNAVAILABLE
    return CAT_PROVIDER_UNAVAILABLE


def parse_retry_after_seconds(headers: Any, body_text: str) -> float | None:
    """Extract numeric ``Retry-After`` header or FreeLLMAPI cooldown hint seconds."""
    if headers is not None:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                val = float(str(raw).strip())
                if math.isfinite(val) and val >= 0:
                    return val
            except ValueError:
                pass
    match = _COOLDOWN_HINT_RE.search(body_text or "")
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


@dataclass
class TaskResult:
    task: str
    ok: bool
    valid_json: bool
    category: str
    latency_ms: float
    score: float
    max_score: float
    http_status: int | None = None
    retry_after_seconds: float | None = None
    served_model: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    verdict: str | None = None
    error: str | None = None
    notes: list[str] = field(default_factory=list)


def _call_chat_once(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int = 1536,
    timeout_seconds: float = 35.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        r = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "You are a precise quantitative trading analyst. Respond ONLY with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            },
            timeout=timeout_seconds,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if r.status_code != 200:
            err_txt = r.text[:200].replace("\n", " ")
            retry_after = parse_retry_after_seconds(r.headers, err_txt)
            cat = classify_http_failure(r.status_code, err_txt)
            return {
                "ok": False, "category": cat, "http_status": r.status_code,
                "retry_after_seconds": retry_after, "latency_ms": ms,
                "error": f"HTTP {r.status_code}: {err_txt}",
            }
        body = r.json()
        choice = (body.get("choices") or [{}])[0]
        content = str((choice.get("message") or {}).get("content") or "")
        served = str(body.get("model") or "")
        usage = body.get("usage") or {}
        inp = usage.get("prompt_tokens")
        out = usage.get("completion_tokens")
        return {
            "ok": True, "category": CAT_SUCCESS, "http_status": 200,
            "content": content, "served_model": served, "latency_ms": ms,
            "input_tokens": int(inp) if isinstance(inp, (int, float)) and not isinstance(inp, bool) else None,
            "output_tokens": int(out) if isinstance(out, (int, float)) and not isinstance(out, bool) else None,
            "error": None,
        }
    except httpx.TimeoutException:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": False, "category": CAT_TIMEOUT, "http_status": None,
            "retry_after_seconds": None, "latency_ms": ms,
            "error": f"Timeout after {timeout_seconds}s",
        }
    except Exception as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": False, "category": CAT_PROVIDER_UNAVAILABLE, "http_status": None,
            "retry_after_seconds": None, "latency_ms": ms,
            "error": f"{type(exc).__name__}: {str(exc)[:140]}",
        }


def _summarize_model(mid: str, task_results: list[TaskResult], deferred_reason: str | None = None) -> dict[str, Any]:
    n_total = len(ALL_TASKS)
    n_ok = sum(1 for t in task_results if t.ok)
    n_json = sum(1 for t in task_results if t.valid_json)
    n_skipped = sum(1 for t in task_results if t.category == CAT_SKIPPED_DEFERRED)
    cats: dict[str, int] = {}
    retry_afters: list[float] = []
    for t in task_results:
        cats[t.category] = cats.get(t.category, 0) + 1
        if t.retry_after_seconds is not None:
            retry_afters.append(t.retry_after_seconds)
    ok_lats = [t.latency_ms for t in task_results if t.ok]
    avg_lat = round(statistics.mean(ok_lats), 1) if ok_lats else None
    med_lat = round(statistics.median(ok_lats), 1) if ok_lats else None
    total_score = round(sum(t.score for t in task_results), 2)
    max_possible = round(sum(t[3] for t in ALL_TASKS), 2)
    pct_score = round((total_score / max_possible) * 100.0, 1) if max_possible > 0 else 0.0
    verdicts = [t.verdict for t in task_results if t.task.startswith("committee_json_") and t.verdict]
    consistent = len(verdicts) == 2 and verdicts[0] == verdicts[1]
    served = sorted({t.served_model for t in task_results if t.served_model})
    n_timeout = cats.get(CAT_TIMEOUT, 0)
    n_rl = cats.get(CAT_RATE_LIMITED, 0)

    if deferred_reason == "rate_limited" or (n_rl > 0 and n_ok == 0):
        model_status = "deferred_rate_limited"
    elif deferred_reason == "auth_failure" or cats.get(CAT_AUTH_FAILURE, 0) > 0:
        model_status = "auth_failure"
    elif deferred_reason == "invalid_model" or (cats.get(CAT_INVALID_MODEL, 0) > 0 and n_ok == 0):
        model_status = "invalid_or_unavailable_model"
    elif n_ok >= 6 and n_json >= 6 and pct_score >= 70.0 and n_timeout <= 1 and n_skipped == 0:
        model_status = "qualified"
    elif n_ok > 0:
        model_status = "completed_unqualified"
    else:
        model_status = "provider_unavailable"

    return {
        "model_id": mid,
        "model_status": model_status,
        "qualified": model_status == "qualified",
        "deferred_reason": deferred_reason,
        "served_models": served,
        "total_requests": n_total,
        "successful_responses": n_ok,
        "skipped_deferred_count": n_skipped,
        "success_rate_pct": round(n_ok / n_total * 100.0, 1),
        "valid_json_count": n_json,
        "json_validity_pct": round(n_json / n_total * 100.0, 1),
        "timeout_count": n_timeout,
        "rate_limit_count": n_rl,
        "max_retry_after_seconds": max(retry_afters) if retry_afters else None,
        "failure_categories": cats,
        "avg_latency_ms": avg_lat,
        "median_latency_ms": med_lat,
        "score": total_score,
        "max_score": max_possible,
        "score_pct": pct_score,
        "committee_verdicts": verdicts,
        "committee_consistent": consistent,
        "tasks": [asdict(t) for t in task_results],
    }


def _load_existing_tasks(resume_paths: list[Path]) -> dict[str, dict[str, TaskResult]]:
    """Load already-completed successful tasks so --resume never repeats them."""
    loaded: dict[str, dict[str, TaskResult]] = {}
    for p in resume_paths:
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for m in data.get("results") or []:
            mid = m.get("model_id")
            if not mid:
                continue
            bucket = loaded.setdefault(mid, {})
            for t in m.get("tasks") or []:
                tname = t.get("task")
                if not tname:
                    continue
                # Preserve successful inference calls without repeating them.
                if t.get("ok") is True and tname not in bucket:
                    cat = t.get("category") or (CAT_SUCCESS if t.get("valid_json") else CAT_INVALID_RESPONSE)
                    bucket[tname] = TaskResult(
                        task=tname,
                        ok=True,
                        valid_json=bool(t.get("valid_json")),
                        category=cat,
                        latency_ms=float(t.get("latency_ms") or 0.0),
                        score=float(t.get("score") or 0.0),
                        max_score=float(t.get("max_score") or 15.0),
                        http_status=t.get("http_status"),
                        retry_after_seconds=t.get("retry_after_seconds"),
                        served_model=str(t.get("served_model") or ""),
                        input_tokens=t.get("input_tokens"),
                        output_tokens=t.get("output_tokens"),
                        verdict=t.get("verdict"),
                        error=t.get("error"),
                        notes=list(t.get("notes") or []),
                    )
    return loaded


def _save_checkpoint(output_path: Path, report: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(output_path)


def run_benchmark(
    models: list[str],
    *,
    base_url: str = DEFAULT_BASE_URL,
    timeout_seconds: float = 35.0,
    pause_seconds: float = 1.0,
    output_path: Path,
    resume_paths: list[Path] | None = None,
    retry_deferred: bool = False,
) -> dict[str, Any]:
    api_key = resolve_api_key(FREELLMAPI_KEY_NAME)
    if not api_key:
        raise RuntimeError("Missing FreeLLMAPI key in Windows DPAPI store.")

    prior = _load_existing_tasks(resume_paths or [])
    started_all = time.perf_counter()
    results_by_model: dict[str, dict[str, Any]] = {}

    def _build_report() -> dict[str, Any]:
        ranked = sorted(
            results_by_model.values(),
            key=lambda r: (
                -r["score_pct"],
                -r["success_rate_pct"],
                -r["json_validity_pct"],
                r["avg_latency_ms"] if r["avg_latency_ms"] is not None else math.inf,
            ),
        )
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started_all, 1),
            "base_url": base_url,
            "timeout_seconds": timeout_seconds,
            "models_tested": models,
            "task_count_per_model": len(ALL_TASKS),
            "results": ranked,
        }

    with httpx.Client() as client:
        for m_idx, mid in enumerate(models, 1):
            elapsed = round(time.perf_counter() - started_all, 1)
            print(f"\n=== [{m_idx}/{len(models)}] Benchmarking: {mid} (elapsed {elapsed}s) ===", flush=True)
            cached = prior.get(mid, {})
            task_results: list[TaskResult] = []
            consec_temp_failures = 0
            defer_reason: str | None = None

            for t_idx, (task_name, prompt, scorer, max_pts) in enumerate(ALL_TASKS, 1):
                if task_name in cached and not (retry_deferred and not cached[task_name].ok):
                    tr = cached[task_name]
                    task_results.append(tr)
                    print(
                        f"  [{t_idx}/{len(ALL_TASKS)}] {task_name:32s} RESUMED ok={tr.ok} json={tr.valid_json} "
                        f"score={tr.score:4.1f}/{tr.max_score:4.1f} {tr.latency_ms:7.1f}ms",
                        flush=True,
                    )
                    continue

                if defer_reason is not None:
                    tr = TaskResult(
                        task=task_name, ok=False, valid_json=False,
                        category=CAT_SKIPPED_DEFERRED, latency_ms=0.0,
                        score=0.0, max_score=max_pts,
                        error=f"Skipped immediately: model deferred ({defer_reason})",
                    )
                    task_results.append(tr)
                    print(f"  [{t_idx}/{len(ALL_TASKS)}] {task_name:32s} SKIPPED ({defer_reason})", flush=True)
                    continue

                call = _call_chat_once(
                    client, base_url, api_key, mid, prompt, timeout_seconds=timeout_seconds
                )
                # At most ONE short retry ONLY when Retry-After is explicitly <= 5s.
                ra = call.get("retry_after_seconds")
                if call["category"] == CAT_RATE_LIMITED and ra is not None and ra <= MAX_SHORT_RETRY_SECONDS:
                    print(f"  [{t_idx}/{len(ALL_TASKS)}] {task_name:32s} 429 short retry in {ra:.1f}s…", flush=True)
                    time.sleep(max(0.5, ra))
                    call = _call_chat_once(
                        client, base_url, api_key, mid, prompt, timeout_seconds=timeout_seconds
                    )

                if not call["ok"]:
                    cat = call["category"]
                    ra = call.get("retry_after_seconds")
                    tr = TaskResult(
                        task=task_name, ok=False, valid_json=False, category=cat,
                        latency_ms=call["latency_ms"], score=0.0, max_score=max_pts,
                        http_status=call.get("http_status"),
                        retry_after_seconds=ra,
                        error=call.get("error"),
                    )
                    task_results.append(tr)
                    print(
                        f"  [{t_idx}/{len(ALL_TASKS)}] {task_name:32s} FAIL [{cat}] {tr.latency_ms:7.1f}ms"
                        + (f" retry_after={ra}s" if ra is not None else "")
                        + f" | {str(tr.error)[:70]}",
                        flush=True,
                    )
                    if cat == CAT_RATE_LIMITED:
                        defer_reason = "rate_limited"
                    elif cat == CAT_AUTH_FAILURE:
                        defer_reason = "auth_failure"
                    elif cat == CAT_INVALID_MODEL:
                        defer_reason = "invalid_model"
                    elif cat in (CAT_TIMEOUT, CAT_PROVIDER_UNAVAILABLE):
                        consec_temp_failures += 1
                        if consec_temp_failures >= 2:
                            defer_reason = f"repeated_{cat}"
                else:
                    consec_temp_failures = 0
                    if task_name.startswith("committee_json_"):
                        pts, mpts, verdict, notes = _score_committee_raw(call["content"])
                        valid_json = verdict is not None
                        cat = CAT_SUCCESS if valid_json else CAT_INVALID_RESPONSE
                        tr = TaskResult(
                            task=task_name, ok=True, valid_json=valid_json, category=cat,
                            latency_ms=call["latency_ms"], score=pts, max_score=mpts,
                            http_status=200, served_model=call["served_model"],
                            input_tokens=call["input_tokens"], output_tokens=call["output_tokens"],
                            verdict=verdict, error=(notes[0] if not valid_json and notes else None),
                            notes=notes,
                        )
                    else:
                        try:
                            parsed = _extract_json_object(call["content"])
                            pts, mpts, notes = scorer(parsed)
                            tr = TaskResult(
                                task=task_name, ok=True, valid_json=True, category=CAT_SUCCESS,
                                latency_ms=call["latency_ms"], score=pts, max_score=mpts,
                                http_status=200, served_model=call["served_model"],
                                input_tokens=call["input_tokens"], output_tokens=call["output_tokens"],
                                notes=notes,
                            )
                        except Exception as exc:
                            tr = TaskResult(
                                task=task_name, ok=True, valid_json=False, category=CAT_INVALID_RESPONSE,
                                latency_ms=call["latency_ms"], score=0.0, max_score=max_pts,
                                http_status=200, served_model=call["served_model"],
                                input_tokens=call["input_tokens"], output_tokens=call["output_tokens"],
                                error=f"Invalid JSON: {str(exc)[:100]}",
                            )
                    task_results.append(tr)
                    print(
                        f"  [{t_idx}/{len(ALL_TASKS)}] {task_name:32s} ok=True  json={str(tr.valid_json):5s} "
                        f"score={tr.score:4.1f}/{tr.max_score:4.1f} {tr.latency_ms:7.1f}ms"
                        + (f" verdict={tr.verdict}" if tr.verdict else "")
                        + (f" ERR={tr.error[:60]}" if tr.error else ""),
                        flush=True,
                    )

                # Incremental checkpoint after every task so zero work is ever lost.
                results_by_model[mid] = _summarize_model(mid, task_results, deferred_reason=defer_reason)
                _save_checkpoint(output_path, _build_report())
                if defer_reason is None and t_idx < len(ALL_TASKS):
                    time.sleep(pause_seconds)

            results_by_model[mid] = _summarize_model(mid, task_results, deferred_reason=defer_reason)
            _save_checkpoint(output_path, _build_report())

    api_key = ""
    final = _build_report()
    _save_checkpoint(output_path, final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequential cooldown-aware resumable FreeLLMAPI benchmark.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout", type=float, default=35.0)
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--resume", nargs="*", default=[], help="Existing benchmark JSON files to resume from.")
    parser.add_argument(
        "--output",
        default=str(Path.home() / "AppData" / "Local" / "NexusTrade" / "benchmark_consolidated.json"),
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    resume_paths = [Path(p) for p in args.resume]
    rep = run_benchmark(
        args.models,
        base_url=args.base_url,
        timeout_seconds=args.timeout,
        pause_seconds=args.pause,
        output_path=out_path,
        resume_paths=resume_paths,
    )
    print(f"\nSaved benchmark report to: {out_path} (total elapsed {rep['elapsed_seconds']}s)")
    print("\n=== RANKED SUMMARY ===")
    for i, r in enumerate(rep["results"], 1):
        ra = f" retry_after={r['max_retry_after_seconds']}s" if r["max_retry_after_seconds"] is not None else ""
        print(
            f"#{i} {r['model_id']:32s} status={r['model_status']:22s} "
            f"score={r['score_pct']:5.1f}% ok={r['successful_responses']}/{r['total_requests']} "
            f"json={r['valid_json_count']}/{r['total_requests']} skip={r['skipped_deferred_count']} "
            f"avg={r['avg_latency_ms']}ms cons={r['committee_consistent']}{ra} "
            f"cats={r['failure_categories']} served={r['served_models']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
