"""Reproducible standalone News Trading historical backtest & retrospective AI replay.

Strictly standalone — NEVER touches or combines capital/P&L with V2.3 seven sleeves.
Reuses real:
  - NewsTradingStore (read-only against source DB)
  - EventReactionAnalyzer + MarketContextBuilder + mask_future_analogue_horizons
  - AINewsIntelligenceEngine + NewsLLMBridge (shared LLMRouter)
  - NewsCommitteeReviewer + AICommittee (all 4 AI agents)
  - NewsPortfolioSimulator (realistic session-aware entries, immediate SL/TP exits,
    conservative same-candle SL-first rule, post-exit-only cooldown, full accounting)
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_backtest import (
    BacktestConfig,
    ReplayDecisionCache,
    build_deterministic_eps_decisions,
    evaluate_with_splits,
    exchange_session_close_utc,
    exchange_tz_for,
    market_for_symbol,
    run_causal_ai_replay_batch,
)
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.committee_adapter import NewsCommitteeReviewer
from nexustrade.news_trading.llm_bridge import (
    DEFAULT_CONFIG_PATH,
    NewsLLMBridge,
    load_news_llm_runtime,
)
from nexustrade.news_trading.store import NewsTradingStore


def fetch_daily_bars_for_symbols(
    symbols: list[str],
    *,
    start: str = "2020-06-01",
    end: str = "2026-12-31",
) -> dict[str, list[OHLCV]]:
    """Fetch clean daily OHLCV bars for backtest symbols via yfinance."""
    out: dict[str, list[OHLCV]] = {}
    for sym in sorted(set(symbols)):
        try:
            df = yf.download(sym, start=start, end=end, interval="1d", progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            bars: list[OHLCV] = []
            seen: set[datetime] = set()
            for ts, row in df.iterrows():
                try:
                    o = float(row["Open"])
                    hi = float(row["High"])
                    lo = float(row["Low"])
                    c = float(row["Close"])
                    v = float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0
                except Exception:
                    continue
                if (
                    not all(math.isfinite(x) for x in (o, hi, lo, c, v))
                    or min(o, hi, lo, c) <= 0
                    or v < 0
                    or hi < max(o, c, lo)
                    or lo > min(o, c, hi)
                ):
                    continue
                dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.fromisoformat(
                    str(ts)
                )
                mkt = market_for_symbol(sym)
                # Preserve exact EXCHANGE-LOCAL trading date!
                # - If tz-aware (e.g., yfinance Ticker.history Asia/Kolkata midnight),
                #   convert into the exchange timezone BEFORE extracting .date() so
                #   NSE bars never shift back one calendar day into UTC.
                # - If naive (e.g., yf.download), the calendar date is already local.
                if dt.tzinfo is None or dt.utcoffset() is None:
                    local_d = dt.date()
                else:
                    local_d = dt.astimezone(exchange_tz_for(mkt)).date()
                close_utc = exchange_session_close_utc(local_d, mkt)
                if close_utc in seen:
                    continue
                seen.add(close_utc)
                bars.append(
                    OHLCV(
                        symbol=sym,
                        timestamp=close_utc,
                        open=o,
                        high=hi,
                        low=lo,
                        close=c,
                        volume=v,
                        timeframe="1d",
                        source="yahoo",
                    )
                )
            bars.sort(key=lambda b: b.timestamp)
            if bars:
                out[sym] = bars
        except Exception:
            continue
    return out


def run_backtest(
    *,
    news_db_path: Path,
    output_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    run_ai_replay: bool = True,
    max_ai_events: int = 30,
    cooldown_days: int = 3,
    train_end: date = date(2023, 12, 31),
    val_end: date = date(2025, 12, 31),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    store = NewsTradingStore(news_db_path)
    events = store.load_events(include_duplicates=False, ascending=True, limit=5000)
    reactions = {r.event_id: r for r in store.load_reactions()}

    symbols = sorted({e.primary_symbol for e in events if e.primary_symbol})
    print(f"Loaded {len(events)} unique events across {len(symbols)} symbols.")
    bars_by_sym = fetch_daily_bars_for_symbols(symbols)
    print(f"Fetched valid daily OHLCV bars for {len(bars_by_sym)}/{len(symbols)} symbols.")

    cfg = BacktestConfig(cooldown_trading_days=cooldown_days)
    cfg_no_cd = BacktestConfig(cooldown_trading_days=0)

    # 1) Deterministic EPS baseline (with cooldown & without cooldown for impact measurement!)
    eps_decs = build_deterministic_eps_decisions(events, cfg)
    det_res = evaluate_with_splits(
        eps_decs,
        bars_by_sym,
        cfg,
        mode="deterministic_eps_baseline",
        train_end=train_end,
        val_end=val_end,
    )
    det_no_cd = evaluate_with_splits(
        eps_decs,
        bars_by_sym,
        cfg_no_cd,
        mode="deterministic_eps_baseline",
        train_end=train_end,
        val_end=val_end,
    )

    # 2) Retrospective causal AI replay (real AINewsIntelligenceEngine + 4-agent AICommittee)
    ai_on_res: dict[str, Any] | None = None
    ai_off_res: dict[str, Any] | None = None
    ai_meta: dict[str, Any] = {"ran": False}

    if run_ai_replay and max_ai_events > 0:
        llm_cfg, router, comm_cfg = load_news_llm_runtime(config_path)
        if router is None:
            ai_meta = {"ran": False, "reason": f"LLM config missing at {config_path}"}
        else:
            bridge = NewsLLMBridge(
                router=router,
                config=llm_cfg,
                cooldown_threshold=2,
                default_cooldown_seconds=30.0,
                timeout_seconds=30.0,
            )
            intel = AINewsIntelligenceEngine(store=None, llm_bridge=bridge)
            reviewer = NewsCommitteeReviewer(router, store=None, config=comm_cfg)
            cache = ReplayDecisionCache(output_dir / "replay_cache.jsonl")

            # Stratify across ALL available event categories (NOT restricted to EPS!)
            from collections import Counter, defaultdict

            by_cat_all: dict[str, list[Any]] = defaultdict(list)
            for e in events:
                if e.primary_symbol and e.primary_symbol in bars_by_sym:
                    by_cat_all[e.category.value].append(e)
            eligible_by_category = {k: len(v) for k, v in sorted(by_cat_all.items())}

            # Guarantee every category gets at least 1 event (up to max_ai_events),
            # then fill remaining slots round-robin evenly across categories.
            sample_picked: list[Any] = []
            seen_pick: set[str] = set()
            cat_keys = sorted(by_cat_all.keys())
            round_idx = 0
            while len(sample_picked) < max_ai_events:
                added_this_round = False
                for ck in cat_keys:
                    items = by_cat_all[ck]
                    if round_idx < len(items):
                        # Spread picks chronologically within each category
                        stride = max(1, len(items) // max(1, (max_ai_events // len(cat_keys)) + 1))
                        idx = (round_idx * stride) % len(items)
                        cand = items[idx]
                        if cand.event_id not in seen_pick:
                            sample_picked.append(cand)
                            seen_pick.add(cand.event_id)
                            added_this_round = True
                            if len(sample_picked) >= max_ai_events:
                                break
                if not added_this_round:
                    break
                round_idx += 1
            sample = sorted(sample_picked, key=lambda e: e.published_at)

            print(
                f"Starting multi-category retrospective causal AI replay on {len(sample)} events "
                f"across {len({e.category.value for e in sample})}/{len(cat_keys)} categories "
                f"(4-agent roles: {[a.role.value for a in comm_cfg.agents]})..."
            )

            def _prog(idx: int, total: int, label: str) -> None:
                print(f"  [{idx}/{total}] {label}")

            primary_model = router.resolve_provider_config(channel="fast").model
            ai_decs = run_causal_ai_replay_batch(
                events=sample,
                reactions_by_event=reactions,
                bars_by_symbol=bars_by_sym,
                intelligence_engine=intel,
                committee_reviewer=reviewer,
                config=cfg,
                model_id=primary_model,
                cache=cache,
                progress_cb=_prog,
            )
            (output_dir / "ai_decisions.json").write_text(
                json.dumps([d.__dict__ for d in ai_decs], indent=2), encoding="utf-8"
            )
            ai_on_res = evaluate_with_splits(
                ai_decs,
                bars_by_sym,
                cfg,
                mode="ai_committee_on",
                train_end=train_end,
                val_end=val_end,
            )
            ai_off_res = evaluate_with_splits(
                ai_decs,
                bars_by_sym,
                cfg,
                mode="ai_committee_off",
                train_end=train_end,
                val_end=val_end,
            )
            # Also run aligned deterministic baseline on the EXACT SAME sample!
            sample_ids = {e.event_id for e in sample}
            det_sample_decs = [d for d in eps_decs if d.event_id in sample_ids]
            det_aligned = evaluate_with_splits(
                det_sample_decs,
                bars_by_sym,
                cfg,
                mode="deterministic_eps_baseline",
                train_end=train_end,
                val_end=val_end,
            )
            cat_breakdown: dict[str, dict[str, int]] = {}
            for ck in sorted(eligible_by_category):
                c_decs = [d for d in ai_decs if d.category == ck]
                status_c = Counter(d.ai_response_status for d in c_decs)
                rec_c = Counter(d.entry_recommendation for d in c_decs)
                cat_breakdown[ck] = {
                    "eligible": eligible_by_category[ck],
                    "replayed": len(c_decs),
                    "enter_now": rec_c.get("ENTER_NOW", 0),
                    "wait": rec_c.get("WAIT_FOR_CONFIRMATION", 0),
                    "abstained": rec_c.get("ABSTAIN", 0),
                    "untestable": rec_c.get("UNTESTABLE", 0),
                    "malformed_json": status_c.get("malformed_json", 0),
                    "timeout": status_c.get("timeout", 0),
                }
            ai_status_totals = dict(Counter(d.ai_response_status for d in ai_decs))
            ai_meta = {
                "ran": True,
                "retrospective_causal_ai_replay": True,
                "run_version": "v2_exchange_local_multicategory",
                "sample_events": len(sample),
                "categories_covered": len({d.category for d in ai_decs}),
                "categories_available": len(eligible_by_category),
                "by_category": cat_breakdown,
                "response_status_counts": ai_status_totals,
                "committee_roles": [a.role.value for a in comm_cfg.agents],
                "committee_models": {a.role.value: a.model for a in comm_cfg.agents},
                "untestable_or_cooldown": sum(
                    1 for d in ai_decs if d.entry_recommendation == "UNTESTABLE"
                ),
                "deterministic_aligned_sample": det_aligned["full"],
            }

    # Save machine-readable trade ledger & report
    (output_dir / "deterministic_trades.json").write_text(
        json.dumps(det_res["trades"], indent=2), encoding="utf-8"
    )
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "standalone_news_only": True,
        "v23_seven_sleeves_combined": False,
        "data_coverage": {
            "news_db_path": str(news_db_path),
            "unique_events": len(events),
            "symbols_total": len(symbols),
            "symbols_with_bars": len(bars_by_sym),
            "missing_symbols": sorted(set(symbols) - set(bars_by_sym)),
            "train_end": train_end.isoformat(),
            "val_end": val_end.isoformat(),
        },
        "config": cfg.__dict__,
        "deterministic_baseline_with_cooldown": {
            k: v for k, v in det_res.items() if k != "trades"
        },
        "deterministic_baseline_no_cooldown": {
            k: v for k, v in det_no_cd.items() if k != "trades"
        },
        "ai_replay_meta": ai_meta,
        "ai_committee_on": ({k: v for k, v in ai_on_res.items() if k != "trades"}
                            if ai_on_res else None),
        "ai_committee_off": ({k: v for k, v in ai_off_res.items() if k != "trades"}
                             if ai_off_res else None),
    }
    (output_dir / "backtest_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone AI News Trading backtest.")
    parser.add_argument("--news-db", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-ai-events", type=int, default=24)
    parser.add_argument("--cooldown-days", type=int, default=3)
    parser.add_argument("--skip-ai", action="store_true")
    args = parser.parse_args()
    rep = run_backtest(
        news_db_path=args.news_db,
        output_dir=args.output_dir,
        run_ai_replay=not args.skip_ai,
        max_ai_events=args.max_ai_events,
        cooldown_days=args.cooldown_days,
    )
    print("=== DETERMINISTIC FULL (WITH COOLDOWN) ===")
    print(json.dumps(rep["deterministic_baseline_with_cooldown"]["full"], indent=2))
    print("=== DETERMINISTIC FULL (NO COOLDOWN) ===")
    print(json.dumps(rep["deterministic_baseline_no_cooldown"]["full"], indent=2))
    print("=== AI REPLAY META ===")
    print(json.dumps(rep["ai_replay_meta"], indent=2))
    if rep["ai_committee_on"]:
        print("=== AI COMMITTEE ON (FULL) ===")
        print(json.dumps(rep["ai_committee_on"]["full"], indent=2))
        print("=== AI COMMITTEE OFF (FULL) ===")
        print(json.dumps(rep["ai_committee_off"]["full"], indent=2))


if __name__ == "__main__":
    main()
