"""End-to-end real-data ingestion, event analysis, selective AI & OOS backtest runner.

Populates the isolated SQLite DB (.nexustrade/news_trading/news_trading.sqlite3)
with REAL historical corporate earnings (NSE/India + US, 2021-2026), REAL recent
Yahoo ticker news (NSE/US/Gold/FX), REAL Google News RSS feeds, and probes GDELT.
Zero fabricated news or timestamps. Zero live orders.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yfinance as yf

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ai_intelligence import AINewsIntelligenceEngine
from nexustrade.news_trading.analyzer import EventReactionAnalyzer
from nexustrade.news_trading.backtester import (
    NewsEventBacktester,
    always_abstain_baseline,
    earnings_surprise_baseline,
    momentum_baseline,
)
from nexustrade.news_trading.ingestion import (
    GDELTAdapter,
    GoogleNewsRSSAdapter,
    IngestionPipeline,
    YahooEarningsAdapter,
    YahooNewsAdapter,
    default_earnings_symbols,
    default_news_universe_symbols,
    default_rss_queries,
)
from nexustrade.news_trading.models import (
    DEFAULT_NEWS_DB_PATH,
    NewsBacktestConfig,
    NewsEventRecord,
)
from nexustrade.news_trading.paper_engine import NewsPaperTradingEngine
from nexustrade.news_trading.store import NewsTradingStore


def download_bars(symbols: list[str], start: str = "2020-06-01") -> dict[str, list[OHLCV]]:
    out: dict[str, list[OHLCV]] = {}
    for sym in symbols:
        df = yf.download(sym, start=start, end="2026-12-31", interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        bars: list[OHLCV] = []
        seen = set()
        for ts, row in df.iterrows():
            try:
                o, h, low, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
                v = float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0
            except Exception:
                continue
            if not all(math.isfinite(x) for x in (o, h, low, c, v)) or min(o, h, low, c) <= 0 or v < 0:
                continue
            if h < max(o, c, low) or low > min(o, c, h):
                continue
            dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.fromisoformat(str(ts))
            dt = dt.replace(tzinfo=UTC) if (dt.tzinfo is None or dt.utcoffset() is None) else dt.astimezone(UTC)
            if dt in seen:
                continue
            seen.add(dt)
            bars.append(
                OHLCV(
                    symbol=sym,
                    timestamp=dt,
                    open=o,
                    high=h,
                    low=low,
                    close=c,
                    volume=v,
                    timeframe="1d",
                    source="yahoo",
                )
            )
        bars.sort(key=lambda b: b.timestamp)
        out[sym] = bars
    return out


def main() -> int:
    db_path = DEFAULT_NEWS_DB_PATH
    store = NewsTradingStore(db_path)
    pipeline = IngestionPipeline(store)

    print("=== 1. Ingesting real news & historical earnings ===")
    health_reports = [
        pipeline.run_adapter(YahooEarningsAdapter(default_earnings_symbols(), limit_per_symbol=25)),
        pipeline.run_adapter(YahooNewsAdapter(default_news_universe_symbols())),
        pipeline.run_adapter(GoogleNewsRSSAdapter(default_rss_queries(), timeout=12.0)),
        pipeline.run_adapter(GDELTAdapter(timeout=5.0)),
    ]
    for h in health_reports:
        print(
            f"  {h.source_name:22s}: status={h.status:11s} fetched={h.items_fetched:4d} "
            f"inserted={h.items_inserted:4d} dedup={h.duplicates_skipped:3d} "
            f"range={h.earliest_utc and h.earliest_utc[:10]} -> {h.latest_utc and h.latest_utc[:10]}"
        )

    events = store.load_events(include_duplicates=False, ascending=True)
    print(f"Total unique stored events: {len(events)}")

    print("=== 2. Downloading historical daily bars (2020-2026) ===")
    syms = default_news_universe_symbols()
    bars_map = download_bars(syms)
    print(f"Loaded bars for {len(bars_map)}/{len(syms)} symbols.")

    print("=== 3. Measuring causal event reactions & cross-market moves ===")
    analyzer = EventReactionAnalyzer(bars_map)
    rxn_count = 0
    rxn_by_event: dict[str, Any] = {}
    for ev in events:
        rxn = analyzer.analyze_event(ev)
        if rxn is not None:
            store.save_reaction(rxn)
            rxn_by_event[ev.event_id] = rxn
            rxn_count += 1
    print(f"Measured {rxn_count} event reactions.")

    print("=== 4. Running rule-based assessments + optional selective FreeLLMAPI probe ===")
    ai_rule = AINewsIntelligenceEngine(store=store, enable_llm=False)
    for ev in events:
        rxn = rxn_by_event.get(ev.event_id)
        ai_rule.assess_event(
            ev,
            events,
            cross_market_context=rxn.cross_market_pre_moves_5d if rxn else None,
            pre_event_drift_5d=rxn.pre_event_drift_5d_pct if rxn else None,
            force_tier="fast_rule",
        )

    # Probe live FreeLLMAPI selectively on up to 6 high-impact recent events (never blocks!).
    llm_ok = 0
    llm_err = 0
    high_impact = [
        ev for ev in reversed(events) if ev.numeric_surprise_pct is not None and abs(ev.numeric_surprise_pct) >= 5.0
    ][:6]
    ai_llm = AINewsIntelligenceEngine(
        store=store,
        fast_llm_model="gpt-oss-20b",
        deep_llm_model="gpt-oss-120b",
        enable_llm=True,
        timeout_s=15.0,
    )
    for ev in high_impact:
        rxn = rxn_by_event.get(ev.event_id)
        res = ai_llm.assess_event(
            ev,
            events,
            cross_market_context=rxn.cross_market_pre_moves_5d if rxn else None,
            pre_event_drift_5d=rxn.pre_event_drift_5d_pct if rxn else None,
        )
        if res.error is None:
            llm_ok += 1
        else:
            llm_err += 1
    print(f"Selective LLM probe: {llm_ok} succeeded, {llm_err} failed/abstained.")

    print("=== 5. Running zero-leakage chronological backtests, baselines & OOS/WF ===")
    bt = NewsEventBacktester(bars_map)

    # Rule-based selective policy using pre-event drift (priced-in guard!) + earnings surprise.
    def selective_rule_policy(
        ev: NewsEventRecord,
        prior_bars: list[OHLCV],
        prior_events: list[NewsEventRecord],
    ) -> tuple[Literal["long", "short", "abstain"], float]:
        del prior_events
        if ev.numeric_surprise_pct is None:
            return "abstain", 0.0
        pre_drift = (
            ((prior_bars[-1].close - prior_bars[-6].close) / prior_bars[-6].close) * 100.0
            if len(prior_bars) >= 6 and prior_bars[-6].close > 0
            else 0.0
        )
        if ev.numeric_surprise_pct >= 2.0 and pre_drift < 6.0:
            return "long", min(0.85, 0.55 + abs(ev.numeric_surprise_pct) / 40.0)
        if ev.numeric_surprise_pct <= -2.0 and pre_drift > -6.0:
            return "short", min(0.85, 0.55 + abs(ev.numeric_surprise_pct) / 40.0)
        return "abstain", 0.35

    is_start = datetime(2021, 1, 1, tzinfo=UTC)
    is_end = datetime(2024, 1, 1, tzinfo=UTC)
    oos_end = datetime(2026, 12, 31, tzinfo=UTC)
    wf_splits = [
        (datetime(2021, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC)),
        (datetime(2021, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)),
        (datetime(2021, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 12, 31, tzinfo=UTC)),
    ]

    runs_spec = [
        ("full_earnings_baseline_1x", "earnings_surprise_baseline", earnings_surprise_baseline, is_start, oos_end, 1.0),
        ("full_selective_rule_1x", "selective_rule_priced_in_guard", selective_rule_policy, is_start, oos_end, 1.0),
        ("full_selective_rule_2x", "selective_rule_priced_in_guard", selective_rule_policy, is_start, oos_end, 2.0),
        ("full_selective_rule_4x", "selective_rule_priced_in_guard", selective_rule_policy, is_start, oos_end, 4.0),
        ("full_momentum_baseline_1x", "momentum_baseline", momentum_baseline, is_start, oos_end, 1.0),
        ("full_abstain_baseline", "always_abstain_baseline", always_abstain_baseline, is_start, oos_end, 1.0),
        ("IS_2021_2023_selective_1x", "selective_rule_priced_in_guard", selective_rule_policy, is_start, is_end, 1.0),
        ("OOS_2024_2026_selective_1x", "selective_rule_priced_in_guard", selective_rule_policy, is_end, oos_end, 1.0),
    ]
    now_iso = datetime.now(UTC).isoformat()
    report_runs: list[dict[str, Any]] = []
    for label, sname, fn, ps, pe, mult in runs_spec:
        cfg = NewsBacktestConfig(label=label, cost_multiplier=mult, holding_bars=5)
        res = bt.run(events, fn, cfg, strategy_name=sname, period_start=ps, period_end=pe)
        if label == "full_selective_rule_1x":
            res.walk_forward_folds = bt.run_walk_forward(events, fn, cfg, wf_splits)
        store.save_backtest_run(f"run_{uuid.uuid4().hex[:10]}", now_iso, res)
        print(
            f"  {label:28s}: tr={res.trades:3d} abst={res.abstained:3d} "
            f"ret={res.net_return_pct:+6.2f}% pnl=${res.net_pnl:+9.2f} "
            f"WR={res.win_rate_pct} PF={res.profit_factor} DD={res.max_drawdown_pct:.2f}% "
            f"Sh={res.sharpe_ratio} cost=${res.total_costs:,.2f}"
        )
        report_runs.append(res.model_dump(mode="json", exclude={"trades_detail", "equity_curve"}))

    # Ensure supervised paper trading account is initialized PAUSED.
    NewsPaperTradingEngine(store)

    out_json = Path(".nexustrade/news_trading/research_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "generated_at": now_iso,
                "total_unique_events": len(events),
                "total_reactions": rxn_count,
                "llm_probe": {"succeeded": llm_ok, "failed_or_abstained": llm_err},
                "data_health": [h.model_dump(mode="json") for h in health_reports],
                "backtest_runs": report_runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
