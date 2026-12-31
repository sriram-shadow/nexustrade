"""End-to-end Intelligence-Led News Trading cycle runner.

Runs discovery (all configured adapters with failure isolation), causal reaction
updates, atomic pending-analysis queue processing via the shared LLMRouter,
selective Four-AI committee review, and forecast evaluation.

Paper trading remains PAUSED by default; zero real or paper orders are placed.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

from nexustrade.core.models import OHLCV
from nexustrade.news_trading.ingestion import default_news_universe_symbols
from nexustrade.news_trading.models import DEFAULT_NEWS_DB_PATH
from nexustrade.news_trading.pipeline import NewsIntelligenceOrchestrator
from nexustrade.news_trading.store import NewsTradingStore


def download_bars(symbols: list[str], start: str = "2020-06-01") -> dict[str, list[OHLCV]]:
    out: dict[str, list[OHLCV]] = {}
    for sym in symbols:
        df = yf.download(
            sym, start=start, end="2026-12-31", interval="1d", progress=False, auto_adjust=True
        )
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        bars: list[OHLCV] = []
        seen = set()
        for ts, row in df.iterrows():
            try:
                o, h, low, c = (
                    float(row["Open"]),
                    float(row["High"]),
                    float(row["Low"]),
                    float(row["Close"]),
                )
                v = float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0
            except Exception:
                continue
            if not all(math.isfinite(x) for x in (o, h, low, c, v)) or min(o, h, low, c) <= 0 or v < 0:
                continue
            if h < max(o, c, low) or low > min(o, c, h):
                continue
            dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.fromisoformat(str(ts))
            dt = (
                dt.replace(tzinfo=UTC)
                if (dt.tzinfo is None or dt.utcoffset() is None)
                else dt.astimezone(UTC)
            )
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
    store = NewsTradingStore(DEFAULT_NEWS_DB_PATH)
    bars_map = download_bars(default_news_universe_symbols())
    orchestrator = NewsIntelligenceOrchestrator(store, bars_by_symbol=bars_map)
    summary = orchestrator.run_cycle(max_queue_items=10, allow_paper_proposals=False)
    out_json = Path(".nexustrade/news_trading/research_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
