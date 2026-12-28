"""SQLite persistence for Phase 11 robustness reports and comparisons."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nexustrade.robustness.models import (
    RobustnessComparisonReport,
    RobustnessReport,
    RobustnessVerdict,
)


class RobustnessStore:
    """Durable SQLite repository for Phase 11 robustness and comparison reports."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS robustness_reports (
                        report_id TEXT PRIMARY KEY,
                        strategy_type TEXT NOT NULL,
                        strategy_name TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        market TEXT,
                        verdict TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        report_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS robustness_comparisons (
                        comparison_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        report_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save_report(self, report: RobustnessReport) -> None:
        payload = report.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO robustness_reports (
                        report_id, strategy_type, strategy_name, symbol,
                        timeframe, market, verdict, created_at, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.report_id,
                        report.strategy_type,
                        report.strategy_name,
                        report.symbol,
                        report.timeframe,
                        report.market,
                        report.verdict.value,
                        report.created_at.isoformat(),
                        payload,
                    ),
                )
        finally:
            conn.close()

    def load_report(self, report_id: str) -> RobustnessReport | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT report_json FROM robustness_reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return RobustnessReport.model_validate_json(row[0])

    def list_reports(
        self,
        *,
        strategy_type: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        market: str | None = None,
        verdict: RobustnessVerdict | None = None,
        limit: int = 50,
    ) -> list[RobustnessReport]:
        clauses: list[str] = []
        params: list[object] = []
        if strategy_type:
            clauses.append("LOWER(strategy_type) = LOWER(?)")
            params.append(strategy_type.strip())
        if symbol:
            clauses.append("UPPER(symbol) = UPPER(?)")
            params.append(symbol.strip())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe.strip())
        if market:
            clauses.append("LOWER(market) = LOWER(?)")
            params.append(market.strip())
        if verdict is not None:
            clauses.append("verdict = ?")
            params.append(verdict.value)

        sql = "SELECT report_json FROM robustness_reports"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))

        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [RobustnessReport.model_validate_json(r[0]) for r in rows]

    def save_comparison(self, report: RobustnessComparisonReport) -> None:
        payload = report.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO robustness_comparisons (
                        comparison_id, created_at, report_json
                    ) VALUES (?, ?, ?)
                    """,
                    (report.comparison_id, report.created_at.isoformat(), payload),
                )
        finally:
            conn.close()

    def load_comparison(self, comparison_id: str) -> RobustnessComparisonReport | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT report_json FROM robustness_comparisons WHERE comparison_id = ?",
                (comparison_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return RobustnessComparisonReport.model_validate_json(row[0])

    def list_comparisons(self, *, limit: int = 50) -> list[RobustnessComparisonReport]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT report_json FROM robustness_comparisons
                ORDER BY created_at DESC, rowid DESC LIMIT ?
                """,
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        finally:
            conn.close()
        return [RobustnessComparisonReport.model_validate_json(r[0]) for r in rows]
