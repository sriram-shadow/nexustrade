"""SQLite persistence for Phase 10 strategy evaluations and comparison reports."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nexustrade.evaluation.models import (
    StrategyComparisonReport,
    StrategyEvaluationRecord,
)


class EvaluationStore:
    """Durable SQLite repository for individual evaluations and comparison reports."""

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
                    CREATE TABLE IF NOT EXISTS strategy_evaluations (
                        evaluation_id TEXT PRIMARY KEY,
                        strategy_type TEXT NOT NULL,
                        strategy_name TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        market TEXT,
                        evaluated_at TEXT NOT NULL,
                        record_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS strategy_comparisons (
                        comparison_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        market TEXT,
                        report_json TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save_evaluation(self, record: StrategyEvaluationRecord) -> None:
        payload = record.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO strategy_evaluations (
                        evaluation_id, strategy_type, strategy_name, symbol,
                        timeframe, market, evaluated_at, record_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.evaluation_id,
                        record.strategy_type,
                        record.strategy_name,
                        record.symbol,
                        record.timeframe,
                        record.market,
                        record.evaluated_at.isoformat(),
                        payload,
                    ),
                )
        finally:
            conn.close()

    def load_evaluation(self, evaluation_id: str) -> StrategyEvaluationRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT record_json FROM strategy_evaluations WHERE evaluation_id = ?",
                (evaluation_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return StrategyEvaluationRecord.model_validate_json(row[0])

    def list_evaluations(
        self,
        *,
        strategy_type: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        market: str | None = None,
        limit: int = 50,
    ) -> list[StrategyEvaluationRecord]:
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

        sql = "SELECT record_json FROM strategy_evaluations"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY evaluated_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))

        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [StrategyEvaluationRecord.model_validate_json(r[0]) for r in rows]

    def save_comparison(self, report: StrategyComparisonReport) -> None:
        payload = report.model_dump_json()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO strategy_comparisons (
                        comparison_id, created_at, market, report_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        report.comparison_id,
                        report.created_at.isoformat(),
                        report.market,
                        payload,
                    ),
                )
        finally:
            conn.close()
        for evaluation in report.evaluations:
            self.save_evaluation(evaluation)

    def load_comparison(self, comparison_id: str) -> StrategyComparisonReport | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT report_json FROM strategy_comparisons WHERE comparison_id = ?",
                (comparison_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return StrategyComparisonReport.model_validate_json(row[0])

    def list_comparisons(self, *, limit: int = 50) -> list[StrategyComparisonReport]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT report_json FROM strategy_comparisons
                ORDER BY created_at DESC, rowid DESC LIMIT ?
                """,
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        finally:
            conn.close()
        return [StrategyComparisonReport.model_validate_json(r[0]) for r in rows]
