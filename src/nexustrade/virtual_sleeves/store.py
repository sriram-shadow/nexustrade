"""Atomic SQLite WAL persistence store for the isolated virtual seven-sleeve ledger."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.virtual_sleeves.models import (
    EquitySnapshot,
    PersistedSignalRecord,
    PollRunRecord,
    ShortTrimEventRecord,
    VirtualAuditEvent,
    VirtualClosedTradeRecord,
    VirtualExecutionFill,
    VirtualOrderRecord,
    VirtualPortfolioState,
    VirtualPositionRecord,
    VirtualSleeveConfig,
    VirtualSleeveState,
)

LATEST_SCHEMA_VERSION = 2


class VirtualSleeveStore:
    """Isolated SQLite store with WAL mode and BEGIN IMMEDIATE atomic transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, isolation_level=None, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute multiple ledger mutations atomically; rollback on any error."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        self._apply_migrations()

    def _apply_migrations(self) -> None:
        """Apply ordered, transactional schema migrations preserving all existing rows."""
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vs_schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                int(r[0])
                for r in conn.execute("SELECT version FROM vs_schema_migrations").fetchall()
            }
            now_iso = datetime.now(UTC).isoformat()

            if 1 not in applied:
                self._migration_v1_baseline(conn)
                conn.execute(
                    """
                    INSERT INTO vs_schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (1, "baseline_v1", now_iso),
                )

            if 2 not in applied:
                self._migration_v2_polls_signals_audit_idem(conn)
                conn.execute(
                    """
                    INSERT INTO vs_schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (2, "add_poll_signals_and_audit_idempotency", now_iso),
                )

    def _migration_v1_baseline(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_portfolio_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_sleeves (
                sleeve_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_positions (
                position_id TEXT PRIMARY KEY,
                sleeve_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_orders (
                order_id TEXT PRIMARY KEY,
                sleeve_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                status TEXT NOT NULL,
                signal_time TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_executions (
                fill_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                sleeve_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                fill_time TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_closed_trades (
                trade_id TEXT PRIMARY KEY,
                position_id TEXT NOT NULL,
                sleeve_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                exit_fill_time TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_trim_events (
                trim_id TEXT PRIMARY KEY,
                sleeve_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_equity_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_cash_interest_log (
                entry_id TEXT PRIMARY KEY,
                sleeve_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                annual_rate_pct REAL NOT NULL,
                free_cash_basis REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_audit_log (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                sleeve_id TEXT,
                severity TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )

    def _migration_v2_polls_signals_audit_idem(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_poll_runs (
                poll_id TEXT PRIMARY KEY,
                polled_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                signals_total INTEGER NOT NULL,
                proposals_submitted INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vs_signals (
                signal_id TEXT PRIMARY KEY,
                poll_id TEXT NOT NULL,
                sleeve_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                signal_time TEXT NOT NULL,
                signal_outcome TEXT NOT NULL,
                proposal_order_id TEXT,
                payload_json TEXT NOT NULL,
                UNIQUE(poll_id, sleeve_id, symbol, action, signal_time)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vs_signals_poll ON vs_signals(poll_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vs_signals_sleeve ON vs_signals(sleeve_id)"
        )
        cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(vs_audit_log)").fetchall()
        }
        if "idempotency_key" not in cols:
            conn.execute("ALTER TABLE vs_audit_log ADD COLUMN idempotency_key TEXT")
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_vs_audit_idem
            ON vs_audit_log(idempotency_key)
            """
        )

    def schema_version(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM vs_schema_migrations"
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def applied_migrations(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT version, name, applied_at FROM vs_schema_migrations ORDER BY version"
            ).fetchall()
            return [{"version": r[0], "name": r[1], "applied_at": r[2]} for r in rows]
        finally:
            conn.close()

    def is_initialized(self) -> bool:
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) FROM vs_portfolio_state WHERE id = 1").fetchone()
            return bool(row and row[0] == 1)
        finally:
            conn.close()

    # -- Transactional write helpers --

    def save_config(self, conn: sqlite3.Connection, config: VirtualSleeveConfig) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO vs_config (id, payload_json) VALUES (1, ?)",
            (config.model_dump_json(),),
        )

    def save_portfolio_state(
        self, conn: sqlite3.Connection, state: VirtualPortfolioState
    ) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO vs_portfolio_state (id, payload_json) VALUES (1, ?)",
            (state.model_dump_json(),),
        )

    def save_sleeve(self, conn: sqlite3.Connection, sleeve: VirtualSleeveState) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO vs_sleeves (sleeve_id, payload_json) VALUES (?, ?)",
            (sleeve.sleeve_id, sleeve.model_dump_json()),
        )

    def save_position(self, conn: sqlite3.Connection, pos: VirtualPositionRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO vs_positions
                (position_id, sleeve_id, symbol, side, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (pos.position_id, pos.sleeve_id, pos.symbol, pos.side, pos.model_dump_json()),
        )

    def delete_position(self, conn: sqlite3.Connection, position_id: str) -> None:
        conn.execute("DELETE FROM vs_positions WHERE position_id = ?", (position_id,))

    def save_order(self, conn: sqlite3.Connection, order: VirtualOrderRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO vs_orders
                (order_id, sleeve_id, symbol, status, signal_time, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                order.order_id,
                order.sleeve_id,
                order.symbol,
                order.status.value,
                order.signal_time.isoformat(),
                order.model_dump_json(),
            ),
        )

    def save_execution(self, conn: sqlite3.Connection, fill: VirtualExecutionFill) -> None:
        conn.execute(
            """
            INSERT INTO vs_executions
                (fill_id, order_id, sleeve_id, symbol, fill_time, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                fill.fill_id,
                fill.order_id,
                fill.sleeve_id,
                fill.symbol,
                fill.fill_time.isoformat(),
                fill.model_dump_json(),
            ),
        )

    def save_closed_trade(
        self, conn: sqlite3.Connection, trade: VirtualClosedTradeRecord
    ) -> None:
        conn.execute(
            """
            INSERT INTO vs_closed_trades
                (trade_id, position_id, sleeve_id, symbol, exit_fill_time, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.position_id,
                trade.sleeve_id,
                trade.symbol,
                trade.exit_fill_time.isoformat(),
                trade.model_dump_json(),
            ),
        )

    def save_trim_event(self, conn: sqlite3.Connection, event: ShortTrimEventRecord) -> None:
        conn.execute(
            """
            INSERT INTO vs_trim_events
                (trim_id, sleeve_id, symbol, timestamp, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                event.trim_id,
                event.sleeve_id,
                event.symbol,
                event.timestamp.isoformat(),
                event.model_dump_json(),
            ),
        )

    def save_snapshot(self, conn: sqlite3.Connection, snap: EquitySnapshot) -> None:
        conn.execute(
            """
            INSERT INTO vs_equity_snapshots (snapshot_id, timestamp, payload_json)
            VALUES (?, ?, ?)
            """,
            (snap.snapshot_id, snap.timestamp.isoformat(), snap.model_dump_json()),
        )

    def save_cash_interest(
        self,
        conn: sqlite3.Connection,
        entry_id: str,
        sleeve_id: str,
        timestamp_iso: str,
        amount_usd: float,
        annual_rate_pct: float,
        free_cash_basis: float,
    ) -> None:
        conn.execute(
            """
            INSERT INTO vs_cash_interest_log
                (entry_id, sleeve_id, timestamp, amount_usd, annual_rate_pct, free_cash_basis)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (entry_id, sleeve_id, timestamp_iso, amount_usd, annual_rate_pct, free_cash_basis),
        )

    def save_audit(self, conn: sqlite3.Connection, event: VirtualAuditEvent) -> bool:
        """Append audit row; silently deduplicates when idempotency_key already exists."""
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO vs_audit_log
                (event_id, timestamp, event_type, sleeve_id, severity,
                 payload_json, idempotency_key)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.timestamp.isoformat(),
                event.event_type,
                event.sleeve_id,
                event.severity,
                event.model_dump_json(),
                event.idempotency_key,
            ),
        )
        return cur.rowcount == 1

    def save_poll_and_signals(
        self,
        conn: sqlite3.Connection,
        poll_run: PollRunRecord,
        signals: list[PersistedSignalRecord],
    ) -> tuple[bool, int]:
        """Atomically persist a poll run and its candidate signals (idempotent by poll_id)."""
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO vs_poll_runs
                (poll_id, polled_at, mode, signals_total, proposals_submitted, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                poll_run.poll_id,
                poll_run.polled_at.isoformat(),
                poll_run.mode,
                poll_run.signals_total,
                poll_run.proposals_submitted,
                poll_run.model_dump_json(),
            ),
        )
        poll_inserted = cur.rowcount == 1
        sig_inserted = 0
        for sig in signals:
            scur = conn.execute(
                """
                INSERT OR IGNORE INTO vs_signals
                    (signal_id, poll_id, sleeve_id, symbol, action,
                     signal_time, signal_outcome, proposal_order_id, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig.signal_id,
                    sig.poll_id,
                    sig.sleeve_id,
                    sig.symbol,
                    sig.action,
                    sig.signal_time.isoformat(),
                    sig.signal_outcome,
                    sig.proposal_order_id,
                    sig.model_dump_json(),
                ),
            )
            if scur.rowcount == 1:
                sig_inserted += 1
        return poll_inserted, sig_inserted

    def load_poll_runs(self, limit: int = 100) -> list[PollRunRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_poll_runs ORDER BY polled_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [PollRunRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_signals(
        self,
        *,
        poll_id: str | None = None,
        sleeve_id: str | None = None,
        limit: int = 500,
    ) -> list[PersistedSignalRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if poll_id:
            clauses.append("poll_id = ?")
            params.append(poll_id)
        if sleeve_id:
            clauses.append("sleeve_id = ?")
            params.append(sleeve_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT payload_json FROM vs_signals {where} "
                "ORDER BY signal_time DESC, sleeve_id ASC, symbol ASC LIMIT ?",
                params,
            ).fetchall()
            return [PersistedSignalRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    # -- Read helpers --

    def load_config(self) -> VirtualSleeveConfig | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT payload_json FROM vs_config WHERE id = 1").fetchone()
            return VirtualSleeveConfig.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def load_portfolio_state(self) -> VirtualPortfolioState | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM vs_portfolio_state WHERE id = 1"
            ).fetchone()
            return VirtualPortfolioState.model_validate_json(row[0]) if row else None
        finally:
            conn.close()

    def load_sleeves(self) -> dict[str, VirtualSleeveState]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT sleeve_id, payload_json FROM vs_sleeves").fetchall()
            return {r[0]: VirtualSleeveState.model_validate_json(r[1]) for r in rows}
        finally:
            conn.close()

    def load_positions(self) -> list[VirtualPositionRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_positions ORDER BY sleeve_id, symbol, side"
            ).fetchall()
            return [VirtualPositionRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_orders(self) -> list[VirtualOrderRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_orders ORDER BY signal_time DESC"
            ).fetchall()
            return [VirtualOrderRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_executions(self) -> list[VirtualExecutionFill]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_executions ORDER BY fill_time DESC"
            ).fetchall()
            return [VirtualExecutionFill.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_closed_trades(self) -> list[VirtualClosedTradeRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_closed_trades ORDER BY exit_fill_time DESC"
            ).fetchall()
            return [VirtualClosedTradeRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_trim_events(self) -> list[ShortTrimEventRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_trim_events ORDER BY timestamp DESC"
            ).fetchall()
            return [ShortTrimEventRecord.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_snapshots(self) -> list[EquitySnapshot]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_equity_snapshots ORDER BY timestamp ASC"
            ).fetchall()
            return [EquitySnapshot.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def load_cash_interest_log(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT entry_id, sleeve_id, timestamp, amount_usd, annual_rate_pct, free_cash_basis
                FROM vs_cash_interest_log ORDER BY timestamp DESC
                """
            ).fetchall()
            return [
                {
                    "entry_id": r[0],
                    "sleeve_id": r[1],
                    "timestamp": r[2],
                    "amount_usd": r[3],
                    "annual_rate_pct": r[4],
                    "free_cash_basis": r[5],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def load_audit_log(self, limit: int = 500) -> list[VirtualAuditEvent]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM vs_audit_log ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [VirtualAuditEvent.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()

    def integrity_check(self) -> bool:
        """Run SQLite PRAGMA integrity_check."""
        conn = self._connect()
        try:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            return bool(row and json.dumps(row[0]) == '"ok"')
        finally:
            conn.close()
