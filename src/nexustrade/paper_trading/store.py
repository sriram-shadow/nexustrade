"""SQLite persistence for Phase 12 realistic paper-trading state and recovery."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexustrade.paper_trading.models import (
    ClosedPaperTradeRecord,
    PaperAuditEvent,
    PaperExecutionRecord,
    PaperOrderRecord,
    PaperOrderStatus,
    PaperPositionRecord,
)


class PaperTradingStore:
    """Durable SQLite store persisting orders, fills, positions, trades, cash, and audit log."""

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
                    CREATE TABLE IF NOT EXISTS paper_account (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_orders (
                        order_id TEXT PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_executions (
                        execution_id TEXT PRIMARY KEY,
                        order_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        executed_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_positions (
                        position_id TEXT PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        status TEXT NOT NULL,
                        opened_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_closed_trades (
                        trade_id TEXT PRIMARY KEY,
                        position_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        closed_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_audit (
                        event_id TEXT PRIMARY KEY,
                        event_type TEXT NOT NULL,
                        symbol TEXT,
                        timestamp TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_idempotency (
                        idem_key TEXT PRIMARY KEY,
                        order_id TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def save_account(self, account_state: dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_account (id, payload_json)
                    VALUES (1, ?)
                    """,
                    (json.dumps(account_state),),
                )
        finally:
            conn.close()

    def load_account(self) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM paper_account WHERE id = 1"
            ).fetchone()
        finally:
            conn.close()
        return json.loads(row[0]) if row is not None else None

    def save_order(self, order: PaperOrderRecord) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_orders (
                        order_id, symbol, status, created_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        order.order_id,
                        order.symbol,
                        order.status.value,
                        order.created_at.isoformat(),
                        order.model_dump_json(),
                    ),
                )
        finally:
            conn.close()

    def load_order(self, order_id: str) -> PaperOrderRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM paper_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        finally:
            conn.close()
        return PaperOrderRecord.model_validate_json(row[0]) if row is not None else None

    def list_orders(
        self,
        *,
        status: PaperOrderStatus | None = None,
        symbol: str | None = None,
        limit: int = 200,
    ) -> list[PaperOrderRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if symbol:
            clauses.append("UPPER(symbol) = UPPER(?)")
            params.append(symbol.strip())
        sql = "SELECT payload_json FROM paper_orders"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 1000)))
        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [PaperOrderRecord.model_validate_json(r[0]) for r in rows]

    def save_execution(self, execution: PaperExecutionRecord) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_executions (
                        execution_id, order_id, symbol, executed_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        execution.execution_id,
                        execution.order_id,
                        execution.symbol,
                        execution.executed_at.isoformat(),
                        execution.model_dump_json(),
                    ),
                )
        finally:
            conn.close()

    def list_executions(
        self,
        *,
        order_id: str | None = None,
        symbol: str | None = None,
        limit: int = 500,
    ) -> list[PaperExecutionRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if order_id:
            clauses.append("order_id = ?")
            params.append(order_id)
        if symbol:
            clauses.append("UPPER(symbol) = UPPER(?)")
            params.append(symbol.strip())
        sql = "SELECT payload_json FROM paper_executions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY executed_at ASC, rowid ASC LIMIT ?"
        params.append(max(1, min(int(limit), 2000)))
        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [PaperExecutionRecord.model_validate_json(r[0]) for r in rows]

    def save_position(self, position: PaperPositionRecord) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_positions (
                        position_id, symbol, status, opened_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        position.position_id,
                        position.symbol,
                        position.status,
                        position.opened_at.isoformat(),
                        position.model_dump_json(),
                    ),
                )
        finally:
            conn.close()

    def list_positions(
        self,
        *,
        include_closed: bool = False,
        symbol: str | None = None,
    ) -> list[PaperPositionRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if not include_closed:
            clauses.append("status = 'open'")
        if symbol:
            clauses.append("UPPER(symbol) = UPPER(?)")
            params.append(symbol.strip())
        sql = "SELECT payload_json FROM paper_positions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY opened_at ASC, rowid ASC"
        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [PaperPositionRecord.model_validate_json(r[0]) for r in rows]

    def save_closed_trade(self, trade: ClosedPaperTradeRecord) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_closed_trades (
                        trade_id, position_id, symbol, closed_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        trade.trade_id,
                        trade.position_id,
                        trade.symbol,
                        trade.closed_at.isoformat(),
                        trade.model_dump_json(),
                    ),
                )
        finally:
            conn.close()

    def list_closed_trades(
        self,
        *,
        symbol: str | None = None,
        limit: int = 500,
    ) -> list[ClosedPaperTradeRecord]:
        sql = "SELECT payload_json FROM paper_closed_trades"
        params: list[object] = []
        if symbol:
            sql += " WHERE UPPER(symbol) = UPPER(?)"
            params.append(symbol.strip())
        sql += " ORDER BY closed_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 2000)))
        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [ClosedPaperTradeRecord.model_validate_json(r[0]) for r in rows]

    def save_audit(self, event: PaperAuditEvent) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_audit (
                        event_id, event_type, symbol, timestamp, payload_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.event_type,
                        event.symbol,
                        event.timestamp.isoformat(),
                        event.model_dump_json(),
                    ),
                )
        finally:
            conn.close()

    def list_audit(
        self, *, event_type: str | None = None, limit: int = 200
    ) -> list[PaperAuditEvent]:
        sql = "SELECT payload_json FROM paper_audit"
        params: list[object] = []
        if event_type:
            sql += " WHERE event_type = ?"
            params.append(event_type)
        sql += " ORDER BY timestamp DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 1000)))
        conn = self._connect()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        finally:
            conn.close()
        return [PaperAuditEvent.model_validate_json(r[0]) for r in rows]

    def register_idempotency_key(self, idem_key: str, order_id: str) -> bool:
        """Atomically claim *idem_key*; returns False if already registered."""
        conn = self._connect()
        try:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO paper_idempotency (idem_key, order_id, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (idem_key, order_id, datetime.now(UTC).isoformat()),
                )
                return cursor.rowcount == 1
        finally:
            conn.close()

    def lookup_idempotency_key(self, idem_key: str) -> str | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT order_id FROM paper_idempotency WHERE idem_key = ?",
                (idem_key,),
            ).fetchone()
        finally:
            conn.close()
        return str(row[0]) if row is not None else None

    def count_idempotency_keys(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) FROM paper_idempotency").fetchone()
        finally:
            conn.close()
        return int(row[0]) if row is not None else 0

    def save_external_order_with_audit_atomically(
        self,
        *,
        order: PaperOrderRecord,
        audit_event: PaperAuditEvent,
    ) -> None:
        """Atomically persist an external order record and its audit event."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_orders (
                    order_id, symbol, status, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    order.symbol,
                    order.status.value,
                    order.created_at.isoformat(),
                    order.model_dump_json(),
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_audit (
                    event_id, event_type, symbol, timestamp, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    audit_event.event_id,
                    audit_event.event_type,
                    audit_event.symbol,
                    audit_event.timestamp.isoformat(),
                    audit_event.model_dump_json(),
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def apply_external_fill_atomically(
        self,
        *,
        idem_key: str,
        order: PaperOrderRecord,
        execution: PaperExecutionRecord,
        positions: list[PaperPositionRecord],
        closed_trades: list[ClosedPaperTradeRecord],
        account_state: dict[str, Any],
        audit_event: PaperAuditEvent,
    ) -> bool:
        """Persist an external fill and ALL derived accounting state in ONE SQLite transaction.

        Returns ``True`` if committed, or ``False`` if ``idem_key`` was already
        present (no writes performed). Rolls back ALL writes and re-raises on
        any database error so no partial accounting state can ever persist.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO paper_idempotency (idem_key, order_id, created_at)
                VALUES (?, ?, ?)
                """,
                (idem_key, order.order_id, datetime.now(UTC).isoformat()),
            )
            if cursor.rowcount == 0:
                conn.rollback()
                return False

            self._tx_write_order(conn, order)
            self._tx_write_execution(conn, execution)
            for pos in positions:
                self._tx_write_position(conn, pos)
            for trade in closed_trades:
                self._tx_write_closed_trade(conn, trade)
            self._tx_write_account(conn, account_state)
            self._tx_write_audit(conn, audit_event)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _tx_write_order(conn: sqlite3.Connection, order: PaperOrderRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO paper_orders (
                order_id, symbol, status, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                order.order_id,
                order.symbol,
                order.status.value,
                order.created_at.isoformat(),
                order.model_dump_json(),
            ),
        )

    @staticmethod
    def _tx_write_execution(conn: sqlite3.Connection, execution: PaperExecutionRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO paper_executions (
                execution_id, order_id, symbol, executed_at, payload_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                execution.execution_id,
                execution.order_id,
                execution.symbol,
                execution.executed_at.isoformat(),
                execution.model_dump_json(),
            ),
        )

    @staticmethod
    def _tx_write_position(conn: sqlite3.Connection, position: PaperPositionRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO paper_positions (
                position_id, symbol, status, opened_at, payload_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                position.position_id,
                position.symbol,
                position.status,
                position.opened_at.isoformat(),
                position.model_dump_json(),
            ),
        )

    @staticmethod
    def _tx_write_closed_trade(conn: sqlite3.Connection, trade: ClosedPaperTradeRecord) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO paper_closed_trades (
                trade_id, position_id, symbol, closed_at, payload_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.position_id,
                trade.symbol,
                trade.closed_at.isoformat(),
                trade.model_dump_json(),
            ),
        )

    @staticmethod
    def _tx_write_account(conn: sqlite3.Connection, account_state: dict[str, Any]) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO paper_account (id, payload_json)
            VALUES (1, ?)
            """,
            (json.dumps(account_state),),
        )

    @staticmethod
    def _tx_write_audit(conn: sqlite3.Connection, event: PaperAuditEvent) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO paper_audit (
                event_id, event_type, symbol, timestamp, payload_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.event_type,
                event.symbol,
                event.timestamp.isoformat(),
                event.model_dump_json(),
            ),
        )

    def has_persisted_activity(self) -> bool:
        """Return True if ANY trading, balance, audit, or idempotency activity exists.

        Checks orders, executions, open/closed positions, closed trades, audit
        events, idempotency keys, and any non-initial cash/PnL/fee/counter state
        in ``paper_account``.
        """
        conn = self._connect()
        try:
            for table in (
                "paper_orders",
                "paper_executions",
                "paper_positions",
                "paper_closed_trades",
                "paper_audit",
                "paper_idempotency",
            ):
                row = conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                if row is not None:
                    return True
            acct_row = conn.execute(
                "SELECT payload_json FROM paper_account WHERE id = 1"
            ).fetchone()
        finally:
            conn.close()

        if acct_row is None:
            return False
        acct = json.loads(acct_row[0])
        initial_cash = float(acct.get("initial_cash", 0.0))
        cash = float(acct.get("cash", initial_cash))
        if abs(cash - initial_cash) > 1e-6:
            return True
        for field_name in (
            "daily_pnl",
            "realized_pnl_gross",
            "realized_pnl_net",
            "total_fees_paid",
            "total_brokerage_fees",
            "total_exchange_fees",
            "total_taxes",
            "total_slippage_cost",
            "total_spread_cost",
        ):
            if abs(float(acct.get(field_name, 0.0))) > 1e-9:
                return True
        if acct.get("position_entry_fees"):
            return True
        counters = acct.get("counters") or {}
        if isinstance(counters, dict) and any(int(v or 0) > 0 for v in counters.values()):
            return True
        return False
