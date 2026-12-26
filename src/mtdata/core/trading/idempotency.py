"""Order idempotency stores for live trading operations."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, ContextManager, Dict, Iterator, Optional, Protocol

from mtdata.bootstrap.env import get_float_env

_DEFAULT_TTL_SECONDS = 86_400.0  # 24 hours
_BUSY_SECONDS = 10.0  # to wait for another program that is writing
_DEFAULT_DATABASE_PATH = Path.home() / ".mtdata" / "trade_idempotency.sqlite3"


class TradeIdempotencyStoreProtocol(Protocol):
    """Reserve/record/release contract used by live trade use cases."""

    scope: str
    durable: bool

    def check(self, key: Optional[str]) -> Optional[Dict[str, Any]]:
        ...

    def reserve(
        self,
        key: Optional[str],
        *,
        request_signature: Optional[str] = None,
        mark: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        ...

    def record(
        self,
        key: Optional[str],
        outcome: Dict[str, Any],
        *,
        request_signature: Optional[str] = None,
        for_others: bool = False,
    ) -> None:
        ...

    def release(
        self,
        key: Optional[str],
        *,
        request_signature: Optional[str] = None,
    ) -> None:
        ...


def _build_duplicate_payload(
    key: str,
    request_signature: Optional[str],
    *,
    in_progress: bool,
    created_at: float,
    original_outcome: Any = None,
    mark: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "duplicate": True,
        "idempotency_key": key,
        "request_signature": request_signature,
        "created_at": created_at,
        "mark": mark,
    }
    if in_progress:
        payload["in_progress"] = True
    else:
        payload["original_outcome"] = original_outcome
    return payload


class SQLiteIdempotencyStore:
    """Process-safe durable idempotency store backed by SQLite.

    In-progress reservations are deliberately fail-closed after a process
    crash. Automatically recycling one could submit a second live trade when
    the first broker response was lost.

    The file is opened when a live request brings the first key, so that a damaged
    or locked one stops nothing else.
    """

    scope = "sqlite"
    durable = True

    def __init__(
        self,
        database_path: str | os.PathLike[str],
        ttl_seconds: float = _DEFAULT_TTL_SECONDS,
    ) -> None:
        self.path = Path(database_path).expanduser().resolve()
        self._ttl = float(ttl_seconds)
        self._owner = uuid.uuid4().hex
        self._initialized = False

    def _connect(self) -> ContextManager[sqlite3.Connection]:
        if not self._initialized or not self.path.exists():  # Somebody may have removed the file meanwhile.
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
            self._initialized = True
        return self._open()

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=_BUSY_SECONDS)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._open() as connection:
            with suppress(sqlite3.OperationalError):  # Fails at once if another process does the same at this moment.
                connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_idempotency (
                    key TEXT PRIMARY KEY,
                    request_signature TEXT,
                    outcome_json TEXT,
                    status TEXT NOT NULL,
                    owner TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(trade_idempotency)")
            }
            if "created_at" not in columns:
                connection.execute(
                    "ALTER TABLE trade_idempotency ADD COLUMN created_at REAL"
                )
                connection.execute(
                    "UPDATE trade_idempotency SET created_at = updated_at"
                )
            connection.execute(
                """CREATE INDEX IF NOT EXISTS trade_idempotency_expiry
                   ON trade_idempotency(status, updated_at)"""
            )

    @staticmethod
    def _duplicate_payload(row: sqlite3.Row) -> Dict[str, Any]:
        complete = row["status"] == "complete"
        stored = json.loads(row["outcome_json"] or "{}") or {}  # A key that is only reserved has nothing but its mark.
        return _build_duplicate_payload(
            row["key"],
            row["request_signature"],
            in_progress=not complete,
            created_at=row["created_at"],
            mark=stored.pop("mark", None),
            original_outcome=stored if complete else None,
        )

    def check(self, key: Optional[str]) -> Optional[Dict[str, Any]]:
        """Return what is stored under a key, without reserving it."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM trade_idempotency WHERE key = ? AND (status <> 'complete' OR updated_at >= ?)",
                (key, time.time() - self._ttl),
            ).fetchone()
        return None if row is None else self._duplicate_payload(row)

    def reserve(
        self,
        key: Optional[str],
        *,
        request_signature: Optional[str] = None,
        mark: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Reserve a key, or return what is stored under it. ``mark`` tells the order of this request from all others."""
        if key is None:
            return None
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """DELETE FROM trade_idempotency
                   WHERE status = 'complete' AND updated_at < ?""",
                (now - self._ttl,),
            )
            row = connection.execute(
                "SELECT * FROM trade_idempotency WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                connection.execute(
                    """INSERT INTO trade_idempotency
                       (key, request_signature, outcome_json, status, owner,
                        created_at, updated_at)
                       VALUES (?, ?, ?, 'in_progress', ?, ?, ?)""",
                    (key, request_signature, json.dumps({"mark": mark}) if mark else None, self._owner, now, now),
                )
                return None
            return self._duplicate_payload(row)

    def record(
        self,
        key: Optional[str],
        outcome: Dict[str, Any],
        *,
        request_signature: Optional[str] = None,
        for_others: bool = False,
    ) -> None:
        """Store the outcome of a request. ``for_others`` also if another process has reserved the key and was interrupted."""
        if key is None:
            return
        encoded = json.dumps(outcome, sort_keys=True, separators=(",", ":"), default=str)
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status, owner FROM trade_idempotency WHERE key = ?", (key,)
            ).fetchone()
            reserved = row is not None and row["status"] == "in_progress"
            if reserved and row["owner"] != self._owner and not for_others:
                return
            connection.execute(
                """INSERT INTO trade_idempotency
                   (key, request_signature, outcome_json, status, owner,
                    created_at, updated_at)
                   VALUES (?, ?, ?, 'complete', NULL, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                       request_signature = excluded.request_signature,
                       outcome_json = excluded.outcome_json,
                       status = 'complete', owner = NULL,
                       updated_at = excluded.updated_at""",
                (key, request_signature, encoded, now, now),
            )

    def release(self, key: Optional[str], *, request_signature: Optional[str] = None) -> None:
        if key is None:
            return
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """DELETE FROM trade_idempotency
                   WHERE key = ? AND status = 'in_progress' AND owner = ?
                     AND (request_signature = ? OR request_signature IS NULL OR ? IS NULL)""",
                (key, self._owner, request_signature, request_signature),
            )

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM trade_idempotency")

    def __len__(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM trade_idempotency").fetchone()
            return int(row[0])


def create_default_idempotency_store() -> SQLiteIdempotencyStore:
    """Create the durable store configured for all trading transports.

    A relative path has to be the same file for all of them, wherever they were started.
    """
    path = Path(os.getenv("MTDATA_TRADE_IDEMPOTENCY_DB") or _DEFAULT_DATABASE_PATH).expanduser()
    ttl_seconds = get_float_env(
        "MTDATA_TRADE_IDEMPOTENCY_TTL_SECONDS",
        _DEFAULT_TTL_SECONDS,
    )
    return SQLiteIdempotencyStore(_DEFAULT_DATABASE_PATH.parent / path, ttl_seconds=max(ttl_seconds, 1.0))
