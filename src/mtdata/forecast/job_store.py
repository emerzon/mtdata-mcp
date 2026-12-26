"""The list of training jobs, in an SQLite file that all programs share.

A job belongs to the program that submitted it, and ends with it. Other programs may read a job, cancel it
while it waits, ask for a running one to be stopped, and close it when its program is gone.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional

import psutil

from .interface import TrainedModelHandle

logger = logging.getLogger(__name__)

JobStatus = Literal["pending", "running", "completed", "failed", "cancelled"]
FINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
ABANDONED = "The program that ran this training has ended."

_DEFAULT_DB_PATH = os.path.join(
    os.path.expanduser("~"),
    ".mtdata",
    "forecast",
    "jobs.sqlite",
)


def _env_db_path() -> str:
    return os.path.expanduser(os.environ.get("MTDATA_FORECAST_JOBS_DB") or _DEFAULT_DB_PATH)


@dataclass(frozen=True)
class TrainingJob:
    """What the list says about a training."""

    task_id: str
    method: str
    data_scope: str
    params_hash: str
    status: JobStatus
    created_at: float
    owner_pid: Optional[int] = None
    owner_started: Optional[float] = None
    stage: Optional[str] = None
    result: Optional[TrainedModelHandle] = None
    forecast: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    pid: Optional[int] = None
    cancel_requested: bool = False
    started_at: Optional[float] = None
    completed_at: Optional[float] = None


def _from_numpy(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else str(value)


def _program_runs(job: TrainingJob) -> bool:
    """Whether the program that submitted a job still runs."""
    # Jobs from older versions name only their worker. Its ID may belong to another process by now.
    pid = job.owner_pid or job.pid
    try:
        started = psutil.Process(pid).create_time() if pid else None
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True
    return started is not None and (job.owner_started is None or abs(started - job.owner_started) < 1)


class JobStore:
    """Keeps training jobs for all programs of this user."""

    def __init__(self, path: Optional[str] = None) -> None:
        self._path = Path(path) if path else Path(_env_db_path())
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._init_db()
        except sqlite3.DatabaseError as exc:
            if not self._is_corruption_error(exc):
                raise
            quarantined = self._quarantine_corrupt_database()
            logger.warning(
                "Forecast job database was corrupt and has been quarantined; "
                "path=%s quarantined=%s error=%s",
                self._path,
                ",".join(str(path) for path in quarantined),
                exc,
            )
            self._init_db()

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self._path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            # Only older versions, which may use the same file, need heartbeat_at and model_id.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    task_id TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    data_scope TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_json TEXT,
                    result_json TEXT,
                    error TEXT,
                    pid INTEGER,
                    heartbeat_at REAL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    model_id TEXT,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    completed_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_jobs_active
                ON jobs(method, data_scope, params_hash)
                WHERE status IN ('pending', 'running')
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_status_created_at
                ON jobs(status, created_at DESC)
                """
            )
            integrity_row = conn.execute("PRAGMA quick_check").fetchone()
            integrity_result = str(integrity_row[0]) if integrity_row else "missing result"
            if integrity_result.lower() != "ok":
                raise sqlite3.DatabaseError(
                    f"database corruption detected by quick_check: {integrity_result}"
                )
            known = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            for column in ("owner_pid INTEGER", "owner_started REAL", "forecast_json TEXT"):
                if column.split()[0] not in known:
                    try:
                        conn.execute(f"ALTER TABLE jobs ADD COLUMN {column}")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column" not in str(exc):  # another program was faster
                            raise

    @staticmethod
    def _is_corruption_error(exc: sqlite3.DatabaseError) -> bool:
        error_code = getattr(exc, "sqlite_errorcode", None)
        if isinstance(error_code, int):
            primary_code = error_code & 0xFF
            if primary_code in {sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB}:
                return True
        message = str(exc).strip().lower()
        return any(
            marker in message
            for marker in (
                "file is not a database",
                "database disk image is malformed",
                "database corruption detected",
            )
        )

    def _quarantine_corrupt_database(self) -> List[Path]:
        suffix = f".corrupt-{time.time_ns()}"
        quarantined: List[Path] = []
        for source in (
            self._path,
            Path(f"{self._path}-wal"),
            Path(f"{self._path}-shm"),
        ):
            if not source.exists():
                continue
            destination = source.with_name(f"{source.name}{suffix}")
            source.replace(destination)
            quarantined.append(destination)
        return quarantined

    @staticmethod
    def _to_columns(values: Dict[str, Any]) -> Dict[str, Any]:
        columns = dict(values)
        if "stage" in columns:
            stage = columns.pop("stage")
            columns["progress_json"] = json.dumps({"stage": stage}) if stage else None
        if "result" in columns:
            result = columns.pop("result")
            columns["result_json"] = json.dumps(asdict(result), sort_keys=True, default=str) if result else None
        if "forecast" in columns:
            forecast = columns.pop("forecast")
            columns["forecast_json"] = json.dumps(forecast, default=_from_numpy) if forecast else None
        return columns

    @staticmethod
    def _decode(payload: Optional[str]) -> Dict[str, Any]:
        try:
            data = json.loads(payload or "{}")
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    @classmethod
    def _to_job(cls, row: sqlite3.Row) -> TrainingJob:
        progress, result = cls._decode(row["progress_json"]), cls._decode(row["result_json"])
        known = {field.name for field in fields(TrainedModelHandle)}
        return TrainingJob(
            task_id=row["task_id"],
            method=row["method"],
            data_scope=row["data_scope"],
            params_hash=row["params_hash"],
            status=row["status"],
            created_at=row["created_at"],
            owner_pid=row["owner_pid"],
            owner_started=row["owner_started"],
            stage=progress.get("stage"),
            result=(
                TrainedModelHandle(**{key: value for key, value in result.items() if key in known})
                if result.get("model_id") else None
            ),
            forecast=cls._decode(row["forecast_json"]) or None,
            error=row["error"],
            pid=row["pid"],
            cancel_requested=bool(row["cancel_requested"]),
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    def _select(self, condition: str = "", values: tuple[Any, ...] = ()) -> List[TrainingJob]:
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM jobs {condition} ORDER BY created_at DESC", values).fetchall()
        return [self._close_if_abandoned(self._to_job(row)) for row in rows]

    def _close_if_abandoned(self, job: TrainingJob) -> TrainingJob:
        if job.status in FINAL_STATUSES or _program_runs(job):
            return job
        outcome = {"status": "failed", "error": ABANDONED, "completed_at": time.time()}
        if not self.change(job.task_id, only_if=job.status, **outcome):
            return self.get(job.task_id) or job  # it went on after it was read
        logger.warning("Training job %s was abandoned by its program (process %s).", job.task_id, job.owner_pid)
        return replace(job, **outcome)

    def add(self, job: TrainingJob) -> None:
        """Add a job. Raises ``sqlite3.IntegrityError`` if another one trains the same model."""
        columns = self._to_columns(vars(job))
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO jobs ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
                tuple(columns.values()),
            )

    def change(self, task_id: str, *, only_if: Optional[str] = None, **values: Any) -> bool:
        """Change a job, if wanted only in one status. Returns whether it was changed."""
        columns = self._to_columns(values)
        condition, parameters = "task_id = ?", [*columns.values(), task_id]
        if only_if:
            condition, parameters = f"{condition} AND status = ?", [*parameters, only_if]
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE jobs SET {', '.join(f'{name} = ?' for name in columns)} WHERE {condition}", parameters,
            )
        return cursor.rowcount > 0

    def get(self, task_id: str) -> Optional[TrainingJob]:
        return next(iter(self._select("WHERE task_id = ?", (task_id,))), None)

    def list_jobs(self, *, status: Optional[str] = None) -> List[TrainingJob]:
        """All jobs, newest first."""
        jobs = self._select()
        return [job for job in jobs if job.status == status] if status else jobs

    def find_active(self, method: str, data_scope: str, params_hash: str) -> Optional[TrainingJob]:
        """The job that is waiting or running for this model."""
        jobs = self._select("WHERE method = ? AND data_scope = ? AND params_hash = ?", (method, data_scope, params_hash))
        return next((job for job in jobs if job.status not in FINAL_STATUSES), None)

    def cleanup_completed(self, max_age_seconds: float) -> int:
        """Forget jobs that ended longer ago. Returns how many."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM jobs WHERE status IN ('completed', 'failed', 'cancelled') AND completed_at < ?",
                (time.time() - max_age_seconds,),
            )
        return cursor.rowcount
