"""Background training of forecast models.

Each job trains in a process of its own, because nothing else can stop a fit that takes too long. A thread
of the submitting program waits for a free slot, starts the worker, and writes down how the job ended.
"""

from __future__ import annotations

import atexit
import faulthandler
import logging
import multiprocessing as mp
import os
import re
import signal
import sqlite3
import threading
import time
import traceback
import uuid
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, TextIO

import psutil

from ..bootstrap.env import get_float_env, get_int_env
from .forecast_registry import ForecastRegistry
from .interface import TrainedModelHandle, TrainingProgress
from .job_store import FINAL_STATUSES, JobStore, TrainingJob
from .model_store import ModelStore
from .training import TrainingSpec, store_model

logger = logging.getLogger(__name__)

_MAX_WORKERS_DEFAULT = 4
_HEAVY_WORKERS_DEFAULT = 1
_TASK_TTL_DEFAULT = 86400.0
_TRAINING_DIAGNOSTIC_LIMIT = 16_000
_PUBLIC_TRAINING_ERROR_LIMIT = 1_000
_TIMEOUT_DEFAULTS = {"fast": 120.0, "moderate": 600.0, "heavy": 1800.0}
# How often a running job is checked for its end and for a request to stop it.
_CHECK_SECONDS = 0.25
_CANCELLED = "The training was cancelled."
_PROGRAM_CLOSED = "The program that ran this training was closed."
_WINDOWS_EXIT_CODES = {
    0xC0000005: "access violation",
    0xC0000017: "insufficient memory",
    0xC0000135: "missing dependency",
    0xC0000409: "stack buffer overrun or fast-fail termination",
}
_POSIX_SIGNAL_NAMES = {
    6: "SIGABRT",
    7: "SIGBUS",
    8: "SIGFPE",
    9: "SIGKILL",
    11: "SIGSEGV",
    15: "SIGTERM",
}


def _bounded_training_diagnostic(value: Any) -> str:
    text = str(value or "").strip()
    if len(text) <= _TRAINING_DIAGNOSTIC_LIMIT:
        return text
    marker = "\n... training diagnostic truncated ...\n"
    keep = _TRAINING_DIAGNOSTIC_LIMIT - len(marker)
    return marker + text[-keep:]


def scrub_local_paths(text: str) -> str:
    """Replace local filesystem paths in public error text."""
    text = re.sub(r"(?i)\b[A-Z]:[\\/][^\s'\"]+", "<local-path>", text)
    return re.sub(r"(?<!\w)/(?:[^\s/'\"]+/)+[^\s'\"]+", "<local-path>", text)


def _public_training_error(message: Any, *, exception_type: Any = None) -> str:
    """Return a bounded one-line worker error without local filesystem paths."""
    text = " ".join(str(message or "Training failed").split())
    text = scrub_local_paths(text)
    error_type = str(exception_type or "").strip()
    if error_type and not text.startswith(f"{error_type}:"):
        text = f"{error_type}: {text}"
    if len(text) > _PUBLIC_TRAINING_ERROR_LIMIT:
        text = text[: _PUBLIC_TRAINING_ERROR_LIMIT - 3].rstrip() + "..."
    return text


def _format_worker_exit(exitcode: Optional[int], *, platform_name: Optional[str] = None) -> str:
    if exitcode in (None, 0):
        return "Training worker exited without reporting a terminal status."
    platform = platform_name or os.name
    if platform != "nt" and exitcode < 0:
        signal_number = -exitcode
        signal_name = _POSIX_SIGNAL_NAMES.get(signal_number)
        if signal_name is None:
            try:
                signal_name = signal.Signals(signal_number).name
            except ValueError:
                signal_name = f"signal {signal_number}"
        guidance = " Check OS/container logs for the termination cause."
        if signal_name == "SIGKILL":
            guidance = (
                " This may indicate an OS/container out-of-memory kill or forced "
                "termination; check system and container logs."
            )
        elif signal_name == "SIGSEGV":
            guidance = " This indicates a native-code crash; inspect the captured fault output."
        return (
            f"Training worker terminated by {signal_name} "
            f"(signal {signal_number}, exit code {exitcode}).{guidance}"
        )
    if platform == "nt":
        if 0 < exitcode <= 255:
            return f"Training worker exited with code {exitcode}."
        unsigned_code = exitcode & 0xFFFFFFFF
        description = _WINDOWS_EXIT_CODES.get(unsigned_code)
        suffix = f" ({description})" if description else ""
        return (
            f"Training worker exited with Windows status 0x{unsigned_code:08X}{suffix} "
            f"(exit code {exitcode})."
        )
    return f"Training worker exited with code {exitcode}."


def _read_training_diagnostic_tail(path: str | Path) -> str:
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - (_TRAINING_DIAGNOSTIC_LIMIT * 2)))
            return _bounded_training_diagnostic(
                stream.read().decode("utf-8", errors="replace")
            )
    except OSError:
        return ""


def _remove_training_diagnostic(path: str | Path) -> None:
    target = Path(path)
    try:
        target.unlink(missing_ok=True)
        target.parent.rmdir()
    except OSError:
        if target.exists():
            logger.debug("Failed to remove training diagnostic file %s", path, exc_info=True)


@contextmanager
def _capture_training_diagnostics(path: str | Path, spec: TrainingSpec, task_id: str) -> Iterator[TextIO]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", buffering=1) as stream:
        stream.write(
            f"task_id={task_id} method={spec.method} "
            f"data_scope={spec.data_scope} params_hash={spec.params_hash}\n"
        )
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.WARNING)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        was_fault_handler_enabled = faulthandler.is_enabled()
        try:
            try:
                faulthandler.enable(file=stream, all_threads=True)
            except (OSError, RuntimeError):
                pass
            with redirect_stderr(stream):
                yield stream
        finally:
            root_logger.removeHandler(handler)
            try:
                if was_fault_handler_enabled:
                    faulthandler.enable(all_threads=True)
                else:
                    faulthandler.disable()
            except (OSError, RuntimeError):
                pass


def _train_and_store(
    spec: TrainingSpec, store_root: str, task_id: str, report: Callable[[TrainingProgress], None]
) -> TrainedModelHandle:
    # The spec carries only the name, because the classes behind names such as sf_theta cannot be pickled.
    trained = ForecastRegistry.get(spec.method).train(
        spec.series,
        spec.horizon,
        spec.seasonality,
        dict(spec.params),
        progress_callback=report,
        exog=spec.exog,
        timeframe=spec.timeframe,
    )
    return store_model(ModelStore(root=store_root), spec, trained, source_task_id=task_id)


def _end_with_program() -> None:
    """Let a worker end as soon as its program does. Nobody would watch it any more."""
    program = mp.parent_process()

    def wait() -> None:
        program.join()
        os._exit(1)

    if program is not None:
        threading.Thread(target=wait, daemon=True).start()


def _run_worker(spec: TrainingSpec, task_id: str, store_root: str, outbox: Any, log_path: str) -> None:
    """What the process of a worker does. Every message changes the job; one with a status ends it."""
    _end_with_program()
    with _capture_training_diagnostics(log_path, spec, task_id) as log:
        try:
            model = _train_and_store(spec, store_root, task_id, lambda progress: outbox.send({"stage": progress.message}))
            outbox.send({"status": "completed", "result": model})
        except BaseException as exc:
            log.write(traceback.format_exc())
            outbox.send({"status": "failed", "error": _public_training_error(exc, exception_type=type(exc).__name__)})


class TaskManager:
    """Submits, watches and stops the trainings of this program."""

    def __init__(
        self,
        *,
        max_workers: int | None = None,
        heavy_limit: int | None = None,
        store: ModelStore | None = None,
        job_store: JobStore | None = None,
    ) -> None:
        self._limits = {
            "light": max(1, max_workers or get_int_env("MTDATA_TRAIN_WORKERS", _MAX_WORKERS_DEFAULT)),
            "heavy": max(1, heavy_limit or get_int_env("MTDATA_HEAVY_LIMIT", _HEAVY_WORKERS_DEFAULT)),
        }
        self._slots = {name: threading.Semaphore(limit) for name, limit in self._limits.items()}
        self._mp_context = mp.get_context("spawn")
        # Daemon threads, because Python waits for all others before it closes.
        self._watchers: Dict[str, threading.Thread] = {}
        self._closing = False
        self._store = store
        self._jobs = job_store if job_store is not None else JobStore()

    @property
    def store(self) -> ModelStore:
        if self._store is None:
            from .model_store import model_store as _default

            self._store = _default
        return self._store

    # ------------------------------------------------------------------
    # The trainings of this program
    # ------------------------------------------------------------------

    def submit(self, spec: TrainingSpec) -> tuple[str, bool]:
        """Start a training, or return the job that already trains the same model."""
        if self._closing:
            raise RuntimeError("This program is closing and starts no more trainings.")
        job = TrainingJob(
            task_id=uuid.uuid4().hex[:12],
            method=spec.method,
            data_scope=spec.data_scope,
            params_hash=spec.params_hash,
            status="pending",
            created_at=time.time(),
            owner_pid=os.getpid(),
            owner_started=psutil.Process().create_time(),
        )
        same_model = (spec.method, spec.data_scope, spec.params_hash)
        running = self._jobs.find_active(*same_model)
        if running is None:
            try:
                self._jobs.add(job)
            except sqlite3.IntegrityError:
                running = self._jobs.find_active(*same_model)  # another program was faster
                if running is None:
                    raise
        if running is not None:
            return running.task_id, False
        watcher = threading.Thread(target=self._run_job, args=(job.task_id, spec), name=f"training-{job.task_id}", daemon=True)
        self._watchers[job.task_id] = watcher
        watcher.start()
        return job.task_id, True

    def _run_job(self, task_id: str, spec: TrainingSpec) -> None:
        category = str(ForecastRegistry.get(spec.method).training_category)
        with self._slots["heavy" if category == "heavy" else "light"]:
            try:
                # Somebody may have cancelled the job while it was waiting.
                if self._jobs.change(task_id, only_if="pending", status="running", started_at=time.time()):
                    self._jobs.change(task_id, **self._watch_worker(task_id, spec, category), completed_at=time.time())
            except Exception as exc:
                logger.exception("event=forecast_training_failed task_id=%s method=%s", task_id, spec.method)
                error = _public_training_error(exc, exception_type=type(exc).__name__)
                self._jobs.change(task_id, status="failed", error=error, completed_at=time.time())
            finally:
                self._watchers.pop(task_id, None)

    def _watch_worker(self, task_id: str, spec: TrainingSpec, category: str) -> Dict[str, Any]:
        """Train in a new process. Returns how the job ended."""
        setting = f"MTDATA_TRAIN_TIMEOUT_{category.upper()}_SECONDS"
        limit = max(1.0, get_float_env(setting, _TIMEOUT_DEFAULTS.get(category, _TIMEOUT_DEFAULTS["moderate"])))
        log_path = self.store.root / ".task-diagnostics" / f"{task_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        inbox, outbox = self._mp_context.Pipe(duplex=False)
        worker = self._mp_context.Process(
            target=_run_worker, args=(spec, task_id, str(self.store.root), outbox, str(log_path)), daemon=True,
        )
        deadline = time.monotonic() + limit
        try:
            worker.start()
            outbox.close()
            self._jobs.change(task_id, pid=worker.pid)
            while True:
                alive = worker.is_alive()  # asked first, so that the last message of an ended worker still counts
                try:
                    message = inbox.recv() if inbox.poll(_CHECK_SECONDS if alive else 0) else {}
                except (EOFError, OSError):
                    worker.join(_CHECK_SECONDS)
                    message = {}
                if message.get("status") == "failed":
                    self._log_failure(task_id, spec, message["error"], log_path)
                if "status" in message:
                    return message
                if message:
                    self._jobs.change(task_id, **message)
                elif not alive:
                    error = _format_worker_exit(worker.exitcode)
                    self._log_failure(task_id, spec, error, log_path)
                    return {"status": "failed", "error": error}
                elif self._closing:
                    return {"status": "cancelled", "error": _PROGRAM_CLOSED}
                elif self._jobs.get(task_id).cancel_requested:
                    return {"status": "cancelled", "error": _CANCELLED}
                elif time.monotonic() > deadline:
                    return {
                        "status": "failed",
                        "error": f"The training took longer than {limit:g} seconds and was stopped. {setting} sets the limit.",
                    }
        finally:
            for stop in (worker.terminate, worker.kill):
                if worker.is_alive():
                    stop()
                    worker.join(2.0)
            inbox.close()
            _remove_training_diagnostic(log_path)

    def _log_failure(self, task_id: str, spec: TrainingSpec, error: str, log_path: Path) -> None:
        logger.error(
            "event=forecast_training_failed task_id=%s method=%s data_scope=%s error=%s diagnostic=\n%s",
            task_id, spec.method, spec.data_scope, error, _read_training_diagnostic_tail(log_path),
        )

    def shutdown(self) -> None:
        """Stop the trainings of this program. Those of other programs go on."""
        self._closing = True
        watchers = dict(self._watchers)
        for task_id in watchers:
            self._jobs.change(task_id, only_if="pending", status="cancelled", error=_PROGRAM_CLOSED, completed_at=time.time())
        for watcher in watchers.values():
            watcher.join(timeout=5.0)

    # ------------------------------------------------------------------
    # The jobs of all programs
    # ------------------------------------------------------------------

    def get_status(self, task_id: str) -> Optional[TrainingJob]:
        return self._jobs.get(task_id)

    def list_tasks(self, *, status: Optional[str] = None) -> List[TrainingJob]:
        """All jobs that have not ended too long ago, newest first."""
        self._jobs.cleanup_completed(max(60.0, get_float_env("MTDATA_FORECAST_TASK_TTL_SECONDS", _TASK_TTL_DEFAULT)))
        return self._jobs.list_jobs(status=status)

    def runtime_snapshot(self) -> Dict[str, Any]:
        """The queues of all programs, and the limits of this one."""
        jobs = self.list_tasks()
        counts: Dict[str, int] = {}
        for job in jobs:
            counts[job.status] = counts.get(job.status, 0) + 1
        waiting = sorted((job for job in jobs if job.status == "pending"), key=lambda job: job.created_at)
        queues: Dict[Any, List[str]] = {}
        for job in waiting:
            queues.setdefault(job.owner_pid, []).append(job.task_id)
        return {
            "workers": {f"{name}_limit": limit for name, limit in self._limits.items()},
            "queue": {"pending": len(waiting), "running": counts.get("running", 0), "status_counts": counts},
            "queue_positions": {
                task_id: position for queue in queues.values() for position, task_id in enumerate(queue, start=1)
            },
        }

    def wait_for_status(self, task_id: str, timeout_seconds: float = 30.0, poll_interval: float = 0.25) -> Optional[TrainingJob]:
        """Wait until a job of any program has ended, or until the time is up."""
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        while True:
            job = self.get_status(task_id)
            if job is None:
                return None
            remaining = deadline - time.monotonic()
            if job.status in FINAL_STATUSES or remaining <= 0:
                return job
            time.sleep(min(remaining, max(0.05, float(poll_interval))))

    def cancel(self, task_id: str) -> Optional[TrainingJob]:
        """Stop a job of any program: at once while it waits, else as soon as its program has noticed."""
        request = {"cancel_requested": True}
        ended = {"status": "cancelled", "error": _CANCELLED, "completed_at": time.time()}
        if not self._jobs.change(task_id, only_if="pending", **request, **ended):
            self._jobs.change(task_id, only_if="running", **request)
        return self.get_status(task_id)


_global_manager: Optional[TaskManager] = None
_global_lock = threading.Lock()


def get_task_manager() -> TaskManager:
    global _global_manager
    with _global_lock:
        if _global_manager is None:
            _global_manager = TaskManager()
            # Python runs these handlers in reverse order. The one of multiprocessing kills the workers, so
            # it has to be registered first for ours to say why the jobs ended.
            import multiprocessing.util  # noqa: F401

            atexit.register(_global_manager.shutdown)
    return _global_manager
