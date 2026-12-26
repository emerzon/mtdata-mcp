"""Trained models on disk.

One folder per model: ``{root}/{method}/{symbol_timeframe}/{hash of the settings}/`` with ``model.bin``, the
bytes that the method made of the model, and ``metadata.json``. The change time of ``metadata.json`` is the
time of the last use. A model that nobody has used for ``MTDATA_MODEL_TTL_DAYS`` expires.

All programs share the folder ``MTDATA_MODEL_STORE``. One lock for all of it keeps the two files of a model
together; everything done under it takes milliseconds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from filelock import FileLock, Timeout

from ..bootstrap.env import get_float_env
from ..utils.atomic_io import atomic_write_bytes, atomic_write_text
from .interface import TrainedModelHandle

logger = logging.getLogger(__name__)

_DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), ".mtdata", "models")
_DEFAULT_TTL_DAYS = 7.0
_DAY = 86400.0


def _env_root() -> str:
    return os.path.expanduser(os.environ.get("MTDATA_MODEL_STORE") or _DEFAULT_ROOT)


def _env_ttl_seconds() -> float:
    days = get_float_env("MTDATA_MODEL_TTL_DAYS", _DEFAULT_TTL_DAYS)
    return max(0.0, days * _DAY)


def store_problem(exc: OSError) -> str:
    """Why the store did not work, in words for the user and without local paths."""
    if isinstance(exc, Timeout):
        return "another program keeps the store locked, or its folder cannot be written"
    return exc.strerror or type(exc).__name__


class ModelStore:
    """Keeps trained models for all programs of this user."""

    def __init__(
        self,
        root: Optional[str] = None,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        self._root = Path(root) if root else Path(_env_root())
        self._ttl = ttl_seconds if ttl_seconds is not None else _env_ttl_seconds()
        # Works between threads as well, and a program that ends releases it. On Windows, the whole time
        # passes if this program may not write to the folder, so it is not long.
        self._lock = FileLock(self._root / ".lock", timeout=10, poll_interval=0.01)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def ttl_seconds(self) -> float:
        return float(self._ttl)

    @staticmethod
    def _validate_path_component(value: str, *, name: str) -> str:
        component = str(value)
        if (
            not component
            or component in {".", ".."}
            or "\x00" in component
            or "/" in component
            or "\\" in component
        ):
            raise ValueError(f"Invalid model {name}: {value!r}")
        return component

    def _resolve_within_root(self, path: Path) -> Path:
        root = self._root.resolve()
        candidate = path.resolve()

        def _normalized_path_text(value: Path) -> str:
            text = os.path.normcase(str(value))
            if text.startswith("\\\\?\\"):
                text = text[4:]
            return text

        root_text = _normalized_path_text(root)
        candidate_text = _normalized_path_text(candidate)
        try:
            common = os.path.commonpath((root_text, candidate_text))
        except ValueError as exc:
            raise ValueError(f"Model path escapes store root: {candidate}") from exc
        if common != root_text:
            raise ValueError(f"Model path escapes store root: {candidate}")
        if candidate_text == root_text:
            raise ValueError("Model path must be below the store root")
        return candidate

    def _model_dir(self, method: str, data_scope: str, params_hash: str) -> Path:
        safe_method = self._validate_path_component(method, name="method")
        safe_scope = self._validate_path_component(
            quote(str(data_scope), safe=""),
            name="data_scope",
        )
        safe_hash = self._validate_path_component(params_hash, name="params_hash")
        return self._resolve_within_root(
            self._root / safe_method / safe_scope / safe_hash
        )

    @classmethod
    def model_id(cls, method: str, data_scope: str, params_hash: str) -> str:
        safe_method = cls._validate_path_component(method, name="method")
        safe_scope = cls._validate_path_component(
            quote(str(data_scope), safe=""),
            name="data_scope",
        )
        safe_hash = cls._validate_path_component(params_hash, name="params_hash")
        return f"{safe_method}/{safe_scope}/{safe_hash}"

    def _model_dir_from_id(self, model_id: str) -> Path:
        parts = str(model_id).split("/")
        if len(parts) != 3:
            raise ValueError(f"Invalid model_id format: {model_id}")
        method, encoded_scope, params_hash = parts
        safe_method = self._validate_path_component(method, name="method")
        safe_scope = self._validate_path_component(encoded_scope, name="data_scope")
        safe_hash = self._validate_path_component(params_hash, name="params_hash")
        return self._resolve_within_root(
            self._root / safe_method / safe_scope / safe_hash
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(
        self,
        method: str,
        data_scope: str,
        params_hash: str,
        artifact_bytes: bytes,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TrainedModelHandle:
        """Store a model, in place of an older one with the same identity."""
        model_dir = self._model_dir(method, data_scope, params_hash)
        now = time.time()
        handle = TrainedModelHandle(
            model_id=self.model_id(method, data_scope, params_hash),
            method=method,
            data_scope=data_scope,
            params_hash=params_hash,
            created_at=now,
            metadata=dict(metadata or {}),
            last_used=now,
        )
        record = {
            "model_id": handle.model_id,
            "method": method,
            "data_scope": data_scope,
            "params_hash": params_hash,
            "created_at": now,
            "metadata": handle.metadata,
            "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        }
        with self._lock:
            model_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(model_dir / "model.bin", artifact_bytes)
            atomic_write_text(model_dir / "metadata.json", json.dumps(record, indent=2, default=str))
        logger.debug("Saved model %s to %s", handle.model_id, model_dir)
        self.cleanup_daily()
        return handle

    def get(self, model_id: str, *, include_expired: bool = False) -> Optional[TrainedModelHandle]:
        """Look up a stored model by its ID. An expired one counts as missing unless asked for."""
        try:
            model_dir = self._model_dir_from_id(model_id)
        except ValueError:
            return None
        if not model_dir.is_dir():
            return None
        with self._lock:
            handle = self._read_handle(model_dir)
        return None if handle is None or (self.has_expired(handle) and not include_expired) else handle

    def load_bytes(self, model_id: str) -> bytes:
        """The bytes of a model. Raises ``FileNotFoundError`` if it is missing or incomplete.

        Loading is not using: call ``mark_used`` after a forecast with the model has succeeded.
        """
        try:
            model_dir = self._model_dir_from_id(model_id)
        except ValueError as exc:
            raise FileNotFoundError(f"Invalid model_id format: {model_id}") from exc
        if not model_dir.is_dir():
            raise FileNotFoundError(f"There is no stored model '{model_id}'.")
        with self._lock:
            data = (model_dir / "model.bin").read_bytes()
            record = self._read_record(model_dir) or {}
        # A program may have ended between writing the one file and the other.
        if record.get("artifact_sha256") != hashlib.sha256(data).hexdigest():
            raise FileNotFoundError(f"The stored model '{model_id}' is incomplete.")
        return data

    def mark_used(self, model_id: str) -> None:
        """Let the time until a model expires start again."""
        with suppress(OSError, ValueError):
            os.utime(self._model_dir_from_id(model_id) / "metadata.json")

    def has_expired(self, handle: TrainedModelHandle) -> bool:
        return self._ttl > 0 and time.time() - handle.last_used > self._ttl

    def list_models(
        self,
        method: Optional[str] = None,
        *,
        include_expired: bool = False,
    ) -> List[TrainedModelHandle]:
        """Stored models by their ID, without the expired ones unless asked for."""
        if not self._root.is_dir():
            return []
        with self._lock:
            handles = [self._read_handle(path) for path in self._model_dirs() if method in (None, path.parts[-3])]
        return [handle for handle in handles if handle and (include_expired or not self.has_expired(handle))]

    def delete(
        self, model_id: str, *, expected_usage: Optional[tuple[float, float]] = None,
    ) -> bool:
        """Delete a model, optionally only if its times of creation and last use are still the same."""
        try:
            model_dir = self._model_dir_from_id(model_id)
        except ValueError:
            return False
        if not model_dir.is_dir():
            return False
        with self._lock:
            if expected_usage is not None:
                handle = self._read_handle(model_dir)
                if handle is None or (handle.created_at, handle.last_used) != expected_usage:
                    return False
            return self._remove(model_dir)

    def model_path(self, handle: TrainedModelHandle) -> Path:
        """The file with the bytes of a model."""
        return self._model_dir_from_id(handle.model_id) / "model.bin"

    def describe_model(self, handle: TrainedModelHandle, *, include_size: bool = True) -> Dict[str, Any]:
        """Ages and size of a stored model. Raises ``FileNotFoundError`` if it is gone."""
        model_dir = self._model_dir_from_id(handle.model_id)
        if not (model_dir / "model.bin").is_file() or not (model_dir / "metadata.json").is_file():
            raise FileNotFoundError(f"There is no stored model '{handle.model_id}'.")
        with self._lock:
            handle = self._read_handle(model_dir)
            sizes = [path.stat().st_size for path in model_dir.iterdir()] if include_size else []
        if handle is None:
            raise ValueError("The metadata of the model cannot be read.")
        now = time.time()
        idle = max(0.0, now - handle.last_used)
        return {
            "model_dir": str(model_dir),
            "created_at": handle.created_at,
            "last_used": handle.last_used,
            "age_seconds": max(0.0, now - handle.created_at),
            "idle_seconds": idle,
            "ttl_seconds": self._ttl,
            "expires_in_seconds": self._ttl - idle if self._ttl > 0 else None,
            "expired": self.has_expired(handle),
            **({"size_bytes": sum(sizes), "file_count": len(sizes)} if include_size else {}),
        }

    def cleanup_expired(self) -> int:
        """Remove expired models, and what ended programs have left behind. Returns the number of models."""
        if not self._root.is_dir():
            return 0
        removed = 0
        with self._lock:
            (self._root / ".cleaned").touch()
            for model_dir in self._model_dirs():
                handle = self._read_handle(model_dir)
                # What a program left that ended while it was saving. Everything else may belong to somebody.
                half_saved = all(file.name == "model.bin" or file.suffix == ".tmp" for file in model_dir.iterdir())
                if half_saved or (handle and self.has_expired(handle)):
                    removed += self._remove(model_dir)
            for log in self._root.glob(".task-diagnostics/*.log"):
                with suppress(OSError):
                    if time.time() - log.stat().st_mtime > _DAY:
                        log.unlink()
            for of_older_versions in (".locks", ".deleted"):
                shutil.rmtree(self._root / of_older_versions, ignore_errors=True)
            for folder in (*self._root.glob("[!.]*/*"), *self._root.glob("[!.]*")):
                with suppress(OSError):
                    folder.rmdir()  # only if it is empty
        return removed

    def cleanup_daily(self) -> None:
        """Clean up unless a program has done so in the last 24 hours."""
        try:
            with suppress(FileNotFoundError):
                if time.time() - (self._root / ".cleaned").stat().st_mtime < _DAY:
                    return
            self.cleanup_expired()
        except OSError:
            logger.warning("The model store could not be cleaned up.", exc_info=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _model_dirs(self) -> List[Path]:
        return sorted(path for path in self._root.glob("[!.]*/*/*") if path.is_dir())

    def _read_handle(self, model_dir: Path) -> Optional[TrainedModelHandle]:
        record = self._read_record(model_dir)
        if record is None or not (model_dir / "model.bin").is_file():
            return None
        created_at, metadata = record.get("created_at"), record.get("metadata") or {}
        if isinstance(created_at, bool) or not isinstance(created_at, (int, float)) or not isinstance(metadata, dict):
            return None
        if not 0 <= created_at < math.inf:
            return None
        return TrainedModelHandle(
            model_id="/".join(model_dir.parts[-3:]),
            method=str(record.get("method") or model_dir.parts[-3]),
            data_scope=str(record.get("data_scope") or ""),
            params_hash=model_dir.name,
            created_at=created_at,
            metadata=metadata,
            last_used=(model_dir / "metadata.json").stat().st_mtime,
        )

    @staticmethod
    def _read_record(model_dir: Path) -> Optional[Dict[str, Any]]:
        path = model_dir / "metadata.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("Expected a model metadata object")
            return record
        except FileNotFoundError:
            return None
        except Exception as exc:
            logger.warning(
                "Corrupt or unreadable model metadata at %s: %s: %s; the model is "
                "not visible to the store until the metadata is repaired.",
                path,
                type(exc).__name__,
                exc,
            )
            return None

    def _remove(self, model_dir: Path) -> bool:
        """Remove a model. If a file of it is in use, the next cleanup removes the rest."""
        try:
            (model_dir / "metadata.json").unlink(missing_ok=True)
            shutil.rmtree(model_dir)
        except OSError as exc:
            logger.warning("Model %s could not be removed completely: %s", model_dir, exc)
        return not (model_dir / "metadata.json").exists()


# Module-level singleton
model_store = ModelStore()
