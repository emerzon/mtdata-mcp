"""Keeps large models in memory between forecasts, because loading one takes seconds."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict


class _Entry:
    def __init__(self) -> None:
        self.loading = threading.Lock()
        self.model: Any = None


class ModelCache:
    """The models that were used last. Each one needs 1 GB or more, so there are few."""

    def __init__(self, max_entries: int = 2) -> None:
        self._max = max_entries
        self._entries: Dict[str, _Entry] = {}  # the one used last is at the end
        self._lock = threading.Lock()

    def get_or_load(self, key: str, loader: Callable[[], Any]) -> Any:
        """Return a model, and load it first if necessary. Callers with other keys need not wait for that."""
        with self._lock:
            entry = self._entries.pop(key, None) or _Entry()
            self._entries[key] = entry
            while len(self._entries) > self._max:
                del self._entries[next(iter(self._entries))]
        with entry.loading:
            if entry.model is None:
                entry.model = loader()
            return entry.model

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


model_cache = ModelCache()
