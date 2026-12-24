"""A made-up method that can be trained, known to the tests and to the workers they start."""

from __future__ import annotations

import multiprocessing
import time
from typing import Any

import numpy as np
import pandas as pd

from mtdata.forecast.forecast_registry import (
    ForecastRegistry,
    _cached_forecast_methods_snapshot,
)
from mtdata.forecast.interface import (
    ForecastMethod,
    ForecastResult,
    TrainingProgress,
    TrainResult,
)

# Longest wait for a worker. On a busy computer, starting Python alone takes seconds.
WORKER_SECONDS = 60.0


class MadeUp(ForecastMethod):
    """Learns the average of the history. Settings make the training slow or let it fail."""

    PARAMS = [
        {"name": "seconds", "type": "float", "description": "How long the training takes."},
        {"name": "error", "type": "str", "description": "What the training fails with."},
    ]
    name = "made_up"
    category = "classical"
    required_packages: list = []
    supports_training = True
    training_category = "fast"

    def train(self, series, horizon, seasonality, params, *, progress_callback=None, **kwargs: Any) -> TrainResult:
        if progress_callback:
            progress_callback(TrainingProgress(step=0, total_steps=2))
        time.sleep(float(params.get("seconds", 0)))
        if params.get("error"):
            raise RuntimeError(params["error"])
        return TrainResult(self.serialize_artifact(float(series.mean())), params_used=dict(params))

    def predict_with_model(self, model, series, horizon, seasonality, params, **kwargs: Any) -> ForecastResult:
        return ForecastResult(np.full(horizon, model), params_used=dict(params))


class MadeUpHeavy(MadeUp):
    """The same, in the queue for heavy methods."""

    name = "made_up_heavy"
    training_category = "heavy"


METHODS = (MadeUp, MadeUpHeavy)


def registered():
    """Offer the methods as long as the generator lives. For fixtures."""
    for method in METHODS:
        ForecastRegistry.register(method.name)(method)
    yield
    for method in METHODS:
        del ForecastRegistry._methods[method.name]
    _cached_forecast_methods_snapshot.cache_clear()


def _run_with_made_up_methods(target, *args) -> None:
    for method in METHODS:
        ForecastRegistry.register(method.name)(method)
    target(*args)


class Workers:
    """Starts real worker processes that know the made-up methods. Stands in for a multiprocessing context."""

    def __init__(self) -> None:
        self._spawn = multiprocessing.get_context("spawn")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._spawn, name)

    def Process(self, *, target, args, **options: Any):
        return self._spawn.Process(target=_run_with_made_up_methods, args=(target, *args), **options)


def prices(count: int = 100) -> pd.Series:
    """A history that wanders a little around 110."""
    noise = np.random.default_rng(42).normal(0, 0.5, count)
    return pd.Series(np.linspace(100, 120, count) + noise)
