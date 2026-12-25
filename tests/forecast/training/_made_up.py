"""A made-up method that can be trained, known to the tests and to the workers they start."""

from __future__ import annotations

import multiprocessing
import os
import signal
import sys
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
    TrainResult,
)
from mtdata.forecast.training import TrainingSpec, training_spec, training_window
from tests.analytics.strategies._broker import HOUR, bars_from, random_walk

# Longest wait for a worker. On a busy computer, starting Python alone takes seconds.
WORKER_SECONDS = 60.0


class MadeUp(ForecastMethod):
    """Learns the average of the history. Settings make the training slow or let it fail."""

    PARAMS = [
        {"name": "seconds", "type": "float", "description": "How long the training takes."},
        {"name": "error", "type": "str", "description": "What the training fails with."},
        {"name": "exit_code", "type": "int", "description": "Ends the worker without a word."},
        {"name": "interrupted", "type": "bool", "description": "Whether somebody presses Ctrl+C meanwhile."},
        {"name": "seasonality", "type": "int", "description": "Bars after which the pattern repeats."},
    ]
    name = "made_up"
    category = "classical"
    required_packages: list = []
    supports_training = True
    training_category = "fast"

    def train(self, series, horizon, seasonality, params, **kwargs: Any) -> TrainResult:
        os.write(1, b"printed by a C library\n")
        print("\u2713 printed by Python")  # the usual code page of Windows does not have this character
        if params.get("interrupted"):
            signal.raise_signal(signal.SIGINT)
        time.sleep(float(params.get("seconds", 0)))
        if "exit_code" in params:
            print("a last word", file=sys.stderr)
            os._exit(params["exit_code"])
        if params.get("error"):
            raise RuntimeError(params["error"])
        return TrainResult(self.serialize_artifact(float(series.mean())), params_used=dict(params))

    def predict_with_model(self, model, series, horizon, seasonality, params, **kwargs: Any) -> ForecastResult:
        return ForecastResult(np.full(horizon, model), params_used=dict(params))


class MadeUpHeavy(MadeUp):
    """The same, in the queue for heavy methods."""

    name = "made_up_heavy"
    training_category = "heavy"


class MadeUpLive(MadeUp):
    """The same, but a trained model can go on with newer bars."""

    name = "made_up_live"
    supports_live_model_update = True


METHODS = (MadeUp, MadeUpHeavy, MadeUpLive)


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


class Market:
    """Hourly bars, of which the last ``hidden`` ones are still to come. Stands in for the history loader."""

    def __init__(self, count: int = 400, hidden: int = 60) -> None:
        self.bars = bars_from(random_walk(count))
        self.closed = count - hidden

    def next_bar(self, count: int = 1) -> None:
        self.closed += count

    def __call__(
        self, symbol, timeframe, need, as_of=None, *, start=None, end=None, range_selection=None, **_: Any,
    ) -> pd.DataFrame:
        bars = self.bars.iloc[:self.closed]
        if as_of or end:
            bars = bars[bars["time"] + HOUR <= pd.Timestamp(as_of or end).timestamp()]
        if start:
            bars = bars[bars["time"] >= pd.Timestamp(start).timestamp()]
        if not start or range_selection == "last_n":
            bars = bars.iloc[-need:]
        return bars.reset_index(drop=True)


def training(method: str = "made_up", symbol: str = "EURUSD", **params: Any) -> TrainingSpec:
    """A training on 100 hourly bars."""
    bars = bars_from(random_walk(100))
    return training_spec(
        ForecastRegistry.get(method), method=method, symbol=symbol, timeframe="H1", horizon=5, seasonality=1,
        params=params, quantity="price", series=bars["close"], series_quantity="price", exog=None, window=training_window(),
        lookback_bars=100, df=bars, base_col="close",
    )
