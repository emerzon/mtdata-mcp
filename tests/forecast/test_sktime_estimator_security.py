"""From sktime, a request can only choose forecasters that calculate from the history alone."""

import builtins
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sktime")

from mtdata.forecast.forecast_registry import ForecastRegistry  # noqa: E402
from mtdata.forecast.methods import sktime as sktime_methods  # noqa: E402
from mtdata.forecast.methods.sktime import (  # noqa: E402
    FORECASTERS,
    _validated_estimator_path,
)
from tests.core._terminal import Terminal, connect, json_answer  # noqa: E402

_mt5_stub = Terminal()

# This class of the library runs the text in fh_params as Python.
RUNS_TEXT = "sktime.forecasting.compose.FhPlexForecaster"
SETTINGS = {"estimator_params": {"forecaster": "x", "fh_params": "RAN.append(1) or {}"}}
CHOICE = {"estimator": RUNS_TEXT, **SETTINGS}


@pytest.mark.parametrize(("tool", "arguments"), [
    ("forecast_generate", {"method": "sktime", "params": CHOICE}),
    ("forecast_generate", {"library": "sktime", "method": RUNS_TEXT, "params": SETTINGS}),
    ("forecast_generate", {"library": "sktime", "method": "FhPlexForecaster", "params": SETTINGS}),
    ("forecast_generate", {"method": "skt_theta", "params": CHOICE}),
    ("forecast_generate", {"method": "ensemble", "params": {"methods": ["naive", "sktime"], "method_params": {"sktime": CHOICE}}}),
    ("forecast_generate", {"method": "sktime", "params": CHOICE, "model_cache": "reuse"}),
    ("forecast_backtest_run", {"methods": ["sktime"], "params_per_method": {"sktime": CHOICE}, "steps": 2}),
    ("forecast_conformal_intervals", {"method": "sktime", "params": CHOICE, "steps": 5}),
    ("forecast_tune_optuna", {"methods": ["sktime"], "n_trials": 1, "search_space": {
        "sktime": {"estimator": {"type": "categorical", "choices": [RUNS_TEXT]}},
    }}),
    ("forecast_train", {"method": "sktime", "params": CHOICE}),
])
def test_a_text_in_the_settings_never_runs(monkeypatch, tool, arguments):
    connect(monkeypatch, _mt5_stub)
    monkeypatch.setattr(builtins, "RAN", [], raising=False)
    answer = json_answer(tool, symbol="BTCUSD", timeframe="H1", horizon=2, **arguments)
    assert "is not among the sktime forecasters that mtdata runs" in answer["error"]
    assert not builtins.RAN


@pytest.mark.parametrize("path", [
    "subprocess.Popen", "os.system", "sktime.registry.all_estimators", RUNS_TEXT,
    "sktime.forecasting.compose._fhplex.FhPlexForecaster",
    "sktime.forecasting.chronos.ChronosForecaster",  # runs a text from the files of the model
    "sktime.forecasting.lagllama.LagLlamaForecaster",  # unpickles a file
    "sktime.forecasting.timer_s1.TimerS1Forecaster",  # runs the code of a model from Hugging Face
    "sktime.forecasting.time_llm.TimeLLMForecaster",  # loads a model
    "sktime.forecasting.falcon_x.FalconXForecaster",  # sends the prices to an address from its settings
    "theta.ThetaForecaster", "os.theta", "TimeLLMForecaster",
])
def test_other_classes_are_refused_before_anything_is_imported(monkeypatch, path):
    monkeypatch.setattr(sktime_methods, "importlib", SimpleNamespace(
        import_module=lambda name: pytest.fail(f"imported {name}"),
    ))
    with pytest.raises(ValueError, match="is not among the sktime forecasters"):
        ForecastRegistry.get("sktime").settings_for({"estimator": path})


@pytest.mark.parametrize(("given", "name"), [
    (None, "ThetaForecaster"), ("theta", "ThetaForecaster"), ("THETAFORECASTER", "ThetaForecaster"),
    ("naive_fore", "NaiveForecaster"), ("autoets", "AutoETS"), ("poly", "PolynomialTrendForecaster"),
    ("sktime.forecasting.naive.NaiveForecaster", "NaiveForecaster"),
    ("sktime.forecasting.naive._naive.NaiveForecaster", "NaiveForecaster"),
])
def test_a_forecaster_is_found_by_its_name_or_its_path(given, name):
    assert _validated_estimator_path(given) == FORECASTERS[name]


@pytest.mark.parametrize(("name", "advice"), [
    ("ETSForecaster", "Did you mean AutoETS or StatsForecastAutoETS? "),
    ("ThetaForcaster", "Did you mean ThetaForecaster? "),
    ("Auto", "Did you mean AutoARIMA or AutoREG or AutoETS? "),
    ("BestForecaster", "mtdata runs. forecast_list_library_models lists them all."),
    ("LSTM", "mtdata runs. forecast_list_library_models lists them all."),
])
def test_an_unknown_name_never_runs_another_model(monkeypatch, name, advice):
    connect(monkeypatch, _mt5_stub)
    answer = json_answer("forecast_generate", symbol="BTCUSD", library="sktime", method=name)
    assert answer["error_code"] == "invalid_forecast_model"
    assert advice in answer["error"]


@pytest.mark.parametrize("name", sorted(FORECASTERS))
def test_every_forecaster_on_the_list_forecasts(name):
    hours = np.arange(120)
    prices = pd.Series(100 + np.cumsum(np.random.default_rng(1).normal(0, 0.1, 120)) + np.sin(hours * np.pi / 12))
    season = {"season_length": 24} if name == "StatsForecastMSTL" else {}
    try:
        answer = ForecastRegistry.get("sktime").forecast(prices, 3, 24, {
            "estimator": name, "estimator_params": season, "seasonality": 24,
        })
    except ModuleNotFoundError as missing:
        pytest.skip(str(missing))
    assert np.isfinite(answer.forecast).all()
    assert answer.params_used["estimator"] == FORECASTERS[name]


def test_the_list_of_models_shows_what_is_allowed():
    shown = json_answer("forecast_list_library_models", library="sktime", limit=100)["models"]
    assert [row["method"] for row in shown] == sorted(FORECASTERS)
