"""Which stored model belongs to which request."""

import numpy as np
import pytest

from mtdata.forecast.training import training_spec, training_window
from tests.analytics.strategies._broker import bars_from, random_walk
from tests.forecast.training._made_up import MadeUp

pytestmark = pytest.mark.usefixtures("quick_training")

BARS = bars_from(random_walk(200))


def _identity(bars=BARS, *, series=None, **changes):
    request = {
        "method": "made_up", "symbol": "TEST", "timeframe": "H1", "horizon": 5, "seasonality": 24, "params": {},
        "quantity": "price", "series_quantity": "price", "exog": None, "window": training_window(), "lookback_bars": 200, "base_col": "close",
    }
    series = bars["close"] if series is None else series
    return training_spec(MadeUp(), series=series, df=bars, **{**request, **changes}).params_hash


@pytest.mark.parametrize("change", [
    {"horizon": 6},
    {"seasonality": 0},
    {"timeframe": "H4"},
    {"params": {"seconds": 1}},
    {"quantity": "return"},
    {"base_col": "close_dn", "denoise": {"method": "ema"}},
    {"features": {"include": ["open"]}},
    {"target_spec": {"base": "volume"}},
    {"exog": np.ones((200, 2))},
    {"dimred_method": "pca", "dimred_params": {"n_components": 1}},
    {"lookback_bars": 100},
])
def test_whatever_changes_the_model_changes_its_identity(change):
    assert _identity(**change) != _identity()


def test_new_bars_leave_the_identity_of_a_live_model_alone():
    assert _identity(BARS.iloc[1:]) == _identity(BARS.iloc[:-1]) == _identity()


def test_model_of_the_past_belongs_to_its_bars():
    window = training_window(as_of="2024-01-08T00:00Z")
    assert _identity(BARS.iloc[:-1], window=window) != _identity(window=window)
    assert _identity(window=window) == _identity(window=window, lookback_bars=300)
    assert _identity(window=window) != _identity()


def test_empty_features_are_no_features():
    assert _identity(features={}) == _identity(features=None)


def test_forecast_uses_the_model_that_was_trained_under_the_same_name(tools, store):
    methods = ("sf_theta", "skt_theta", "mlf_rf")
    jobs = {method: tools.train(method=method)["task_id"] for method in methods}
    for method, job in jobs.items():
        trained = tools.wait(task_id=job)
        answer = tools.generate(method=method, model_cache="require_existing")
        assert answer["model_info"]["model_id"] == trained["model_id"]
        assert answer["method"] == method
    assert len(store.list_models()) == len(methods)


@pytest.mark.parametrize("request_", [
    {"method": "sf_theta"},
    {"method": "skt_theta"},
    {"library": "statsforecast", "method": "Theta"},
    {"library": "sktime"},
    {"library": "sktime", "method": "sktime.forecasting.naive.NaiveForecaster"},
    {"method": "statsforecast:naive"},
])
def test_model_id_of_an_answer_fits_the_same_request(tools, request_):
    first = tools.generate(**request_, model_cache="reuse")
    again = tools.generate(**request_, model_id=first["model_info"]["model_id"])
    assert again["model_info"]["source"] == "model_store"
    assert again["forecast"] == first["forecast"]


@pytest.mark.parametrize("library, names, setting, name", [
    ("statsforecast", ["Theta", "theta", "THETA"], "model_name", "Theta"),
    ("mlforecast", ["Ridge", "ridge", "sklearn.linear_model.Ridge"], "model", "sklearn.linear_model.Ridge"),
    ("sktime", ["ThetaForecaster", "theta", "sktime.forecasting.theta.ThetaForecaster"], "estimator",
     "sktime.forecasting.theta.ThetaForecaster"),
])
def test_the_spelling_of_a_model_makes_no_other_model(tools, store, library, names, setting, name):
    for spelling in names:
        tools.generate(library=library, method=spelling, model_cache="reuse")
        tools.generate(library=library, method=library, params={setting: spelling}, model_cache="reuse")
    (model,) = store.list_models()
    assert model.metadata["reuse_request"]["params"] == {setting: name}


@pytest.mark.parametrize("request_", [
    {"method": "sf_theta", "params": {"model_name": "Naive"}},
    {"method": "skt_theta", "params": {"estimator": "sktime.forecasting.naive.NaiveForecaster"}},
])
def test_name_of_one_model_cannot_run_another(tools, request_):
    answer = tools.generate(**request_)
    assert answer["error_code"] == "unknown_parameter"
