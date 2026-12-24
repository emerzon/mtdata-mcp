"""What forecast_train passes on, and what it answers."""

import sys

import pytest

from mtdata.utils import mt5


@pytest.mark.parametrize("window", [
    {"mode": "latest"},
    {"mode": "latest", "lookback": 100},
    {"mode": "as_of", "as_of": "2024-01-10T00:00:00Z", "lookback": 100},
    {"mode": "range", "start": "2024-01-02T00:00:00Z", "end": "2024-01-10T00:00:00Z"},
])
def test_training_uses_the_requested_part_of_the_history(tools, market, monkeypatch, manager, window):
    sent = []
    monkeypatch.setattr(manager, "_run_job", lambda task_id, spec, answer: sent.append(spec))
    asked = {key: value for key, value in window.items() if key != "mode"}
    answer = tools.train(method="made_up", **asked)
    manager.shutdown()
    assert answer["training_window"] == sent[0].window == window
    expected = market("TEST", "H1", asked.pop("lookback", 1000), **asked)
    assert sent[0].series.tolist() == expected["close"].tolist()


@pytest.mark.parametrize("method, params, problem", [
    ("mlf_rf", {"n_estimator": 5}, "n_estimator: n_estimators"),
    ("skt_theta", {"seasonalty": 24}, "seasonalty: seasonality"),
    ("statsforecast", {"model_name": "AutoTheta", "seasonality": 24}, "key(s): seasonality."),
    ("mlforecast", {"model": "sklearn.linear_model.Ridge", "alhpa": 5}, "alhpa: alpha"),
    ("mlforecast", {"model": "sklearn.linear_model.Rigde"}, "Allowed models: catboost.CatBoostRegressor"),
])
def test_settings_that_a_method_does_not_have_are_refused_as_in_a_forecast(tools, monkeypatch, method, params, problem):
    pytest.importorskip(method if method in ("statsforecast", "mlforecast") else "sktime")
    monkeypatch.setattr(mt5, "ensure_mt5_connection_or_raise", lambda *_: pytest.fail("connected before the check"))
    refused = tools.train(method=method, params=params)
    assert problem in refused["error"]
    assert refused["error"] == tools.generate(method=method, params=params)["error"]
    assert tools.tasks() == []


def test_settings_of_a_chosen_model_reach_it_and_belong_to_its_identity(tools, store, quick_training):
    pytest.importorskip("mlforecast")
    settings = {"method": "mlforecast", "params": {"model": "sklearn.ensemble.RandomForestRegressor", "n_estimators": 7}}
    model_id = tools.wait(task_id=tools.train(**settings)["task_id"])["model_id"]
    answer = tools.generate(**settings, model_cache="require_existing")
    assert answer["model_info"]["model_id"] == model_id
    assert answer["params_used"]["n_estimators"] == 7


@pytest.mark.parametrize("method, library", [("sf_theta", "statsforecast"), ("skt_theta", "sktime")])
def test_missing_library_is_named_even_if_the_request_has_settings(tools, monkeypatch, method, library):
    monkeypatch.setitem(sys.modules, library, None)
    monkeypatch.setattr("mtdata.forecast.methods.sktime._HAS_SKTIME", False)
    for tool in (tools.train, tools.generate):
        assert f"Requires: {library}. Install with" in tool(method=method, params={"seasonal": 1})["error"]
