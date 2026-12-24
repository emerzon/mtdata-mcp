"""Which stored model belongs to which request."""

import pytest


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
    {"library": "sktime", "method": "sktime.forecasting.naive.NaiveForecaster"},
    {"method": "statsforecast:naive"},
])
def test_model_id_of_an_answer_fits_the_same_request(tools, request_):
    first = tools.generate(**request_)
    again = tools.generate(**request_, model_id=first["model_info"]["model_id"])
    assert again["model_info"]["source"] == "model_store"
    assert again["forecast"] == first["forecast"]


@pytest.mark.parametrize("request_", [
    {"method": "sf_theta", "params": {"model_name": "Naive"}},
    {"method": "skt_theta", "params": {"estimator": "sktime.forecasting.naive.NaiveForecaster"}},
])
def test_name_of_one_model_cannot_run_another(tools, request_):
    answer = tools.generate(**request_)
    assert answer["error_code"] == "unknown_parameter"
