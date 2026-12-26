"""Settings of forecast methods as the command line sends them, and what the answer says about them."""

import numpy as np
import pytest

from mtdata.forecast.exceptions import ForecastResultError
from mtdata.forecast.forecast_registry import get_forecast_methods_data
from tests.forecast.methods._bars import hourly, random_walk

BARS = hourly(random_walk())
CHOICES = [
    (row["method"], param["name"], choice) for row in get_forecast_methods_data()["methods"]
    for param in row["params"] for choice in param.get("choices", ())
]


@pytest.mark.parametrize("method, text, numbers", [
    ("arima", {"order": "2,1,0"}, {"order": [2, 1, 0]}),
    ("sarima", {"seasonal_order": "0,1,1,4"}, {"seasonal_order": [0, 1, 1, 4]}),
    ("sf_arima", {"order": "2,1,0"}, {"order": [2, 1, 0]}),
    ("mlf_rf", {"lags": "1,2,24"}, {"lags": [1, 2, 24]}),
    ("mlf_rf", {"lags": "3"}, {"lags": [1, 2, 3]}),
    ("sf_mstl", {"season_length": "4,12"}, {"season_length": [4, 12]}),
    ("statsforecast", {"model_name": "AutoRegressive", "lags": "1,24"}, {"model_name": "AutoRegressive", "lags": [1, 24]}),
])
def test_lists_can_be_written_with_commas(forecast, method, text, numbers):
    # "invalid literal for int() with base 10: ','"
    np.testing.assert_array_equal(forecast(BARS, method, params=text), forecast(BARS, method, params=numbers))
    assert not np.array_equal(forecast(BARS, method, params=text), forecast(BARS, method))


@pytest.mark.parametrize("method, name, choice", CHOICES)
def test_the_values_that_the_catalog_names_work(forecast, method, name, choice):
    assert np.isfinite(forecast(BARS, method, params={name: choice}, lookback=120)).all()


def test_an_approved_model_is_found_by_its_class(ask):
    # The guide showed --method LGBMRegressor, which was "not available in library mlforecast".
    settings = {"library": "mlforecast", "params": {"n_estimators": 20, "lags": "1,2,3"}}
    short, long = (ask(BARS, method=name, **settings) for name in ("ExtraTreesRegressor", "sklearn.ensemble.ExtraTreesRegressor"))
    assert short["params_used"] == long["params_used"] | {"model": "ExtraTreesRegressor"}
    assert short["params_used"]["n_estimators"] == 20
    refused = ask(BARS, library="mlforecast", method="NuSVR")
    assert refused["error_code"] == "invalid_forecast_model"
    assert refused["error"].startswith("Model 'NuSVR' is not allowed for mlforecast. Allowed models: catboost.CatBoostRegressor, ")


@pytest.mark.parametrize("method", ["theta", "fourier_ols", "ets", "holt_winters_add", "ensemble"])
def test_a_season_that_does_not_fit_twice_is_refused(forecast, method):
    # Some methods left it out without a word.
    with pytest.raises(ForecastResultError, match=r"at least 96 observations \(2 full cycles of 48 bars on H1\); got 80"):
        forecast(BARS, method, params={"seasonality": 48}, lookback=80)
    assert np.isfinite(forecast(BARS, method, params={"seasonality": 48})).all()


@pytest.mark.parametrize("params", [{"terms": 2}, {"terms": "5"}, {"terms": 2, "trend": True}])
def test_a_number_of_waves_is_used_although_prices_show_no_pattern(forecast, params):
    # The answer was the last price twelve times, and with a trend a straight line.
    path = forecast(BARS, "fourier_ols", params=params)
    assert not np.allclose(np.diff(path, 2), 0, atol=1e-9)
    np.testing.assert_array_equal(path, forecast(BARS, "fourier_ols", params={**params, "seasonality": 24}))
    assert np.ptp(forecast(BARS, "fourier_ols", params={"terms": 0})) == 0


@pytest.mark.parametrize("method, params, message", [
    ("arima", {"order": "1,0"}, "order must be 3 whole numbers from 0, such as [1, 1, 1]"),
    ("sarima", {"seasonal_order": "0,1,1"}, "seasonal_order must be 4 whole numbers from 0, such as [0, 1, 1, 24]"),
    ("sf_arima", {"order": "a,b,c"}, "order must be 3 whole numbers"),
    ("mlf_rf", {"lags": "0,5"}, "lags must be whole numbers from 1, such as [1, 2, 24]"),
    ("sf_mstl", {"season_length": "day"}, "season_length must be whole numbers from 1, such as [24, 120]"),
    # "'>=' not supported between instances of 'list' and 'int'"
    ("sf_theta", {"season_length": "24,48"}, "Theta knows one season only, so season_length must be one whole number, such as 24"),
])
def test_a_wrong_list_is_refused_in_plain_words(forecast, method, params, message):
    with pytest.raises(ForecastResultError) as refused:
        forecast(BARS, method, params=params)
    assert message in str(refused.value)


@pytest.mark.parametrize("lookback", [None, 300])
@pytest.mark.parametrize("method, params, message", [
    ("ensemble", {"methods": "naive,nonsense"}, "Ensemble methods are unavailable or unknown: nonsense"),
    ("ensemble", {"mode": "best"}, "Ensemble mode must be average or rmse_weighted."),
    ("ets", {"seasonal": "yes"}, "Invalid ETS seasonal: 'yes' (use auto, add, mul or none)"),
    ("sarima", {"seasonal_order": "0,1,1"}, "seasonal_order must be 4 whole numbers from 0, such as [0, 1, 1, 24]."),
    ("analog", {"window_size": 1}, "window_size must be an integer between 5 and "),
    ("fourier_ols", {"terms": -1}, "terms must be an integer between 0 and "),
])
def test_a_wrong_setting_is_named_first_also_with_a_lookback(forecast, method, params, message, lookback):
    # With a lookback, the text began with "Forecast engine failed", which did not count as a wrong request.
    with pytest.raises(ForecastResultError) as refused:
        forecast(BARS, method, params=params, lookback=lookback)
    assert str(refused.value).startswith(message)
