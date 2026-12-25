"""How much history a forecast learns from if the request does not say so."""

import pytest

from mtdata.forecast import forecast_registry
from mtdata.forecast.lookback import default_training_bars, fewest_bars, training_bars


def test_a_given_lookback_counts():
    assert training_bars("theta", 4, 10, 24, "H1") == 10
    assert training_bars("analog", 4, 200, 24, "H1", {"window_size": 256}) == 200


@pytest.mark.parametrize("method", ["naive", "theta", "holt", "arima", "seasonal_naive", "mc_gbm", "ensemble"])
def test_forecasts_learn_from_a_thousand_bars_by_default(method):
    assert default_training_bars(method, 12, "H1") == 1_000
    assert default_training_bars(method, 12, "D1") == 1_000


@pytest.mark.parametrize("method", ["chronos3", "timesfm", "timestral"])
def test_pretrained_models_see_four_thousand_bars_by_default(method):
    assert default_training_bars(method, 12, "H1") == 4_000
    # Five years at most.
    assert default_training_bars(method, 12, "D1") == 1_826
    assert default_training_bars(method, 12, "W1") == 260


def test_weekly_and_monthly_forecasts_do_not_ask_for_decades_of_prices():
    # Five years, or what a method needs.
    assert default_training_bars("holt", 12, "W1") == 260
    assert default_training_bars("theta", 12, "W1") == 300
    assert default_training_bars("holt", 12, "MN1") == 100


@pytest.mark.parametrize("method, params", [
    ("seasonal_naive", {}), ("sf_seasonalnaive", {}), ("statsforecast", {"model_name": "seasonalnaive"}),
    ("statsforecast", {"model_name": "SeasonalExponentialSmoothingOptimized"}), ("sarima", {"P": 1}),
    ("ets", {"seasonal": "add"}), ("sf_ets", {"model": "ANA"}), ("fourier_ols", {"terms": 2}),
    ("ensemble", {"method_params": {"fourier_ols": {"terms": 2}}}),
])
def test_a_method_that_needs_a_season_gets_three_of_them(method, params):
    # library=statsforecast with SeasonalNaive got 1,000 bars for a day of 1,440.
    assert default_training_bars(method, 12, "M1", params) == 3 * 1_440


@pytest.mark.parametrize("method, params", [
    ("holt_winters_add", {"seasonality": 500}), ("sf_mstl", {"season_length": "500"}), ("sf_mstl", {"season_length": "24,500"}),
    ("sf_mstl", {"season_length": [24, 500]}), ("sarima", {"seasonal_order": [0, 1, 1, 500]}), ("skt_naive", {"sp": 500}),
    ("skt_theta", {"estimator_params": {"sp": 500}}), ("ensemble", {"seasonality": 500}),
    ("ensemble", {"methods": "naive,theta", "method_params": {"theta": {"seasonality": 500}}}),
])
def test_a_season_that_somebody_asks_for_occurs_three_times(method, params):
    assert default_training_bars(method, 12, "H1", params) == 1_500


@pytest.mark.parametrize("method", ["fourier_ols", "holt_winters_add", "theta", "sf_mstl", "sarima", "skt_theta", "ensemble"])
def test_a_season_that_is_only_tried_makes_no_history_longer(method):
    assert default_training_bars(method, 12, "M1") == 1_000
    assert default_training_bars("fourier_ols", 12, "M1", {"terms": 0}) == 1_000
    assert default_training_bars(method, 12, "M1", {"seasonality": 0} if method != "sf_mstl" else {"season_length": 1}) == 1_000


@pytest.mark.parametrize("params, timeframe, bars", [
    ({"methods": "naive,seasonal_naive"}, "M1", 3 * 1_440),
    ({"methods": "naive,analog"}, "H1", 5_000),
    ({"methods": "chronos3,analog"}, "H1", 5_000),
    ({"methods": "theta,chronos3"}, "H1", 4_000),
    ({"methods": "theta,fourier_ols", "method_params": {"fourier_ols": {"seasonality": 1_440}}}, "M1", 3 * 1_440),
    # Every past forecast that decides the weights learns from as much.
    ({"mode": "rmse_weighted"}, "H1", 1_000 + 12 + 6 - 1),
    ({"mode": "rmse_weighted", "min_train_size": 1_300, "cv_points": 50}, "H1", 1_364),
])
def test_an_ensemble_loads_what_its_methods_need(monkeypatch, params, timeframe, bars):
    # The large models are not installed everywhere.
    monkeypatch.setattr(forecast_registry, "get_available_forecast_methods", forecast_registry.ForecastRegistry.get_all_method_names)
    assert default_training_bars("ensemble", 12, timeframe, params) == bars


def test_a_forecast_with_less_than_two_seasons_is_marked_as_short_of_history():
    assert fewest_bars("holt_winters_add", 12, 96, {"seasonality": 96}) == 2 * 96 + 12
    assert fewest_bars("holt_winters_add", 12, 96, {}) == 100
    assert fewest_bars("ensemble", 12, 96, {"seasonality": 96}) == 2 * 96 + 12
    assert fewest_bars("ensemble", 12, 96, {}) == 100
