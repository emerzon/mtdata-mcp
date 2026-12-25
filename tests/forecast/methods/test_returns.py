"""Methods from the libraries say the same about returns as their native twins."""

import numpy as np
import pytest

from mtdata.forecast.exceptions import ForecastResultError
from tests.forecast.methods._bars import hourly, random_walk

BARS = hourly(random_walk())


@pytest.mark.parametrize("twin, native", [("sf_naive", "naive"), ("sf_randomwalkwithdrift", "drift")])
@pytest.mark.parametrize("target", [{"quantity": "return"}, {"target_spec": {"column": "close", "transform": "log_return"}}])
def test_twins_agree_on_returns_and_prices(forecast, twin, native, target):
    # The twins repeated the last return: 1.3% away from the price after half a day of EURUSD.
    np.testing.assert_allclose(forecast(BARS, twin, **target), forecast(BARS, native, **target), atol=1e-12)
    np.testing.assert_allclose(forecast(BARS, twin), forecast(BARS, native))


def test_a_method_that_would_repeat_the_last_return_names_another(forecast):
    with pytest.raises(ForecastResultError, match="would repeat the last return for every bar. Use method naive."):
        forecast(BARS, "skt_naive", quantity="return")
    np.testing.assert_allclose(forecast(BARS, "skt_naive"), BARS["close"].iloc[-1])
    # Whoever asks for the average gets it.
    average = forecast(BARS, "skt_naive", quantity="return", params={"strategy": "mean"})
    np.testing.assert_allclose(average, forecast(BARS, "drift", quantity="return"))


def test_a_pattern_that_grows_with_the_value_is_left_out_of_returns(forecast):
    # "endog must be strictly positive", but only on days on which the returns showed a pattern.
    daily = hourly(random_walk() * (1 + 0.01 * (np.arange(400) % 24 < 12)))
    assert np.isfinite(forecast(daily, "holt_winters_mul", quantity="return")).all()
    for method, params in (("holt_winters_mul", {"seasonality": 24}), ("ets", {"seasonal": "mul"}), ("ets", {"trend": "mul"})):
        with pytest.raises(ForecastResultError, match="grows with the value .mul. needs values above 0. Use one that is added"):
            forecast(daily, method, quantity="return", params=params)
        assert np.isfinite(forecast(daily, method, params=params)).all()


def test_the_theta_model_of_sktime_accepts_values_that_are_not_above_zero(ask, forecast):
    assert abs(forecast(BARS, "skt_theta", quantity="return")).max() < 1e-3
    # Every fourth value is higher, and some of them are zero.
    values = np.tile([0.0, 2.0, 1.0, 9.0], 100) + np.random.default_rng(1).uniform(0, 0.1, 400) * np.tile([0, 1, 1, 1], 100)
    target = {"target_spec": {"column": "tick_volume"}, "horizon": 4, "params": {"seasonality": 4}}
    np.testing.assert_allclose(forecast(hourly(BARS["close"], values), "skt_theta", **target), [0, 2, 1, 9], atol=0.3)
    with pytest.raises(ForecastResultError, match="not appropriate for zero"):
        forecast(hourly(BARS["close"], values), "skt_theta", **{
            **target, "params": {"seasonality": 4, "deseasonalize_model": "multiplicative"},
        })
