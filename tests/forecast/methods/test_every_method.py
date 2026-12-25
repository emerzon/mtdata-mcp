"""Every method gets the same histories through the public use case, and has to give a sensible answer."""

import numpy as np
import pytest

from mtdata.forecast.exceptions import ForecastResultError
from mtdata.forecast.forecast_registry import (
    PRETRAINED_METHODS,
    get_available_forecast_methods,
)
from tests.forecast.methods._bars import hourly, random_walk

METHODS = [name for name in get_available_forecast_methods() if name not in PRETRAINED_METHODS]
PRICES = random_walk()
VOLUMES = 500 * (1 + (np.arange(400) % 24 > 11)) * np.random.default_rng(3).lognormal(0, 0.2, 400)
MOVE = np.diff(np.log(PRICES)).std()
TARGETS = {
    "price": {}, "return": {"quantity": "return"}, "log_return": {"target_spec": {"column": "close", "transform": "log_return"}},
    "volume": {"target_spec": {"column": "tick_volume"}},
}
# What cannot work has to say why.
_ONLY_THE_LAST = "would repeat the last return for every bar. Use method naive."
REFUSED = {
    ("analog", 30): "at least 10 are needed. Use a longer history", ("skt_naive", "return"): _ONLY_THE_LAST,
    ("skt_naive", "log_return"): _ONLY_THE_LAST,
}


@pytest.mark.parametrize("bars, horizon", [(400, 100), (30, 1)])
@pytest.mark.parametrize("method", METHODS)
def test_a_forecast_stays_near_what_has_happened(forecast, method, bars, horizon):
    away = 4 * MOVE * np.array([-1, 1])
    near = {
        "price": PRICES[-1] * np.exp(away * np.sqrt(horizon)), "return": away, "log_return": away,
        "volume": (VOLUMES.min(), VOLUMES.max()),
    }
    for name, target in TARGETS.items():
        settings = {"lookback": bars, "horizon": horizon, **target}
        if reason := REFUSED.get((method, bars)) or REFUSED.get((method, name)):
            with pytest.raises(ForecastResultError, match=reason):
                forecast(hourly(PRICES, VOLUMES), method, **settings)
            continue
        path = forecast(hourly(PRICES, VOLUMES), method, **settings)
        lowest, highest = near[name]
        assert len(path) == horizon and lowest <= path.min() and path.max() <= highest, (name, path)


def test_theta_goes_on_with_what_repeats_exactly(forecast):
    # Such as a spread with fixed hours. Without its season, it never changes, and theta expected 5.3 instead of 2.
    repeated = hourly(np.tile([1.0, 2.0, 3.0, 4.0], 100))
    np.testing.assert_allclose(forecast(repeated, "theta", horizon=6, params={"seasonality": 4}), [1, 2, 3, 4, 1, 2])


@pytest.mark.parametrize("method", METHODS)
def test_what_never_moved_stays_where_it_is(forecast, method):
    # theta expected 11.93 after a price of 3.75, and three methods failed.
    flat = hourly(np.full(400, 3.75))
    if method == "analog":
        with pytest.raises(ForecastResultError, match="did not move, so there is nothing to compare"):
            forecast(flat, method)
        return
    np.testing.assert_allclose(forecast(flat, method), 3.75, rtol=1e-9)
    np.testing.assert_allclose(forecast(flat, method, quantity="return"), 0, atol=1e-9)
    np.testing.assert_allclose(forecast(flat, method, target_spec={"column": "tick_volume"}), 500, rtol=1e-9)
    # Most forex brokers report no traded volume.
    nothing = {"target_spec": {"column": "real_volume"}}
    if method in ("mc_gbm", "hmm_mc"):
        with pytest.raises(ForecastResultError, match="values above 0"):
            forecast(flat.assign(real_volume=0), method, **nothing)
        return
    np.testing.assert_array_equal(forecast(flat.assign(real_volume=0), method, **nothing), 0)
