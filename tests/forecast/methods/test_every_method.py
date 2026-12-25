"""Every method gets the same histories through the public use case, and has to give a sensible answer."""

import numpy as np
import pytest

from mtdata.forecast.exceptions import ForecastResultError
from mtdata.forecast.forecast_registry import (
    PRETRAINED_METHODS,
    get_available_forecast_methods,
)
from tests.forecast.methods._bars import hourly

METHODS = [name for name in get_available_forecast_methods() if name not in PRETRAINED_METHODS]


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
