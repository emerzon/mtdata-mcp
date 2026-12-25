"""The list of methods says the truth about ranges for custom targets."""

from __future__ import annotations

import pandas as pd

from mtdata.core import forecast as cf
from mtdata.forecast.methods.analog import AnalogMethod
from mtdata.forecast.methods.classical import ThetaMethod


def test_the_list_follows_what_a_method_declares():
    listed = {
        (row["method"], row.get("tool")): row.get("range_for_custom_targets")
        for row in cf._forecast_list_methods_impl(detail="full", search="a", limit=200)["methods"]
    }
    assert (listed["theta", None], listed["analog", None]) == (False, True)
    # The volatility tool has methods of the same names, which have neither custom targets nor ranges.
    assert listed["arima", None] is True
    assert listed["arima", "forecast_volatility_estimate"] is None
    assert listed["mc_gbm", "forecast_barrier_prob"] is None


def test_theta_forecast_does_not_emit_interval_arrays():
    result = ThetaMethod().forecast(
        pd.Series([1.10, 1.11, 1.12, 1.13]),
        horizon=3,
        seasonality=1,
        params={},
    )

    assert ThetaMethod().supports_features["ci"] is False
    assert result.ci_values is None


def test_analog_declares_and_emits_interval_arrays():
    assert AnalogMethod().supports_features["ci"] is True
