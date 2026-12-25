import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.capabilities import get_library_capabilities
from mtdata.forecast.forecast_registry import ForecastRegistry
from mtdata.forecast.methods.statsforecast import GenericStatsForecastMethod


@pytest.mark.parametrize("bounds", [
    {"pred-lo-95": [8, 9], "other-hi-95": [12, 13]},
    {"other-lo-95": [8, 9], "other-hi-95": [12, 13]},
    {"pred-lo-95": [True, 9], "pred-hi-95": [12, 13]},
    {"pred-lo-95": [11, 9], "pred-hi-95": [12, 13]},
])
def test_unusable_or_unrelated_bands_preserve_the_selected_point_path(bounds):
    class Model:
        models = (object(),)

        def predict(self, **kwargs):
            return pd.DataFrame({"pred": [10, 11], **bounds})

    result = GenericStatsForecastMethod().predict_with_model(
        Model(), pd.Series([9, 10]), 2, 1, {}, ci_alpha=0.05,
    )
    assert result.forecast.tolist() == [10, 11]
    assert result.ci_values is None
    assert result.metadata["ci_unavailable_reason"] == "pred did not return a usable range for this series."


@pytest.mark.parametrize("alpha", [0.01, 0.0001, 0.0255])
def test_statsforecast_preserves_requested_fractional_coverage(alpha):
    pytest.importorskip("statsforecast")
    series = pd.Series(100 + np.arange(80) * 0.03 + np.sin(np.arange(80)))
    result = GenericStatsForecastMethod().forecast(series, 2, 1, {"model_name": "AutoETS"}, ci_alpha=alpha)
    assert result.ci_values is not None
    assert np.isfinite(result.ci_values).all()


def test_extreme_coverage_produces_wider_bands():
    pytest.importorskip("statsforecast")
    series = pd.Series(100 + np.sin(np.arange(80)))
    method = GenericStatsForecastMethod()
    narrow = method.forecast(series, 2, 1, {"model_name": "AutoETS"}, ci_alpha=0.01)
    wide = method.forecast(series, 2, 1, {"model_name": "AutoETS"}, ci_alpha=0.0001)
    assert np.all(wide.ci_values[1] - wide.ci_values[0] > narrow.ci_values[1] - narrow.ci_values[0])


VOLUME = pd.Series(np.random.default_rng(1).lognormal(5, 0.3, 200) * np.tile([1, 2, 1, 3], 50))
REQUIRED = {"alpha": 0.3, "alpha_d": 0.3, "alpha_p": 0.3, "window_size": 3, "constant": 5.0, "lags": 2, "p": 1, "q": 1}


def test_the_list_of_models_knows_which_ones_have_a_range():
    pytest.importorskip("statsforecast")
    wrong = {}
    for row in get_library_capabilities("statsforecast"):
        needed = {param["name"] for param in row["params"] if param.get("required") or param["name"] == "test_size"}
        params = {name: value for name, value in {**REQUIRED, "test_size": 8}.items() if name in needed}
        season = {"season_length": 4} if any(param["name"] == "season_length" for param in row["params"]) else {}
        settings = {"model_name": row["method"], **season, **params}
        result = GenericStatsForecastMethod().forecast(VOLUME, 4, 1, settings, ci_alpha=0.1)
        assert np.isfinite(result.forecast).all()
        # A range without any width is none.
        has_range = result.ci_values is not None and not np.allclose(*result.ci_values)
        if row["supports"]["ci"] is not has_range:
            wrong[row["method"]] = result.metadata
    assert wrong == {}


@pytest.mark.parametrize("model, horizon", [("MFLES", 3), ("CrostonClassic", 3), ("SeasonalExponentialSmoothingOptimized", 3)])
def test_a_model_without_a_range_still_forecasts(model, horizon):
    pytest.importorskip("statsforecast")
    # The whole forecast failed with "You must pass `prediction_intervals` to compute them."
    method, params = GenericStatsForecastMethod(), {"model_name": model, "season_length": 4}
    asked, plain = (method.forecast(VOLUME, horizon, 1, params, ci_alpha=alpha) for alpha in (0.1, None))
    np.testing.assert_array_equal(asked.forecast, plain.forecast)
    assert asked.ci_values is None
    assert asked.metadata == {"ci_unavailable_reason": f"{model} of StatsForecast has no range here."}


def test_a_name_of_its_own_says_if_the_model_has_a_range():
    assert [ForecastRegistry.get(name).supports_features["ci"] for name in ("sf_mfles", "sf_theta")] == [False, True]
