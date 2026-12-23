import numpy as np
import pandas as pd
import pytest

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
    assert result.metadata["diagnostics"]["ci"]["available"] is False


@pytest.mark.parametrize("alpha", [0.01, 0.0001, 0.0255])
def test_statsforecast_preserves_requested_fractional_coverage(alpha):
    pytest.importorskip("statsforecast")
    series = pd.Series(100 + np.arange(80) * 0.03 + np.sin(np.arange(80)))
    result = GenericStatsForecastMethod().forecast(series, 2, 1, {"model_name": "AutoETS"}, ci_alpha=alpha)
    assert result.ci_values is not None
    ci = result.metadata["diagnostics"]["ci"]
    assert ci["alpha"] == alpha
    assert ci["level"] == pytest.approx((1 - alpha) * 100)
    assert np.isfinite(result.ci_values).all()


def test_extreme_coverage_produces_wider_bands():
    pytest.importorskip("statsforecast")
    series = pd.Series(100 + np.sin(np.arange(80)))
    method = GenericStatsForecastMethod()
    narrow = method.forecast(series, 2, 1, {"model_name": "AutoETS"}, ci_alpha=0.01)
    wide = method.forecast(series, 2, 1, {"model_name": "AutoETS"}, ci_alpha=0.0001)
    assert np.all(wide.ci_values[1] - wide.ci_values[0] > narrow.ci_values[1] - narrow.ci_values[0])
