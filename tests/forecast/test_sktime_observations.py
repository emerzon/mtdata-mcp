from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.methods import sktime


def _predict(monkeypatch, points, bounds=None):
    monkeypatch.setattr(sktime, "_HAS_SKTIME", True)
    estimator = SimpleNamespace(
        predict=lambda **kwargs: points,
        predict_interval=lambda **kwargs: bounds,
    )
    return sktime.GenericSktimeMethod().predict_with_model(
        estimator, pd.Series([1, 2]), 2, 1, {}, ci_alpha=0.1,
    )


@pytest.mark.parametrize("points", [
    [True, 4], np.ma.array([3, 4], mask=[True, False]), pd.DataFrame({"x": [3, 4], "y": [4, 5]}),
    pd.Series([3, 4], index=[3, 3]), pd.Series([3, 4], index=[4, 3]),
])
def test_sktime_needs_one_chronological_point_series(monkeypatch, points):
    with pytest.raises(ValueError):
        _predict(monkeypatch, points)


@pytest.mark.parametrize("target,level,index,low", [
    ("other", 0.9, [2, 3], [2, 3]), ("y", 0.9005, [2, 3], [2, 3]),
    ("y", 0.9, [3, 4], [2, 3]), ("y", 0.9, [2, 3], [True, 3]),
    ("y", 0.9, [2, 3], [4, 3]),
])
def test_sktime_disputed_interval_cannot_replace_a_valid_point_forecast(monkeypatch, target, level, index, low):
    points = pd.Series([3, 4], name="y", index=[2, 3])
    bounds = pd.DataFrame({("y", 0.9, "lower"): low, (target, level, "upper"): [4, 5]}, index=index)
    result = _predict(monkeypatch, points, bounds)
    assert result.forecast.tolist() == [3, 4]
    assert result.ci_values is None
    assert "could not compute a range" in result.metadata["ci_unavailable_reason"]
