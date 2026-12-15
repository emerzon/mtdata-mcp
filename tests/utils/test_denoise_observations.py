import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise import api
from mtdata.utils.denoise.base import DenoiseExecutionError


@pytest.mark.parametrize("value", [True, np.bool_(True), 10 + 3j, np.inf, np.nan, "bad"])
def test_bad_observations_are_missing_and_do_not_move_later_estimates(value):
    series = pd.Series([value, 10., value, 16., 20.], dtype=object, name="close")
    output = api.denoise_series(series, "ema", {"alpha": 0.5})
    np.testing.assert_allclose(output, [np.nan, 10., np.nan, 13., 16.5], equal_nan=True)
    assert output.attrs["denoise_warnings"]


@pytest.mark.parametrize("output", [
    1.0, [1., 2.], [1., 2., 3., 4.], [1., np.nan, 3.], [1., np.inf, 3.],
    [1., 2. + 1j, 3.], [True, False, True],
    pd.Series([1., 2., 3.], index=[4, 3, 2]),
])
def test_backend_must_produce_one_real_value_at_each_observation(monkeypatch, output):
    series = pd.Series([np.nan, 10., 11., 13.], index=[1, 2, 3, 4])
    monkeypatch.setattr(api, "get_filter", lambda name: lambda *args: output)
    with pytest.raises(DenoiseExecutionError):
        api.denoise_series(series, "ema")
    frame = pd.DataFrame({"close": series})
    with pytest.raises(DenoiseExecutionError):
        api.apply_denoise(frame, {"method": "ema", "keep_original": False})
    pd.testing.assert_series_equal(frame.close, series.rename("close"))
