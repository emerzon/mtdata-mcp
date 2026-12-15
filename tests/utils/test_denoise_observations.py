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


@pytest.mark.parametrize("price", [1e-10, 100., 1e8])
def test_geometry_repair_respects_one_tick_and_preserves_unobserved_extremes(price):
    higher = np.nextafter(price, np.inf)
    lower = np.nextafter(price, 0.)
    frame = pd.DataFrame({
        "open": [price, lower, price], "close": [higher, price, price],
        "high": [price, price, np.nan], "low": [price, price, np.nan],
    })
    api.apply_denoise(frame, {"method": "ema", "alpha": 1, "keep_original": False})
    assert frame.high.iloc[0] == higher
    assert frame.low.iloc[1] == lower
    assert frame.loc[2, ["low", "high"]].isna().all()
    application = frame.attrs["denoise_last_application"]
    assert application["ohlc_geometry_repaired"] == 2
    assert set(application["overwrote_columns"]) == {"close", "high", "low"}


@pytest.mark.parametrize("existing", ["close_dn", "CLOSE_DN"])
def test_denoise_preserves_existing_columns_before_writing_any_outputs(existing):
    frame = pd.DataFrame({"open": [1., 2., 3.], "close": [2., 3., 4.], existing: [0., 0., 0.]})
    original = frame.copy()
    with pytest.raises(DenoiseExecutionError, match="already exists"):
        api.apply_denoise(frame, {"method": "sma", "columns": ["open", "close"]})
    pd.testing.assert_frame_equal(frame, original)


def test_denoise_rejects_ambiguous_case_insensitive_inputs():
    frame = pd.DataFrame({"RSI": [1., 2., 3.], "rsi": [2., 3., 4.]})
    with pytest.raises(DenoiseExecutionError, match="Ambiguous"):
        api.apply_denoise(frame, {"method": "sma", "columns": ["Rsi"]})


def test_stale_suffixed_price_is_not_evidence_of_a_new_filter_result():
    frame = pd.DataFrame({"open": [1., 2., 3.], "close": [2., 3., 4.], "close_dn": [0., 0., 0.]})
    spec = {"method": "sma", "columns": ["open"]}
    added = api.apply_denoise(frame, spec)
    assert api.effective_denoise_base_col(frame, spec, added_columns=added) == "close"
    assert api.effective_denoise_base_col(frame, spec) == "close"


@pytest.mark.parametrize("keep", [True, False])
def test_failed_second_column_does_not_publish_first_result(keep):
    frame = pd.DataFrame({"open": [1., 3., 9.], "close": [np.nan, np.nan, np.nan]})
    original = frame.copy()
    with pytest.raises(DenoiseExecutionError, match="close"):
        api.apply_denoise(frame, {"method": "ema", "columns": ["open", "close"], "keep_original": keep})
    pd.testing.assert_frame_equal(frame, original)
    assert frame.attrs["denoise_last_application"] == {"added_columns": [], "overwrote_columns": []}
    assert any("close" in message for message in api.consume_denoise_warnings(frame))


@pytest.mark.parametrize("clock", ["time", "__epoch", "time_msc", "Timestamp"])
def test_denoise_cannot_rewrite_observation_clocks(clock):
    frame = pd.DataFrame({clock: [10, 20, 30], "close": [5., 6., 9.], "spread_available": [True, False, True]})
    with pytest.raises(DenoiseExecutionError, match="clock"):
        api.apply_denoise(frame, {"method": "ema", "columns": [clock], "keep_original": False})
    assert api.apply_denoise(frame, {"method": "ema", "columns": "all"}) == ["close_dn"]
    assert frame[clock].tolist() == [10, 20, 30]
