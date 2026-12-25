"""Filters on tables of bars: which columns they read and write, and what they say about it."""

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise import (
    DenoiseColumnError,
    DenoiseFailed,
    api,
    apply_denoise,
    consume_denoise_warnings,
    denoise_series,
    effective_denoise_base_col,
    filtered_closes,
)
from mtdata.utils.denoise.base import DenoiseExecutionError

from .test_properties import walk

SMA = {"method": "sma", "params": {"window": 5}}


@pytest.fixture
def bars() -> pd.DataFrame:
    close = walk(20, 200)
    return pd.DataFrame({
        "open": close + 1e-4, "high": close + 5e-3, "low": close - 5e-3, "close": close, "volume": np.arange(200) % 7 + 1.0,
    })


@pytest.mark.parametrize("nothing", [None, {}, {"method": "none"}])
def test_without_a_filter_nothing_changes(bars, nothing):
    raw = bars.copy()
    assert apply_denoise(bars, nothing) == []
    pd.testing.assert_frame_equal(bars, raw)


def test_smoothed_closes_stand_beside_the_real_ones(bars):
    raw = bars.copy()
    assert apply_denoise(bars, SMA) == ["close_dn"]
    pd.testing.assert_frame_equal(bars[raw.columns], raw)
    pd.testing.assert_series_equal(bars["close_dn"], raw["close"].rolling(5, min_periods=1).mean(), check_names=False)


@pytest.mark.parametrize("keep", [False, "false"])
def test_smoothed_closes_can_take_the_place_of_the_real_ones(bars, keep):
    raw = bars.copy()
    assert apply_denoise(bars, {**SMA, "keep_original": keep}) == []
    assert list(bars) == list(raw)
    pd.testing.assert_series_equal(bars["close"], raw["close"].rolling(5, min_periods=1).mean())
    pd.testing.assert_series_equal(bars["open"], raw["open"])


@pytest.mark.parametrize(("columns", "expected"), [
    ("ohlc", {"open", "high", "low", "close"}), ("ohlcv", {"open", "high", "low", "close", "volume"}),
    ("all", {"open", "high", "low", "close", "volume"}), ("price", {"close"}), (["low", "HIGH"], {"low", "high"}),
])
def test_one_word_can_name_several_columns(bars, columns, expected):
    assert set(apply_denoise(bars, {**SMA, "columns": columns})) == {f"{name}_dn" for name in expected}
    said = " ".join(consume_denoise_warnings(bars))
    assert ("'HIGH' resolved to 'high'" in said) == (columns == ["low", "HIGH"])
    assert consume_denoise_warnings(bars) == []


def test_another_suffix(bars):
    spec = {**SMA, "suffix": "_smooth"}
    added = apply_denoise(bars, spec)
    assert added == ["close_smooth"]
    assert effective_denoise_base_col(bars, spec, added_columns=added) == "close_smooth"


@pytest.mark.parametrize("columns", [["nonexistent"], ["close", "nonexistent"]])
def test_a_missing_column_changes_nothing(bars, columns):
    raw = bars.copy()
    with pytest.raises(DenoiseColumnError, match="nonexistent"):
        apply_denoise(bars, {**SMA, "columns": columns})
    pd.testing.assert_frame_equal(bars, raw)


@pytest.mark.parametrize("keep", [True, False])
def test_a_filter_that_fails_on_one_column_changes_no_other(keep):
    frame = pd.DataFrame({"open": [1.0, 3.0, 9.0], "close": [np.nan] * 3})
    raw = frame.copy()
    with pytest.raises(DenoiseExecutionError, match="close.*no finite values"):
        apply_denoise(frame, {"method": "ema", "columns": ["open", "close"], "keep_original": keep})
    pd.testing.assert_frame_equal(frame, raw)
    assert frame.attrs["denoise_last_application"] == {"added_columns": [], "overwrote_columns": []}
    assert "close" in " ".join(consume_denoise_warnings(frame))


@pytest.mark.parametrize("spec", [{"method": "nonexistent"}, {"method": "wavelet", "causality": "causal"}])
def test_an_unknown_filter_or_mode_leaves_the_bars_alone(bars, spec):
    raw = bars.copy()
    with pytest.raises(ValueError, match="Unknown denoise method|does not support causality='causal'"):
        apply_denoise(bars, {**spec, "keep_original": False})
    pd.testing.assert_frame_equal(bars, raw)


@pytest.mark.parametrize("existing", ["close_dn", "CLOSE_DN"])
def test_an_existing_column_is_not_written_over(bars, existing):
    bars[existing] = 0.0
    raw = bars.copy()
    with pytest.raises(DenoiseExecutionError, match="already exists"):
        apply_denoise(bars, {**SMA, "columns": ["open", "close"]})
    pd.testing.assert_frame_equal(bars, raw)


def test_an_old_smoothed_column_is_no_result_of_a_new_filter(bars):
    bars["close_dn"] = 0.0
    spec = {**SMA, "columns": ["open"]}
    added = apply_denoise(bars, spec)
    assert effective_denoise_base_col(bars, spec, added_columns=added) == "close"
    assert effective_denoise_base_col(bars, spec) == "close"


def test_names_that_differ_only_in_case_are_ambiguous():
    frame = pd.DataFrame({"RSI": [1.0, 2.0, 3.0], "rsi": [2.0, 3.0, 4.0]})
    with pytest.raises(DenoiseExecutionError, match="Ambiguous"):
        apply_denoise(frame, {"method": "sma", "columns": ["Rsi"]})


@pytest.mark.parametrize("clock", ["time", "__epoch", "time_msc", "Timestamp"])
def test_the_time_of_a_bar_is_no_price(clock):
    frame = pd.DataFrame({clock: [10, 20, 30], "close": [5.0, 6.0, 9.0], "spread_available": [True, False, True]})
    with pytest.raises(DenoiseExecutionError, match="clock"):
        apply_denoise(frame, {"method": "ema", "columns": [clock], "keep_original": False})
    assert apply_denoise(frame, {"method": "ema", "columns": "all"}) == ["close_dn"]
    assert frame[clock].tolist() == [10, 20, 30]


@pytest.mark.parametrize("price", [1e-10, 100.0, 1e8])
def test_no_smoothed_close_lies_above_the_high_of_its_bar(price):
    higher, lower = np.nextafter(price, np.inf), np.nextafter(price, 0.0)
    frame = pd.DataFrame({
        "open": [price, lower, price], "close": [higher, price, price],
        "high": [price, price, np.nan], "low": [price, price, np.nan],
    })
    apply_denoise(frame, {"method": "ema", "alpha": 1, "keep_original": False})
    assert (frame["high"].iloc[0], frame["low"].iloc[1]) == (higher, lower)
    assert frame.loc[2, ["low", "high"]].isna().all()  # An unknown price stays unknown.
    done = frame.attrs["denoise_last_application"]
    assert done["ohlc_geometry_repaired"] == 2 and set(done["overwrote_columns"]) == {"close", "high", "low"}
    assert "Repaired OHLC geometry on 2" in " ".join(consume_denoise_warnings(frame))


@pytest.mark.parametrize("nothing", [True, np.bool_(True), 10 + 3j, np.inf, np.nan, "bad"])
def test_values_that_are_no_prices_stay_empty_and_move_no_other(nothing):
    prices = pd.Series([nothing, 10.0, nothing, 16.0, 20.0], dtype=object, name="close")
    smoothed = denoise_series(prices, "ema", {"alpha": 0.5})
    np.testing.assert_allclose(smoothed, [np.nan, 10.0, np.nan, 13.0, 16.5], equal_nan=True)
    assert "restored those positions to NaN" in " ".join(smoothed.attrs["denoise_warnings"])


def test_a_causal_filter_begins_at_the_first_price():
    prices = pd.Series([np.nan, np.nan, 1.0, 1.2, 0.9], name="close")
    smoothed = denoise_series(prices, "kalman")
    assert smoothed.iloc[:2].isna().all()
    np.testing.assert_allclose(smoothed.iloc[2:], denoise_series(prices.iloc[2:], "kalman"))


def test_two_prices_are_too_few_to_smooth():
    prices = pd.Series([1.0, 2.0])
    pd.testing.assert_series_equal(denoise_series(prices, "ema"), prices)
    pd.testing.assert_series_equal(denoise_series(prices), prices)
    with pytest.raises(ValueError, match="Unknown denoise method"):
        denoise_series(prices, "nonexistent")


@pytest.mark.parametrize("broken", [
    1.0, [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0], [1.0, np.inf, 3.0], [1.0, 2.0 + 1j, 3.0],
    [True, False, True], pd.Series([1.0, 2.0, 3.0], index=[4, 3, 2]),
], ids=str)
def test_a_filter_has_to_return_one_price_per_bar(monkeypatch, broken):
    prices = pd.Series([np.nan, 10.0, 11.0, 13.0], index=[1, 2, 3, 4], name="close")
    monkeypatch.setattr(api, "get_filter", lambda _name: lambda *_args: broken)
    with pytest.raises(DenoiseExecutionError):
        denoise_series(prices, "ema")
    frame = pd.DataFrame({"close": prices})
    with pytest.raises(DenoiseExecutionError):
        apply_denoise(frame, {"method": "ema", "keep_original": False})
    pd.testing.assert_series_equal(frame["close"], prices)


def test_an_unchanged_price_is_explained(bars):
    apply_denoise(bars, {"method": "median", "params": {"window": 1}})
    assert consume_denoise_warnings(bars) == [
        "Denoise method 'median' on column 'close' returned output identical to input: with these settings it does not smooth."
    ]
    flat = pd.DataFrame({"close": np.ones(20)})
    apply_denoise(flat, SMA)
    assert consume_denoise_warnings(flat) == []


def test_hampel_without_spikes_is_no_fault():
    """It said that the settings may be wrong, although a price without spikes stays as it is."""
    frame = pd.DataFrame({"close": 100 + np.sin(np.arange(60) / 5)})
    apply_denoise(frame, {"method": "hampel"})
    assert frame["close_dn"].tolist() == frame["close"].tolist()
    assert consume_denoise_warnings(frame) == ["hampel found no spikes in 60 values of close."]


@pytest.mark.parametrize("more", [{}, {"keep_original": False}, {"suffix": "_filtered"}])
def test_filtered_closes_are_those_after_the_filter(bars, more):
    raw = bars["close"].copy()
    closes, _warnings = filtered_closes(bars, {**SMA, **more})
    np.testing.assert_allclose(closes, denoise_series(raw, "sma", {"window": 5}))


@pytest.mark.parametrize(("spec", "reason"), [
    ({"method": "sma", "columns": ["high"]}, "not to close"), ({"method": "sma", "columns": ["LOW_"]}, "not found: LOW_"),
    ({"method": "nonsense"}, "Unknown denoise method"),
])
def test_filtered_closes_are_never_the_raw_ones(bars, spec, reason):
    """A filter that failed left only a note behind, and callers went on with the raw prices."""
    with pytest.raises(DenoiseFailed, match=reason):
        filtered_closes(bars, spec)
