import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise.api import (
    apply_denoise,
    denoise_series,
    get_denoise_methods_data,
    normalize_denoise_spec,
)
from mtdata.utils.denoise.base import DenoiseParameterError


@pytest.mark.parametrize("method,key", [("ema", "lenght"), ("kalman", "process_variance"), ("sma", "foo")])
@pytest.mark.parametrize("nested", [False, True])
def test_unknown_parameters_fail_before_filtering(method, key, nested):
    tuning = {key: 10}
    spec = {"method": method, **({"params": tuning} if nested else tuning)}
    with pytest.raises(DenoiseParameterError, match=key):
        normalize_denoise_spec(spec)
    with pytest.raises(DenoiseParameterError, match=key):
        denoise_series(pd.Series([1., 2., 3.]), method, tuning)


@pytest.mark.parametrize("method", ["kalman", "kalman_robust"])
@pytest.mark.parametrize("causality", ["causal", "zero_phase"])
@pytest.mark.parametrize("key,value", [("process_var", -1), ("process_var", float("nan")), ("measurement_var", float("inf")), ("measurement_var", 0), ("initial_cov", -1), ("initial_state", float("nan"))])
def test_invalid_kalman_configuration_is_an_error(method, causality, key, value):
    frame = pd.DataFrame({"close": [1., 3., 2., 4.]})
    with pytest.raises(DenoiseParameterError, match=key):
        apply_denoise(frame, {"method": method, "params": {key: value}, "causality": causality})
    assert list(frame.columns) == ["close"]


@pytest.mark.parametrize("params", [{}, {"process_var": "auto", "measurement_var": 1}, {"process_var": 0, "measurement_var": 1, "initial_cov": 0}])
def test_valid_kalman_boundaries(params):
    result = denoise_series(pd.Series([1., 3., 2., 4.]), "kalman", params)
    assert np.isfinite(result).all()


@pytest.mark.parametrize("params", [{}, {"process_var": 0.01}, {"initial_state": 3.5}])
def test_robust_kalman_initial_covariance_does_not_see_later_observations(params):
    prefix = pd.Series([3., 4., 5., 3., 5., 4.])
    extended = pd.concat([prefix, pd.Series([1e6, -1e6])], ignore_index=True)
    expected = denoise_series(prefix, "kalman_robust", params)
    actual = denoise_series(extended, "kalman_robust", params)
    pd.testing.assert_series_equal(expected, actual.iloc[:len(prefix)], check_exact=True)


@pytest.mark.parametrize("method,key", [
    ("sma", "window"), ("ema", "span"), ("kama", "fast"), ("median", "window"),
    ("savgol", "polyorder"), ("supersmoother", "period"), ("butterworth", "order"),
    ("butterworth", "padlen"), ("beta", "n_iter"), ("loess", "it"), ("vmd", "K"),
    ("ssa", "components"), ("wavelet", "level"), ("stl", "period"), ("eemd", "trials"),
])
@pytest.mark.parametrize("value", [True, np.bool_(True), 2.5, "3.00000000000000001", float("inf")])
def test_counts_are_exact_even_for_short_or_unavailable_filters(method, key, value):
    with pytest.raises(DenoiseParameterError):
        denoise_series(pd.Series([1., 2.]), method, {key: value}, "zero_phase")
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": method, "params": {key: value}, "causality": "zero_phase"})


@pytest.mark.parametrize("method,params", [
    ("hampel", {"window": 2}), ("preaverage", {"window": 1}), ("kama", {"fast": 31}),
    ("savgol", {"polyorder": 11}), ("stl", {"period": 12, "low_pass": 9}),
    ("stl", {"period": 7, "seasonal": 4}), ("vmd", {"dc": 2}), ("vmd", {"init": 3}),
    ("lms", {"order": 0}), ("rls", {"order": -1}), ("tv", {"n_iter": 0}),
])
def test_invalid_windows_and_counts_do_not_silently_select_different_parameters(method, params):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": method, "params": params, "causality": "zero_phase"})


@pytest.mark.parametrize("method,key", [
    ("savgol", "window"), ("savgol", "polyorder"), ("rls", "order"), ("whittaker", "order"),
    ("butterworth", "order"), ("butterworth", "padlen"), ("lms", "order"), ("hampel", "window"),
    ("beta", "n_iter"), ("preaverage", "window"), ("loess", "it"), ("stl", "period"),
])
def test_filter_allocation_limits_are_published_and_checked_during_normalization(method, key):
    methods = {row["method"]: row for row in get_denoise_methods_data()["methods"]}
    param = next(p for p in methods[method]["params"] if p["name"] == key)
    with pytest.raises(DenoiseParameterError, match=key):
        normalize_denoise_spec({"method": method, "causality": "zero_phase", key: param["maximum"] + 1})


@pytest.mark.parametrize("method,key", [("bilateral", "sigma_s"), ("gaussian", "sigma")])
def test_filter_radius_is_bounded_before_converting_to_integer(method, key):
    with pytest.raises(DenoiseParameterError, match="truncate"):
        normalize_denoise_spec({"method": method, "causality": "zero_phase", key: 1e308, "truncate": 2})


def test_exact_decimal_window_and_fractional_ssa_energy_are_distinct_controls():
    raw = {"window": "1e1", "components": "0.9"}
    normalized = normalize_denoise_spec({"method": "ssa", "params": raw, "causality": "zero_phase"})
    assert normalized["params"] == {"window": 10, "components": 0.9}
    assert raw["window"] == "1e1"
    series = pd.Series([1., 20., 30.])
    result = denoise_series(series, "sma", {"window": "2.0"})
    assert result.tolist() == [1., 10.5, 25.]


@pytest.mark.parametrize("method,key", [
    ("kalman", "r"), ("kalman_robust", "nu"), ("ema", "alpha"), ("hampel", "n_sigmas"),
    ("gaussian", "sigma"), ("lms", "mu"), ("rls", "lambda"), ("butterworth", "cutoff"),
    ("vmd", "tau"), ("tv", "weight"), ("wavelet", "threshold"),
])
@pytest.mark.parametrize("value", [True, np.bool_(True), 1 + 0j, np.array([1.]), np.nan, np.inf])
def test_denoise_coefficients_reject_nonreal_or_nonscalar_controls(method, key, value):
    with pytest.raises(DenoiseParameterError):
        denoise_series(pd.Series([1., 2.]), method, {key: value}, "zero_phase")


@pytest.mark.parametrize("method,key,value", [
    ("loess", "frac", 1.01), ("loess", "delta", -1), ("rls", "delta", 0),
    ("lms", "bias", "false"), ("stl", "robust", 1), ("lms", "mu", 2.0),
    ("rls", "lambda", 0.1), ("lowpass_fft", "cutoff_ratio", -1), ("bilateral", "sigma_r", 0),
    ("hampel", "n_sigmas", -1), ("butterworth", "cutoff", [0.8, 0.2]), ("beta", "eps", 0),
])
def test_out_of_domain_coefficients_are_not_clamped_or_interpreted_by_truthiness(method, key, value):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": method, "params": {key: value}, "causality": "zero_phase"})


@pytest.mark.parametrize("name,dependency,causal", [
    ("savgol", "polynomial._correlate1d", True), ("butterworth", "spectral._filtfilt", True),
    ("stl", "polynomial._STL", False), ("loess", "polynomial._lowess", False),
    ("gaussian", "trend._gaussian_filter1d", False), ("whittaker", "trend._sps", False),
])
def test_catalog_and_execution_agree_when_a_backend_is_unavailable(monkeypatch, name, dependency, causal):
    monkeypatch.setattr(f"mtdata.utils.denoise.filters.{dependency}", None)
    catalog = {row["method"]: row for row in get_denoise_methods_data()["methods"]}
    entry = catalog[name]
    assert entry["available"] is causal
    values = pd.Series(np.sin(np.arange(60)))
    if causal:
        assert entry["supports"]["causality"] == ["causal"]
        assert not np.allclose(denoise_series(values, name), values)
    params = {"period": 12} if name == "stl" else {}
    with pytest.raises(RuntimeError, match="requires"):
        denoise_series(values, name, params=params, causality="zero_phase")


@pytest.mark.parametrize("spec", [
    {"method": "kalman", "r": 2, "measurement_var": 1},
    {"method": "kalman", "q": 2, "params": {"process_var": 1}},
    {"method": "rls", "params": {"lambda": 0.95, "lam": 0.99}},
    {"method": "vmd", "K": 2, "k": 3, "causality": "zero_phase"},
])
def test_conflicting_filter_aliases_are_not_order_dependent(spec):
    with pytest.raises(DenoiseParameterError, match="only one"):
        normalize_denoise_spec(spec)


@pytest.mark.parametrize("setting", [
    {"when": "typo"}, {"columns": []}, {"columns": ", "}, {"columns": ["open", ""]},
    {"columns": False}, {"suffix": " "}, {"keep_original": "nope"}, {"keep_original": 2},
])
def test_malformed_pipeline_settings_cannot_fall_back_to_another_target(setting):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": "ema", **setting})


def test_string_false_overwrites_the_intended_column_only():
    frame = pd.DataFrame({"open": [1., 3., 2.], "close": [10., 9., 11.]})
    added = apply_denoise(frame, {"method": "ema", "columns": "open", "keep_original": "false", "alpha": 0.5})
    assert added == []
    assert frame.open.tolist() == [1., 2., 2.]
    assert frame.close.tolist() == [10., 9., 11.]


@pytest.mark.parametrize("method,name", [
    ("stl", "component"), ("gaussian", "mode"), ("savgol", "mode"),
    ("preaverage", "space"), ("wavelet", "mode"), ("wavelet_packet", "mode"),
])
def test_method_choices_are_declared_and_validated_before_dispatch(method, name):
    row = next(row for row in get_denoise_methods_data()["methods"] if row["method"] == method)
    parameter = next(p for p in row["params"] if p["name"] == name)
    assert parameter["default"] in parameter["choices"]
    for choice in parameter["choices"]:
        spec = normalize_denoise_spec({"method": method, "causality": "zero_phase", name: choice.upper()})
        assert spec["params"][name] == choice
    for value in (False, ["trend"], "mistyped"):
        with pytest.raises(DenoiseParameterError, match=name):
            denoise_series(pd.Series([1.]), method, {name: value}, "zero_phase")


@pytest.mark.parametrize("method", ["wavelet", "wavelet_packet"])
def test_unknown_or_continuous_wavelets_cannot_silently_return_the_input(method):
    pytest.importorskip("pywt")
    for name in ("morl", "nonexistent", None):
        with pytest.raises(DenoiseParameterError, match="discrete"):
            denoise_series(pd.Series(np.arange(64.)), method, {"wavelet": name}, "zero_phase")


@pytest.mark.parametrize("params", [
    {"btype": "typo"}, {"btype": "stop"}, {"btype": "bandpass", "cutoff": 0.2},
    {"btype": "lowpass", "cutoff": [0.1, 0.3]}, {"btype": False},
])
def test_butterworth_requires_compatible_type_and_cutoff(params):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": "butterworth", "params": params})


def test_butterworth_pair_defaults_to_bandpass_and_aliases_use_correct_padding():
    from scipy.signal import butter, filtfilt

    values = np.random.default_rng(74).normal(size=120)
    b, a = butter(3, [0.1, 0.3], btype="bandpass")
    for extra in ({}, {"btype": "BP"}):
        params = {"cutoff": [0.1, 0.3], "order": 3, **extra}
        spec = normalize_denoise_spec({"method": "butterworth", "causality": "zero_phase", "params": params})
        assert spec["params"]["btype"] == "bandpass"
        assert normalize_denoise_spec(spec) == spec
        filtered = denoise_series(pd.Series(values), "butterworth", params, "zero_phase")
        np.testing.assert_allclose(filtered, filtfilt(b, a, values))
