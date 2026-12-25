"""Which settings of a filter are accepted, and what becomes of the others."""

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise import (
    DenoiseCausalityError,
    api,
    apply_denoise,
    denoise_series,
    get_denoise_methods_data,
    list_filters,
    normalize_denoise_spec,
)
from mtdata.utils.denoise.base import DenoiseParameterError

LATER_BARS = {"causality": "zero_phase"}  # every filter can run with them


def _parameters(method):
    return next(row for row in get_denoise_methods_data()["methods"] if row["method"] == method)["params"]


@pytest.mark.parametrize("name", sorted(list_filters()))
def test_a_spec_is_filled_in_with_the_published_defaults(name):
    spec = normalize_denoise_spec({"method": name.upper(), **LATER_BARS})
    assert (spec["method"], spec["causality"]) == (name, "zero_phase")
    assert (spec["when"], spec["columns"], spec["keep_original"], spec["suffix"]) == ("pre_ti", ["close"], True, "_dn")
    assert spec["params"] == {row["name"]: row["default"] for row in _parameters(name)}
    assert normalize_denoise_spec(spec) == spec


def test_a_name_is_a_spec_and_nothing_is_none():
    assert normalize_denoise_spec("ema") == normalize_denoise_spec({"method": "ema"})
    assert normalize_denoise_spec("ema", default_when="post_ti")["when"] == "post_ti"
    assert all(normalize_denoise_spec(nothing) is None for nothing in (None, "", "none"))


def test_filters_that_need_later_bars_ask_for_consent():
    with pytest.raises(DenoiseCausalityError, match="explicit.*zero_phase") as refused:
        normalize_denoise_spec("wavelet")
    assert refused.value.method == "wavelet"
    with pytest.raises(ValueError, match="does not support causality='causal'"):
        normalize_denoise_spec({"method": "wavelet", "causality": "causal"})
    assert normalize_denoise_spec("savgol")["causality"] == "causal"


@pytest.mark.parametrize(("given", "columns"), [
    ("open, high", ["open", "high"]), (["close"], ["close"]), ("ohlcv", "ohlcv"), (["ohlc"], "ohlc"), ("price", "price"),
    ("all", "all"),
])
def test_columns_are_names_or_one_word_for_several(given, columns):
    assert normalize_denoise_spec({"method": "sma", "columns": given})["columns"] == columns


def test_settings_may_stand_beside_the_method_and_nested_ones_win():
    spec = normalize_denoise_spec({"method": "ema", "alpha": 0.2, "when": "post_ti"})
    assert spec["params"] == {"span": 10, "alpha": 0.2} and spec["when"] == "post_ti" and "alpha" not in spec
    assert normalize_denoise_spec({"method": "ema", "span": 5, "params": {"span": 20}})["params"]["span"] == 20


@pytest.mark.parametrize(("method", "alias", "name"), [
    ("hp", "lambda", "lamb"), ("whittaker", "lambda", "lamb"), ("l1_trend", "lambda", "lamb"), ("tv", "lambda", "weight"),
    ("kalman", "q", "process_var"), ("kalman_robust", "r", "measurement_var"),
])
def test_other_names_of_a_setting(method, alias, name):
    spec = normalize_denoise_spec({"method": method, alias: 12.0, **LATER_BARS})
    assert spec["params"][name] == 12.0 and alias not in spec["params"]
    with pytest.raises(DenoiseParameterError, match="only one"):
        normalize_denoise_spec({"method": method, alias: 2, "params": {name: 1}, **LATER_BARS})


@pytest.mark.parametrize(("method", "wrong"), [("ema", "lenght"), ("kalman", "initial_state"), ("loess", "frac")])
@pytest.mark.parametrize("nested", [False, True])
def test_unknown_settings_are_refused(method, wrong, nested):
    spec = {"method": method, **LATER_BARS, **({"params": {wrong: 10}} if nested else {wrong: 10})}
    problem = f"The filter {method} has no setting {wrong}. It takes {', '.join(row['name'] for row in _parameters(method))}."
    with pytest.raises(DenoiseParameterError, match=problem):
        normalize_denoise_spec(spec)
    with pytest.raises(DenoiseParameterError, match=problem):
        denoise_series(pd.Series([1.0, 2.0, 3.0]), method, {wrong: 10}, "zero_phase")


def _counts_and_numbers():
    for name in sorted(list_filters()):
        for row in _parameters(name):
            if row["type"].startswith(("integer", "number")) or row["name"] == "alpha":
                yield name, row["name"]


@pytest.mark.parametrize(("method", "name"), _counts_and_numbers())
def test_a_number_is_a_finite_real_number(method, name):
    """Flags, texts and infinity were read as numbers, or a different setting was used without a word."""
    for value in (True, np.bool_(True), "many", 1 + 0j, np.array([1.0]), np.nan, np.inf, "3.00000000000000001x"):
        with pytest.raises(DenoiseParameterError, match=name):
            denoise_series(pd.Series([1.0, 2.0]), method, {name: value}, "zero_phase")


@pytest.mark.parametrize(("method", "wrong"), [
    ("sma", {"window": 0}), ("sma", {"window": 2.5}), ("hampel", {"window": 2}), ("hampel", {"n_sigmas": -1}),
    ("ema", {"span": 0}), ("ema", {"alpha": 1.1}), ("kama", {"fast": 31}), ("savgol", {"polyorder": 11}),
    ("loess", {"window": 3}), ("loess", {"delta": -1}), ("stl", {"period": 12, "low_pass": 9}),
    ("stl", {"period": 7, "seasonal": 4}), ("stl", {"robust": 1}), ("stl", {"robust": "false"}), ("tv", {"n_iter": 0}),
    ("whittaker", {"order": 0}), ("lowpass_fft", {"cutoff_ratio": -1}), ("bilateral", {"sigma_r": 0}),
    ("beta", {"eps": 0}), ("beta", {"beta": 2.1}), ("kalman", {"process_var": 0}), ("kalman", {"measurement_var": "auto"}),
    ("bilateral", {"sigma_s": 1e308}), ("gaussian", {"sigma": 1e308}), ("ssa", {"components": 0}), ("ssa", {"components": 1.5}),
    ("butterworth", {"cutoff": 0}), ("butterworth", {"cutoff": 1.0}), ("butterworth", {"cutoff": [0.8, 0.2]}),
    ("butterworth", {"btype": "typo"}), ("butterworth", {"btype": "stop"}), ("butterworth", {"btype": False}),
    ("butterworth", {"btype": "bandpass", "cutoff": 0.2}), ("butterworth", {"btype": "lowpass", "cutoff": [0.1, 0.3]}),
    ("emd", {"keep_imfs": [0, 0]}), ("emd", {"drop_imfs": [False]}), ("emd", {"keep_imfs": "1, 2.1"}),
    ("emd", {"drop_imfs": []}), ("emd", {"keep_imfs": 0, "drop_imfs": 1}),
], ids=str)
def test_impossible_settings_are_refused(method, wrong):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": method, "params": wrong, **LATER_BARS})
    frame = pd.DataFrame({"close": [1.0, 3.0, 2.0, 4.0]})
    with pytest.raises(DenoiseParameterError):
        apply_denoise(frame, {"method": method, "params": wrong, **LATER_BARS})
    assert list(frame) == ["close"]


def _limited():
    return [(row["method"], p["name"]) for row in get_denoise_methods_data()["methods"] for p in row["params"] if "maximum" in p]


@pytest.mark.parametrize(("method", "name"), _limited())
def test_settings_that_would_take_forever_are_refused(method, name):
    most = next(row["maximum"] for row in _parameters(method) if row["name"] == name)
    with pytest.raises(DenoiseParameterError, match=name):
        normalize_denoise_spec({"method": method, name: most + 1, **LATER_BARS})


def test_whole_numbers_and_shares_may_be_texts():
    given = {"window": "1e1", "components": "0.9"}
    assert normalize_denoise_spec({"method": "ssa", "params": given, **LATER_BARS})["params"] == {"window": 10, "components": 0.9}
    assert given["window"] == "1e1"
    assert denoise_series(pd.Series([1.0, 20.0, 30.0]), "sma", {"window": "2.0"}).tolist() == [1.0, 10.5, 25.0]


def test_a_pair_of_cutoffs_is_a_band():
    for more in ({}, {"btype": "BP"}):
        spec = normalize_denoise_spec({"method": "butterworth", "params": {"cutoff": [0.1, 0.3], **more}})
        assert spec["params"]["btype"] == "bandpass"


@pytest.mark.parametrize(("method", "name"), [
    ("stl", "component"), ("gaussian", "mode"), ("savgol", "mode"), ("wavelet", "mode"), ("wavelet_packet", "mode"),
])
def test_choices_are_published_and_checked(method, name):
    row = next(row for row in _parameters(method) if row["name"] == name)
    assert row["default"] in row["choices"]
    for choice in row["choices"]:
        assert normalize_denoise_spec({"method": method, name: choice.upper(), **LATER_BARS})["params"][name] == choice
    for wrong in (False, ["trend"], "mistyped"):
        with pytest.raises(DenoiseParameterError, match=name):
            denoise_series(pd.Series([1.0]), method, {name: wrong}, "zero_phase")


@pytest.mark.parametrize("wavelet", ["morl", "nonexistent", None])
def test_a_wavelet_has_to_exist(wavelet):
    for method in ("wavelet", "wavelet_packet"):
        with pytest.raises(DenoiseParameterError, match="discrete"):
            denoise_series(pd.Series(np.arange(64.0)), method, {"wavelet": wavelet}, "zero_phase")


@pytest.mark.parametrize("setting", [
    {"when": "typo"}, {"columns": []}, {"columns": ", "}, {"columns": ["open", ""]}, {"columns": False},
    {"suffix": " "}, {"keep_original": "nope"}, {"keep_original": 2}, {"params": [1]},
], ids=str)
def test_what_goes_in_and_out_is_checked_as_well(setting):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": "ema", **setting})


@pytest.mark.parametrize("given", [{"params": {"order": 5}}, {"order": 5}, {}])
def test_a_removed_filter_names_its_replacement_whatever_its_settings_were(given):
    """With settings, the answer was that rls takes none."""
    with pytest.raises(ValueError, match="The filter rls was removed; use kalman."):
        normalize_denoise_spec({"method": "rls", **given})


@pytest.mark.parametrize(("method", "wrong", "most"), [
    ("hp", {"lamb": 1e12}, "lamb <= 6.25e.11"), ("l1_trend", {"lamb": 1e12}, "lamb <= 6.25e.11"),
    ("whittaker", {"lamb": 1e4, "order": 16}, "lamb <= 2.33e.03 at order 16"),
])
def test_curves_that_are_too_stiff_for_exact_numbers_are_refused(method, wrong, most):
    """whittaker answered up to 1e18 with success."""
    with pytest.raises(DenoiseParameterError, match=most):
        normalize_denoise_spec({"method": method, **wrong, **LATER_BARS})


def test_stl_needs_a_period():
    with pytest.raises(DenoiseParameterError, match="a whole number of at least 2, the length of the repeating pattern"):
        denoise_series(pd.Series(np.arange(60.0)), "stl", {}, "zero_phase")


def test_settings_beside_a_spec_are_sorted_into_it():
    """The command line and the Web API pass them as texts in one list."""
    given = {"keep_original": "true", "columns": "close,high", "span": "24"}
    assert api.split_denoise_companion_params(given) == ({"keep_original": "true", "columns": "close,high"}, {"span": "24"})
    helpers = {
        "coerce_scalar": lambda value: {"true": True, "false": False}.get(value, value),
        "normalize_columns": lambda value: value.split(","),
    }
    spec = api.apply_denoise_companion_params(
        {"method": "ema", "params": {"span": 10}}, given, merge=lambda old, new: {**old, **new}, **helpers,
    )
    assert spec == {"method": "ema", "params": {"span": "24"}, "keep_original": True, "columns": ["close", "high"]}
    with pytest.raises(ValueError, match="keep_original must be true or false"):
        api.normalize_denoise_pipeline_values({"keep_original": "maybe"}, **helpers)
