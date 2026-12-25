"""The list of filters that people and the Web UI choose from."""

from typing import get_args

from mtdata.shared.schema import DenoiseMethodLiteral
from mtdata.utils.denoise import get_denoise_methods_data, list_filters


def _methods():
    return {row["method"]: row for row in get_denoise_methods_data()["methods"]}


def test_requests_accept_exactly_the_filters_that_exist():
    assert set(get_args(DenoiseMethodLiteral)) == {"none", *list_filters()} == set(_methods())


def test_every_filter_says_what_it_does_and_which_bars_it_needs():
    for name, row in _methods().items():
        assert row["available"] is True and row["description"].endswith("."), name
        modes = row["supports"]["causality"]
        assert modes in (["causal", "zero_phase"], ["zero_phase"]), name
        assert row["supports_causal"] is ("causal" in modes) is not row["requires_causality_opt_in"]
        assert row["defaults"]["causality"] == modes[0]


def test_every_setting_has_a_type_and_a_meaning():
    """sigma_r=0.5 without a unit left everybody guessing whether it meant pips, percent or deviations."""
    kinds = {
        "integer", "number", "string", "boolean", "array", "number_or_auto", "integer_or_auto", "number_or_pair",
        "integer_or_fraction",
    }
    for name, row in _methods().items():
        for setting in row["params"]:
            assert setting["type"] in kinds, (name, setting)
            assert 10 < len(setting["description"]) <= 130 and setting["description"].endswith("."), (name, setting)


def test_settings_have_the_types_and_limits_that_a_form_needs():
    settings = {name: {p["name"]: p for p in row["params"]} for name, row in _methods().items()}
    assert settings["ema"]["alpha"]["type"] == "number"
    assert settings["butterworth"]["cutoff"]["type"] == "number_or_pair"
    assert settings["wavelet"]["threshold"]["type"] == "number_or_auto"
    assert settings["emd"]["max_imfs"]["type"] == "integer_or_auto"
    assert settings["stl"]["period"]["required"] and settings["stl"]["period"]["minimum"] == 2
    assert (settings["savgol"]["window"]["minimum"], settings["savgol"]["window"]["maximum"]) == (3, 4095)
    assert "minimum" not in settings["ssa"]["components"]  # A share below 1 is fine, too.


def test_the_libraries_of_filters_are_named():
    assert {name: row["requires"] for name, row in _methods().items() if row["requires"]} == {
        "emd": "EMD-signal", "tv": "scikit-image", "wavelet": "PyWavelets", "wavelet_packet": "PyWavelets",
    }
