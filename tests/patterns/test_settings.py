"""Settings of a request. What a mode does not know or cannot read is an error before any bar is loaded."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtdata.core.patterns_settings import MODES, apply_settings, read_settings

CHART_KEYS = {"swing_atr", "tolerance_atr", "min_height_atr", "native_multiscale", "scan_historical"}


@pytest.fixture
def refused(market):
    """The answer to a request with settings that must fail before the terminal is asked for bars."""
    market = market("2026-12-22 15:30:20", ("H1", 60))

    def _refused(mode, config, **request):
        answer = market.detect(mode=mode, config=config, **request)
        assert market.reads == []
        assert answer["success"] is False
        return answer

    return _refused


# ── Names ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", MODES)
def test_an_unknown_name_is_an_error_that_lists_the_valid_ones(refused, mode):
    answer = refused(mode, {"swing_artr": 3})

    assert answer["error_code"] == "unknown_config_key" and answer["unknown_keys"] == ["swing_artr"]
    assert ("swing_atr" in answer["valid_keys"]) is (mode in ("classic", "harmonic", "elliott"))
    assert ("Close matches: swing_artr: swing_atr" in answer["error"]) is ("swing_atr" in answer["valid_keys"])


@pytest.mark.parametrize("mode, key", [
    ("candlestick", "use_volume_confirmation"), ("classic", "min_r2"), ("classic", "calibrate_confidence"),
    ("classic", "ensemble_weights"), ("classic", "max_bars"), ("classic", "max_pattern_age_bars"),
    ("elliott", "scale_mode"), ("elliott", "min_prominence_pct"), ("elliott", "max_scan_timeframes"),
    ("harmonic", "min_confidence"), ("fractal", "include_stale_levels"),
])
def test_settings_that_are_gone_are_refused(refused, mode, key):
    assert refused(mode, {key: 1})["unknown_keys"] == [key]


def test_a_scan_of_all_modes_refuses_what_none_of_them_knows(refused):
    """Such a scan once reported some of its modes as failed, and the others as if nothing were wrong."""
    answer = refused("all", {"breakout_basiz": "high_low"})
    nested = refused("all", {"harmonic": {"tolerance_atr": 1}})

    assert answer["unknown_keys"] == ["breakout_basiz"]
    assert {*MODES, *CHART_KEYS, "breakout_basis", "ratio_tolerance"} <= set(answer["valid_keys"])
    assert nested["unknown_keys"] == ["tolerance_atr"] and nested["error"].startswith("Unknown config.harmonic key(s)")
    assert "harmonic must hold the settings of this mode, got 'wide'" in refused("all", {"harmonic": "wide"})["error"]


@pytest.mark.parametrize("key", [
    "volume_profile", "volume_profile_max_ticks", "scan_timeframes", "stock_bars_left",
])
def test_a_scan_of_all_modes_refuses_what_only_a_single_mode_does(refused, key):
    """A volume profile was accepted there and never computed."""
    assert refused("all", {key: 5})["unknown_keys"] == [key]


# ── Values ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode, config, problem", [
    ("classic", {"swing_atr": -1}, "swing_atr must be a number above 0, got -1.0"),
    ("classic", {"swing_atr": "wide"}, "swing_atr cannot be 'wide'"),
    ("classic", {"tolerance_atr": float("nan")}, "tolerance_atr cannot be nan"),
    ("classic", {"tolerance_atr": 2.0}, "tolerance_atr must be less than half of swing_atr (3), got 2"),
    ("classic", {"max_pattern_span_bars": 0}, "max_pattern_span_bars must be between 1 and 1,500, got 0"),
    ("classic", {"max_pattern_span_bars": 1.3}, "max_pattern_span_bars cannot be 1.3"),
    ("classic", {"scan_historical": 2}, "scan_historical cannot be 2"),
    ("classic", {"native_multiscale": "maybe"}, "native_multiscale must be a boolean"),
    ("classic", {"native_scale_factors": [1, -2]}, "native_scale_factors must contain numbers from 0.3 to 3"),
    ("classic", {"native_scales": "1,5"}, "native_scales must contain numbers from 0.3 to 3"),
    ("classic", {"stock_bars_left": 1.5}, "stock_bars_left must be a positive integer"),
    ("harmonic", {"ratio_tolerance": 9}, "ratio_tolerance must be at least 0 and below 1, got 9.0"),
    ("harmonic", {"ratio_tolerance": True}, "ratio_tolerance cannot be True"),
    ("harmonic", {"pattern_types": ["gartley", "dragon"]}, "pattern_types must name some of"),
    ("elliott", {"swing_atr": 0}, "swing_atr must be a number above 0, got 0.0"),
    ("elliott", {"pattern_types": "impulse,zigzag"}, "pattern_types must be impulse, correction or both, got zigzag"),
    ("elliott", {"max_pattern_span_bars": 10**9}, "max_pattern_span_bars must be between 1 and 1,500, got 1,000,000,000"),
    ("elliott", {"scan_timeframes": "H1,HOUR"}, "Invalid timeframe: HOUR"),
    ("elliott", {"scan_timeframes": []}, "Invalid timeframe: none"),
    ("fractal", {"right_bars": "2.00000000000000001"}, "right_bars cannot be '2.00000000000000001'"),
    ("fractal", {"breakout_basis": "intrabar"}, "breakout_basis must be 'close' or 'high_low', got 'intrabar'"),
    ("fractal", {"volume_profile": "maybe"}, "volume_profile must be true or false, got 'maybe'"),
    ("fractal", {"volume_profile_source": "tape"}, "volume_profile_source must be auto, ticks or m1_bars, got 'tape'"),
    ("fractal", {"volume_profile_tolerance_points": 0}, "volume_profile_tolerance_points must be a number above 0, got 0"),
    ("fractal", {"volume_profile_max_ticks": "many"}, "volume_profile_max_ticks must be an integer >= 1 and <= 200000"),
    ("fractal", {"volume_profile_max_tick_window_days": 2.5}, "volume_profile_max_tick_window_days must be an integer"),
])
def test_a_value_without_sense_is_an_error_and_not_a_default(refused, mode, config, problem):
    """Many of them once switched a detector off or fell back to the default without a word."""
    alone = refused(mode, config)
    assert alone["error"].startswith(f"Invalid {mode} config: {problem}")
    assert alone["error_code"] == "invalid_input"

    if not any(name.startswith(("volume_profile", "scan_timeframes", "stock_bars")) for name in config):
        assert refused("all", {mode: config})["error"] == alone["error"]


def test_a_timeframe_leaves_nothing_to_scan(refused):
    answer = refused("elliott", {"scan_timeframes": ["H4"]}, timeframe="H1")

    assert answer["error"] == "Pass either timeframe or config.scan_timeframes, not both."


# ── Which mode gets what ─────────────────────────────────────────────────


def test_a_setting_belongs_to_every_mode_that_knows_it():
    settings = read_settings("all", {"swing_atr": 5, "elliott": {"swing_atr": 2, "max_pattern_span_bars": 43}})

    assert {mode: settings[mode].detector.swing_atr for mode in ("classic", "harmonic", "elliott")} == {
        "classic": 5.0, "harmonic": 5.0, "elliott": 2.0,
    }
    assert settings["elliott"].detector.max_pattern_span_bars == 43
    assert settings["classic"].detector.max_pattern_span_bars == 250


def test_one_mode_can_repair_what_would_be_wrong_for_it():
    """The nested value counts, whichever comes first."""
    for config in ({"swing_atr": 1, "classic": {"swing_atr": 4}}, {"classic": {"swing_atr": 4}, "swing_atr": 1}):
        assert read_settings("all", config)["classic"].detector.swing_atr == 4.0


def test_settings_of_the_tool_itself_are_kept_apart():
    settings = read_settings("classic", {"native_multiscale": True, "tolerance_atr": 0.4})["classic"]

    assert settings.options == {"native_multiscale": True} and settings.detector.tolerance_atr == 0.4


@pytest.mark.parametrize("default, value, read", [
    (0.5, 0.8, 0.8), (0.5, "0.8", 0.8), (5, "10", 10), (False, "yes", True), (True, "off", False), (True, 0, False),
    (["a"], "impulse,correction", ["impulse", "correction"]), (["a"], "one; two,", ["one", "two"]), (["a"], ("b", "c"), ["b", "c"]),
    (["a"], "b", ["b"]), ("close", "high_low", "high_low"),
])
def test_values_take_the_type_of_the_default(default, value, read):
    """The command line sends texts."""
    target = SimpleNamespace(setting=default)

    assert apply_settings(target, {"setting": value}) == []
    assert target.setting == read and type(target.setting) is type(read)


def test_values_that_cannot_be_read_change_nothing():
    target = SimpleNamespace(size=1.5, flag=True)

    assert apply_settings(target, {"size": "wide", "flag": "maybe", "other": 1}) == ["size", "flag", "other"]
    assert (target.size, target.flag) == (1.5, True) and not hasattr(target, "other")
