"""What a search tries, and in which order."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from mtdata.forecast.backtest_engine import check_params
from mtdata.forecast.exceptions import BacktestRefused
from mtdata.forecast.forecast import forecast
from mtdata.forecast.forecast_methods import get_forecast_method_names
from mtdata.forecast.forecast_registry import (
    get_available_forecast_methods,
    is_slow_method,
)
from mtdata.forecast.series_traits import default_seasonality
from mtdata.forecast.tuning_space import (
    Choices,
    Range,
    SearchPlan,
    SettingsSearch,
    default_space,
    extremes,
    number_of_settings,
    read_search_space,
    settings_text,
)
from mtdata.forecast.volatility_catalog import VOLATILITY_METHODS
from mtdata.utils.utils import parse_kv_or_json
from tests.forecast.methods._bars import hourly, random_walk

WHOLE = Range(1, 3, whole=True)


@pytest.mark.parametrize("quantity", ["price", "volatility"])
def test_methods_know_the_settings_that_are_tried_by_default(quantity):
    pytest.importorskip("statsforecast")
    methods = VOLATILITY_METHODS if quantity == "volatility" else get_forecast_method_names()
    tunable = 0
    for method in methods:
        space = default_space(method, quantity)
        tunable += bool(space)
        for settings in extremes(space):
            check_params(method, settings, quantity)
    assert tunable > 15


def test_every_default_search_can_change_a_forecast_of_prices():
    pytest.importorskip("statsforecast")
    bars = hourly(random_walk(300))

    def ask(method, params):
        answer = forecast(symbol="TEST", timeframe="H1", method=method, horizon=3, params=params, prefetched_df=bars)
        return answer["forecast_price"]

    spaces = {method: default_space(method, "price") for method in get_available_forecast_methods() if not is_slow_method(method)}
    without_effect = [
        method for method, space in spaces.items()
        if space and not any(ask(method, settings) != ask(method, {}) for settings in extremes(space))
    ]
    assert without_effect == []
    assert sum(map(bool, spaces.values())) > 15


@pytest.mark.parametrize("timeframe", ["M15", "M30", "H1", "H2", "H3", "H4", "D1"])
def test_waves_are_tried_that_repeat_every_day_or_every_week(timeframe):
    # At even distances from 8 to 96 bars, 22 and 27 were tried on H1, but not 24.
    tried = [settings["seasonality"] for settings in SettingsSearch(default_space("fourier_ols", "price"), SearchPlan(10))]
    assert default_seasonality(timeframe) in tried


@pytest.mark.parametrize("method", ["naive", "drift", "theta", "ensemble", "ets", "sf_ets", "sf_autoets", "skt_autoets", "sf_holt"])
def test_methods_without_a_setting_worth_trying_get_no_search(method):
    assert default_space(method, "price") == {}
    assert extremes({}) == [{}]


@pytest.mark.parametrize(("given", "read"), [
    ([1, 5, "x"], Choices((1, 5, "x"))),
    ({"choices": [True, None]}, Choices((True, None))),
    ("log_r2", Choices(("log_r2",))),
    (24, Choices((24,))),
    ({"min": 1, "max": 3}, WHOLE),
    ({"min": "1", "max": "3"}, WHOLE),
    ({"type": "float", "min": 1, "max": 3}, Range(1, 3)),
    ({"min": 0.1, "max": 1}, Range(0.1, 1)),
    ({"min": 1, "max": 100, "log": True}, Range(1, 100, whole=True, log=True)),
])
def test_settings_are_read_from_lists_limits_and_single_values(given, read):
    assert read_search_space({"a": given}, ["ses", "holt"], "price") == {"ses": {"a": read}, "holt": {"a": read}}


@pytest.mark.parametrize("quantity, method, setting, limits, wanted", [
    # Only 0 and 1 were tried, and no weight between them.
    ("price", "ses", "alpha", {"min": 0, "max": 1}, Range(0, 1)),
    ("price", "ses", "alpha", {"min": 0, "max": 1, "type": "int"}, Range(0, 1, whole=True)),
    ("volatility", "ewma", "halflife", {"min": 10, "max": 200}, Range(10, 200)),
    ("price", "theta", "seasonality", {"min": 8, "max": 48}, Range(8, 48, whole=True)),
    # A whole number counts bars here, and a decimal one is a share below 1.
    ("price", "mlf_rf", "min_samples_leaf", {"min": 1, "max": 50}, Range(1, 50, whole=True)),
])
def test_whole_limits_of_a_weight_allow_the_numbers_between(quantity, method, setting, limits, wanted):
    assert read_search_space({setting: limits}, [method], quantity) == {method: {setting: wanted}}


def test_methods_that_are_not_named_keep_their_default_space():
    spaces = read_search_space({"SES": {"alpha": [0.2]}}, ["ses", "holt"], "price")
    assert spaces == {"ses": {"alpha": Choices((0.2,))}, "holt": default_space("holt", "price")}
    assert read_search_space({}, ["ses"], "price") == read_search_space(None, ["ses"], "price") == {"ses": default_space("ses", "price")}
    assert read_search_space({"ewma": {"lambda_": [0.9]}}, ["ewma"], "volatility") == {"ewma": {"lambda_": Choices((0.9,))}}


@pytest.mark.parametrize("quantity, given, methods, left", [
    ("price", {"seasonality": [12, 24]}, ["fourier_ols", "holt", "ses", "theta"], ["fourier_ols", "theta"]),
    ("price", {"alpha": [0.2], "beta": [0.1]}, ["fourier_ols", "holt", "ses", "theta"], ["holt"]),
    ("volatility", {"window": [50, 100]}, ["ewma", "yang_zhang", "garch"], ["yang_zhang"]),
    # Settings of a certain method do not concern the others.
    ("price", {"ses": {"alpha": [0.2]}}, ["ses", "theta"], ["ses", "theta"]),
])
def test_settings_that_only_some_default_methods_have_choose_among_them(quantity, given, methods, left):
    assert list(read_search_space(given, methods, quantity, automatic=True)) == left
    # Methods that somebody has named stay, and the settings that they do not have are refused later.
    assert list(read_search_space(given, methods, quantity)) == methods


@pytest.mark.parametrize("given, error, remediation", [
    ({"window_size": [16]}, r"None of the default methods \(ses, theta\) has all of these settings: window_size\.", "such as analog"),
    ({"alpha": [0.2], "seasonality": [24]}, r"settings: alpha, seasonality\.", "such as ets, holt_winters_add, holt_winters_mul"),
    ({"seasonalty": [24]}, "seasonalty: seasonality", "only keys listed in valid_keys"),
    ({"alpha": [0.2], "top_k": [50]}, "Unknown search_space key\\(s\\): top_k", "only keys listed in valid_keys"),
])
def test_settings_that_no_default_method_has_are_refused_with_advice(given, error, remediation):
    with pytest.raises(BacktestRefused) as refused:
        read_search_space(given, ["ses", "theta"], "price", automatic=True)
    assert refused.value.payload["error_code"] == "unknown_parameter"
    assert re.search(error, refused.value.payload["error"])
    assert remediation in refused.value.payload["remediation"]


def test_settings_that_only_different_methods_have_are_shown_sorted_by_method():
    methods = ["ewma", "yang_zhang", "garch"]
    with pytest.raises(BacktestRefused, match="has all of these settings: lambda_, window") as refused:
        read_search_space({"lambda_": [0.9], "window": [10, 20]}, methods, "volatility", automatic=True)
    advice = refused.value.payload["remediation"].removeprefix("Write them below the name of each method: ").removesuffix(".")
    assert json.loads(advice) == {"ewma": {"lambda_": [0.9]}, "yang_zhang": {"window": [10, 20]}}
    assert list(read_search_space(json.loads(advice), methods, "volatility", automatic=True)) == methods


@pytest.mark.parametrize(("given", "message"), [
    ([1, 2], "search_space must be an object"),
    ({"theta": {}, "ses": {}}, "search_space names theta, which is not among the methods"),
    ({"ses": [0.1]}, "search_space for ses must be an object"),
    ({"alpha": []}, "ses.alpha needs at least one value"),
    ({"alpha": {"choices": 3}}, "ses.alpha.choices must be a list"),
    ({"alpha": {"min": 0.1}}, "ses.alpha needs min and max"),
    ({"alpha": {"min": 2, "max": 1}}, "min not above max"),
    ({"alpha": {"min": 0, "max": float("nan")}}, "needs min and max as numbers"),
    ({"alpha": {"min": 0.5, "max": 2, "type": "int"}}, "ses.alpha.type must be int, with whole numbers"),
    ({"alpha": {"min": 1, "max": 2, "type": "text"}}, "ses.alpha.type must be int"),
    ({"alpha": {"min": 0, "max": 2, "log": True}}, "ses.alpha.log .* needs a min above 0"),
    ({"alpha": {"min": 1, "max": 2, "log": "perhaps"}}, "ses.alpha.log must be true or false"),
    ({"alpha": {"min": 1, "max": 2, "step": 1}}, "ses.alpha has unknown entries: step"),
])
def test_what_cannot_be_read_is_explained(given, message):
    with pytest.raises(BacktestRefused) as refused:
        read_search_space(given, ["ses"], "price")
    assert refused.value.payload["error_code"] == "invalid_search_space"
    assert re.search(message, refused.value.payload["error"])
    assert "min" in refused.value.payload["remediation"]


def test_the_longest_history_is_needed_by_the_largest_numbers_and_one_of_the_choices():
    space = {"window": Range(5, 90, whole=True), "season": Choices((1, 24)), "weight": Range(0.1, 0.9)}
    assert extremes(space) == [
        {"window": 90, "season": 1, "weight": 0.9}, {"window": 90, "season": 24, "weight": 0.9},
    ]


def test_all_settings_are_tried_if_they_are_few():
    space = {"a": WHOLE, "b": Choices(("x", "y"))}
    assert number_of_settings(space) == 6
    assert list(SettingsSearch(space, SearchPlan(trials=6))) == [{"a": a, "b": b} for a in (1, 2, 3) for b in ("x", "y")]
    assert list(SettingsSearch({}, SearchPlan(trials=6))) == []
    assert number_of_settings({"a": WHOLE, "weight": Range(0, 1)}) == np.inf


@pytest.mark.parametrize("space, trials, tried", [
    ({"w": Range(0, 1)}, 5, [0, 0.25, 0.5, 0.75, 1]),
    ({"w": Range(0.05, 1)}, 1, [0.525]),
    ({"w": Range(1, 100, log=True)}, 3, [1, 10, 100]),
    ({"w": Range(8, 48, whole=True)}, 6, [8, 16, 24, 32, 40, 48]),
    # Each value once, although three digits leave only five of them.
    ({"w": Range(0.9, 0.904)}, 50, [0.9, 0.901, 0.902, 0.903, 0.904]),
])
def test_a_single_number_is_tried_at_even_distances(space, trials, tried):
    search = SettingsSearch({**space, "fixed": Choices((2,))}, SearchPlan(trials))
    assert search.sampler is None
    settings = list(search)
    assert sorted(one["w"] for one in settings) == tried
    assert all(one["fixed"] == 2 for one in settings)


def test_the_first_tries_already_cover_the_whole_range():
    # A time limit can end the search early.
    tried = [settings["w"] for settings in SettingsSearch({"w": Range(0, 1)}, SearchPlan(33))]
    for count in (5, 10, 20):
        assert np.diff(sorted([0, *tried[:count], 1])).max() <= 0.26


@pytest.mark.parametrize("space, plan, sampler", [
    ({"a": WHOLE, "b": Range(0, 1)}, SearchPlan(20), "tpe"),
    # tpe draws ten settings at random before it learns.
    ({"a": WHOLE, "b": Range(0, 1)}, SearchPlan(10), "random"),
    ({"a": WHOLE, "b": Range(0, 1)}, SearchPlan(20, "random"), "random"),
    ({"a": Range(0, 1)}, SearchPlan(20, "genetic"), "genetic"),
    ({"a": Range(0, 1), "b": Range(4, 4, whole=True)}, SearchPlan(20), None),
    ({"a": WHOLE}, SearchPlan(20, "genetic"), None),
    ({}, SearchPlan(20), None),
])
def test_a_sampler_is_named_only_if_it_chooses(space, plan, sampler):
    assert SettingsSearch(space, plan).sampler == sampler


def _search(plan, space, error):
    """Search for the smallest error, and return all settings that were tried."""
    search, tried = SettingsSearch(space, plan), []
    for settings in search:
        tried.append(settings)
        search.learn(error(settings))
    return tried


@pytest.mark.parametrize("sampler", ["tpe", "random", "genetic"])
def test_a_long_search_stays_within_its_limits_and_repeats_with_its_seed(sampler):
    pytest.importorskip("optuna")
    space = {"n": Range(3, 40, whole=True), "w": Range(0.001, 10, log=True), "c": Choices(("x", None, [1]))}
    def error(settings):
        return None if settings["c"] == "x" else abs(settings["n"] - 20)

    tried = _search(SearchPlan(30, sampler, seed=5), space, error)
    assert len(tried) == 30
    for settings in tried:
        assert isinstance(settings["n"], int) and 3 <= settings["n"] <= 40
        assert 0.001 <= settings["w"] <= 10 and settings["w"] == float(f"{settings['w']:.3g}")
        assert settings["c"] in ("x", None, [1])
    assert tried == _search(SearchPlan(30, sampler, seed=5), space, error)
    assert tried != _search(SearchPlan(30, sampler, seed=6), space, error)


def test_small_numbers_are_tried_as_often_as_large_ones_on_a_log_scale():
    pytest.importorskip("optuna")
    tried = _search(SearchPlan(200, "random"), {"w": Range(0.001, 10, log=True)}, lambda _: 1.0)
    assert 80 <= sum(settings["w"] < 0.1 for settings in tried) <= 120


@pytest.mark.parametrize("plan", [SearchPlan(80, "tpe"), SearchPlan(80, "genetic", mutation_rate=0.3)])
def test_a_guided_search_comes_closer_and_closer(plan):
    pytest.importorskip("optuna")
    def distance(settings):
        return abs(settings["w"] - 0.7)

    tried = _search(plan, {"w": Range(0, 10), "v": Range(0, 1)}, distance)
    assert np.median([distance(one) for one in tried[-20:]]) < np.median([distance(one) for one in tried[:20]]) / 2


@pytest.mark.parametrize("settings", [
    {"seasonality": 24, "damped": False, "alpha": 0.25, "proxy": "log_r2"},
    {"lags": [1, 2, 24], "max_depth": None, "terms": 2},
    {"order": [0, 1, 1]},
])
def test_settings_are_written_the_way_params_are_given(settings):
    assert parse_kv_or_json(settings_text(settings)) == settings
    assert settings_text({}) == "default"
