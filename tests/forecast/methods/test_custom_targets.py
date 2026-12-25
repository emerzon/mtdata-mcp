"""Forecasts of something else than the price: a column of the bars, an indicator, or a change of either."""

import numpy as np
import pytest

from tests.forecast.methods._bars import hourly, random_walk

CHANGES = ["return", "log_return", "pct", "pct_change", "diff"]


@pytest.mark.parametrize("transform", CHANGES)
def test_methods_know_that_a_change_says_nothing_about_the_next_one(ask, forecast, transform):
    # The price rises by 0.5 in every hour, and by 2 more in the last one.
    closes = 100 + 0.5 * np.arange(400) + 2.0 * (np.arange(400) == 399)
    target = {"column": "close", "transform": transform}
    # It used to repeat the last change, as if it were a price.
    np.testing.assert_array_equal(forecast(hourly(closes), "naive", target_spec=target), 0)
    average = forecast(hourly(closes), "drift", target_spec=target)
    assert np.ptp(average) == 0
    if transform == "diff":
        np.testing.assert_allclose(average, (0.5 * 398 + 2.5) / 399)
    # These two refused every change below zero.
    walk = hourly(random_walk())
    assert abs(forecast(walk, "analog", target_spec=target)).max() < 1
    np.testing.assert_array_equal(forecast(walk, "mc_gbm", target_spec=target), 0)
    members = ask(walk, method="ensemble", target_spec=target)["ensemble"]["components"]
    np.testing.assert_array_equal(members["naive"], 0)


@pytest.mark.parametrize("settings, method", [
    ({}, "ensemble"), ({"quantity": "return"}, "ensemble"), ({"target_spec": {"column": "tick_volume"}}, "theta"),
    ({"target_spec": {"column": "tick_volume"}, "method": "ensemble"}, "ensemble"),
])
def test_other_targets_than_prices_and_returns_have_their_own_default(ask, settings, method):
    # Volume can be forecast, and the last value is a poor member of an average there.
    answer = ask(hourly(random_walk(), volume=np.linspace(400, 800, 400)), **settings)
    assert answer["method"] == method


def test_changes_over_several_bars_overlap_and_are_no_returns(forecast):
    bars = hourly(random_walk())
    target = {"column": "close", "transform": "log_return", "k": 3}
    last = np.log(bars["close"].iloc[-1] / bars["close"].iloc[-4])
    np.testing.assert_allclose(forecast(bars, "naive", target_spec=target), last)


def test_the_target_decides_what_a_method_sees_and_not_the_quantity(ask):
    bars = hourly(random_walk(), volume=np.linspace(400, 800, 400))
    answer = ask(bars, method="ensemble", quantity="return", target_spec={"column": "tick_volume", "transform": "none"})
    # naive forecast a volume of 0.
    assert set(answer["ensemble"]["components"]["naive"]) == {800.0}


@pytest.mark.parametrize("target", [{"column": "close", "transform": "log_return"}, {"column": "tick_volume"}])
def test_a_range_without_any_width_is_not_shown(ask, target):
    # Zero is all that this model says about returns, and the volume never changed.
    answer = ask(hourly(random_walk()), method="sf_naive", target_spec=target, ci_alpha=0.1)
    assert answer["ci_status"] == "unavailable"
    assert answer["warnings"] == ["The range of sf_naive has no width, as if the forecast were certain, so it is not shown."]
    assert not {"lower", "upper"} & set(answer["forecast"][0])


def test_analog_gives_a_change_in_percent_only_if_changes_add_up(ask):
    bars = hourly(random_walk(600))
    for transform, shown in {"log_return": True, "return": False, "diff": False, "none": True}.items():
        matches = ask(bars, method="analog", target_spec={"column": "close", "transform": transform})["best_matches"]
        assert all(("change_after_pct" in match) is shown for match in matches)
