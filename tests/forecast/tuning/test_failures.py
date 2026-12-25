"""Forecasts that fail during a search for better settings."""

from __future__ import annotations

import pytest

from tests.forecast.backtests._market import hourly, rising

from ._growth import Growth, registered, row_of, tune

pytest.importorskip("optuna")
RATES = {"rate": [0.0005, 0.001, 0.002]}
# The last bars that the forecasts of the search and of the check see, with 20 test points.
IN_THE_SEARCH, IN_THE_CHECK = range(1_259, 1_368, 12), range(1_379, 1_488, 12)


@pytest.fixture(autouse=True)
def growth():
    yield from registered()


def _fails_at(monkeypatch, market, *bars, only_default=False):
    """Let growth fail if one of these bars is the last one that it sees."""
    prices = set(market.brokers["H1"].bars["close"].iloc[list(bars)])
    usual = Growth.forecast

    def forecast(self, series, horizon, seasonality, params, exog_future=None, **kwargs):
        if series.iloc[-1] in prices and not (only_default and params):
            raise ValueError("no convergence")
        return usual(self, series, horizon, seasonality, params, exog_future, **kwargs)

    monkeypatch.setattr(Growth, "forecast", forecast)


@pytest.mark.parametrize("bar", [IN_THE_SEARCH[3], IN_THE_CHECK[3]])
def test_a_failed_forecast_does_not_replace_the_default_settings(monkeypatch, bar):
    # Prices wander, so the last one is the best forecast, and that is what growth does without a rate.
    _fails_at(monkeypatch, hourly(monkeypatch), bar, only_default=True)
    answer = tune(search_space=RATES)
    assert (answer["status"], answer["recommendation"]["settings"]) == ("complete", "default")
    [warning] = answer["warnings"]
    assert warning.startswith("1 of 20 forecasts with the default settings of growth failed. First problem: ")
    assert warning.endswith("no convergence")
    default = row_of(answer, "default")
    assert default["verdict"] != "failed" and "error" not in default
    # The others are still compared with the default settings, at the test points where both worked.
    assert row_of(answer, "rate=0.0005")["error_vs_default_pct"] > 0


def test_better_settings_are_found_although_the_default_ones_fail_once(monkeypatch):
    _fails_at(monkeypatch, rising(monkeypatch), IN_THE_CHECK[3], only_default=True)
    choice = tune(search_space=RATES)["recommendation"]
    assert (choice["settings"], choice["params"]) == ("tuned", {"rate": 0.001})
    assert "% smaller at 9 later test points than with the default settings" in choice["explanation"]


def test_the_answer_counts_only_the_test_points_at_which_the_default_settings_worked(monkeypatch):
    usual = Growth.forecast

    def grows_by_default(self, series, horizon, seasonality, params, exog_future=None, **kwargs):
        return usual(self, series, horizon, seasonality, {"rate": 0.001, **params}, exog_future, **kwargs)

    monkeypatch.setattr(Growth, "forecast", grows_by_default)
    _fails_at(monkeypatch, rising(monkeypatch), IN_THE_CHECK[3], only_default=True)
    choice = tune(search_space={"rate": [0.002]})["recommendation"]
    assert (choice["settings"], choice["beats_benchmark"]) == ("default", True)
    assert choice["explanation"].startswith("At the same 9 test points, the errors of growth were 9")


def test_a_test_point_at_which_all_settings_fail_does_not_end_the_search(monkeypatch):
    _fails_at(monkeypatch, rising(monkeypatch), IN_THE_CHECK[3])
    answer = tune(search_space=RATES, detail="full")
    assert (answer["success"], answer["status"], answer["recommendation"]["settings"]) == (True, "complete", "default")
    failed = row_of(answer, "rate=0.001")
    assert (failed["rank"], failed["verdict"]) == (None, "failed")
    assert failed["error"].endswith("no convergence")


def test_default_settings_that_fail_often_are_not_used(monkeypatch):
    _fails_at(monkeypatch, rising(monkeypatch), *IN_THE_SEARCH[:2], IN_THE_CHECK[0], only_default=True)
    answer = tune(search_space=RATES)
    choice = answer["recommendation"]
    assert (choice["params"], choice["beats_benchmark"]) == ({"rate": 0.001}, True)
    assert "growth fails too often with its default settings." in choice["explanation"]
    default = row_of(answer, "default")
    assert (default["verdict"], default["rank"]) == ("failed", None)
    assert default["error"].endswith("no convergence")


def test_a_method_that_needs_a_setting_can_be_tuned(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "needs_a_rate", True)
    answer = tune(search_space=RATES)
    assert answer["recommendation"]["params"] == {"rate": 0.001}
    assert "growth needs a rate." in row_of(answer, "default")["error"]


def test_settings_that_fail_later_on_are_not_recommended(monkeypatch):
    market = rising(monkeypatch)
    # Between the last test point of the search and the first one of the check.
    level = market.brokers["H1"].bars["close"].iloc[1_373]
    usual = Growth.forecast

    def fails_at_high_prices(self, series, horizon, seasonality, params, exog_future=None, **kwargs):
        if params and series.iloc[-1] > level:
            raise ValueError("The price is too high.")
        return usual(self, series, horizon, seasonality, params, exog_future, **kwargs)

    monkeypatch.setattr(Growth, "forecast", fails_at_high_prices)
    answer = tune(search_space=RATES, detail="full")
    explanation = answer["recommendation"]["explanation"]
    assert explanation.endswith("Keep the default settings of growth, because the others failed at one of the later test points.")
    failed = row_of(answer, "rate=0.001")
    assert (failed["rank"], failed["verdict"]) == (None, "failed")
    assert failed["error"].endswith("The price is too high.")
    assert failed["tuning_avg_rmse"] < row_of(answer, "default")["tuning_avg_rmse"]


def test_settings_that_fail_are_counted_and_the_search_goes_on(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "highest_rate", 0.0015)
    answer = tune(search_space={"rate": [0.001, 0.002, 0.003]})
    assert answer["status"] == "complete"
    assert answer["recommendation"]["params"] == {"rate": 0.001}
    assert "2 of 3 tried settings of growth failed, such as rate=0.002: " in answer["warnings"][0]
    assert "The rate is too high." in answer["warnings"][0]
    explanation = tune(search_space={"rate": [0.002, 0.003]})["recommendation"]["explanation"]
    assert explanation.endswith("Keep the default settings of growth, because no others made usable forecasts.")


def test_a_method_without_working_settings_does_not_stop_the_others(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "needs_a_rate", True)
    monkeypatch.setattr(Growth, "highest_rate", 0.0)
    answer = tune(methods=["growth", "ses"], search_space={"growth": RATES}, steps=10)
    assert (answer["success"], answer["status"], answer["params_per_method"]) == (True, "partial", {"ses": {}})

    answer = tune(search_space=RATES, steps=10)
    assert (answer["success"], answer["error_code"]) == (False, "forecast_tuning_no_successful_settings")
    assert "growth needs a rate." in answer["error"]
    assert "recommendation" not in answer


def test_a_short_history_is_mentioned_as_in_a_backtest(monkeypatch):
    market = hourly(monkeypatch, 400)
    warnings = tune(methods=["theta", "ses"], search_space=None, n_trials=1, steps=20, spacing=None)["warnings"]
    assert warnings == market.test(methods=["theta", "ses"], steps=20)["warnings"]
    assert warnings[0].startswith("Some forecasts used less history than recommended: ")
