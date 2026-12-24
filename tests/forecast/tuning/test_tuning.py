"""Better settings count only if they also forecast better later on."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.forecast.forecast import forecast
from mtdata.forecast.requests import (
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
)
from tests.forecast.backtests._market import (
    HOUR,
    Market,
    at,
    bars_from,
    hourly,
    random_walk,
    rising,
)

from ._growth import Growth, registered, tune

pytest.importorskip("optuna")
RATES = {"rate": [0.0005, 0.001, 0.002]}


@pytest.fixture(autouse=True)
def growth():
    yield from registered()


def _row(answer, settings):
    return next(row for row in answer["ranked_settings"] if row["settings"] == settings)


def test_the_best_setting_is_found_checked_later_and_recommended(monkeypatch):
    rising(monkeypatch)
    answer = tune(detail="full", steps=None)
    choice = answer["recommendation"]
    # The market gains 0.1% in every bar.
    assert choice["params"]["rate"] == pytest.approx(0.001, rel=0.1)
    assert (choice["method"], choice["settings"], choice["beats_benchmark"]) == ("growth", "tuned", True)
    assert "smaller with these settings than with the default ones. Chance rarely explains that" in choice["explanation"]
    assert "The errors were also 9" in choice["explanation"]

    best, default = answer["ranked_settings"][0], _row(answer, "default")
    assert (best["rank"], best["verdict"], default["verdict"]) == (1, "better", "same_as_benchmark")
    assert best["error_vs_default_pct"] == best["error_vs_benchmark_pct"] < -80
    assert best["p_value_vs_default"] < 0.001
    # Five settings are checked next to the default ones, and all that were tried are listed.
    assert len(answer["ranked_settings"]) == 6
    assert len(answer["tried_settings"]) == answer["tuning_plan"]["settings_tried"]["growth"] + 1 <= 21
    errors = [row["tuning_avg_rmse"] for row in answer["tried_settings"]]
    assert errors == sorted(errors)

    plan, window = answer["tuning_plan"], answer["analysis_time_window"]
    assert (plan["tuning_points"], plan["check_points"], plan["spacing_bars"]) == (50, 50, 12)
    assert plan["chosen_automatically"] == ["lookback", "steps", "spacing"]
    # 100 test points of 12 bars end with the newest bar. The check follows the search.
    assert (window["tuning_start"], window["tuning_end"]) == (at(300), at(899))
    assert (window["check_start"], window["check_end"]) == (at(900), at(1_499))
    assert answer["ranked_by"] == "avg_rmse"
    assert answer["units"]["avg_rmse"] == answer["units"]["tuning_avg_rmse"] == "price"


def test_the_recommended_settings_work_in_forecasts_and_backtests(monkeypatch):
    market = rising(monkeypatch)
    answer = tune(methods=["growth", "ses"], search_space={"growth": RATES, "ses": {"alpha": [0.2, 0.9]}})
    params = answer["params_per_method"]
    assert params["growth"] == {"rate": 0.001}
    tested = market.test(methods=list(params), params_per_method=params, steps=5)
    assert tested["ranked_methods"][0]["method"] == "growth"
    bars = market.brokers["H1"].bars
    live = forecast(symbol="TEST", timeframe="H1", method="growth", horizon=2, params=params["growth"], prefetched_df=bars)
    assert live["forecast_price"][0] == pytest.approx(bars["close"].iloc[-1] * np.exp(0.001), rel=1e-9)


def test_the_search_does_not_see_the_prices_of_the_check(monkeypatch):
    calm = random_walk(1_500, seed=4)
    other = np.concatenate([calm[:900], calm[899] * np.exp(np.cumsum(np.full(600, 0.004)))])
    answers = []
    for closes in (calm, other):
        Market(monkeypatch, H1=bars_from(closes))
        answers.append(tune(detail="full", steps=None, n_trials=5))
    assert answers[0]["tried_settings"] == answers[1]["tried_settings"]
    # Only later prices tell which of the settings that seemed good are.
    first, second = (_row(answer, "default")["avg_rmse"] for answer in answers)
    assert second > 5 * first
    assert answers[0]["recommendation"]["settings"] == "default"


def test_default_settings_stay_unless_others_are_much_better(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "PARAMS", [*Growth.PARAMS, {"name": "extra", "type": "float", "description": "Added to the rate."}])
    usual = Growth.forecast

    def nearly_right(self, series, horizon, seasonality, params, exog_future=None, **kwargs):
        rate = 0.001 + 0.000001 * float(params.get("extra", 0.0))
        return usual(self, series, horizon, seasonality, {"rate": rate}, exog_future, **kwargs)

    monkeypatch.setattr(Growth, "forecast", nearly_right)
    answer = tune(methods=["growth"], search_space={"extra": [-2, -1, 1, 2]})
    choice = answer["recommendation"]
    assert (choice["settings"], choice["params"], choice["beats_benchmark"]) == ("default", {}, True)
    assert "Keep the default settings of growth, because the best of 4 others" in choice["explanation"]
    assert "The errors were 9" in choice["explanation"]
    assert all(-1 < row["error_vs_default_pct"] < 1 for row in answer["ranked_settings"] if row["settings"] != "default")


def test_a_lead_that_luck_can_explain_does_not_replace_the_default_settings(monkeypatch):
    # Prices wander, but happen to rise a little during the check, which are the last 120 bars.
    steps = np.random.default_rng(0).normal(0.0, 0.002, 1_500)
    steps[-120:] += 0.0003 - steps[-120:].mean()
    Market(monkeypatch, H1=bars_from(100.0 * np.exp(np.cumsum(steps))))
    answer = tune(search_space={"rate": [0.0003, 0.0004]})
    best = min((row for row in answer["ranked_settings"] if row["settings"] != "default"), key=lambda row: row["avg_rmse"])
    assert best["error_vs_default_pct"] < -1
    assert best["p_value_vs_default"] > 0.05
    choice = answer["recommendation"]
    assert (choice["settings"], choice["params"]) == ("default", {})
    assert f"({best['settings']}) made only {-best['error_vs_default_pct']:g}% smaller errors" in choice["explanation"]
    assert "and luck can explain that (p-value 0." in choice["explanation"]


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
    assert answer["recommendation"]["explanation"].startswith("Keep the default settings of growth, because no others")
    failed = _row(answer, "rate=0.001")
    assert (failed["rank"], failed["verdict"]) == (None, "failed")
    assert failed["error"].endswith("The price is too high.")
    assert failed["tuning_avg_rmse"] < _row(answer, "default")["tuning_avg_rmse"]


def test_without_a_direction_nothing_beats_the_last_price(monkeypatch):
    hourly(monkeypatch)
    choice = tune()["recommendation"]
    assert (choice["settings"], choice["beats_benchmark"]) == ("default", False)
    assert choice["explanation"].endswith("This is the benchmark itself.")


def test_a_lead_must_be_larger_if_many_settings_are_checked(monkeypatch):
    # With one setting, this lead is convincing. As the best of many, it is not.
    steps = np.random.default_rng(2).normal(0.0, 0.002, 1_500)
    steps[-120:] += 0.00035 - steps[-120:].mean()
    Market(monkeypatch, H1=bars_from(100.0 * np.exp(np.cumsum(steps))))
    alone = tune(search_space={"rate": [0.0003]})
    assert alone["recommendation"]["settings"] == "tuned"
    many = tune(methods=["growth", "ses"], search_space={"growth": {"rate": [0.0003]}, "ses": {"alpha": [0.1, 0.3, 0.5, 0.7]}})
    assert many["params_per_method"]["growth"] == {}
    assert _row(many, "rate=0.0003")["p_value_vs_default"] == pytest.approx(5 * _row(alone, "rate=0.0003")["p_value_vs_default"], abs=0.001)


def test_better_settings_can_still_be_worse_than_the_benchmark(monkeypatch):
    hourly(monkeypatch)
    choice = tune(methods=["seasonal_naive"], search_space={"seasonality": [2]}, steps=60)["recommendation"]
    assert (choice["settings"], choice["beats_benchmark"]) == ("tuned", False)
    assert "But seasonal_naive was still worse than assuming that the price stays where it is" in choice["explanation"]


def test_a_single_other_setting_is_not_called_the_best(monkeypatch):
    hourly(monkeypatch)
    explanation = tune(methods=["holt"])["recommendation"]["explanation"]
    assert explanation.startswith("Keep the default settings of holt, because the other choice")


def test_a_method_without_settings_is_only_compared_with_the_benchmark(monkeypatch):
    hourly(monkeypatch)
    answer = tune(methods=["drift"])
    assert answer["recommendation"]["explanation"] == (
        "drift has no settings to tune. It was not reliably better than assuming that the price stays where it is, "
        "so it gives no direction worth trading."
    )
    assert answer["tuning_plan"]["settings_tried"] == {"drift": 0}


def test_settings_that_fail_are_counted_and_the_search_goes_on(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "highest_rate", 0.0015)
    answer = tune(search_space={"rate": [0.001, 0.002, 0.003]})
    assert answer["status"] == "complete"
    assert answer["recommendation"]["params"] == {"rate": 0.001}
    assert "2 of 3 tried settings of growth failed, such as rate=0.002: " in answer["warnings"][0]
    assert "The rate is too high." in answer["warnings"][0]


def test_a_method_that_fails_with_its_default_settings_can_still_be_tuned(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "needs_a_rate", True)
    answer = tune(search_space=RATES)
    choice = answer["recommendation"]
    assert (choice["params"], choice["beats_benchmark"]) == ({"rate": 0.001}, True)
    assert "growth makes no usable forecast with its default settings." in choice["explanation"]
    default = _row(answer, "default")
    assert (default["verdict"], default["rank"]) == ("failed", None)
    assert "growth needs a rate." in default["error"]


def test_a_method_without_working_settings_does_not_stop_the_others(monkeypatch):
    rising(monkeypatch)
    monkeypatch.setattr(Growth, "needs_a_rate", True)
    monkeypatch.setattr(Growth, "highest_rate", 0.0)
    answer = tune(methods=["growth", "ses"], search_space={"growth": RATES}, steps=10)
    assert (answer["success"], answer["status"], answer["recommendation"]["method"]) == (True, "partial", "ses")

    answer = tune(search_space=RATES, steps=10)
    assert (answer["success"], answer["error_code"]) == (False, "forecast_tuning_no_successful_settings")
    assert "growth needs a rate." in answer["error"]
    assert "recommendation" not in answer


def test_the_time_limit_ends_the_search_but_not_the_check(monkeypatch):
    rising(monkeypatch)
    answer = tune(max_search_time_seconds=1e-6)
    assert "The time limit ended the search for growth after 0 of at most 20 settings." in answer["warnings"]
    assert answer["success"] is True
    assert (answer["recommendation"]["settings"], answer["tuning_plan"]["settings_tried"]) == ("default", {"growth": 0})
    assert "There was no time to try other settings of growth." in answer["recommendation"]["explanation"]


@pytest.mark.parametrize("settings", [{"sampler": "random"}, {"request_type": ForecastTuneGeneticRequest}])
def test_other_ways_to_search_get_the_same_check(monkeypatch, settings):
    rising(monkeypatch)
    answer = tune(**settings)
    assert answer["tuning_plan"]["sampler"] == ("random" if settings.get("sampler") else "genetic")
    assert answer["recommendation"]["params"]["rate"] == pytest.approx(0.001, rel=0.25)


def test_the_same_seed_gives_the_same_answer(monkeypatch):
    rising(monkeypatch)
    assert tune(seed=3) == tune(seed=3)


def test_the_average_error_to_minimize_can_be_chosen(monkeypatch):
    rising(monkeypatch)
    answer = tune(search_space=RATES, metric="avg_mae")
    assert answer["ranked_by"] == "avg_mae"
    assert _row(answer, "rate=0.001")["avg_mae"] < _row(answer, "default")["avg_mae"] == answer["benchmark"]["avg_mae"]
    assert tune(search_space=RATES, metric="avg_qlike")["error_code"] == "unsupported_metric"


def test_forecasts_from_prices_that_were_smoothed_with_later_ones_are_never_recommended(monkeypatch):
    rising(monkeypatch)
    answer = tune(search_space=RATES, steps=10, denoise={"method": "ema", "params": {"span": 5}, "causality": "zero_phase"})
    assert "params" not in answer["recommendation"]
    assert answer["denoise_usage"] == "research_only"


def test_prices_are_loaded_once_for_all_methods_and_settings(monkeypatch):
    market = rising(monkeypatch)
    tune(methods=["growth", "ses", "holt"], search_space=None, steps=4)
    assert len(market.requests) == 1


@pytest.mark.parametrize(("settings", "code"), [
    ({"methods": ["groth"]}, "unsupported_method"),
    ({"methods": ["growth"], "search_space": {"speed": [1]}}, "unknown_parameter"),
    ({"methods": ["growth"], "search_space": {"rate": []}}, "invalid_search_space"),
])
def test_mistakes_are_refused_before_prices_are_loaded(monkeypatch, settings, code):
    market = rising(monkeypatch)
    assert tune(**settings)["error_code"] == code
    assert market.requests == []


def test_tuning_needs_a_later_test_point(monkeypatch):
    rising(monkeypatch, 73)
    refused = tune(horizon=12, steps=None)
    assert refused["error_code"] == "forecast_tuning_insufficient_history"
    assert "at least two test points" in refused["error"]


def test_a_short_history_gives_fewer_test_points(monkeypatch):
    rising(monkeypatch, 200)
    answer = tune(search_space=RATES, steps=None)
    plan = answer["tuning_plan"]
    assert (plan["tuning_points"], plan["check_points"]) == (6, 6)
    assert any("12 test points" in text or "of 100" in text for text in answer["warnings"])


def test_volatility_methods_compete_with_the_default_method(monkeypatch):
    Market(monkeypatch, H1=bars_from(random_walk(3_000, seed=2)))
    answer = tune(methods=["ewma"], search_space={"lambda_": [0.9, 0.97]}, quantity="volatility", steps=6)
    assert (answer["ranked_by"], answer["benchmark"]["method"]) == ("avg_qlike", "adaptive")
    assert answer["tuning_plan"]["settings_tried"] == {"ewma": 2}
    assert {row["settings"].split("=")[0] for row in answer["ranked_settings"]} == {"default", "lambda_"}


def test_methods_are_chosen_automatically(monkeypatch):
    rising(monkeypatch)
    answer = tune(methods=None, n_trials=2, steps=4)
    assert set(answer["params_per_method"]) == {"fourier_ols", "holt", "ses", "theta"}
    assert answer["tuning_plan"]["settings_tried"] == {"fourier_ols": 2, "holt": 1, "ses": 2, "theta": 2}
    assert answer["tuning_plan"]["chosen_automatically"][:2] == ["methods", "search_space"]


def _hints(**settings):
    return tune(request_type=ForecastOptimizeHintsRequest, **{"search_space": RATES, **settings})


def _two_timeframes(monkeypatch):
    """Hourly prices rise steadily, and those of every four hours wander."""
    steady = 100.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.001, 0.0002, 1_500)))
    return Market(monkeypatch, H1=bars_from(steady), H4=bars_from(random_walk(1_500, seed=1), step=4 * HOUR))


def test_hints_name_the_best_timeframe_and_what_was_left_out(monkeypatch):
    _two_timeframes(monkeypatch)
    answer = _hints(timeframes=["D1", "H4", "H1"])
    choice = answer["recommendation"]
    assert (choice["timeframe"], choice["method"], choice["params"], choice["beats_benchmark"]) == ("H1", "growth", {"rate": 0.001}, True)
    assert [(row["rank"], row["timeframe"], row["settings"]) for row in answer["hints"]] == [(1, "H1", "rate=0.001"), (2, "H4", "default")]
    assert answer["status"] == "partial"
    assert any(text.startswith("D1 was left out: No data is available") for text in answer["warnings"])
    assert [row["timeframe"] for row in answer["timeframes"]] == ["H4", "H1"]
    assert answer["tuning_plan"]["combinations_ranked"] == 2
    assert _hints(timeframes=["H4", "H1"], top_n=1)["hints"] == answer["hints"][:1]


def test_hints_without_any_prices_say_why(monkeypatch):
    _two_timeframes(monkeypatch)
    answer = _hints(timeframes=["D1"])
    assert answer["error_code"] == "history_unavailable"
