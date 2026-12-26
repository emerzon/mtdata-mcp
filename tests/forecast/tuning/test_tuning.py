"""Better settings count only if they also forecast better later on."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.forecast import backtest_engine
from mtdata.forecast.requests import (
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
    ForecastTuneOptunaRequest,
)
from tests.forecast.backtests._market import (
    Market,
    at,
    bars_from,
    random_walk,
    rising,
)

from ._growth import Growth, registered, row_of, tune

pytest.importorskip("optuna")
RATES = {"rate": [0.0005, 0.001, 0.002]}


@pytest.fixture(autouse=True)
def growth():
    yield from registered()


def test_the_best_setting_is_found_checked_later_and_recommended(monkeypatch):
    rising(monkeypatch)
    answer = tune(detail="full", steps=None, spacing=None)
    choice = answer["recommendation"]
    # The market gains 0.1% in every bar.
    assert choice["params"]["rate"] == pytest.approx(0.001, rel=0.1)
    assert (choice["method"], choice["settings"], choice["beats_benchmark"]) == ("growth", "tuned", True)

    best, default = answer["ranked_settings"][0], row_of(answer, "default")
    assert (best["rank"], best["verdict"], default["verdict"]) == (1, "better", "same_as_benchmark")
    assert best["error_vs_default_pct"] == best["error_vs_benchmark_pct"] < -80
    assert best["p_value_vs_default"] < 0.001
    # Five settings are checked next to the default ones, and all that were tried are listed.
    assert len(answer["ranked_settings"]) == 6
    assert len(answer["tried_settings"]) == answer["tuning_plan"]["settings_tried"]["growth"] + 1 <= 21
    errors = [row["tuning_avg_rmse"] for row in answer["tried_settings"]]
    assert errors == sorted(errors)

    plan, window = answer["tuning_plan"], answer["analysis_time_window"]
    assert (plan["tuning_points"], plan["check_points"], plan["spacing_bars"]) == (50, 50, 13)
    assert plan["chosen_automatically"] == ["lookback", "steps", "spacing"]
    # 100 test points, 13 bars apart, end with the newest bar. The check follows the search.
    assert (window["tuning_start"], window["tuning_end"]) == (at(201), at(849))
    assert (window["check_start"], window["check_end"]) == (at(851), at(1_499))
    assert answer["ranked_by"] == "avg_rmse"
    assert answer["units"] == {
        "avg_rmse": "price", "tuning_avg_rmse": "price", "error_vs_benchmark_pct": "percent", "p_value": "probability",
        "error_vs_default_pct": "percent", "p_value_vs_default": "probability",
    }


def test_the_search_does_not_see_the_prices_of_the_check(monkeypatch):
    calm = random_walk(1_500, seed=4)
    other = np.concatenate([calm[:900], calm[899] * np.exp(np.cumsum(np.full(600, 0.004)))])
    answers = []
    for closes in (calm, other):
        Market(monkeypatch, H1=bars_from(closes))
        answers.append(tune(detail="full", steps=None, n_trials=5))
    assert answers[0]["tried_settings"] == answers[1]["tried_settings"]
    # Only later prices tell which of the settings that seemed good are.
    first, second = (row_of(answer, "default")["avg_rmse"] for answer in answers)
    assert second > 5 * first
    assert answers[0]["recommendation"]["settings"] == "default"


def test_settings_that_change_nothing_are_not_checked(monkeypatch):
    rising(monkeypatch)
    # Without a rate, the price stays where it is, like with a rate of 0.
    answer = tune(search_space={"rate": [0, 0.0, 0.0005]}, detail="full")
    assert [row["settings"] for row in answer["ranked_settings"]] == ["rate=0.0005", "default"]
    assert answer["tuning_plan"]["settings_tried"] == {"growth": 3}
    explanation = tune(search_space={"rate": [0]})["recommendation"]["explanation"]
    assert explanation.endswith("Keep the default settings of growth, because the others made the same forecasts.")


def test_settings_that_forecast_alike_are_checked_once(monkeypatch):
    rising(monkeypatch)
    # The best five are all different, although two of the seven are copies.
    rows = tune(search_space={"rate": [0.001, "1e-3", 0.0011, "11e-4", 0.0009, 0.0012, 0.0008]}, detail="full")["ranked_settings"]
    assert {row["settings"] for row in rows} == {"default", *(f"rate={rate}" for rate in (0.001, 0.0011, 0.0009, 0.0012, 0.0008))}


def test_a_genetic_search_gets_the_same_check(monkeypatch):
    rising(monkeypatch)
    answer = tune(request_type=ForecastTuneGeneticRequest)
    assert answer["tuning_plan"]["sampler"] == "genetic"
    assert answer["recommendation"]["params"]["rate"] == pytest.approx(0.001, rel=0.25)


def test_the_answer_names_the_sampler_and_its_seed_if_there_is_one(monkeypatch):
    rising(monkeypatch)
    assert not {"sampler", "seed"} & set(tune()["tuning_plan"])
    two_numbers = {"seasonality": {"min": 8, "max": 96}, "terms": {"min": 1, "max": 4}}
    settings = {"methods": ["fourier_ols"], "search_space": two_numbers, "steps": 4}
    answer = tune(**settings, n_trials=12, seed=7)
    assert (answer["tuning_plan"]["sampler"], answer["tuning_plan"]["seed"]) == ("tpe", 7)
    assert answer == tune(**settings, n_trials=12, seed=7)
    # The first ten tries of tpe are random ones, so that is what fewer tries are.
    assert tune(**settings, n_trials=3)["tuning_plan"]["sampler"] == "random"


def test_the_average_error_to_minimize_can_be_chosen(monkeypatch):
    rising(monkeypatch)
    answer = tune(search_space=RATES, metric="avg_mae")
    assert answer["ranked_by"] == "avg_mae"
    assert row_of(answer, "rate=0.001")["avg_mae"] < row_of(answer, "default")["avg_mae"] == answer["benchmark"]["avg_mae"]
    assert tune(search_space=RATES, metric="avg_qlike")["error_code"] == "unsupported_metric"


def test_settings_are_recommended_with_a_filter_that_looks_ahead_too(monkeypatch):
    # Each forecast smooths only the bars that it knows, like a live one.
    rising(monkeypatch)
    answer = tune(search_space=RATES, steps=10, denoise={"method": "ema", "params": {"span": 5}, "causality": "zero_phase"})
    assert (answer["recommendation"]["method"], answer["recommendation"]["params"]) == ("growth", {"rate": 0.001})
    assert "No forecast sees prices from after its start." in answer["denoise_note"]


def test_prices_are_loaded_once_for_all_methods_and_settings(monkeypatch):
    market = rising(monkeypatch)
    tune(methods=["growth", "ses", "holt"], search_space=None, steps=4)
    assert len(market.requests) == 1


@pytest.mark.parametrize(("settings", "code"), [
    ({"methods": ["groth"]}, "unsupported_method"),
    ({"methods": ["growth"], "search_space": {"speed": [1]}}, "unknown_parameter"),
    ({"methods": ["growth"], "search_space": {"rate": []}}, "invalid_search_space"),
    ({"methods": None, "search_space": {"rate": [1]}}, "unknown_parameter"),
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


@pytest.mark.parametrize("season, points", [([6, 12], 50), ([6, 24], 10)])
def test_one_slow_setting_is_enough_for_fewer_test_points(monkeypatch, season, points):
    Market(monkeypatch, H1=bars_from(random_walk(4_000)))
    monkeypatch.setattr(backtest_engine, "forecast_volatility", lambda **_: {"success": True, "volatility_horizon": 0.01})
    answer = tune(methods=["sarima"], search_space={"seasonality": season}, quantity="volatility", steps=None)
    assert answer["tuning_plan"]["tuning_points"] == answer["tuning_plan"]["check_points"] == points


def test_methods_are_chosen_automatically(monkeypatch):
    rising(monkeypatch)
    answer = tune(methods=None, n_trials=7, steps=4)
    assert set(answer["params_per_method"]) == {"fourier_ols", "holt", "ses", "theta"}
    assert answer["tuning_plan"]["settings_tried"] == {"fourier_ols": 7, "holt": 1, "ses": 7, "theta": 0}
    assert answer["tuning_plan"]["chosen_automatically"][:2] == ["methods", "search_space"]


@pytest.mark.parametrize("request_type", [ForecastTuneOptunaRequest, ForecastOptimizeHintsRequest])
def test_own_values_are_tried_with_the_default_methods_that_have_the_setting(monkeypatch, request_type):
    rising(monkeypatch)
    answer = tune(request_type=request_type, methods=None, search_space={"seasonality": [12, 24]}, steps=4)
    assert answer["tuning_plan"]["settings_tried"] == {"fourier_ols": 2, "theta": 2}
    assert answer["warnings"][0] == "Not tuned, because they do not have every setting of search_space: holt, ses."
