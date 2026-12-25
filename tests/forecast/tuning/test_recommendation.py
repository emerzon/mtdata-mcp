"""Which method and which settings a search recommends, and how it explains that."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from mtdata.forecast.forecast import forecast
from mtdata.forecast.interface import ForecastResult
from mtdata.forecast.requests import ForecastOptimizeHintsRequest
from tests.forecast.backtests._market import (
    HOUR,
    Market,
    bars_from,
    hourly,
    random_walk,
    rising,
)

from ._growth import Growth, registered, row_of, tune

pytest.importorskip("optuna")
RATES = {"rate": [0.0005, 0.001, 0.002]}
NOTHING_BETTER = (
    "No method was reliably better than assuming that the price stays where it is, so none of them gives a direction "
    "worth trading."
)


@pytest.fixture(autouse=True)
def growth():
    yield from registered()


def test_the_recommended_settings_work_in_forecasts_and_backtests(monkeypatch):
    market = rising(monkeypatch)
    answer = tune(methods=["growth", "ses"], search_space={"growth": RATES, "ses": {"alpha": [0.2, 0.9]}})
    params = answer["params_per_method"]
    assert params["growth"] == answer["recommendation"]["params"] == {"rate": 0.001}
    tested = market.test(methods=list(params), params_per_method=params, steps=5)
    assert tested["ranked_methods"][0]["method"] == "growth"
    bars = market.brokers["H1"].bars
    live = forecast(symbol="TEST", timeframe="H1", method="growth", horizon=2, params=params["growth"], prefetched_df=bars)
    assert live["forecast_price"][0] == pytest.approx(bars["close"].iloc[-1] * np.exp(0.001), rel=1e-9)


def test_the_best_of_several_settings_comes_with_a_warning(monkeypatch):
    rising(monkeypatch)
    explanation = tune(search_space=RATES)["recommendation"]["explanation"]
    assert explanation.startswith("At the same 10 test points, the errors of growth were 9")
    assert "With rate=0.001, the errors of growth were 9" in explanation
    assert explanation.endswith("Expect less than that, because it is the best of 3 checked settings.")
    assert "Expect less" not in tune(search_space={"rate": [0.001]})["recommendation"]["explanation"]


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
    assert (choice["method"], choice["settings"], choice["params"], choice["beats_benchmark"]) == ("growth", "default", {}, True)
    assert "Keep the default settings of growth, because luck can explain why the best of 4 others" in choice["explanation"]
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
    assert choice["explanation"].endswith(
        f"Keep the default settings of growth, because luck can explain why the best of 2 others ({best['settings']}) made "
        f"{-best['error_vs_default_pct']:g}% smaller errors at 10 later test points (p-value {best['p_value_vs_default']:.2g})."
    )


def test_a_sure_lead_can_be_too_small(monkeypatch):
    rising(monkeypatch, noise=0.0)
    choice = tune(search_space={"rate": [0.000005]})["recommendation"]
    assert choice["settings"] == "default"
    assert choice["explanation"].endswith(
        "the other choice (rate=5e-06) made only 0.5% smaller errors at 10 later test points, which is too little to matter."
    )


def test_a_lead_must_be_larger_if_many_settings_are_checked(monkeypatch):
    # With one setting, this lead is convincing. As the best of many, it is not.
    steps = np.random.default_rng(2).normal(0.0, 0.002, 1_500)
    steps[-120:] += 0.00035 - steps[-120:].mean()
    Market(monkeypatch, H1=bars_from(100.0 * np.exp(np.cumsum(steps))))
    alone = tune(search_space={"rate": [0.0003]})
    assert alone["recommendation"]["settings"] == "tuned"
    many = tune(methods=["growth", "ses"], search_space={"growth": {"rate": [0.0003]}, "ses": {"alpha": [0.1, 0.3, 0.5, 0.7]}})
    assert many["params_per_method"]["growth"] == {}
    assert row_of(many, "rate=0.0003")["p_value_vs_default"] == pytest.approx(5 * row_of(alone, "rate=0.0003")["p_value_vs_default"], abs=0.001)


def test_a_small_lead_that_lasts_counts_more_than_a_large_one_by_luck(monkeypatch):
    # Prices rise a little in every bar, and once by 5%.
    steps = np.random.default_rng(3).normal(0.0002, 0.00002, 1_500)
    steps[1_428] += 0.05
    closes = 100.0 * np.exp(np.cumsum(steps))
    Market(monkeypatch, H1=bars_from(closes))

    class Lucky(Growth):
        name = "lucky"

        def forecast(self, series, horizon, *_args, **_kwargs):
            before_the_jump = np.isclose(series.iloc[-1], closes[1_427], rtol=1e-9)
            return ForecastResult(forecast=np.full(horizon, series.iloc[-1] * (1.05 if before_the_jump else 1.0)), params_used={})

    with contextmanager(registered)(Lucky):
        answer = tune(methods=["lucky", "growth"], search_space={"growth": {"rate": [0.0002]}}, metric="avg_mae", steps=40)
    first, second = answer["ranked_settings"][:2]
    assert (first["method"], first["verdict"], second["method"], second["verdict"]) == ("lucky", "no_clear_difference", "growth", "better")
    assert first["error_vs_benchmark_pct"] < second["error_vs_benchmark_pct"]
    choice = answer["recommendation"]
    assert (choice["method"], choice["params"], choice["beats_benchmark"]) == ("growth", {"rate": 0.0002}, True)


@pytest.mark.parametrize("quantity, method, simplest", [("price", "holt", "naive"), ("volatility", "ewma", "adaptive")])
def test_the_simplest_forecast_is_recommended_unless_a_method_beats_it(monkeypatch, quantity, method, simplest):
    market = Market(monkeypatch, H1=bars_from(random_walk(3_000, seed=2)))
    answer = tune(methods=[method], search_space=None, n_trials=1, quantity=quantity)
    choice = answer["recommendation"]
    assert (choice["method"], choice["params"], choice["settings"], choice["beats_benchmark"]) == (simplest, {}, "default", False)
    # A backtest of the same bars gives the same answer.
    assert market.test(methods=[method], quantity=quantity, steps=20)["recommendation"]["method"] == simplest
    # The best settings of the method itself are still there.
    assert answer["params_per_method"] == {method: {}}


def test_better_settings_of_a_method_that_beats_nothing_are_still_named(monkeypatch):
    hourly(monkeypatch)
    answer = tune(methods=["seasonal_naive"], search_space={"seasonality": [2]}, steps=60)
    choice = answer["recommendation"]
    assert (choice["method"], choice["params"], choice["beats_benchmark"]) == ("naive", {}, False)
    assert choice["explanation"].startswith(f"{NOTHING_BETTER} With seasonality=2, the errors of seasonal_naive were ")
    assert answer["params_per_method"] == {"seasonal_naive": {"seasonality": 2}}

    both = tune(methods=["seasonal_naive", "drift"], search_space={"seasonal_naive": {"seasonality": [2]}}, steps=60)
    assert both["params_per_method"] == {"seasonal_naive": {"seasonality": 2}, "drift": {}}
    assert both["recommendation"]["explanation"] == (
        f"{NOTHING_BETTER} Keep the default settings, except for seasonal_naive on H1 (seasonality=2)."
    )


@pytest.mark.parametrize("methods, about_settings", [
    (["holt"], "Keep the default settings of holt, because the other choice (damped=false) made no smaller errors at 10 later test"),
    (["drift"], "By default, no other settings of drift are tried."),
    (["holt", "drift"], "Keep the default settings of all methods, because no others were reliably better."),
    (["naive", "drift"], "No other settings were tried."),
])
def test_the_answer_says_why_the_default_settings_stay(monkeypatch, methods, about_settings):
    hourly(monkeypatch)
    explanation = tune(methods=methods)["recommendation"]["explanation"]
    assert explanation.startswith(f"{NOTHING_BETTER} {about_settings}")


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


def test_hints_name_no_timeframe_if_nothing_beats_the_last_price(monkeypatch):
    _two_timeframes(monkeypatch)
    choice = _hints(timeframes=["H4"])["recommendation"]
    assert (choice["method"], "timeframe" in choice) == ("naive", False)


def test_hints_without_any_prices_say_why(monkeypatch):
    _two_timeframes(monkeypatch)
    answer = _hints(timeframes=["D1"])
    assert answer["error_code"] == "history_unavailable"
