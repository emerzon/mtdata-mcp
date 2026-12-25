"""forecast_conformal_intervals: test the usual range on past forecasts, and correct its width."""

from unittest.mock import Mock

import numpy as np
import pytest

from mtdata.forecast import backtest_engine, forecast_engine
from mtdata.forecast.backtest_runs import MethodRun
from mtdata.forecast.exceptions import ForecastError
from mtdata.forecast.forecast import forecast
from mtdata.forecast.range_check import check_range, corrected_range
from mtdata.forecast.requests import ForecastConformalIntervalsRequest
from mtdata.forecast.use_cases import run_forecast_conformal_intervals

from ._market import Market, at, bars_from, hourly


def _tests(misses, *, below=0.01, above=0.01):
    """Past forecasts of 100 with a range around them, and prices that missed by these log moves."""
    return [
        {
            "success": True, "forecast": [100.0] * len(row), "actual": (100 * np.exp(row)).tolist(),
            "lower_price": [100 * np.exp(-below)] * len(row), "upper_price": [100 * np.exp(above)] * len(row),
        }
        for row in np.atleast_2d(misses)
    ]


@pytest.mark.parametrize("alpha, inside, factor", [(0.1, 50.0, 1.82), (0.05, 50.0, 1.92), (0.5, 50.0, 1.02)])
def test_the_factor_is_the_width_that_would_have_held(alpha, inside, factor):
    # The misses are 2%, 4% ... 200% of half the range, in both directions.
    misses = np.linspace(0.0002, 0.02, 100).reshape(50, 2) * [1, -1]
    assert check_range(_tests(misses), alpha) == {
        "past_forecasts": 50, "past_prices": 100, "inside_pct": inside, "expected_pct": 100 * (1 - alpha),
        "width_factor": pytest.approx(factor),
    }


def test_each_side_of_the_range_has_its_own_width():
    high, low = (check_range(_tests(np.full((40, 1), miss), below=0.02, above=0.005), 0.1) for miss in (0.01, -0.01))
    assert (high["inside_pct"], high["width_factor"]) == (0.0, 2.0)
    assert (low["inside_pct"], low["width_factor"]) == (100.0, 0.5)


@pytest.mark.parametrize("tests, alpha", [
    (_tests(np.full((19, 12), 0.01)), 0.1),  # too few forecasts
    (_tests(np.full((50, 1), 0.01)), 0.01),  # 1% of 50 prices is less than one
    (_tests(np.full((50, 1), 0.01), above=0.0), 0.1),  # a range without width cannot be stretched
])
def test_there_is_no_factor_without_enough_evidence(tests, alpha):
    assert "width_factor" not in check_range(tests, alpha)


def test_prices_that_were_hit_exactly_count_as_inside():
    assert check_range(_tests(np.zeros((30, 2)), above=0.0, below=0.0), 0.1)["inside_pct"] == 100.0
    assert check_range([], 0.1) == {"past_forecasts": 0}


def test_a_corrected_range_keeps_its_centre_and_its_shape():
    payload = {"forecast_price": [100.0, 101.0], "lower_price": [98.0, 97.0], "upper_price": [101.0, 104.0], "method": "theta"}
    wider = corrected_range(payload, 2.0)
    np.testing.assert_allclose(np.log(np.divide(wider["upper_price"], [100, 101])), 2 * np.log(np.divide([101, 104], [100, 101])))
    np.testing.assert_allclose(np.log(np.divide(wider["lower_price"], [100, 101])), 2 * np.log(np.divide([98, 97], [100, 101])))
    assert (wider["forecast_price"], wider["method"], wider["interval_method"]) == ([100.0, 101.0], "theta", "past_errors")
    np.testing.assert_allclose(corrected_range(payload, 1.0)["upper_price"], payload["upper_price"])


LIVE = {
    "success": True, "forecast_time": ["2026-06-02 20:00", "2026-06-02 21:00"], "forecast_price": [100.0, 100.0],
    "lower_price": [99.0, 99.0], "upper_price": [101.0, 101.0], "ci_status": "available", "ci_available": True,
    "ci_alpha": 0.1, "interval_method": "recent_volatility", "last_price": 100.0, "digits": 5,
}


def _ask(rows, live=LIVE, **settings):
    request = ForecastConformalIntervalsRequest(symbol="EURUSD", horizon=2, **settings)
    forecast = Mock(return_value=live)
    answer = run_forecast_conformal_intervals(
        request, test_past_ranges=lambda request, method: MethodRun(rows=dict(enumerate(rows))), forecast_impl=forecast,
    )
    return answer, forecast.call_args.kwargs


def test_the_answer_is_a_forecast_with_a_corrected_range_and_the_check():
    answer, asked = _ask(_tests(np.full((30, 2), 0.02)), lookback=200, params={}, as_of="2026-06-02T20:00:00Z")
    assert answer["range_check"] == {
        "past_forecasts": 30, "past_prices": 60, "inside_pct": 0.0, "expected_pct": 90.0, "width_factor": 2.0,
    }
    assert answer["interval_method"] == "past_errors"
    assert [row["upper_price"] for row in answer["forecast"]] == [102.01, 102.01]
    assert answer["forecast_vs_last_price"]["direction"] == "neutral"
    assert "warnings" not in answer
    # The forecast learns from the same history as the past ones.
    assert (asked["lookback"], asked["as_of"], asked["ci_alpha"], asked["method"]) == (200, "2026-06-02T20:00:00Z", 0.1, "ensemble")


def test_too_few_past_forecasts_leave_the_usual_range():
    answer, _ = _ask(_tests(np.full((8, 2), 0.02)), steps=8)
    assert answer["interval_method"] == "recent_volatility"
    assert answer["forecast"][0]["upper_price"] == 101.0
    assert answer["warnings"] == [
        "8 past forecasts are too few to correct the range, so it is the usual one. Set steps to 20 or more."
    ]


def test_failed_forecasts_are_counted_and_explained():
    failed = [{"success": False, "error": "no convergence"}] * 3
    answer, _ = _ask([*_tests(np.full((30, 2), 0.01)), *failed])
    assert answer["range_check"]["past_forecasts"] == 30
    assert answer["warnings"] == ["3 of 33 past forecasts could not be used: no convergence"]
    with pytest.raises(ForecastError, match="could not be tested on past forecasts: no convergence"):
        _ask(failed)


def test_a_missing_range_stays_missing():
    live = {**{key: value for key, value in LIVE.items() if "_price" not in key or key == "forecast_price"}, "ci_status": "unavailable"}
    live["ci_available"] = False
    answer, _ = _ask(_tests(np.full((30, 2), 0.01)), live)
    assert answer["ci_status"] == "unavailable"
    assert "upper_price" not in answer["forecast"][0]


def _live(monkeypatch, market, **settings):
    monkeypatch.setattr(forecast_engine, "_fetch_history", market.fetch)
    return run_forecast_conformal_intervals(ForecastConformalIntervalsRequest(symbol="TEST", **{"horizon": 12, **settings}))


def test_only_a_method_with_large_errors_needs_another_width(monkeypatch):
    market = hourly(monkeypatch, 2_500)
    plain, seasonal = (
        _live(monkeypatch, market, method=name, horizon=1, steps=200)["range_check"] for name in ("naive", "seasonal_naive")
    )
    assert (plain["past_forecasts"], plain["past_prices"]) == (200, 200)
    assert plain["inside_pct"] == pytest.approx(90, abs=6)
    assert plain["width_factor"] == pytest.approx(1, abs=0.2)
    # Its range already allows for the distance to the last price, but by too much.
    assert seasonal["inside_pct"] > 95
    assert seasonal["width_factor"] < 0.9


@pytest.mark.parametrize("settings, spacing, end", [({}, 12, None), ({"spacing": 20}, 20, None), ({"as_of": at(1_800)}, 12, at(1_800))])
def test_past_forecasts_end_before_the_new_one_starts(monkeypatch, settings, spacing, end):
    market = hourly(monkeypatch, 2_000)
    answer = _live(monkeypatch, market, method="naive", steps=30, **settings)
    assert answer["range_check"]["past_forecasts"] == 30
    past, live = market.requests
    assert past["count"] == 1_000 + 29 * spacing + 12
    assert (past.get("end"), live["as_of"]) == (end, end)


def test_past_ranges_are_those_that_a_forecast_would_have_shown(monkeypatch):
    # The hours differ, and the method alone sees less than a week.
    moves = np.random.default_rng(1).normal(0, 0.0002, 9_000) * (1 + 4 * (np.arange(9_000) // 12 % 24 == 14))
    market = Market(monkeypatch, M5=bars_from(100 * np.exp(np.cumsum(moves)), step=300))
    past = {}

    def remember(**settings):
        return past.setdefault(settings["as_of"], forecast(**settings))

    monkeypatch.setattr(backtest_engine, "forecast", remember)
    _live(monkeypatch, market, method="naive", timeframe="M5", steps=20)
    for moment in list(past)[::6]:
        alone = forecast_engine.forecast_engine("TEST", "M5", "naive", 12, as_of=moment, ci_alpha=0.1)
        assert past[moment]["diagnostics"]["history_bars_used"] == alone["diagnostics"]["history_bars_used"] == 1_000
        assert past[moment]["upper_price"] == pytest.approx(alone["upper_price"], rel=1e-9)


def test_a_request_without_enough_history_is_refused(monkeypatch):
    answer = _live(monkeypatch, hourly(monkeypatch, 300), method="naive")
    assert answer["success"] is False
    assert "50" in answer["error"]
