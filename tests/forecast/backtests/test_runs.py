"""How each past forecast is checked and compared with what followed."""

import math

import numpy as np
import pytest

from mtdata.forecast.backtest_runs import FailedTest, MethodRun, forecast_path

TIMES = ["t1", "t2", "t3"]


@pytest.mark.parametrize("path", [
    [[108], [109]], [108, "bad"], [True, 109], [108, 109, 110], [108, math.inf], [108, math.nan], [[108], 109], [], None,
    "108", 108.0,
])
def test_values_that_are_not_a_path_are_refused(path):
    with pytest.raises(FailedTest):
        forecast_path({"forecast_price": path}, "forecast_price", 2)


@pytest.mark.parametrize("result", [
    {"horizon": 3}, {"truncated": True}, {"success": False}, {"error": "no convergence"},
])
def test_good_looking_values_do_not_hide_a_failed_forecast(result):
    with pytest.raises(FailedTest):
        forecast_path({"forecast_price": [108.0, 109.0], **result}, "forecast_price", 2)


def test_a_failed_forecast_keeps_its_message_and_code():
    with pytest.raises(FailedTest, match="no convergence") as failed:
        forecast_path({"error": "no convergence", "error_code": "fit_failed"}, "forecast_price", 2)
    assert failed.value.details == {"error_code": "fit_failed"}
    with pytest.raises(FailedTest, match="no result"):
        forecast_path(None, "forecast_price", 2)
    # Prices don't stand in for missing returns.
    with pytest.raises(FailedTest, match="forecast_return"):
        forecast_path({"forecast_price": [1.0, 2.0]}, "forecast_return", 2)


def _score(run, path, actual, *, anchor=0, last_close=100.0, returns=False, **named):
    run.add_path(
        anchor, {"anchor": f"a{anchor}", **named}, np.asarray(path, dtype=float), np.asarray(actual, dtype=float),
        TIMES[:len(actual)], last_close=np.float64(last_close), returns=returns,
    )
    return run.rows[anchor]


def test_a_forecast_is_scored_bar_by_bar():
    row = _score(MethodRun(), [101.0, 103.0], [102.0, 101.0])
    assert row["success"] is True
    assert row["mae"] == 1.5
    assert row["rmse"] == pytest.approx(math.sqrt(2.5))
    assert (row["forecast"], row["actual"], row["actual_timestamps"]) == ([101.0, 103.0], [102.0, 101.0], ["t1", "t2"])
    assert row["expected_return"] == pytest.approx(0.03)


@pytest.mark.parametrize("path, actual, right", [
    ([99.0, 105.0], [101.0, 104.0], True),   # wrong at first, right at the end
    ([101.0, 98.0], [99.0, 100.5], False),
    ([100.0, 100.0], [99.0, 101.0], None),   # names no direction
    ([101.0, 102.0], [99.0, 100.0], None),   # the price ended where it was
])
def test_the_direction_is_that_of_the_whole_horizon(path, actual, right):
    run = MethodRun()
    assert _score(run, path, actual).get("direction_correct") is right
    assert run.calls == ([] if right is None else [right])


def test_returns_add_up_to_the_direction_of_the_whole_horizon():
    run = MethodRun()
    row = _score(run, [0.02, -0.01], [-0.02, 0.03], returns=True)
    assert row["direction_correct"] is True
    assert row["expected_return"] == pytest.approx(math.expm1(0.01))
    # An absurd forecast stays a number.
    assert math.isfinite(_score(run, [800.0, 900.0], [0.0, 0.01], anchor=1, returns=True)["expected_return"])


def test_a_path_that_ends_early_counts_for_the_errors_only():
    run = MethodRun()
    row = _score(run, [120.0], [101.0, 102.0])
    assert row["horizon_used"] == 1
    assert run.status == "partial"
    assert run.incomplete_paths == 1
    assert run.summary("price")["avg_rmse"] == 19.0
    assert not (run.losses or run.signals or run.calls)


def test_averages_weigh_every_forecast_bar_the_same():
    run = MethodRun()
    _score(run, [2.0, 3.0, 4.0], [1.0, 2.0, 3.0])
    _score(run, [15.0], [10.0, 10.0, 10.0], anchor=1)
    summary = run.summary("price")
    assert summary["avg_mae"] == 2.0
    assert summary["avg_rmse"] == math.sqrt(7.0)


def test_a_miss_that_is_too_large_to_measure_fails():
    with pytest.raises(FailedTest, match="Non-finite forecast errors"):
        _score(MethodRun(), [1.7e308], [-1.7e308])


def test_failures_are_counted_and_the_first_one_is_shown():
    run = MethodRun()
    assert run.status == "failed"
    run.fail(0, {"anchor": "a0"}, FailedTest("no convergence", error_code="fit_failed"))
    run.fail(1, {"anchor": "a1"}, ValueError())
    assert run.rows[1]["error"] == "ValueError"
    failed = run.summary("price")
    assert failed == {
        "success": False, "status": "failed", "num_tests": 2, "successful_tests": 0, "failed_tests": 2,
        "error": "no convergence", "error_code": "fit_failed",
    }
    _score(run, [101.0], [102.0], anchor=2, training_bars_used=300)
    assert run.status == "partial"
    assert run.training_bars == 300
    assert run.summary("price")["failed_tests"] == 2


CLOSES = np.array([100.0, 101.0, 100.0])
REALIZED = math.sqrt(2) * math.log(1.01)


def _volatility(run, anchor=0, closes=CLOSES, **result):
    run.add_volatility(anchor, {"anchor": f"a{anchor}"}, {"volatility_horizon": 0.02, **result}, closes, len(closes) - 1)
    return run.rows[anchor]


def test_volatility_is_compared_with_the_moves_that_followed():
    run = MethodRun()
    row = _volatility(run, data_window={"bars_used": 500}, params_used={"halflife": 20})
    assert row["realized_sigma"] == pytest.approx(REALIZED)
    assert row["forecast_sigma"] == 0.02
    assert row["mae"] == row["rmse"] == pytest.approx(0.02 - REALIZED)
    assert row["params_used"] == {"halflife": 20}
    assert run.training_bars == 500
    assert run.summary("volatility")["avg_qlike"] == run.losses[0] > 0


@pytest.mark.parametrize("result, problem", [
    *(({"volatility_horizon": value}, "finite nonnegative") for value in (None, -0.1, math.inf, True)),
    ({"horizon": 3}, "finite nonnegative"),
    ({"horizon": True}, "finite nonnegative"),
    ({"volatility_unit": "percent"}, "finite nonnegative"),
    ({"success": False}, "failed"),
    ({"error": "too few bars"}, "too few bars"),
    ({"trust_level": "unusable"}, "unusable"),
    ({"history_policy_ok": False}, "unusable"),
])
def test_unusable_volatility_forecasts_are_not_scored(result, problem):
    with pytest.raises(FailedTest, match=problem):
        _volatility(MethodRun(), **result)


def test_a_refused_volatility_forecast_keeps_its_evidence():
    with pytest.raises(FailedTest) as failed:
        _volatility(MethodRun(), trust_level="unusable", input_evidence={"rows": 60}, clipped_forecast_steps=3)
    assert failed.value.details == {
        "error_code": "volatility_forecast_unusable", "trust_level": "unusable", "input_evidence": {"rows": 60},
        "clipped_forecast_steps": 3, "forecast_sigma": 0.02,
    }


def test_a_market_that_stood_still_has_an_error_but_no_loss():
    run = MethodRun()
    row = _volatility(run, closes=np.array([100.0, 100.0]))
    assert row["realized_sigma"] == 0.0
    assert run.losses == {}
    assert run.summary("volatility")["avg_qlike"] is None
    with pytest.raises(FailedTest, match="positive observed prices"):
        _volatility(run, anchor=1, closes=np.array([100.0, -1.0]))
