"""The table and the notes that summarize a backtest."""

import numpy as np
import pytest

from mtdata.analytics.trade_performance import performance_metrics
from mtdata.forecast.backtest_report import ranked_table, run_warnings
from mtdata.forecast.backtest_runs import MethodRun

from ._market import at, hourly


def _result(method, status="complete", rmse=1.0, **more):
    return {"method": method, "status": status, "avg_rmse": rmse, "failed_tests": 0, **more}


def test_every_row_has_the_same_columns_and_only_useful_ones():
    rows = ranked_table([_result("theta", avg_mae=0.5), _result("ses", rmse=2.0)], "avg_rmse")
    assert rows == [
        {"rank": 1, "method": "theta", "status": "complete", "avg_rmse": 1.0, "avg_mae": 0.5},
        {"rank": 2, "method": "ses", "status": "complete", "avg_rmse": 2.0, "avg_mae": None},
    ]


def test_methods_that_missed_test_points_have_no_rank():
    rows = ranked_table(
        [_result("theta"), _result("arima", "partial", 0.1, failed_tests=2, error="no convergence")], "avg_rmse",
    )
    assert [row["rank"] for row in rows] == [1, None]
    assert [row["failed_tests"] for row in rows] == [0, 2]
    assert rows[1]["error"] == "no convergence"


def test_trading_figures_need_enough_trades():
    returns = [np.resize([0.01, -0.005], count) for count in (40, 4)]
    many, few = (performance_metrics(values, np.cumprod(1 + values), "H1") for values in returns)
    evidence = {"classification": "inconclusive"}
    table = ranked_table([
        _result("theta", metrics=many, evidence=evidence),
        _result("ses", rmse=2.0, metrics=few, evidence=evidence),
        _result("drift", rmse=3.0, metrics_reason="no_trades"),
    ], "avg_rmse")
    assert [row["trades_observed"] for row in table] == [40, 4, None]
    assert [row["win_rate_pct"] for row in table] == [50.0, None, None]
    assert table[1]["cumulative_return_pct"] == pytest.approx(100 * (np.prod(1 + returns[1]) - 1), rel=1e-4)
    assert [row["trading_result"] for row in table] == ["inconclusive", "inconclusive", None]
    assert table[2]["metrics_reason"] == "no_trades"


def test_forecasts_that_were_not_traded_are_counted_if_there_are_any():
    rows = ranked_table([_result("theta", forecasts_not_traded=0), _result("ses", rmse=2.0, forecasts_not_traded=46)], "avg_rmse")
    assert [row["forecasts_not_traded"] for row in rows] == [0, 46]
    assert "forecasts_not_traded" not in ranked_table([_result("theta", forecasts_not_traded=0)], "avg_rmse")[0]


def test_counts_stay_whole_numbers():
    row = ranked_table([_result("theta", successful_tests=5, training_bars=300)], "avg_rmse")[0]
    assert [type(row[key]) for key in ("rank", "successful_tests", "training_bars")] == [int, int, int]


def test_numbers_are_shown_with_six_digits():
    assert ranked_table([_result("theta", rmse=0.000123456789)], "avg_rmse")[0]["avg_rmse"] == 0.000123457


def _run(**rows):
    run = MethodRun()
    run.rows = {index: {"success": True, **row} for index, row in enumerate(rows.values())}
    return run


def test_notes_name_failures_and_incomplete_forecasts():
    run = _run(a={}, b={"success": False, "error": "no convergence"}, c={})
    run.incomplete_paths = 1
    failed, incomplete = run_warnings({"arima": run})
    assert failed == "1 of 3 forecasts of arima failed, so it has no rank. First problem: no convergence"
    assert incomplete.startswith("1 of 3 forecasts of arima ended before the horizon.")
    # If all failed, the answer itself says so.
    assert run_warnings({"arima": _run(a={"success": False, "error": "no convergence"})}) == []


@pytest.mark.parametrize("wanted, advice", [(300, " (recommended: 300 bars)"), (None, "")])
def test_short_histories_are_named_in_one_sentence(wanted, advice):
    short = _run(a={"history_sample_ok": False, "recommended_history_bars": wanted}, b={"history_sample_ok": True})
    assert run_warnings({"theta": short, "ses": short, "naive": _run(a={})}) == [
        f"Some forecasts used less history than recommended: 1 of 2 for theta{advice}, 1 of 2 for ses{advice}."
    ]


def test_a_period_with_room_for_one_test_is_mentioned(monkeypatch):
    answer = hourly(monkeypatch).test(methods=["naive"], start=at(1_480), end=at(1_495))
    assert answer["backtest_plan"]["steps"] == 1
    assert answer["warnings"] == ["Only one test point fits into the test period. More of them would give a clearer result."]
