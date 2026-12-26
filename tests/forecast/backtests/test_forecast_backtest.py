"""The forecast backtest from the request to the answer."""

from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast import backtest, backtest_engine
from mtdata.forecast.forecast import forecast
from mtdata.forecast.lookback import default_training_bars
from mtdata.forecast.requests import ForecastBacktestRequest

from ._market import HOUR, MONDAY, Market, at, bars_from, hourly, random_walk, rising


def _rows(answer):
    return {row["method"]: row for row in answer["ranked_methods"]}


def _refused(monkeypatch, **settings):
    market = hourly(monkeypatch, 300)
    with patch.object(backtest_engine, "forecast") as fit:
        answer = market.test(**settings)
    fit.assert_not_called()
    assert answer["success"] is False
    return answer, market.requests


def test_random_prices_give_no_reason_to_use_a_method(monkeypatch):
    answer = hourly(monkeypatch).test()
    assert answer["status"] == "complete"
    assert answer["recommendation"]["method"] == "naive"
    assert answer["recommendation"]["beats_benchmark"] is False
    assert answer["backtest_plan"] == {
        "anchor_mode": "rolling", "steps": 50, "horizon_bars": 12, "spacing_bars": 13, "starts_at_hours_utc": list(range(24)),
        "chosen_automatically": ["methods", "lookback", "steps", "spacing"],
    }
    rows = _rows(answer)
    assert set(rows) == {"ensemble", "theta", "ses"}
    assert all(row["successful_tests"] == 50 == (row["trades_observed"] or 0) + row["forecasts_not_traded"] for row in rows.values())
    assert rows["ses"]["forecasts_not_traded"] > rows["theta"]["forecasts_not_traded"]
    assert {row["verdict"] for row in rows.values()} <= {"no_clear_difference", "worse"}
    assert answer["cost_quality"] == "observed"
    # The request is not repeated.
    assert not {"results", "request", "resolved_request"} & set(answer)
    assert "warnings" not in answer


def test_a_steady_trend_is_found(monkeypatch):
    answer = rising(monkeypatch, noise=0.004).test(methods=["drift", "ses"])
    assert answer["recommendation"]["method"] == "drift"
    assert answer["recommendation"]["beats_benchmark"] is True
    drift = _rows(answer)["drift"]
    assert drift["rank"] == 1
    assert drift["verdict"] == "better"
    assert 0.7 < drift["avg_directional_accuracy"] < 0.9
    assert drift["trading_result"] == "positive"


def test_the_test_points_end_with_the_newest_bars(monkeypatch):
    answer = hourly(monkeypatch).test(methods=["naive"], steps=3, spacing=20, horizon=5)
    assert answer["analysis_time_window"] == {
        "history_start": at(1_500 - 1_000 - 45), "first_anchor": at(1_454), "evaluation_start": at(1_455),
        "last_anchor": at(1_494), "evaluation_end": at(1_499), "timezone": "UTC", "timestamp_basis": "bar_open_time",
    }
    assert answer["backtest_plan"]["chosen_automatically"] == ["lookback"]


def test_a_method_forecasts_like_live_and_sees_nothing_that_came_later(monkeypatch):
    market = hourly(monkeypatch)
    seen = []

    def remember(**settings):
        seen.append(settings)
        return forecast(**settings)

    monkeypatch.setattr(backtest_engine, "forecast", remember)
    details = market.test(methods=["theta"], steps=2, spacing=20, horizon=5, detail="full")["results"]["theta"]["details"]
    bars = market.brokers["H1"].bars
    for call, row, anchor in zip(seen, details, (1_474, 1_494), strict=True):
        known = call["prefetched_df"]
        assert row["anchor"] == at(anchor)
        assert known["time"].iloc[-1] == MONDAY + anchor * HOUR
        assert call["as_of"] == at(anchor + 1)
        assert call["model_cache"] == "ephemeral"
        assert row["training_bars_used"] == len(known) == 1_000
        # The same forecast on a computer that has only these bars.
        alone = forecast(
            symbol="TEST", timeframe="H1", method="theta", horizon=5, prefetched_df=bars.iloc[anchor - 999:anchor + 1],
        )
        assert row["forecast"] == pytest.approx(alone["forecast_price"], rel=1e-9)
        assert row["actual"] == bars["close"].iloc[anchor + 1:anchor + 6].tolist()
        assert row["actual_timestamps"] == [at(hour) for hour in range(anchor + 1, anchor + 6)]


def test_a_given_lookback_limits_every_method(monkeypatch):
    results = hourly(monkeypatch).test(methods=["theta", "ses"], lookback=70, steps=2, detail="full")["results"]
    for result in results.values():
        assert [row["training_bars_used"] for row in result["details"]] == [70, 70]


def test_the_default_history_is_that_of_a_live_forecast(monkeypatch):
    rows = _rows(hourly(monkeypatch, 6_000).test(methods=["ses", "analog"], steps=2))
    assert rows["ses"]["training_bars"] == default_training_bars("ses", 12, "H1") == 1_000
    assert rows["analog"]["training_bars"] == default_training_bars("analog", 12, "H1") == 5_000


def test_a_start_is_the_first_forecast_bar_and_the_test_fills_the_period(monkeypatch):
    market = hourly(monkeypatch, 2_500)
    answer = market.test(methods=["naive"], start=at(1_200), end=at(2_200))
    window = answer["analysis_time_window"]
    assert at(1_199) <= window["first_anchor"] <= at(1_199 + 20)
    # The bar that opens at the end had not closed by then.
    assert window["evaluation_end"] == at(2_199)
    assert window["history_start"] == at(200)
    # 50 tests would be 20 bars apart, which are six hours of the day.
    assert (answer["backtest_plan"]["steps"], answer["backtest_plan"]["spacing_bars"]) == (53, 19)


def test_a_start_without_an_end_runs_to_the_newest_bar(monkeypatch):
    monkeypatch.setattr("time.time", lambda: MONDAY + 1_500 * HOUR + 60)
    window = hourly(monkeypatch).test(methods=["naive"], start=at(1_000), steps=2)["analysis_time_window"]
    assert (window["evaluation_start"], window["evaluation_end"]) == (at(1_000), at(1_499))


def test_a_short_history_is_used_as_far_as_it_goes(monkeypatch):
    answer = hourly(monkeypatch, 200).test(methods=["naive"])
    # Fifty bars come before the first test point.
    assert answer["backtest_plan"]["steps"] == (200 - 50) // 13
    assert answer["warnings"] == [
        "Only 11 test points, 13 bars apart, fit into the available history. More of them would give a clearer result.",
        "Some forecasts used less history than recommended: 4 of 11 for naive (recommended: 100 bars).",
    ]


def test_the_plan_names_the_hours_at_which_forecasts_start(monkeypatch):
    # Spreads are widest after the broker's midnight, so a test that always starts then costs more than others.
    market = hourly(monkeypatch)
    plan = market.test(methods=["naive"], spacing=24, steps=5)["backtest_plan"]
    assert (plan["spacing_bars"], plan["starts_at_hours_utc"]) == (24, [0])  # The last forecast starts at 00:00.
    daily = Market(monkeypatch, D1=bars_from(random_walk(700), step=24 * HOUR)).test(methods=["naive"], steps=5)["backtest_plan"]
    assert daily["spacing_bars"] == 12 and "starts_at_hours_utc" not in daily


def test_each_forecast_has_the_same_history_whatever_the_distance_is(monkeypatch):
    """The distance is known only after the bars were loaded. What is loaded for a larger one is not used."""
    answer = hourly(monkeypatch).test(methods=["naive"], steps=3, lookback=100, detail="full")
    window = answer["analysis_time_window"]
    assert (window["history_start"], window["first_anchor"]) == (at(1_487 - 2 * 13 - 99), at(1_487 - 2 * 13))
    assert [row["training_bars_used"] for row in answer["results"]["naive"]["details"]] == [100] * 3


@pytest.mark.parametrize("settings, missing", [
    ({"steps": 4, "spacing": 200, "horizon": 2, "lookback": 100}, 702 - 300),
    ({"steps": 2, "spacing": 5, "horizon": 1, "lookback": 298}, 4),
    ({"horizon": 280}, 30),
])
def test_a_request_that_does_not_fit_is_refused_before_any_forecast(monkeypatch, settings, missing):
    answer, _ = _refused(monkeypatch, methods=["drift"], **settings)
    assert answer["error_code"] == "forecast_backtest_insufficient_history"
    assert answer["history_shortfall_bars"] == missing


def test_slow_methods_get_fewer_test_points_and_a_note(monkeypatch):
    market = hourly(monkeypatch)
    with patch.object(backtest_engine, "forecast", return_value={"forecast_price": [100.0] * 12}):
        answer = market.test(methods=["naive", "sarima"])
        chosen = market.test(methods=["sarima"], steps=20)
    assert answer["backtest_plan"]["steps"] == 10
    assert any("because sarima takes long" in warning for warning in answer["warnings"])
    assert chosen["backtest_plan"]["steps"] == 20
    assert "warnings" not in chosen


def test_an_unknown_timeframe_is_refused():
    answer = backtest.forecast_backtest("TEST", timeframe="H9")
    assert answer["success"] is False
    assert "Invalid timeframe" in answer["error"]


@pytest.mark.parametrize("settings, part", [
    ({"trade_threshold": -0.01}, "trade_threshold"),
    ({"trade_threshold": float("nan")}, "trade_threshold"),
    ({"steps": 2, "spacing": 5}, "spacing must be greater than or equal to horizon"),
    ({"methods": ["ses", "thetaa"]}, "Invalid method: thetaa. Did you mean: theta"),
    ({"methods": ["ewma"]}, "ewma forecasts volatility. Set quantity=volatility"),
    ({"methods": ["parkinsn"], "quantity": "volatility"}, "Did you mean: parkinson"),
    ({"methods": ["drift"], "quantity": "volatility"}, "Invalid method: drift"),
    ({"methods": ["theta", "THETA"]}, "Duplicate forecast method 'theta'"),
    ({"params_per_method": {"theta": {}, "THETA": {}}}, "Duplicate params_per_method key 'theta'"),
    ({"methods": ["ses"], "params": {"alfa": 0.5}}, "'ses' key(s): alfa"),
    ({"methods": ["ses", "theta"], "params": {"alpha": 0.5}}, "'theta' key(s): alpha"),
    ({"params_per_method": {"theta": {"season": 24}}}, "'theta' key(s): season"),
    ({"methods": ["ewma"], "quantity": "volatility", "params": {"lambda": 0.9}}, "Unknown ewma params key(s): lambda"),
    ({"dimred_method": "pca"}, "dimred_method requires features"),
    ({"denoise": {"method": "wavelet", "causality": "causal"}}, "does not support causality='causal'"),
])
def test_wrong_settings_are_refused_before_prices_are_loaded(monkeypatch, settings, part):
    market = hourly(monkeypatch, 300)
    answer = market.test(**settings)
    assert answer["success"] is False
    assert part in answer["error"]
    assert market.requests == []


def test_missing_history_is_explained(monkeypatch):
    market = hourly(monkeypatch, 300)
    answer = market.test(end="2001-01-01")
    assert answer["error_code"] == "history_unavailable"
    assert "No data is available" in answer["error"]
    monkeypatch.setattr(backtest_engine, "_fetch_history", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("busy")))
    assert market.test() == {"success": False, "error": "busy", "error_code": "history_unavailable"}


def test_parameters_of_one_method_replace_the_common_ones(monkeypatch):
    market = hourly(monkeypatch)
    with patch.object(backtest_engine, "forecast", return_value={"forecast_price": [100.0] * 12}) as fit:
        answer = market.test(
            methods=["holt", "ses"], steps=1, params={"alpha": 0.2},
            params_per_method={"HOLT": {"alpha": 0.7, "damped": False}, "drift": {}},
        )
    assert {call.kwargs["method"]: call.kwargs["params"] for call in fit.call_args_list} == {
        "holt": {"alpha": 0.7, "damped": False}, "ses": {"alpha": 0.2},
    }
    assert answer["warnings"] == ["params_per_method has settings for drift, which the test does not include."]


def test_returns_are_compared_with_an_unchanged_price(monkeypatch):
    answer = hourly(monkeypatch).test(quantity="return", steps=5, detail="full")
    assert set(answer["results"]) == {"ensemble", "theta"}
    assert answer["benchmark"]["method"] == "naive"
    assert answer["units"]["avg_rmse"] == "log_return"
    row = answer["results"]["theta"]["details"][0]
    first = 1_500 - 4 * 13 - 12
    assert row["actual"] == pytest.approx(np.diff(np.log(random_walk(1_500)))[first - 1:first + 11])
    pooled = np.concatenate([row["actual"] for row in answer["results"]["theta"]["details"]])
    assert answer["benchmark"]["avg_rmse"] == pytest.approx(np.sqrt(np.mean(pooled ** 2)), rel=1e-5)


def test_the_last_price_as_a_method_is_the_benchmark(monkeypatch):
    answer = hourly(monkeypatch).test(methods=["naive", "drift"])
    naive = _rows(answer)["naive"]
    assert naive["verdict"] == "same_as_benchmark"
    assert naive["avg_rmse"] == answer["benchmark"]["avg_rmse"]
    # It names no direction, so there is nothing to trade.
    assert naive["metrics_reason"] == "no_trades"
    assert answer["recommendation"]["method"] == "naive"


def _failing(times, answer=None):
    """Forecasts of which the given ones fail."""
    calls = iter(range(10_000))

    def respond(**settings):
        if next(calls) in times:
            return answer or {"error": "no convergence", "error_code": "fit_failed"}
        return {"forecast_price": [100.0] * settings["horizon"]}

    return respond


def test_a_method_with_failures_gets_no_rank(monkeypatch):
    market = hourly(monkeypatch)
    with patch.object(backtest_engine, "forecast", side_effect=_failing({0, 3})):
        answer = market.test(methods=["theta", "ses"], steps=5)
    assert answer["success"] is True
    assert answer["status"] == "partial"
    rows = _rows(answer)
    assert (rows["theta"]["rank"], rows["theta"]["status"], rows["theta"]["failed_tests"]) == (None, "partial", 2)
    assert (rows["ses"]["rank"], rows["ses"]["status"]) == (1, "complete")
    assert answer["warnings"] == ["2 of 5 forecasts of theta failed, so it has no rank. First problem: no convergence"]


def test_one_failure_does_not_hide_that_a_method_was_better(monkeypatch):
    market, calls = rising(monkeypatch), iter(range(100))

    def once_not(**settings):
        return {"error": "no convergence"} if next(calls) == 3 else forecast(**settings)

    monkeypatch.setattr(backtest_engine, "forecast", once_not)
    answer = market.test(methods=["drift"], steps=30)
    assert (_rows(answer)["drift"]["status"], _rows(answer)["drift"]["verdict"]) == ("partial", "better")
    assert answer["recommendation"]["beats_benchmark"] is False
    assert "but 1 of its 30 forecasts failed, so it is not recommended" in answer["recommendation"]["explanation"]


@pytest.mark.parametrize("bad", [
    {"error": "no convergence"}, {"forecast_price": [100.0, float("nan"), 100.0]}, {"forecast_price": []}, None,
    {"forecast_return": [0.0] * 3},
])
def test_no_usable_forecast_at_all_is_an_error(monkeypatch, bad):
    market = hourly(monkeypatch)
    with patch.object(backtest_engine, "forecast", return_value=bad):
        answer = market.test(methods=["theta", "ses"], steps=2, horizon=3)
    assert answer["success"] is False
    assert answer["status"] == "failed"
    assert answer["error_code"] == "forecast_backtest_no_successful_methods"
    assert answer["error"].startswith("No method made a usable forecast. theta: ")
    assert not {"recommendation", "trade_rule", "cost_model"} & set(answer)
    assert all(row["error"] and row["rank"] is None for row in answer["ranked_methods"])


def test_a_method_that_crashes_does_not_stop_the_test(monkeypatch):
    def respond(**settings):
        if settings["method"] == "theta":
            raise MemoryError("too large")
        return {"forecast_price": [100.0] * 12}

    market = hourly(monkeypatch)
    with patch.object(backtest_engine, "forecast", side_effect=respond):
        rows = _rows(market.test(methods=["theta", "ses"], steps=2))
    assert (rows["theta"]["status"], rows["theta"]["error"]) == ("failed", "too large")
    assert rows["ses"]["status"] == "complete"


def test_bars_without_a_price_fail_for_every_method(monkeypatch):
    market = hourly(monkeypatch)
    bars = market.brokers["H1"].bars
    whole = market.fetch("TEST", "H1", 160, end=None)
    whole.loc[whole["time"] == bars["time"].iloc[-3], "close"] = np.nan
    monkeypatch.setattr(backtest_engine, "_fetch_history", lambda *args, **kwargs: whole)
    answer = market.test(methods=["theta"], steps=5, detail="full")
    details = answer["results"]["theta"]["details"]
    assert [row["success"] for row in details] == [True, True, True, True, False]
    assert details[-1]["error"] == "Non-finite actual values"


def test_forecasts_that_end_early_are_named(monkeypatch):
    market = hourly(monkeypatch)
    with patch.object(backtest_engine, "forecast", return_value={"forecast_price": [100.0, 101.0]}):
        answer = market.test(methods=["theta"], steps=2)
    row = _rows(answer)["theta"]
    assert (row["status"], row["rank"]) == ("partial", None)
    assert "trades_observed" not in row
    assert "ended before the horizon" in answer["warnings"][0]


def test_wanted_test_points(monkeypatch):
    market = hourly(monkeypatch)
    wanted = [at(1_020), at(700), at(705)]
    answer = market.test(methods=["naive"], anchors=wanted, horizon=5, detail="full")
    assert answer["backtest_plan"] == {
        "anchor_mode": "explicit", "steps": 3, "horizon_bars": 5, "resolved_anchors": [at(700), at(705), at(1_020)],
        "anchor_resolution": "exact_bar_open",
        "starts_at_hours_utc": [5, 10, 13], "chosen_automatically": ["lookback"],
    }
    assert [row["anchor"] for row in answer["results"]["naive"]["details"]] == [at(700), at(705), at(1_020)]
    assert "warnings" not in answer


@pytest.mark.parametrize("timeframe, opens", [
    # An index rests for an hour every day, from 22:00 UTC on, and on weekends.
    ("H1", [hour for hour in range(24 * 120) if hour % 24 != 22 and hour // 24 % 7 < 5]),
    # Days begin at midnight on the broker's clock, which is not always known.
    ("D1", [24 * day for day in range(500) if day % 7 < 5]),
    ("D1", [24 * day - 2 for day in range(500) if day % 7 < 5]),
])
def test_a_test_can_be_repeated_with_its_own_test_points(monkeypatch, timeframe, opens):
    """These were refused, because the bars after them opened at other times than a live forecast would name."""
    bars = bars_from(random_walk(len(opens))).assign(time=[MONDAY + HOUR * float(hour) for hour in opens])
    market = Market(monkeypatch, **{timeframe: bars})
    settings = {"timeframe": timeframe, "methods": ["naive", "theta"], "detail": "full", "lookback": 60}
    first = market.test(steps=5, **settings)
    details = first["results"]["theta"]["details"]
    again = market.test(anchors=[row["anchor"] for row in details], **settings)
    assert again["status"] == "complete", again
    assert again["results"] == first["results"]


@pytest.mark.parametrize("last", [900, 1_400])
def test_wanted_test_points_do_not_depend_on_the_end_of_the_test(monkeypatch, last):
    answer = hourly(monkeypatch).test(
        methods=["theta"], anchors=[at(700), at(750)], horizon=5, end=at(last), lookback=60, detail="full",
    )
    details = answer["results"]["theta"]["details"]
    assert [(row["anchor"], row["training_bars_used"]) for row in details] == [(at(700), 60), (at(750), 60)]
    alone = hourly(monkeypatch).test(methods=["theta"], anchors=[at(750)], horizon=5, lookback=60, detail="full")
    assert details[1] == alone["results"]["theta"]["details"][0]


def test_wanted_test_points_replace_steps_spacing_and_start(monkeypatch):
    settings = {"methods": ["naive"], "anchors": [at(700), at(705)], "horizon": 5}
    plain = hourly(monkeypatch).test(**settings)
    assert hourly(monkeypatch).test(**settings, steps=9, spacing=1, start=at(1_300)) == plain


def test_wanted_test_points_that_do_not_exist_are_refused(monkeypatch):
    answer, _ = _refused(monkeypatch, methods=["naive"], anchors=[at(100), at(298)])
    assert answer["error_code"] == "forecast_backtest_anchor_resolution_failed"
    assert [issue["reason"] for issue in answer["anchor_resolution_issues"]] == ["incomplete_horizon"]
    answer, requests = _refused(monkeypatch, methods=["naive"], anchors=[at(100), at(100)])
    assert [issue["reason"] for issue in answer["anchor_resolution_issues"]] == ["duplicate_resolution"]
    assert requests == []


@pytest.mark.parametrize("quantity, method, field", [("price", "theta", "forecast"), ("volatility", "ewma", "forecast_sigma")])
def test_a_filter_that_looks_ahead_sees_nothing_after_the_test_point(monkeypatch, quantity, method, field):
    # As in a live forecast, the filter gets the bars up to the test point, so the errors are honest.
    closes, denoise = random_walk(1_100), {"method": "butterworth", "causality": "zero_phase"}
    jump = np.where(np.arange(len(closes)) > 1_050, 1.5, 1.0)
    first, second = (
        Market(monkeypatch, H1=bars_from(prices)).test(
            quantity=quantity, methods=[method], anchors=[at(1_050)], denoise=denoise, detail="full",
        )["results"][method]["details"][0]
        for prices in (closes, closes * jump)
    )
    assert first[field] == second[field]


def test_a_filter_that_looks_ahead_is_judged_like_any_other_setting(monkeypatch):
    answer = rising(monkeypatch).test(methods=["drift"], steps=20, denoise={"method": "ema", "causality": "zero_phase"})
    assert answer["recommendation"]["method"] == "drift"
    assert "its newest values still change when more bars arrive" in answer["denoise_note"]
    assert "warnings" not in answer
    causal = rising(monkeypatch).test(methods=["drift"], steps=20, denoise={"method": "ema", "causality": "causal"})
    assert causal["recommendation"]["method"] == "drift" and "denoise_note" not in causal


def test_full_detail_shows_every_forecast_and_its_trade(monkeypatch):
    answer = hourly(monkeypatch).test(methods=["theta"], steps=3, detail="full")
    assert answer["detail"] == "full"
    result = answer["results"]["theta"]
    assert result["metrics"]["trades_observed"] == len(result["details"]) == 3
    for row in result["details"]:
        assert len(row["forecast"]) == len(row["actual"]) == 12
        assert row["position"] == ("long" if row["expected_return"] > 0 else "short")
        assert row["trade_return"] < row["trade_return_gross"]


def test_costs_lower_the_result(monkeypatch):
    def average(**costs):
        answer = hourly(monkeypatch).test(methods=["theta"], trade_threshold=0.0, **costs)
        return answer["ranked_methods"][0]["avg_return_per_trade_pct"]

    # 9 instead of 1 basis points of spread.
    assert average(spread_bps=1.0) - average(spread_bps=9.0) == pytest.approx(0.08, abs=0.001)


def test_the_answer_says_which_moves_are_worth_a_trade(monkeypatch):
    market = hourly(monkeypatch, spread_bps=20.0)
    answer = market.test(methods=["theta", "ses"], detail="full")
    assert "by more than 0.204%" in answer["trade_rule"]  # The spread and twice the slippage of 0.2 basis points.
    for result in answer["results"].values():
        traded = [row for row in result["details"] if "trade_return" in row]
        assert len(traded) == 50 - result["forecasts_not_traded"]
        assert all(abs(row["expected_return"]) > 0.00204 for row in traded)
    every = market.test(methods=["theta", "ses"], trade_threshold=0)
    assert "ends above the last close, sell" in every["trade_rule"]
    assert not any("forecasts_not_traded" in row for row in every["ranked_methods"])


def test_trades_can_be_left_out(monkeypatch):
    answer = hourly(monkeypatch).test(methods=["theta"], steps=3, simulate_trades=False, detail="full")
    assert not {"trade_rule", "cost_model", "cost_quality"} & set(answer)
    assert "metrics" not in answer["results"]["theta"]


def test_the_answer_names_the_brokers_spelling(monkeypatch):
    market = hourly(monkeypatch)
    monkeypatch.setattr(backtest_engine, "resolve_forecast_symbol", lambda symbol: ("TEST", symbol))
    answer = backtest.forecast_backtest("te/st", methods=["naive"], steps=2, simulate_trades=False)
    assert (answer["symbol"], answer["symbol_requested"]) == ("TEST", "te/st")
    assert market.requests


def test_gaps_and_repeated_bars_are_reported(monkeypatch):
    bars = bars_from(random_walk(300))
    market = Market(monkeypatch, H1=bars)
    warning = "Removed 1 duplicate candle timestamp(s)."
    quality = {"raw_bars_fetched": 301, "warnings": [warning]}
    loaded = market.fetch("TEST", "H1", 200, end=None)
    loaded.attrs = {"history_quality": quality, "warnings": [warning]}
    monkeypatch.setattr(backtest_engine, "_fetch_history", lambda *args, **kwargs: loaded)
    answer = market.test(methods=["naive"], steps=2, detail="full")
    assert answer["history_quality"] == quality
    assert warning in answer["warnings"]
    assert "history_quality" not in market.test(methods=["naive"], steps=2)


@pytest.mark.parametrize("settings, cleaned", [
    ({"methods": ["chronos2"]}, True),
    ({"methods": ["ensemble"], "params_per_method": {"ensemble": {"methods": ["theta", "chronos2"]}}}, True),
    ({"methods": ["theta"]}, False),
])
def test_graphics_memory_is_released_after_large_models(monkeypatch, settings, cleaned):
    market = hourly(monkeypatch)
    with (
        patch.object(backtest_engine, "forecast", return_value={"forecast_price": [100.0] * 12}),
        patch.object(backtest_engine, "cleanup_forecast_gpu_runtime") as cleanup,
        patch("mtdata.forecast.gpu_runtime._pytorch_is_built_for_a_gpu", return_value=True),
        # The large models are not installed everywhere.
        patch("mtdata.forecast.forecast_validation.forecast_method_resolution_error", return_value=None),
        patch("mtdata.forecast.forecast_registry.get_available_forecast_methods", return_value=["chronos2", "theta"]),
    ):
        assert market.test(steps=2, **settings)["success"] is True
    assert cleanup.called is cleaned


def test_an_unknown_commission_is_a_warning_with_a_code(monkeypatch):
    answer = rising(monkeypatch).test(methods=["drift"], horizon=5, steps=20, commission_bps_per_side=None)
    assert answer["cost_model"]["commission_source"] == "none_found"
    codes = [warning["code"] for warning in answer["warnings"] if isinstance(warning, dict)]
    assert codes == ["commission_unavailable"]


def test_a_request_is_passed_on_completely(monkeypatch):
    with patch.object(backtest, "forecast_backtest", return_value={"success": True}) as run:
        request = ForecastBacktestRequest(
            symbol="TEST", methods=["theta"], horizon=5, steps=3, spacing=10, lookback=80, trade_threshold=0.01,
            slippage_bps=0.3, spread_bps=1.0, commission_bps_per_side=0.1, include_financing=False, detail="full",
        )
        assert backtest.run_forecast_backtest(request) == {"success": True}
    passed = run.call_args.kwargs
    for name in (
        "symbol", "methods", "horizon", "steps", "spacing", "lookback", "trade_threshold", "slippage_bps", "spread_bps",
        "commission_bps_per_side", "include_financing", "detail", "anchors", "start", "end", "params",
    ):
        assert passed[name] == getattr(request, name)
