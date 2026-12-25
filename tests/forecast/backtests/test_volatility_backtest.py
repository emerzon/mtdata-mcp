"""Backtests of volatility forecasts."""

import math
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast import backtest_engine, volatility

from ._market import HOUR, MONDAY, Market, at, bars_from, hourly, random_walk

FIVE_MINUTES = HOUR // 12


def _after(label, **later):
    return datetime.fromisoformat(label) + timedelta(**later)


def _rows(answer):
    return {row["method"]: row for row in answer["ranked_methods"]}


def _with(monkeypatch, forecasts, **settings):
    """Run a backtest with these volatility forecasts instead of real ones."""
    market = hourly(monkeypatch, 300)
    answers = iter(forecasts)

    def respond(**call):
        return {"volatility_horizon": 0.01} if call["method"] == "adaptive" else next(answers)

    with patch.object(backtest_engine, "forecast_volatility", side_effect=respond) as fit:
        answer = market.test(quantity="volatility", **{"methods": ["ewma"], "horizon": 3, "detail": "full", **settings})
    return answer, [call.kwargs for call in fit.call_args_list if call.kwargs["method"] != "adaptive"]


def test_methods_are_compared_with_the_default_method(monkeypatch):
    answer = hourly(monkeypatch, 2_200).test(quantity="volatility", steps=8)
    assert answer["status"] == "complete"
    assert answer["ranked_by"] == "avg_qlike"
    rows = _rows(answer)
    assert set(rows) == {"adaptive", "ewma"}
    assert rows["adaptive"]["verdict"] == "same_as_benchmark"
    assert answer["benchmark"]["method"] == answer["recommendation"]["method"] == "adaptive"
    assert answer["benchmark"]["avg_qlike"] == rows["adaptive"]["avg_qlike"]
    assert answer["units"]["avg_rmse"] == "return_fraction"
    # Volatility names no direction, so there is nothing to trade.
    assert not {"trade_rule", "cost_model"} & set(answer)


def test_a_much_better_method_is_recommended(monkeypatch):
    closes = random_walk(300)
    realized = [math.sqrt(np.sum(np.diff(np.log(closes[-3 * step - 1:][:4])) ** 2)) for step in range(20, 0, -1)]
    answer, _ = _with(monkeypatch, [{"volatility_horizon": sigma} for sigma in realized], steps=20, spacing=3)
    assert answer["recommendation"]["method"] == "ewma"
    assert answer["recommendation"]["beats_benchmark"] is True
    result = answer["results"]["ewma"]
    assert result["avg_qlike"] == pytest.approx(0.0, abs=1e-12)
    assert result["error_vs_benchmark_pct"] == -100.0


def test_every_forecast_ends_with_its_test_point(monkeypatch):
    _, calls = _with(monkeypatch, [{"volatility_horizon": 0.01}] * 2, steps=2, spacing=5, lookback=60)
    assert [call["as_of"] for call in calls] == [at(300 - 3 - 5), at(300 - 3)]
    assert all(call["params"] == {"lookback": 60} for call in calls)
    assert all(call["detail"] == "full" for call in calls)


def test_bars_are_loaded_once_and_give_the_same_forecasts(monkeypatch):
    market = hourly(monkeypatch, 2_200)
    answer = market.test(quantity="volatility", methods=["ewma", "parkinson"], steps=4, detail="full")
    assert len(market.requests) == 1
    for method in ("ewma", "parkinson"):
        for row in answer["results"][method]["details"]:
            alone = volatility.forecast_volatility(
                "TEST", "H1", 12, method=method, as_of=_after(row["anchor"], hours=1).isoformat(), detail="full",
            )
            assert row["forecast_sigma"] == alone["volatility_horizon"]
            assert row["training_bars_used"] == alone["data_window"]["bars_used"]


@pytest.mark.parametrize("window", [{}, {"end": at(1_300)}, {"start": at(900)}, {"anchors": [at(850), at(900)]}])
def test_a_short_history_is_loaded_once_too(monkeypatch, window):
    """If the broker has fewer bars than a method would like, each forecast once asked for them again."""
    market = hourly(monkeypatch, 1_400)
    settings = {} if "anchors" in window else {"steps": 4}
    answer = market.test(quantity="volatility", methods=["ewma", "parkinson"], detail="full", **settings, **window)
    assert answer["status"] == "complete"
    # A start needs one request for its period, and one for the bars before it.
    assert len(market.requests) == (2 if "start" in window else 1)
    for method in ("ewma", "parkinson"):
        for row in answer["results"][method]["details"]:
            alone = volatility.forecast_volatility(
                "TEST", "H1", 12, method=method, as_of=_after(row["anchor"], hours=1).isoformat(), detail="full",
            )
            assert row["forecast_sigma"] == alone["volatility_horizon"]


@pytest.mark.parametrize("found, again", [
    ({"newest_bars_missing": "many", "warnings": ["Recent bars may still be loading."]}, True),
    ({"newest_bars_missing": None, "warnings": ["On 2026-08-31, the price fell to 20% overnight, as after a stock split."]}, False),
])
def test_only_bars_that_mt5_is_still_loading_are_asked_for_again(monkeypatch, found, again):
    """A stock split stays in the history forever, so the note about it is no reason to ask."""
    market = hourly(monkeypatch, 1_400)

    def fetch(*args, **bounds):
        bars = market.fetch(*args, **bounds)
        bars.attrs.update(found)
        return bars

    monkeypatch.setattr(backtest_engine, "_fetch_history", fetch)
    answer = market.test(quantity="volatility", methods=["ewma"], steps=3)
    assert answer["status"] == "complete"
    assert (len(market.requests) > 3) is again


def test_daily_forecasts_of_har_rv_need_few_enough_bars(monkeypatch):
    """The five-minute bars of a default test over two years were more than the terminal should be asked for."""
    days = 700
    market = Market(
        monkeypatch,
        D1=bars_from(random_walk(days), step=24 * HOUR),
        M15=bars_from(random_walk(days * 96, step=0.0005), step=HOUR // 4),
    )
    answer = market.test(quantity="volatility", methods=["har_rv"], timeframe="D1", steps=30)
    assert answer["status"] == "complete"
    (request,) = [request for request in market.requests if request["timeframe"] != "D1"]
    assert request["timeframe"] == "M15"
    # The first forecast learns from half a year, which can have ended with a long holiday.
    first = datetime.fromisoformat(answer["analysis_time_window"]["evaluation_start"])
    assert (first - datetime.fromisoformat(request["start"])).days == 190


def _trading_hours(days, step, *, first_day=0):
    """Times of bars of a stock that trades from 14:30 to 21:00 UTC on weekdays."""
    opened = MONDAY + 14.5 * HOUR + np.arange(0, 6.5 * HOUR, step)
    return np.concatenate([opened + day * 24 * HOUR for day in range(first_day, days) if day % 7 < 5])


def _stock(monkeypatch, days, *, first_day=0):
    """Daily bars of a stock and its quarter hours, which begin at ``first_day``."""
    daily = [day for day in range(days) if day % 7 < 5]
    quarters = _trading_hours(days, HOUR / 4, first_day=first_day)
    return Market(
        monkeypatch,
        D1=bars_from(random_walk(len(daily))).assign(time=[MONDAY + day * 24.0 * HOUR for day in daily]),
        M15=bars_from(random_walk(len(quarters), step=0.0005)).assign(time=quarters),
    )


def test_a_long_test_of_a_stock_counts_only_the_bars_that_it_has(monkeypatch):
    """Its 700 days hold 13,000 quarter hours of trading. A market that never closes would have 67,000."""
    monkeypatch.setattr(backtest_engine, "MAX_BARS_PER_READ", 30_000)
    market = _stock(monkeypatch, 700)
    answer = market.test(quantity="volatility", methods=["har_rv"], timeframe="D1", steps=5, spacing=80)
    assert answer["status"] == "complete", answer.get("error")
    asked = [request["start"] for request in market.requests if request["timeframe"] == "M15"]
    # First a look at the newest four weeks, then the whole period, and nothing for single forecasts.
    assert len(asked) == 2 and asked[1] < asked[0]


def test_a_test_that_needs_too_many_short_bars_is_refused(monkeypatch):
    monkeypatch.setattr(backtest_engine, "MAX_BARS_PER_READ", 30_000)
    market = Market(
        monkeypatch,
        D1=bars_from(random_walk(700), step=24 * HOUR),
        M15=bars_from(random_walk(40 * 96), start=MONDAY + 660 * 24 * HOUR, step=HOUR // 4),
    )
    answer = market.test(quantity="volatility", methods=["har_rv"], timeframe="D1", steps=30)
    assert answer["error_code"] == "history_request_too_large"
    assert "more than 30,000 M15 bars for har_rv" in answer["error"] and "longer rv_timeframe" in answer["remediation"]
    # Four weeks were enough to see that.
    (request,) = [request for request in market.requests if request["timeframe"] == "M15"]
    assert (datetime.fromisoformat(request["end"]) - datetime.fromisoformat(request["start"])).days == 28


@pytest.mark.parametrize("first_day, worked", [(400, 9), (None, 0)])
def test_a_short_history_of_short_bars_is_asked_for_only_once(monkeypatch, first_day, worked):
    """Each of the forecasts before it once asked again, for half a year of bars that the broker does not have."""
    market = _stock(monkeypatch, 700, first_day=first_day or 0)
    if first_day is None:
        del market.brokers["M15"]
    answer = market.test(
        quantity="volatility", methods=["har_rv"], timeframe="D1", steps=15, spacing=20,
        params_per_method={"har_rv": {"days": 60}}, detail="full",
    )
    assert len([request for request in market.requests if request["timeframe"] == "M15"]) == 1
    details = answer["results"]["har_rv"]["details"]
    assert [row["success"] for row in details] == [False] * (15 - worked) + [True] * worked
    assert "Not enough closed M15 bars are available" in details[0]["error"]


def test_har_rv_gets_its_shorter_bars(monkeypatch):
    market = Market(
        monkeypatch,
        H1=bars_from(random_walk(2_400)),
        # The last 60 days.
        M5=bars_from(random_walk(60 * 288, step=0.0005), start=MONDAY + 960 * HOUR, step=FIVE_MINUTES),
    )
    answer = market.test(
        quantity="volatility", methods=["har_rv"], horizon=3, steps=2, spacing=12, detail="full",
        params_per_method={"har_rv": {"days": 40, "rv_timeframe": "M5", "window_w": 3, "window_m": 5}},
    )
    assert answer["status"] == "complete"
    # One request for each timeframe, however many test points there are.
    assert sorted(request["timeframe"] for request in market.requests) == ["H1", "M5"]
    for row in answer["results"]["har_rv"]["details"]:
        # Forty days of returns need one bar more.
        assert row["training_bars_used"] == 40 * 24 * 12 + 1
        assert row["params_used"]["days"] == 40
        window = row["data_window"]
        assert datetime.fromisoformat(window["end"]) == _after(row["anchor"], minutes=55)
        assert datetime.fromisoformat(window["start"]) == _after(row["anchor"], minutes=55, days=-40)


@pytest.mark.parametrize("settings", [
    {"lookback": 2_160},
    {"params": {"lookback": 2_160}},
    {"params": {"lookback": None}},
    {"params_per_method": {"har_rv": {"lookback": 2_160}}},
    {"methods": ["ensemble"], "lookback": 2_160, "params_per_method": {"ensemble": {"methods": ["ewma", "har_rv"]}}},
    {"methods": ["ensemble"], "params": {"lookback": 2_160}, "params_per_method": {"ensemble": {"methods": "ewma,har_rv"}}},
    {"methods": ["ensemble"], "params_per_method": {
        "ensemble": {"methods": ["ewma", "har_rv"], "method_params": {"har_rv": {"lookback": None}}},
    }},
])
def test_har_rv_takes_days_instead_of_a_lookback(monkeypatch, settings):
    market = hourly(monkeypatch, 300)
    answer = market.test(quantity="volatility", **{"methods": ["har_rv"], **settings})
    assert answer["success"] is False
    assert answer["error_code"] == "har_rv_lookback_unsupported"
    assert "params.days" in answer["error"]
    assert market.requests == []


def test_a_lookback_of_another_method_does_not_reach_har_rv(monkeypatch):
    _, calls = _with(
        monkeypatch, [{"volatility_horizon": 0.02}] * 2, methods=["har_rv", "ewma"], steps=1,
        params_per_method={"ewma": {"lookback": 60}},
    )
    assert [(call["method"], call["params"]) for call in calls] == [("har_rv", None), ("ewma", {"lookback": 60})]


def test_an_ensemble_without_har_rv_accepts_a_lookback(monkeypatch):
    own = {"methods": ["ewma", "rolling_std"], "lookback": 60}
    answer, calls = _with(
        monkeypatch, [{"volatility_horizon": 0.02}], methods=["ensemble"], steps=1, params_per_method={"ensemble": own},
    )
    assert answer["status"] == "complete"
    assert calls[0]["params"] == own


def test_contradicting_lookbacks_are_refused(monkeypatch):
    market = hourly(monkeypatch, 300)
    answer = market.test(
        quantity="volatility", methods=["ewma"], lookback=100, params_per_method={"ewma": {"lookback": 60}},
    )
    assert answer["error_code"] == "conflicting_lookback"
    assert market.requests == []


def test_the_proxy_stays_the_same_at_every_test_point(monkeypatch):
    params = {"theta": {"proxy": "abs_return", "seasonality": 24}}
    _, calls = _with(
        monkeypatch, [{"volatility_horizon": 0.02}] * 3, methods=["theta"], steps=3, params_per_method=params,
    )
    assert [call["params"] for call in calls] == [params["theta"]] * 3
    assert params == {"theta": {"proxy": "abs_return", "seasonality": 24}}


def test_a_proxy_for_a_method_that_takes_none_is_refused_before_prices_are_loaded(monkeypatch):
    market = hourly(monkeypatch, 300)
    answer = market.test(quantity="volatility", methods=["theta", "ewma"], params={"proxy": "log_r2"})
    assert (answer["error_code"], market.requests) == ("unknown_parameter", [])


@pytest.mark.parametrize("params, steps", [
    ({}, 50), ({"seasonality": 12}, 50), ({"seasonality": 24}, 10), ({"seasonal_order": [0, 1, 1, 24]}, 10),
])
def test_only_a_long_season_makes_sarima_slow(monkeypatch, params, steps):
    # It takes a tenth of a second for a forecast without a season, and more than one with a day of hours.
    market = Market(monkeypatch, H1=bars_from(random_walk(3_000)))
    monkeypatch.setattr(backtest_engine, "forecast_volatility", lambda **_: {"success": True, "volatility_horizon": 0.01})
    answer = market.test(quantity="volatility", methods=["sarima"], params=params)
    assert answer["backtest_plan"]["steps"] == steps
    assert any("because sarima takes long" in text for text in answer.get("warnings", [])) is (steps == 10)


def test_one_bad_forecast_only_costs_its_own_test_point(monkeypatch):
    answer, _ = _with(monkeypatch, [{"volatility_horizon": -0.2}, {"volatility_horizon": 0.01}], steps=2)
    result = answer["results"]["ewma"]
    assert (answer["status"], result["status"], result["failed_tests"]) == ("partial", "partial", 1)
    good = result["details"][1]
    assert result["avg_rmse"] == pytest.approx(abs(0.01 - good["realized_sigma"]))


def test_realized_volatility_sums_the_moves_after_the_test_point(monkeypatch):
    answer, _ = _with(monkeypatch, [{"volatility_horizon": 0.03}], steps=1)
    moves = np.diff(np.log(random_walk(300)[-4:]))
    row = answer["results"]["ewma"]["details"][0]
    assert row["realized_sigma"] == pytest.approx(math.sqrt(np.sum(moves ** 2)))
    assert row["rmse"] == pytest.approx(0.03 - row["realized_sigma"])


def test_full_detail_keeps_the_evidence_of_every_forecast(monkeypatch):
    evidence = {
        "params_used": {"lookback": 60}, "input_evidence": {"source": {"row_sha256": "a" * 64}},
        "fit_diagnostics": {"converged": True}, "denoise_used": {"method": "ema"},
        "denoise_application": {"status": "applied"}, "proxy": "squared_return", "trust_level": "usable",
        "history_policy_ok": True, "clipped_forecast_steps": 1, "warnings": ["bounded warning"],
        "warning": "one component failed", "components": [{"method": "ewma"}],
        "component_errors": [{"method": "garch", "error_code": "not_ready"}],
        "data_window": {"start": "s", "end": "e", "bars_used": 60},
    }
    answer, _ = _with(monkeypatch, [{"volatility_horizon": 0.02, **evidence}], steps=1)
    row = answer["results"]["ewma"]["details"][0]
    assert {key: row[key] for key in evidence} == evidence
    for detail in ("compact", "standard", "summary"):
        short, _ = _with(monkeypatch, [{"volatility_horizon": 0.02, **evidence}], steps=1, detail=detail)
        assert "results" not in short
        assert not set(evidence) & set(_rows(short)["ewma"])


def test_a_failed_forecast_keeps_its_evidence(monkeypatch):
    failure = {
        "success": False, "error": "not ready", "error_code": "garch_fit_not_ready", "remediation": "use another method",
        "input_evidence": {"source": {"row_count": 100}}, "fit_diagnostics": {"optimizer": {"success": False}},
    }
    answer, _ = _with(monkeypatch, [failure], steps=1)
    assert answer["error_code"] == "forecast_backtest_no_successful_methods"
    row = answer["results"]["ewma"]["details"][0]
    assert {key: row[key] for key in failure} == failure
    assert _rows(answer)["ewma"]["error"] == "not ready"


def test_forecasts_that_call_themselves_unusable_are_not_scored(monkeypatch):
    unusable = {
        "success": True, "volatility_horizon": 0.0, "proxy": "squared_return", "trust_level": "unusable",
        "history_policy_ok": False, "clipped_forecast_steps": 3,
    }
    answer, _ = _with(monkeypatch, [unusable], steps=1)
    row = answer["results"]["ewma"]["details"][0]
    assert row["success"] is False
    assert row["error_code"] == "volatility_forecast_unusable"
    assert row["trust_level"] == "unusable"


def test_too_few_bars_are_reported_for_every_method(monkeypatch):
    answer = hourly(monkeypatch, 70).test(quantity="volatility", methods=["yang_zhang", "garch"], steps=1, horizon=1)
    rows = _rows(answer)
    assert rows["garch"]["status"] == "failed"
    assert rows["garch"]["error"]
    assert rows["yang_zhang"]["status"] == "complete"
