"""Combining several volatility methods."""

import numpy as np
import pytest

from mtdata.forecast import volatility as vol

from ._helpers import PriceHistory

VALUES = ("volatility_per_bar", "volatility_horizon", "volatility_annualized")


@pytest.fixture(scope="module")
def market():
    return PriceHistory(100)


def _members(result):
    return [row["method"] for row in result["components"]]


def test_the_default_combines_the_methods_that_did_best_together(market):
    pytest.importorskip("arch")
    result = market.forecast(horizon=4, method="ensemble")
    assert _members(result) == result["params_used"]["methods"] == ["adaptive", "har_rv", "egarch"]
    assert "component_errors" not in result
    for key in VALUES:
        assert result[key] == pytest.approx(np.mean([row[key] for row in result["components"]]))


def test_the_default_leaves_out_what_cannot_work(market, monkeypatch):
    # HAR-RV measures its history in days, so it cannot follow a number of bars.
    monkeypatch.setattr(vol, "_ARCH_AVAILABLE", False)
    assert _members(market.forecast(method="ensemble")) == ["adaptive", "har_rv"]
    result = market.forecast(method="ensemble", lookback=500)
    assert _members(result) == ["adaptive"]
    assert result["data_window"]["bars_used"] == 500
    assert "component_errors" not in result


def test_settings_reach_every_method_or_only_the_named_one(market):
    params = {"methods": "ewma,rolling_std", "time_of_day": "no", "lookback": 400, "method_params": {"rolling_std": {"window": 50}}}
    rows = market.forecast(method="ensemble", params=params)["components"]
    assert [row["params_used"]["lookback"] for row in rows] == [400, 400]
    assert [row["params_used"]["time_of_day"] for row in rows] == [False, False]
    assert rows[1]["params_used"]["window"] == 50
    assert "window" not in rows[0]["params_used"]


@pytest.mark.parametrize(("params", "message"), [
    ({"methods": ["adaptive", "bogus"]}, "Unknown ensemble component method(s): bogus"),
    ({"methods": ["adaptive", "ensemble"]}, "Unknown ensemble component method(s): ensemble"),
    ({"methods": []}, "at least one valid component"),
    ({"aggregator": "best"}, "Use mean, median, or weighted"),
    ({"methods": ["adaptive"], "method_params": {"ewma": {"lambda_": 0.9}}}, "not combined: ewma"),
    ({"method_params": {"adaptive": 5}}, "one set of parameters for each method"),
])
def test_settings_that_cannot_work_are_refused(market, params, message):
    market.calls.clear()
    assert message in market.forecast(method="ensemble", params=params)["error"]
    assert market.calls == []


@pytest.mark.parametrize(("aggregator", "expected"), [("median", np.median), ("weighted", lambda x: x @ [0.6, 0.3, 0.1])])
def test_other_ways_to_combine(market, aggregator, expected):
    params = {"methods": ["adaptive", "rolling_std", "parkinson"], "aggregator": aggregator}
    if aggregator == "weighted":
        params["weights"] = [6, 3, 1]
    result = market.forecast(horizon=4, method="ensemble", params=params)
    for key in VALUES:
        assert result[key] == pytest.approx(expected(np.array([row[key] for row in result["components"]])))
    kind = {"median": "median", "weighted": "weighted mean"}[aggregator]
    assert result["annualization_formula"] == f"{kind} of the components' volatility_annualized"


@pytest.mark.parametrize(("methods", "proxy", "message"), [
    (None, "squared_return", "None of the combined methods uses a proxy: adaptive"),
    (["adaptive", "ewma"], "abs_return", "None of the combined methods uses a proxy: adaptive, ewma. Omit proxy"),
    (["adaptive", "theta"], "nonsense", "Unsupported proxy: nonsense."),
])
def test_a_proxy_without_effect_is_refused(market, methods, proxy, message):
    market.calls.clear()
    params = {"methods": methods} if methods else None
    assert message in market.forecast(method="ensemble", proxy=proxy, params=params)["error"]
    assert market.calls == []
    used = market.forecast(method="ensemble", proxy="squared_return", params={"methods": ["adaptive", "theta"]})
    assert used["proxy"] == used["components"][1]["proxy"] == "squared_return"


def test_a_method_can_have_another_proxy_than_the_others(market):
    params = {"methods": ["ets", "theta"], "method_params": {"theta": {"proxy": "squared_return"}}}
    result = market.forecast(method="ensemble", proxy="log_r2", params=params)
    assert [row["proxy"] for row in result["components"]] == ["log_r2", "squared_return"]


def test_a_failed_method_is_disclosed_and_the_others_are_used():
    result = PriceHistory(20).forecast(method="ensemble", params={"methods": ["adaptive", "har_rv"]})
    assert result["success"] is True
    assert _members(result) == ["adaptive"]
    problem = result["component_errors"][0]
    assert (problem["method"], problem["error_code"]) == ("har_rv", "insufficient_history")
    assert result["warning"] == "1 ensemble component(s) failed."


def test_a_common_cause_of_all_failures_is_named():
    result = PriceHistory(30, size=0.0).forecast(method="ensemble", params={"methods": ["adaptive", "ewma"]})
    assert result["error_code"] == "volatility_ensemble_all_components_failed"
    assert "did not change" in result["error"]
    result = PriceHistory(20).forecast(method="ensemble", params={"methods": ["har_rv", "bipower"]})
    assert "Unknown ensemble component" in result["error"]


def test_ensembles_work_while_the_market_is_closed():
    # Every method used to fail on weekends, because the loader found no bars after the start of its window.
    history = PriceHistory(100, weekends=False)
    result = history.forecast(method="ensemble", symbol="EURUSD", as_of="2024-04-07T12:00Z")
    assert result["success"] is True
    assert "component_errors" not in result
    assert result["last_bar_open"] == "2024-04-05T23:00Z"


def test_compact_answers_round_the_components_as_well(market):
    rows = market.forecast("M5", method="ensemble", params={"methods": ["adaptive", "ewma"]}, detail="compact")["components"]
    for row in rows:
        assert set(row) == {"method", *VALUES}
        assert all(len(f"{row[key]:.12g}".lstrip("0.")) <= 6 for key in VALUES)


def test_components_can_be_hidden(market):
    params = {"methods": ["adaptive", "ewma"], "expose_components": "no"}
    assert "components" not in market.forecast(method="ensemble", params=params)
