"""forecast_generate with quantity=volatility answers like the volatility tool."""

import json
from unittest.mock import patch

import pytest

from mtdata.forecast import volatility as vol
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases.generate import run_forecast_generate

from ._helpers import PriceHistory, waves


@pytest.fixture(scope="module")
def market():
    return PriceHistory(130, size=waves)


def _generate(history, **request):
    with patch.object(vol, "fetch_history_frame", history.fetch):
        return run_forecast_generate(ForecastGenerateRequest(symbol="BTCUSD", quantity="volatility", **request))


def _horizon_pct(answer):
    return answer["forecast"][0]["volatility_horizon_pct"]


def test_volatility_has_a_default_method_of_its_own(market):
    """The default for prices is an ensemble. For volatility it loaded half a year of five-minute bars."""
    market.calls.clear()
    answer = _generate(market)
    assert answer["method"] == "adaptive"
    assert _horizon_pct(answer) == market.forecast(horizon=12, detail="compact")["volatility_horizon_pct"]
    assert {call["timeframe"] for call in market.calls} == {"H1"}
    with patch("mtdata.forecast.forecast_engine.forecast_engine", return_value={"error": "enough"}) as engine:
        with pytest.raises(Exception, match="enough"):
            run_forecast_generate(ForecastGenerateRequest(symbol="BTCUSD"))
    assert engine.call_args.kwargs["method"] == "ensemble"


def test_only_the_full_answer_of_an_ensemble_contains_its_evidence(market):
    pytest.importorskip("arch")
    for detail in ("summary", "compact", "standard", "full"):
        answer = _generate(market, method="ensemble", detail=detail)
        assert [row["method"] for row in answer["components"]] == ["adaptive", "har_rv", "egarch"]
        text = json.dumps(answer)
        assert ("input_evidence" in text) == ("fit_diagnostics" in text) == (detail == "full")
        assert detail == "full" or len(text) < 3_000


@pytest.mark.parametrize(("method", "params"), [
    ("ewma", {"lambda_": 0.94}), ("har_rv", {"days": 60}), ("rolling_std", {"window": 50}), ("ets", {"trend": "add"}),
    ("adaptive", {"time_of_day": False, "lookback": 500}),
    ("ensemble", {"methods": ["ewma", "gk"], "aggregator": "weighted", "weights": [3, 1], "time_of_day": False}),
])
def test_every_setting_of_the_volatility_tool_is_accepted(market, method, params):
    """The settings of an ensemble were compared with those of the price method of that name, and refused."""
    answer = _generate(market, method=method, params=params)
    alone = market.forecast(horizon=12, method=method, params=params, detail="compact")
    assert _horizon_pct(answer) == alone["volatility_horizon_pct"]


@pytest.mark.parametrize(("method", "wrong", "similar"), [("ensemble", "mode", None), ("adaptive", "lookbak", "lookback")])
def test_unknown_settings_are_refused_with_the_names_that_exist(market, method, wrong, similar):
    answer = _generate(market, method=method, params={wrong: 1})
    assert answer["error_code"] == "unknown_parameter"
    assert answer["unknown_keys"] == [wrong] and "time_of_day" in answer["error"]
    assert not similar or similar in answer["suggestions"][wrong]


def test_quiet_one_minute_bars_keep_their_digits():
    """Six decimals left two digits of 1.2e-05, an error of some percent."""
    history = PriceHistory(10, seconds=60, size=1.23456e-5)
    short, answer = (_generate(history, timeframe="M1", horizon=3, detail=detail) for detail in ("compact", "standard"))
    exact = history.forecast("M1", 3)
    for key in ("volatility_per_bar", "volatility_horizon", "volatility_annualized"):
        assert answer[key] == answer["forecast"][0][key] == float(f"{exact[key]:.6g}")
        assert short["forecast"][0][f"{key}_pct"] == answer["forecast"][0][f"{key}_pct"] == float(f"{100 * exact[key]:.6g}")


def test_a_lookback_is_mentioned_only_if_there_were_fewer_bars(market):
    assert not [key for key in _generate(market, lookback=500) if "lookback" in key]
    short = _generate(PriceHistory(10), lookback=500)
    assert (short["requested_lookback"], short["effective_lookback"]) == (500, 240)


@pytest.mark.parametrize("detail", ["compact", "summary"])
def test_the_short_answer_gives_each_number_once(market, detail):
    """Each figure stood in the row as a fraction and in percent, and once more beside it."""
    pytest.importorskip("arch")
    answer = _generate(market, method="ensemble", detail=detail)
    row = answer["forecast"][0]
    assert list(row) == ["start_time", "end_time", "volatility_horizon_pct", "volatility_per_bar_pct", "volatility_annualized_pct"]
    assert answer["expected_move"] == pytest.approx(answer["last_price"] * row["volatility_horizon_pct"] / 100, rel=0.01)
    assert not [key for key in answer if key.startswith("volatility") or key in ("ci_status", "forecast_summary_mode")]
    for part in answer["components"]:
        assert set(part) == {"method", "volatility_horizon_pct", "volatility_per_bar_pct", "volatility_annualized_pct"}
