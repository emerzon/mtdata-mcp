"""What trading on past forecasts would have earned."""

import numpy as np
import pytest

from mtdata.forecast.backtest_trades import trade_forecasts, trade_rule

from ._market import Broker, bars_from

# Up by 1 per bar, then down by 1 per bar.
BARS = bars_from([100, 101, 102, 103, 104, 103, 102, 101, 100, 99])
FREE = {"spread_bps": 0.0, "slippage_bps": 0.0, "commission_bps_per_side": 0.0, "include_financing": False}


def _trade(signals, bars=BARS, *, horizon=2, threshold=0.0, broker=None, first_bar=1, last_bar=9, **costs):
    return trade_forecasts(
        signals, bars, symbol="TEST", timeframe="H1", horizon=horizon, threshold=threshold, first_bar=first_bar,
        last_bar=last_bar, costs={**FREE, "gateway": broker or Broker(bars), **costs},
    )


def test_a_trade_runs_from_the_next_open_to_the_end_of_the_forecast():
    results = _trade({"theta": {0: 0.01, 4: -0.01}})
    first, second = results.by_test["theta"][0], results.by_test["theta"][4]
    assert first == {
        "position": "long", "entry_time": "2024-01-01T01:00:00Z", "entry_price": 100.0,
        "exit_time": "2024-01-01T03:00:00Z", "exit_price": 102.0, "cost_bps": 0.0,
        "trade_return_gross": pytest.approx(0.02), "trade_return": pytest.approx(0.02),
    }
    assert (second["position"], second["entry_price"], second["exit_price"]) == ("short", 104.0, 102.0)
    metrics = results.by_method["theta"]["metrics"]
    assert metrics["trades_observed"] == 2
    assert metrics["cumulative_return_pct"] == pytest.approx(100 * (1.02 * (1 + 2 / 104) - 1))
    assert results.by_method["theta"]["evidence"]["classification"] == "inconclusive"


def test_a_forecast_that_the_open_already_passed_is_traded_like_any_other():
    bars = BARS.copy()
    # The forecast expected 101, and the market opened at 103.
    bars.loc[1, "open"] = 103.0
    trade = _trade({"theta": {0: 0.01}}, bars).by_test["theta"][0]
    assert (trade["position"], trade["entry_price"], trade["exit_price"]) == ("long", 103.0, 102.0)
    assert trade["trade_return"] == pytest.approx(102 / 103 - 1)


def test_costs_are_charged_once_per_trade():
    results = _trade({"theta": {0: 0.01}}, slippage_bps=2.0, spread_bps=1.0, commission_bps_per_side=0.5)
    trade = results.by_test["theta"][0]
    assert trade["cost_bps"] == pytest.approx(2 * 2 + 1 + 2 * 0.5, abs=0.1)
    assert trade["trade_return_gross"] - trade["trade_return"] == pytest.approx(0.0006, abs=1e-5)
    assert results.cost_model["round_trip_cost_bps"] == pytest.approx(6.0, abs=0.1)


def test_real_quotes_price_the_spread():
    results = _trade({"theta": {0: 0.01}}, broker=Broker(BARS, spread_bps=5.0), spread_bps=None)
    assert results.by_test["theta"][0]["cost_bps"] == pytest.approx(5.0, abs=0.01)
    assert results.cost_model["spread_source"] == "real_quotes"
    assert results.cost_quality == "observed"


def test_forecasts_below_the_threshold_are_not_traded():
    results = _trade({"theta": {0: 0.004, 4: -0.02}}, threshold=0.005)
    assert list(results.by_test["theta"]) == [4]
    none = _trade({"theta": {0: 0.004}, "ses": {0: 0.0}, "drift": {0: 0.01}}, threshold=0.005)
    assert none.by_method["theta"]["metrics_available"] is False
    assert none.by_method["theta"]["metrics_reason"] == none.by_method["ses"]["metrics_reason"] == "no_trades"
    assert none.by_method["drift"]["metrics"]["trades_observed"] == 1
    nothing = _trade({"ses": {0: 0.0}})
    assert nothing.cost_model is None and not nothing.warnings


def test_moves_that_cannot_pay_for_a_trade_are_not_traded_by_default():
    """Every forecast that differed from the last close was traded, even if it expected nothing."""
    # A trade costs 100 basis points, so the forecast has to expect more than 1%.
    results = _trade({"theta": {0: 0.0099, 2: 0.02, 4: -0.011}, "ses": {0: 0.001, 4: 0.0}}, threshold=None, spread_bps=100.0)
    assert results.threshold == pytest.approx(0.01)
    assert list(results.by_test["theta"]) == [2, 4]
    theta, ses = results.by_method["theta"], results.by_method["ses"]
    assert (theta["metrics"]["trades_observed"], theta["forecasts_not_traded"]) == (2, 1)
    assert (ses["metrics_reason"], ses["forecasts_not_traded"]) == ("no_trades", 2)
    assert results.cost_model["round_trip_cost_bps"] == pytest.approx(100.0)
    # Zero trades all that name a direction, and a number is kept whatever a trade costs.
    every = _trade({"theta": {0: 0.0099, 2: 0.02, 4: -0.011}}, threshold=0.0, spread_bps=100.0)
    assert (len(every.by_test["theta"]), every.by_method["theta"]["forecasts_not_traded"]) == (3, 0)
    assert list(_trade({"theta": {0: 0.0099, 2: 0.02}}, threshold=0.015, spread_bps=1.0).by_test["theta"]) == [2]


def test_the_average_cost_decides_and_not_that_of_the_trade_itself():
    # A seller pays the spread at the exit, which nobody knows when the trade begins.
    broker = Broker(BARS, spread_bps=[0, 10, 0, 90, 0, 0, 0, 0, 0, 0])
    results = _trade({"theta": {0: 0.0045, 2: 0.0055}}, broker=broker, threshold=None, spread_bps=None)
    assert results.threshold == pytest.approx(0.005, rel=0.01)
    assert list(results.by_test["theta"]) == [2]


def test_nothing_is_traded_if_no_move_pays_for_it():
    nothing = _trade({"ses": {0: 0.001}, "drift": {4: -0.002}}, threshold=None, spread_bps=100.0)
    assert {result["metrics_reason"] for result in nothing.by_method.values()} == {"no_trades"}
    assert nothing.cost_model is None and nothing.threshold == pytest.approx(0.01)


@pytest.mark.parametrize("bad_open", [0.0, -1.0, np.nan, np.inf])
def test_a_missing_price_withholds_the_result_of_that_method_only(bad_open):
    bars = BARS.copy()
    bars.loc[5, "open"] = bad_open
    results = _trade({"theta": {0: 0.01, 4: -0.01}, "ses": {0: 0.01}}, bars)
    assert results.by_method["theta"]["metrics_available"] is False
    assert results.by_method["theta"]["metrics_reason"] == "missing_fill_price"
    assert "theta" not in results.by_test
    assert results.by_method["ses"]["metrics_available"] is True


def test_bars_without_opening_prices_cannot_be_traded():
    results = _trade({"theta": {0: 0.01}}, BARS.drop(columns="open"), broker=Broker(BARS))
    assert results.by_method["theta"]["metrics_reason"] == "missing_fill_price"


def test_an_unknown_spread_withholds_all_results():
    results = _trade({"theta": {0: 0.01}, "ses": {0: 0.0}}, spread_bps=None)
    assert results.by_method["theta"]["metrics_reason"] == "cost_model_unavailable"
    assert results.by_method["ses"]["metrics_reason"] == "no_trades"
    assert "spread_bps" in results.warnings[0]


def test_the_drawdown_counts_losses_of_open_trades():
    bars = bars_from([100, 100, 90, 120])
    metrics = _trade({"theta": {0: 0.01}}, bars, horizon=3, last_bar=3).by_method["theta"]["metrics"]
    assert metrics["cumulative_return_pct"] == pytest.approx(20.0)
    assert metrics["max_drawdown_pct"] == pytest.approx(10.0)


def test_yearly_figures_use_the_whole_tested_period():
    rng = np.random.default_rng(1)
    bars = bars_from(100 * np.exp(np.cumsum(rng.normal(0, 0.001, 3_000))))
    signals = {anchor: 0.01 for anchor in range(100, 2_900, 50)}
    metrics = _trade({"theta": signals}, bars, first_bar=101, last_bar=2_999).by_method["theta"]["metrics"]
    assert metrics["evaluation_bars"] == 2_899
    assert metrics["trades_per_year"] == pytest.approx(56 / metrics["evaluation_years"])


def test_many_methods_that_guess_rarely_look_good_or_bad(monkeypatch):
    """Judged alone, one of eight methods was called positive in 19% of such tests, and one negative in 17%."""
    monkeypatch.setattr("gc.collect", lambda *_args: 0)  # The correction starts it every time.
    found = {"positive": 0, "negative": 0}
    for seed in range(150):
        rng = np.random.default_rng(seed)
        bars = bars_from(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 602))))
        guesses = {f"m{number}": {anchor: rng.choice((-1.0, 1.0)) for anchor in range(0, 600, 12)} for number in range(8)}
        results = _trade(guesses, bars, horizon=12, last_bar=600).by_method.values()
        for verdict in found:
            found[verdict] += any(result["evidence"]["classification"] == verdict for result in results)
    assert max(found.values()) / 150 <= 0.04


def test_the_rule_is_described_in_plain_words():
    assert trade_rule(12, 0.0) == (
        "Buy at the next bar's open if the forecast ends above the last close, sell if it ends below, "
        "and close the trade after 12 bars."
    )
    assert "by more than 0.5%" in trade_rule(12, 0.005)
    assert "after one bar" in trade_rule(1, 0.0)
    at_cost = trade_rule(12, 0.0000617, at_cost=True)
    assert "above the last close by more than 0.00617%, sell" in at_cost
    # The trades that are left can cost another amount on average, which cost_model shows.
    assert at_cost.endswith("Trading every forecast would cost that much on average, so smaller moves cannot pay.")
    # If nobody knows the spread, the results are withheld, but the rule is still the same.
    assert "by more than a trade costs" in trade_rule(12, None, at_cost=True)
    # A broker can pay more interest than a trade costs.
    assert trade_rule(12, 0.0, at_cost=True) == trade_rule(12, 0.0)
