"""Smoothed prices: the answer says that they were smoothed, or that the filter failed."""

import pytest

from ._market import Market, steps, warnings


@pytest.fixture(scope="module")
def market():
    return Market(steps(*[(70, 1e-3), (50, 3e-3)] * 5), seed=2)


@pytest.mark.parametrize("denoise", ["ema", {"method": "ema"}, {"method": "ema", "keep_original": False}])
def test_a_filter_changes_the_answer_and_is_named(market, denoise):
    """As a text, the filter was ignored over HTTP, and the answer said that it had been applied."""
    raw, smoothed = market.ask("hmm"), market.ask("hmm", denoise=denoise)
    assert smoothed["denoise_method"] == "ema" and "denoise_method" not in raw
    assert smoothed["current_regime"]["volatility_pct"] < raw["current_regime"]["volatility_pct"]
    assert "Prices were smoothed with ema first" in warnings(smoothed)
    assert "smoothed" not in warnings(raw)


@pytest.mark.parametrize(("denoise", "reason"), [
    ({"method": "stl", "causality": "zero_phase", "params": {"period": 5_000}}, "period"),
    ({"method": "wavelet", "causality": "zero_phase", "params": {"level": 50}}, "level"),
    ({"method": "ema", "columns": ["high"]}, "not to close"),
    ({"method": "ema", "columns": ["nonsense"]}, "nonsense"),
])
def test_a_filter_that_left_the_closes_alone_is_an_error(market, denoise, reason):
    """These answered with the regime of the raw prices and denoise_applied=true."""
    answer = market.ask("hmm", denoise=denoise)
    assert answer["error_code"] == "denoise_failed", answer
    assert answer["error"].startswith(f"The filter {denoise['method']} failed, so there is no answer for smoothed prices. ")
    assert reason in answer["error"] and "base column" not in answer["error"]
    assert "denoise_describe" in answer["remediation"]


def test_a_filter_that_changes_nothing_has_not_smoothed_the_prices(market):
    answer = market.ask("hmm", denoise={"method": "median", "params": {"window": 1}})
    assert answer["current_regime"] == market.ask("hmm")["current_regime"]
    assert "returned output identical to input" in warnings(answer)
    assert "Prices were smoothed" not in warnings(answer)


def test_a_wrong_filter_is_refused(market):
    assert market.ask("hmm", denoise={"method": "ema", "span": -3})["success"] is False


def test_a_filter_that_does_nothing_is_none(market):
    assert market.ask(denoise={"method": "none"}) == market.ask()


def test_smoothed_prices_are_not_tested_for_a_trend(market):
    """With a filter, 25 to 43% of random walks were "trending", and none without."""
    answer = market.ask(denoise="kalman")
    assert answer["error_code"] == "incompatible_parameters"
    assert "a smoothed price looks like a trend even if there is none" in answer["error"]
    together = market.ask("all", denoise="ema")
    assert "rule_based" not in [row["method"] for row in together["methods"]]
    assert "rule_based is left out" in warnings(together)


def test_a_filter_that_knows_later_bars_is_no_use_for_live_trading(market):
    answer = market.ask("garch", denoise={"method": "savgol", "causality": "zero_phase"})
    assert "no use for live trading" in warnings(answer)
    assert "live trading" not in warnings(market.ask("garch", denoise="ema"))
