"""MT5 stores the lowest spread inside each bar. It must not pass for the usual one, and zero is a real value."""

import numpy as np

from ._market import CODES, codes, texts


def _spreads(answer):
    return [{name: value for name, value in row.items() if "spread" in name} for row in answer["data"]]


def test_a_recorded_zero_is_zero(market):
    """Zeros were replaced by null and called unavailable, although accounts with raw spreads do have them."""
    market = market()
    bars = market.load("EURUSD", "H1", 10)
    bars["spread"] = np.arange(len(bars)) % 3

    answer = market.ask(limit=3, include_spread=True, detail="full")

    assert sorted(row["spread_low_points"] for row in _spreads(answer)) == [0, 1, 2]
    assert all(row["spread_low"] == round(row["spread_low_points"] * 1e-5, 5) for row in _spreads(answer))
    units = answer["meta"]["units"]
    assert (units["spread_low"], units["spread_low_points"]) == ("absolute_price", "broker_points")


def test_only_zeros_are_no_reason_for_a_live_quote(market):
    market = market()
    market.load("EURUSD", "H1", 10)["spread"] = 0

    answer = market.ask(limit=3, include_spread=True)

    assert _spreads(answer) == [{"spread_low": 0.0, "spread_low_points": 0}] * 3
    assert not [name for name in answer if "spread" in name]
    assert (codes(answer), texts(answer)) == ([], "")


def test_the_default_answer_has_no_spreads(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    assert _spreads(market.ask(limit=3)) == [{}] * 3


def test_a_merged_bar_has_the_lowest_spread_of_its_bars(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    bars = market.bars["EURUSD", CODES["H1"]]
    bars["spread"] = 100 + np.arange(len(bars))[::-1] % 7

    single, merged = (
        _spreads(market.ask(limit=6, include_spread=True, **extra))
        for extra in ({}, {"simplify": {"mode": "resample", "bucket_seconds": 86_400}})
    )

    assert len(merged) == 1
    assert merged[0]["spread_low_points"] == min(row["spread_low_points"] for row in single)
    assert merged[0]["spread_low_points"] != single[-1]["spread_low_points"]
