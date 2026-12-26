"""stationarity_test on a random walk, on its steps, and on a price that keeps returning to a mean."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from mtdata.core.diagnostics import stationarity_test
from tests.services.candles._market import CODES


def _ask(symbol="EURUSD", **request) -> dict:
    return stationarity_test(symbol=symbol, json=True, **request)


@pytest.fixture
def pair(market):
    market = market()
    market.trade("EURUSD", "H1", days=60)
    return market


def test_steps_of_a_random_walk_are_stationary_and_the_answer_says_what_that_means(pair):
    answer = _ask()
    assert answer["conclusion"] == "stationary"
    assert "does not mean that the price returns to a mean" in answer["verdict"]


@pytest.mark.parametrize("target", ["log_price", "close"])
def test_a_random_walk_does_not_return_to_a_mean(pair, target):
    answer = _ask(target=target)
    assert answer["conclusion"] == "non_stationary"
    assert answer["verdict"].startswith("The price behaves like a random walk.")


def test_a_price_that_returns_to_its_mean_is_named_with_a_caution(pair):
    bars = pair.bars["EURUSD", CODES["H1"]]
    noise = np.random.default_rng(1).standard_normal(len(bars))
    bars["close"] = 1.07 * np.exp(lfilter([1.0], [1.0, -0.8], 5e-4 * noise))
    bars["high"], bars["low"] = np.maximum(bars["open"], bars["close"]), np.minimum(bars["open"], bars["close"])
    answer = _ask(target="log_price")
    assert answer["conclusion"] == "stationary"
    assert "A few random walks look like this by chance" in answer["verdict"]


def test_with_a_trend_the_verdict_speaks_of_the_trend(pair):
    assert _ask(target="log_price", trend="ct")["verdict"].endswith("returns to a straight trend.")


def test_tests_that_disagree_are_explained(pair):
    """The price falls for two weeks and then rises. ADF and PP call its changes stationary, KPSS does not."""
    turn = pd.Timestamp("2026-12-09", tz="America/New_York")
    pair.trade("EURUSD", "H1", days=60, drift=lambda local: np.where(local < turn, -1.5e-5, 1.5e-5))
    answer = _ask()
    assert {row["test"]: row["stationary"] for row in answer["items"]} == {"adf": True, "kpss": False, "pp": True}
    assert answer["conclusion"] == "mixed"
    assert "a trend began or ended" in answer["verdict"]


def test_the_end_of_the_table_is_a_bound_and_no_warning(pair):
    """Nearly every answer had a warning about it."""
    row = next(row for row in _ask()["items"] if row["test"] == "kpss")
    assert (row["p_value"], row["p_value_bound"]) == (0.1, ">0.1")
    row = next(row for row in _ask(target="close")["items"] if row["test"] == "kpss")
    assert (row["p_value"], row["p_value_bound"]) == (0.01, "<0.01")
    assert "warnings" not in _ask()



def test_no_p_value_is_exactly_zero(pair):
    """ADF and Phillips-Perron gave 0.0 for a statistic beyond the end of their table."""
    rows = {row["test"]: row for row in _ask()["items"]}
    for test in ("adf", "pp"):
        assert (rows[test]["p_value"] == 0) is (rows[test].get("p_value_bound") == "<0.0001")
    assert rows["adf"]["p_value_bound"] == "<0.0001"
