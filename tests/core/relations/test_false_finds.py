"""How often the tools find relations that do not exist, and whether they find those that do.

The tools promise at most 5%. With 50 calls and fixed seeds, 7 hits are far more than that allows. The tools before had
13 to 25.
"""

import numpy as np
import pytest

from ._market import (
    cointegration,
    correlations,
    lead,
    links,
    returning,
    waves,
)

CALLS = 50
MOST = 6
EIGHT = [f"S{number}" for number in range(8)]


def _count(market, found, draw, *symbols):
    """In how many calls something is found."""
    market, hits = market(), 0
    for seed in range(CALLS):
        market.draw(dict(zip(symbols, draw(np.random.default_rng(seed)))))
        hits += bool(found(*symbols))
    return hits


def test_unrelated_markets_have_no_leader(market):
    """It named one in 28% to 33% of all calls."""
    assert _count(market, lambda *pair: lead(*pair)["leader"], lambda rng: waves(rng, 510, 2), "A", "B") <= MOST


def test_unrelated_markets_have_no_wrong_interval_of_their_correlation(market):
    """In 30% of all calls with eight symbols, one of the 28 intervals excluded the true correlation of zero."""
    def wrong(*symbols):
        rows = correlations(*symbols)["items"]
        return any(row["ci_familywise_low"] > 0 or row["ci_familywise_high"] < 0 for row in rows)

    assert _count(market, wrong, lambda rng: waves(rng, 510, 8), *EIGHT) <= MOST


def test_unrelated_markets_with_common_waves_of_volatility_do_not_predict_each_other(market):
    """The plain test took the waves for links: in 18% to 52% of all calls with seven forex pairs."""
    assert _count(
        market, lambda *symbols: links(*symbols)["items"], lambda rng: waves(rng, 510, 3, together=0.6), *EIGHT[:3],
    ) <= MOST


def _cointegrated(answer):
    """Whether Johansen's test found one relation, or Engle-Granger's a pair."""
    rows = answer.get("items", ())
    return answer.get("cointegration_rank") == 1 or any(row["relationship"] == "cointegrated" for row in rows)


@pytest.mark.parametrize("method", ["engle_granger", "johansen"])
def test_unrelated_prices_are_not_cointegrated(market, method):
    def found(*symbols):
        return _cointegrated(cointegration(*symbols, method=method))

    assert _count(market, found, lambda rng: rng.normal(size=(2, 510)), "A", "B") <= MOST


def test_two_markets_with_an_echo_of_their_own_moves_do_not_lead_each_other(market):
    """They move together, and each gives back a tenth of its last move. So the last move of one goes with this one of
    the other, although nobody leads. With 5,000 bars, the tool named a leader in every call."""
    market, named, seen = market(), 0, 0
    for seed in range(10):
        both = np.random.default_rng(seed).normal(size=(2, 5_010))
        both[1] = 0.8 * both[0] + 0.6 * both[1]
        market.draw({"A": returning(both[0], -0.1), "B": returning(both[1], -0.1)})
        answer = lead("A", "B", window_bars=5_000, max_lag=5)
        named += bool(answer["leader"])
        seen += answer["best_nonzero"]["significant"]
        assert links("A", "B", window_bars=5_000)["result"] == "no_links_found"
    assert seen == 10 and named <= 1
    assert answer["verdict"].startswith("No lead: the correlation at lag")
    assert "only repeats the last moves of" in answer["verdict"]


def test_a_market_that_really_moves_first_is_found_by_both_tools(market):
    market, named, linked = market(), 0, 0
    for seed in range(20):
        moves = waves(np.random.default_rng(seed), 512, 2)
        market.draw({"FIRST": moves[0][2:], "LATER": moves[1][2:] + 0.6 * moves[0][:-2]})
        answer = lead("FIRST", "LATER")
        named += (answer["leader"], answer["follower"], answer["best_nonzero"]["lag"]) == ("FIRST", "LATER", 2)
        found = links("FIRST", "LATER")["items"]
        linked += bool(found) and (found[0]["cause"], found[0]["effect"]) == ("FIRST", "LATER")
    assert named >= 17 and linked >= 17


@pytest.mark.parametrize("count", [31, 500])
def test_the_interval_holds_a_known_correlation(market, count):
    """With 31 samples, the interval missed it in 10% to 21% of all calls."""
    market, held = market(), 0
    for seed in range(CALLS):
        market.draw(dict(zip("AB", waves(np.random.default_rng(seed), 510, 2, together=0.7))))
        row, = correlations("A", "B", window_bars=count)["items"]
        held += row["ci_familywise_low"] <= 0.7 <= row["ci_familywise_high"]
    assert held >= CALLS - MOST


@pytest.mark.parametrize("method", ["engle_granger", "johansen"])
def test_prices_that_belong_together_are_found_without_a_drift(market, method):
    """Johansen's test called every third such pair stationary, and Engle-Granger's check refused every fifth."""
    market, found = market(), 0
    for seed in range(CALLS):
        rng = np.random.default_rng(seed)
        wander, distance = np.cumsum(rng.normal(size=510)), returning(rng.normal(size=510), 0.8)
        market.draw({"A": 100 * np.exp(1e-3 * wander), "B": 50 * np.exp(1e-3 * (0.8 * wander + distance))}, prices=True)
        found += _cointegrated(cointegration("A", "B", method=method))
    assert found >= 42


@pytest.mark.parametrize("method", ["engle_granger", "johansen"])
def test_a_price_that_returns_to_a_mean_by_itself_is_not_called_cointegrated(market, method):
    """Johansen's test found a relation in 70% of such cases, which was only this one price."""
    market, refused = market(), 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        market.draw({
            "CALM": 1 + 1e-3 * returning(rng.normal(size=510), 0.8),
            "WANDERS": np.exp(1e-3 * np.cumsum(rng.normal(size=510))),
        }, prices=True)
        answer = cointegration("CALM", "WANDERS", method=method)
        refused += "CALM returned to a mean by itself" in answer["message"]
        assert not answer.get("items") and not answer.get("cointegrating_vectors")
    assert refused >= 19
