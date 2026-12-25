"""cross_correlation: who moves first, by how many bars, and when nobody can tell."""

import numpy as np
import pytest

from ._market import CODES, lead, messages, returning


def _late(first, own, lag, share=0.7):
    """A market that repeats a part of the moves of another one some bars later."""
    return share * np.r_[np.zeros(lag), first[:-lag]] + np.sqrt(1 - share**2) * own


@pytest.fixture
def pair():
    return np.random.default_rng(1).normal(size=(2, 520))


@pytest.mark.parametrize("names", [("FIRST", "LATER"), ("LATER", "FIRST")])
def test_the_leader_is_named_whatever_the_order_of_the_request(market, pair, names):
    market().draw({"FIRST": pair[0], "LATER": _late(*pair, 3)})
    answer = lead(*names)
    assert (answer["leader"], answer["follower"]) == ("FIRST", "LATER")
    assert answer["verdict"].startswith("FIRST moved before LATER, by 3 bars. Chance hardly explains that. But few such")
    best = answer["best_nonzero"]
    assert answer["best_lag"] == best["lag"] == (3 if names[0] == "FIRST" else -3)
    assert answer["lag_convention"] == f"With a positive lag, {names[0]} moves first."
    assert best["significant"] is True
    assert 0.5 < best["ci_familywise_low"] < best["correlation"] < best["ci_familywise_high"]


def test_the_correlation_at_a_lag_is_that_of_moves_so_many_bars_apart(market, pair):
    market().draw(dict(zip("AB", pair)))
    answer = lead("A", "B", window_bars=100, max_lag=2, min_overlap=10, detail="full")
    first, second = pair[:, -100:]
    assert [row["lag"] for row in answer["items"]] == [-2, -1, 0, 1, 2]
    expected = [
        np.corrcoef(first[2:], second[:-2]), np.corrcoef(first[1:], second[:-1]), np.corrcoef(first, second),
        np.corrcoef(first[:-1], second[1:]), np.corrcoef(first[:-2], second[2:]),
    ]
    # One weekend lies in the window, and its move counts at no lag.
    found = [row["correlation"] for row in answer["items"]]
    assert found == pytest.approx([matrix[0, 1] for matrix in expected], abs=0.06)
    assert [row["samples"] for row in answer["items"]] == [95, 97, 99, 97, 95]
    assert answer["zero_lag"] == answer["items"][2] and answer["context"]["lags_tested"] == 5
    assert "items" not in lead("A", "B")


def test_markets_that_move_in_the_same_bar_have_no_leader(market, pair):
    market().draw({"A": pair[0], "B": pair[0] + pair[1]})
    answer = lead("A", "B")
    assert answer["leader"] is answer["follower"] is None and answer["best_lag"] == 0
    assert answer["zero_lag"]["ci_familywise_low"] > 0.5
    # Before, it said only that nothing was found, although 500 bars show nothing weaker than 0.14.
    assert answer["verdict"] == (
        f"No lead found. In {answer['best_nonzero']['samples']} samples, only a lagged correlation of about 0.15 or more "
        "would stand out from chance."
    )


def test_the_answer_shows_the_correlation_at_the_best_lag(market):
    """best_lag had the largest correlation, and best_nonzero the clearest one. In 23% of answers, they differed."""
    market, lags = market(), []
    for seed in range(10):
        market.draw(dict(zip("AB", np.random.default_rng(seed).normal(size=(2, 520)))))
        answer = lead("A", "B", max_lag=5)
        both = {row["lag"]: abs(row["correlation"]) for row in (answer["zero_lag"], answer["best_nonzero"])}
        assert both[answer["best_lag"]] == max(both.values())
        lags.append(answer["best_lag"])
    assert 0 in lags and len(set(lags)) > 3


@pytest.mark.parametrize("transform", ["level", "log_level"])
def test_prices_have_no_leader_because_nothing_is_tested(market, transform):
    """The answer said that nothing was tested, and still named a leader in every fourth call with unrelated prices."""
    wander = np.random.default_rng(10).normal(size=(2, 520))
    market().draw(dict(zip("AB", wander)))
    answer = lead("A", "B", transform=transform)
    assert abs(answer["best_nonzero"]["correlation"]) > 0.7
    assert answer["leader"] is answer["follower"] is None
    assert not {"significant", "ci_familywise_low"} & answer["best_nonzero"].keys()
    assert answer["verdict"].startswith("Nothing was tested")


def test_a_lead_as_long_as_the_longest_lag_is_named_with_a_hint(market, pair):
    """It was suppressed. And 19% of unrelated markets got the hint, although there was nothing to look for."""
    market().draw({"FIRST": pair[0], "LATER": _late(*pair, 3), "OTHER": np.random.default_rng(2).normal(size=520)})
    answer = lead("FIRST", "LATER", max_lag=3)
    assert answer["leader"] == "FIRST" and "Raise max_lag" in messages(answer)
    assert "Raise max_lag" not in messages(lead("FIRST", "LATER", max_lag=5))
    for lag in range(1, 8):
        assert "warnings" not in lead("FIRST", "OTHER", max_lag=lag)


def test_the_first_bar_of_a_day_does_not_follow_the_last_one_of_the_day_before(market):
    """Moves over a night were taken for the next bar, so they decided whether one market leads another."""
    market, (first, second) = market(), np.random.default_rng(3).normal(size=(2, 511))
    market.draw({"A": first, "B": second}, like="TSLA.NAS")
    times = market.bars["A", CODES["H1"]]["time"]
    nights = np.flatnonzero(np.diff(times[:-1]) > 3_600)
    second[nights] = 20 * first[nights - 1]  # B opens where A was heading when it closed.
    market.draw({"A": first, "B": second}, like="TSLA.NAS")
    naive = np.corrcoef(first[:-1], second[1:])[0, 1]
    answer = lead("A", "B", max_lag=3, detail="full")
    row = next(row for row in answer["items"] if row["lag"] == 1)
    assert naive > 0.3
    assert answer["leader"] is None and abs(row["correlation"]) < 0.15


def test_on_daily_bars_monday_follows_friday(market, pair):
    market().draw({"FIRST": pair[0], "LATER": _late(*pair, 1)}, "D1")
    answer = lead("FIRST", "LATER", timeframe="D1", max_lag=2)
    assert answer["leader"] == "FIRST" and answer["best_nonzero"]["samples"] == 499


def test_a_stock_with_one_bar_a_day_can_be_compared(market, pair):
    """The shared loader refused its H8 bars as daily ones."""
    market().draw({"FIRST": pair[0][-150:], "LATER": _late(*pair, 1)[-150:]}, "H8", like="TSLA.NAS")
    answer = lead("FIRST", "LATER", timeframe="H8", window_bars=140, max_lag=2)
    assert answer["leader"] == "FIRST" and answer["best_nonzero"]["samples"] == 139


def test_lags_for_which_the_markets_are_not_open_long_enough_are_named(market, pair):
    """Seven hours a day: no two moves of a stock are 6 to 17 hours apart."""
    market().draw({"FIRST": pair[0], "LATER": _late(*pair, 1)}, like="TSLA.NAS")
    answer = lead("FIRST", "LATER")
    assert answer["leader"] == "FIRST"
    assert "of the lags up to 20 have too few samples and are left out, the first of them" in messages(answer)
    assert answer["context"]["lags_tested"] < 20


def test_more_lags_than_the_period_has_bars_are_named(market, pair):
    """The call failed with "operands could not be broadcast together"."""
    market().draw({"FIRST": pair[0], "LATER": _late(*pair, 1)})
    answer = lead("FIRST", "LATER", start="2026-12-21", max_lag=100, min_overlap=20)
    assert answer["leader"] == "FIRST" and "of the lags up to 100 have too few samples" in messages(answer)


def test_too_few_moves_in_a_row_are_an_error_with_advice(market, pair):
    market().draw(dict(zip("AB", pair[:, :64])), like="TSLA.NAS")
    answer = lead("A", "B", window_bars=60, min_overlap=55, max_lag=2)
    assert answer["error_code"] == "insufficient_overlap" and answer["remediation"] == "Raise window_bars."


def test_a_pattern_that_repeats_itself_has_no_leader(market):
    """Such markets are the same at many lags, so each of them seems to lead."""
    pattern = np.tile([1.0, -2.0, 0.5, 0.5], 130) + np.random.default_rng(4).normal(0, 1e-3, 520)
    market().draw({"A": pattern, "B": pattern})
    answer = lead("A", "B")
    assert answer["leader"] is None and answer["best_nonzero"]["significant"] is True


def test_a_market_that_repeats_only_itself_is_no_follower(market):
    both = np.random.default_rng(5).normal(size=(2, 5_010))
    market().draw({"A": returning(both[0], 0.15), "B": returning(0.9 * both[0] + 0.4 * both[1], 0.15)})
    answer = lead("A", "B", window_bars=5_000, max_lag=5)
    assert answer["best_nonzero"]["significant"] is True and answer["leader"] is None
    follower = "B" if answer["best_nonzero"]["lag"] > 0 else "A"
    assert f"does not stand out any more once the last moves of {follower} itself are" in answer["verdict"]


@pytest.mark.parametrize("names", [("A", "B"), ("B", "A")])
def test_an_echo_does_not_hide_a_lead_at_another_lag(market, names):
    """The clearest correlation was only an echo, so the answer said that nobody leads."""
    both = np.random.default_rng(6).normal(size=(2, 5_010))
    first = returning(both[0], -0.2)
    market().draw({"A": first, "B": returning(0.8 * both[0] + 0.6 * both[1], -0.2) + 0.12 * np.r_[[0] * 3, first[:-3]]})
    answer = lead(*names, window_bars=5_000, max_lag=5, detail="full")
    clearest = min(
        (row for row in answer["items"] if row["lag"]),
        key=lambda row: -max(row["ci_familywise_low"], -row["ci_familywise_high"]),
    )
    assert abs(clearest["lag"]) == 1
    assert (answer["leader"], answer["follower"], abs(answer["best_nonzero"]["lag"])) == ("A", "B", 3)
    assert answer["verdict"].startswith("A moved before B, by 3 bars.")


def test_without_lags_only_the_same_bar_is_compared(market, pair):
    market().draw(dict(zip("AB", pair)))
    answer = lead("A", "B", max_lag=0)
    assert answer["best_nonzero"] is None and answer["zero_lag"]["samples"] < 500
    assert answer["verdict"] == "No other lag than 0 was tested." and "warnings" not in answer


def test_ranks_show_a_lead_that_one_wild_move_hides(market, pair):
    later = _late(*pair, 2)
    later[300] = 400.0
    market().draw({"FIRST": pair[0], "LATER": later})
    assert lead("FIRST", "LATER")["leader"] is None
    assert lead("FIRST", "LATER", method="spearman")["leader"] == "FIRST"


@pytest.mark.parametrize("request_, problem", [
    ({"symbols": "A"}, "Name exactly two symbols"),
    ({"symbols": "A,B,C"}, "Name exactly two symbols"),
    ({"symbols": "A,A"}, "Name at least two different symbols: A, A all mean A."),
    ({"symbols": "A,B", "window_bars": 60}, "need a window_bars of at least 70, not 60"),
    ({"symbols": "A,B", "max_lag": 480}, "need a window_bars of at least 530, not 500"),
])
def test_a_wrong_request_is_explained(market, pair, request_, problem):
    market().draw(dict(zip("AB", pair)))
    answer = lead(**request_)
    assert answer["error_code"] == "invalid_input" and problem in answer["error"]
