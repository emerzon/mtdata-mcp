"""causal_discover_signals: whose past moves help to predict another market, and what an empty answer means."""

import numpy as np
import pytest
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.tsatools import lagmat

from ._market import links, messages, returning


@pytest.fixture
def moves():
    """LATER repeats a part of what FIRST did a bar ago."""
    first, own, other = np.random.default_rng(1).normal(size=(3, 2_020))
    return {"FIRST": first, "LATER": own + 0.4 * np.r_[0, first[:-1]], "OTHER": other}


def test_only_links_that_chance_hardly_explains_are_listed(market, moves):
    market().draw(moves)
    answer = links("FIRST", "LATER", "OTHER", window_bars=2_000)
    assert answer["result"] == "links_found"
    assert [(row["cause"], row["effect"]) for row in answer["items"]] == [("FIRST", "LATER")]
    assert answer["items"][0].keys() == {"cause", "effect", "lag", "p_value", "samples"}
    assert answer["context"]["directed_tests"] == 6 and answer["pagination"]["total"] == 1
    assert "That proves no cause" in answer["message"]


def test_the_full_answer_lists_every_direction_once(market, moves):
    """It had all pairs in three places, and the number of tests in six."""
    market().draw(moves)
    answer = links("FIRST", "LATER", "OTHER", window_bars=2_000, detail="full")
    assert len({(row["cause"], row["effect"]) for row in answer["items"]}) == len(answer["items"]) == 6
    assert [row["significant"] for row in answer["items"]] == [True] + [False] * 5
    assert not {"pairs", "tested_directions", "near_misses", "directed_tests", "undirected_pairs"} & answer.keys()


def test_pages_of_the_full_answer_add_up(market, moves):
    market().draw(moves)
    names = ("FIRST", "LATER", "OTHER")
    pages = [links(*names, detail="full", limit=4, offset=offset) for offset in (0, 4)]
    assert [row for page in pages for row in page["items"]] == links(*names, detail="full")["items"]
    assert pages[0]["pagination"]["next_offset"] == 4 and pages[1]["pagination"]["has_more"] is False


def test_the_p_value_comes_from_errors_that_allow_for_changing_volatility(market, moves):
    """Calculated with the library, and multiplied by the number of lags."""
    market().draw({name: moves[name] for name in ("FIRST", "LATER")}, "D1")
    rows = links("FIRST", "LATER", timeframe="D1", max_lag=3, detail="full")["items"]
    row = next(row for row in rows if row["cause"] == "FIRST")
    cause, effect = moves["FIRST"][-500:], moves["LATER"][-500:]
    expected = []
    for lag in (1, 2, 3):
        past = add_constant(np.column_stack([lagmat(effect, lag, trim="both"), lagmat(cause, lag, trim="both")]))
        restriction = np.eye(lag, past.shape[1], k=1 + lag)
        expected.append(OLS(effect[lag:], past).fit(cov_type="HC3", use_t=True).f_test(restriction).pvalue)
    assert row["lag"] == 1 + int(np.argmin(expected))
    assert row["p_value_lag_adjusted"] == pytest.approx(3 * min(expected), rel=0.01)


def test_p_values_are_raised_for_the_number_of_directions(market):
    symbols = [f"S{number}" for number in range(4)]
    market().draw(dict(zip(symbols, np.random.default_rng(2).normal(size=(4, 520)))))
    rows = links(*symbols, detail="full")["items"]
    single = [row["p_value_lag_adjusted"] for row in rows]
    assert single == sorted(single) and len(rows) == 12
    stepwise = np.maximum.accumulate([min(1.0, p * (12 - place)) for place, p in enumerate(single)])
    assert [row["p_value"] for row in rows] == pytest.approx(stepwise, rel=0.02)


def test_an_empty_answer_says_what_would_have_stood_out(market):
    market().draw(dict(zip("AB", np.random.default_rng(3).normal(size=(2, 520)))))
    answer = links("A", "B")
    assert answer["result"] == "no_links_found" and answer["items"] == []
    assert answer["message"].startswith("No link found. In 4")
    assert "10 tests, only a lagged correlation of about 0.13 or more" in answer["message"]


def test_the_warning_of_a_longer_window_is_a_smaller_correlation(market):
    market().draw(dict(zip("AB", np.random.default_rng(3).normal(size=(2, 5_020)))))
    assert "about 0.04 or more" in links("A", "B", window_bars=5_000)["message"]


def test_two_equal_markets_do_not_predict_each_other(market):
    """Each repeats its own past, and nobody can tell from which of the two that comes."""
    same = returning(np.random.default_rng(4).normal(size=520), 0.5)
    market().draw({"SHARE": same, "SHARE.EXT": same})
    assert links("SHARE", "SHARE.EXT")["result"] == "no_links_found"


def test_lags_longer_than_a_trading_day_are_named(market, moves):
    """A stock has six moves in a row on one day, so its moves can be compared with five earlier ones."""
    market().draw({name: moves[name][-600:] for name in ("FIRST", "LATER")}, like="TSLA.NAS")
    answer = links("FIRST", "LATER", max_lag=8)
    assert [(row["cause"], row["effect"]) for row in answer["items"]] == [("FIRST", "LATER")]
    assert "Not all lags could be tested" in messages(answer) and "FIRST-LATER (up to 5)" in messages(answer)


def test_a_price_that_did_not_move_is_named(market, moves):
    market().draw({**moves, "FLAT": np.zeros(2_020)})
    answer = links("FIRST", "LATER", "FLAT")
    assert "Not compared: FIRST-FLAT, LATER-FLAT. The price of FLAT did not change." in messages(answer)
    assert answer["context"]["directed_tests"] == 2


def test_a_price_that_moved_only_once_does_not_spoil_the_answer(market, moves):
    """The library refused to test it, and the whole call failed."""
    once = np.zeros(2_020)
    once[-100] = 5.0
    market().draw({**moves, "ONCE": once})
    answer = links("FIRST", "LATER", "ONCE", window_bars=2_000)
    assert [(row["cause"], row["effect"]) for row in answer["items"]] == [("FIRST", "LATER")]


@pytest.mark.parametrize("count", [3, 5, 8])
def test_a_symbol_with_a_handful_of_moves_does_not_spoil_the_answer(market, moves, count):
    """The library refused to test it, and the whole call failed."""
    market().draw({**moves, "NEW": moves["OTHER"][:count]})
    answer = links("FIRST", "LATER", "NEW", window_bars=2_000, max_lag=8)
    assert [(row["cause"], row["effect"]) for row in answer["items"]] == [("FIRST", "LATER")]
    assert ("Not compared: FIRST-NEW, LATER-NEW." in messages(answer)) == (count < 8)


def test_too_few_moves_in_a_row_are_an_error_with_advice(market, moves):
    market().draw({name: moves[name][-7:] for name in ("FIRST", "LATER")}, "D1")
    answer = links("FIRST", "LATER", timeframe="D1")
    assert answer["error_code"] == "insufficient_overlap" and "Raise window_bars" in answer["remediation"]
    assert answer["error"] == "No pair can be compared. FIRST-LATER: They have too few samples of moves in a row."


@pytest.mark.parametrize("request_, problem", [
    ({"window_bars": 18}, "max_lag=5 needs a window_bars of at least 19, not 18"),
    ({"max_lag": 0}, "greater than or equal to 1"),
    ({"significance": 1.0}, "less than 1"),
    ({"significance": float("nan")}, "significance"),
    ({"transform": "level"}, "'log_return', 'pct' or 'diff'"),
])
def test_a_wrong_request_is_explained(market, moves, request_, problem):
    market().draw(moves)
    answer = links("FIRST", "LATER", **request_)
    assert answer["error_code"] == "invalid_input" and problem in answer["error"]


def test_the_shortest_window_that_is_allowed_works(market, moves):
    market().draw(moves, "D1")
    assert links("FIRST", "LATER", timeframe="D1", window_bars=19, detail="full")["items"][0]["samples"] >= 14
