"""correlation_matrix: the numbers, their order, and what the answer says about gaps, prices and missing pairs."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ._market import CODES, cointegration, correlations, lead, links, messages


@pytest.fixture
def moves():
    """A and B move together, C against them, and D by itself."""
    common, *own = np.random.default_rng(1).normal(size=(5, 520))
    return {"A": common + 0.5 * own[0], "B": common + own[1], "C": -common + 1.5 * own[2], "D": own[3]}


def test_it_compares_the_moves_of_the_last_closed_bars(market, moves):
    market().draw(moves)
    answer = correlations("A", "B", window_bars=200)
    row, = answer["items"]
    assert " ".join(row) == "symbol1 symbol2 correlation ci_familywise_low ci_familywise_high samples"
    assert (row["symbol1"], row["symbol2"], row["samples"]) == ("A", "B", 200)
    assert row["correlation"] == pytest.approx(np.corrcoef(moves["A"][-200:], moves["B"][-200:])[0, 1], abs=1e-4)
    assert row["ci_familywise_low"] < row["correlation"] < row["ci_familywise_high"]
    context = answer["context"]
    assert (context["period_start"], context["period_end"]) == ("2026-12-10T07:00Z", "2026-12-22T15:00Z")
    assert context["interval"] == "95% confidence that the interval holds the true correlation"
    assert "warnings" not in answer and "data_quality" not in answer


def test_the_strongest_pairs_come_first_whatever_their_sign(market, moves):
    market().draw(moves)
    rows = correlations(*moves)["items"]
    strengths = [abs(row["correlation"]) for row in rows]
    assert strengths == sorted(strengths, reverse=True) and len(rows) == 6
    assert (rows[0]["symbol1"], rows[0]["symbol2"]) == ("A", "B") and min(row["correlation"] for row in rows) < -0.4


def test_pairs_are_ordered_before_their_correlations_are_rounded(market):
    line = np.random.default_rng(2).normal(size=520)
    market().draw({"A": line, "NEARLY": line + 1e-4 * np.random.default_rng(3).normal(size=520), "SAME": line})
    rows = correlations("A", "NEARLY", "SAME")["items"]
    assert [row["correlation"] for row in rows] == [1.0, 1.0, 1.0]
    assert (rows[0]["symbol1"], rows[0]["symbol2"]) == ("A", "SAME")


def test_intervals_widen_with_the_number_of_pairs(market, moves):
    market().draw(moves)
    alone, = correlations("A", "B")["items"]
    among = correlations(*moves)
    together = among["items"][0]
    assert together["correlation"] == alone["correlation"]
    assert together["ci_familywise_low"] < alone["ci_familywise_low"]
    assert together["ci_familywise_high"] > alone["ci_familywise_high"]
    assert among["context"]["interval"] == "95% confidence that all 6 intervals hold the true correlation"


def test_spearman_compares_ranks(market, moves):
    moves["B"][400] = 500.0  # One wild move, which hides that the others go together.
    market().draw(moves)
    plain, = correlations("A", "B", window_bars=300)["items"]
    ranked, = correlations("A", "B", window_bars=300, method="spearman")["items"]
    expected = stats.spearmanr(moves["A"][-300:], moves["B"][-300:]).statistic
    assert ranked["correlation"] == pytest.approx(expected, abs=1e-4)
    assert abs(plain["correlation"]) < 0.2 and ranked["ci_familywise_low"] > 0.4


@pytest.mark.parametrize("transform", ["pct", "diff"])
def test_other_measures_of_a_move(market, moves, transform):
    market().draw(moves)
    closes = pd.DataFrame({name: 100 * np.exp(1e-3 * np.r_[0, np.cumsum(moves[name])]) for name in "AB"})
    changes = (closes.pct_change() if transform == "pct" else closes.diff()).iloc[-500:]
    row, = correlations("A", "B", transform=transform)["items"]
    assert row["correlation"] == pytest.approx(changes["A"].corr(changes["B"]), abs=1e-4)


@pytest.mark.parametrize("transform", ["level", "log_level"])
def test_prices_have_no_interval_because_unrelated_ones_look_related(market, transform):
    wander = np.random.default_rng(10).normal(size=(2, 520))
    market().draw(dict(zip("AB", wander)))
    answer = correlations("A", "B", transform=transform)
    row, = answer["items"]
    assert abs(row["correlation"]) > 0.5 and row["samples"] == 500
    assert not {"ci_familywise_low", "ci_familywise_high"} & row.keys() and "interval" not in answer["context"]
    assert "Prices of unrelated markets often look correlated" in messages(answer)


def test_pages_add_up_and_the_matrix_always_has_all_pairs(market, moves):
    market().draw(moves)
    whole = correlations(*moves, detail="full")
    pages = [correlations(*moves, detail="full", limit=2, offset=offset) for offset in (0, 2, 4)]
    assert [row for page in pages for row in page["items"]] == whole["items"]
    assert [page["pagination"].get("next_offset") for page in pages] == [2, 4, None]
    for page in pages:
        assert page["matrix"] == whole["matrix"]
    matrix = pd.DataFrame(whole["matrix"])
    assert (np.diag(matrix) == 1).all() and matrix.equals(matrix.T) and matrix.notna().all().all()
    assert "matrix" not in correlations(*moves)


def test_a_few_nights_can_hide_how_two_markets_move_while_they_are_open(market):
    """71 nights among 500 hourly moves held 44% to 72% of the variance, and nothing told so."""
    market = market()
    index, stock = np.random.default_rng(4).normal(size=(2, 511))
    stock = 0.8 * index + 0.6 * stock
    market.draw({"INDEX": index, "STOCK": stock}, like="TSLA.NAS")
    times = market.bars["INDEX", CODES["H1"]]["time"]
    nights = np.flatnonzero(np.diff(times[:-1]) > 3_600)
    index[nights] *= 10
    stock[nights] = -index[nights]  # At night, they go against each other.
    market.draw({"INDEX": index, "STOCK": stock}, like="TSLA.NAS")
    answer = correlations("INDEX", "STOCK")
    row, = answer["items"]
    assert row["gap_moves"] == (nights >= 511 - 500).sum() and row["gap_variance_pct"] > 80
    assert row["correlation"] < -0.7 and row["correlation_without_gaps"] == pytest.approx(0.8, abs=0.06)
    assert "correlation_without_gaps leaves them out" in messages(answer)


def test_nights_that_do_not_matter_are_not_mentioned(market, moves):
    market().draw(moves)
    assert not any("gap_moves" in row for row in correlations(*moves)["items"])


def test_on_daily_bars_every_move_contains_a_night(market, moves):
    market().draw(moves, "D1")
    answer = correlations("A", "B", timeframe="D1")
    assert "gap_moves" not in answer["items"][0] and "warnings" not in answer


def test_a_pair_that_is_missing_is_named_with_the_reason(market, moves):
    """With a price that did not move, one of three pairs came back, and the answer called itself complete."""
    market().draw({**moves, "FLAT": np.zeros(520)})
    answer = correlations("A", "B", "FLAT")
    assert len(answer["items"]) == 1
    assert answer["data_quality"] == {"status": "partial", "symbols_left_out": 0, "pairs_left_out": 2}
    assert messages(answer) == "Not compared: A-FLAT, B-FLAT. The price of FLAT did not change."
    full = correlations("A", "B", "FLAT", detail="full")
    reason, = full["data_quality"]["reasons"]
    assert reason == {"reason": "The price of FLAT did not change.", "names": ["A-FLAT", "B-FLAT"]}
    assert full["matrix"]["A"]["FLAT"] is None


def test_pairs_with_too_few_samples_are_left_out(market, moves):
    market = market().draw(moves)
    market.bars["C", CODES["H1"]] = market.bars["C", CODES["H1"]][-20:]
    answer = correlations("A", "B", "C")
    assert [(row["symbol1"], row["symbol2"]) for row in answer["items"]] == [("A", "B")]
    assert "Not compared: A-C, B-C. They have 18 samples in common, and 30 are needed." in messages(answer)
    assert len(correlations("A", "B", "C", min_overlap=10)["items"]) == 3


def test_without_any_pair_the_error_says_why(market, moves):
    market().draw({"A": moves["A"], "FLAT": np.zeros(520)})
    answer = correlations("A", "FLAT")
    assert (answer["success"], answer["error_code"]) == (False, "test_failed")
    assert answer["error"] == "No pair can be compared. A-FLAT: The price of FLAT did not change."


def test_a_price_of_zero_is_no_price(market, moves):
    market = market().draw(moves)
    bars = market.bars["B", CODES["H1"]]
    for field in ("open", "high", "low", "close"):
        bars[field][-100] = 0.0
    row, = correlations("A", "B")["items"]
    assert row["samples"] == 498  # The moves to it and from it are unknown.
    assert abs(row["correlation"] - np.corrcoef(moves["A"][-500:], moves["B"][-500:])[0, 1]) < 0.02


@pytest.mark.parametrize("tool, transform, other", [
    (correlations, "log_return", "diff"), (lead, "log_return", "diff"), (links, "log_return", "diff"),
    (cointegration, "log_level", "level"),
])
def test_prices_below_zero_have_no_logarithm(market, moves, tool, transform, other):
    """The answer said that both have no samples in common, and to choose symbols with similar trading hours."""
    market().draw({"A": moves["A"]}).draw({"SPREAD": np.cumsum(moves["B"]) / 100 - 5}, prices=True)
    answer = tool("A", "SPREAD")
    assert answer["error"].endswith(
        f"A-SPREAD: Too many of these prices are zero or below for transform={transform}. Use transform={other}."
    )
    assert "remediation" not in answer
    assert tool("A", "SPREAD", transform=other)["success"] is True


def test_a_bar_that_is_still_forming_counts_only_if_asked_for(market, moves):
    market = market().draw(moves)
    for name in "AB":
        for field in ("high", "close"):
            market.bars[name, CODES["H1"]][field][-1] *= 1.2
    assert correlations("A", "B")["items"][0]["correlation"] < 0.8
    answer = correlations("A", "B", include_incomplete=True)
    assert answer["items"][0]["correlation"] > 0.95
    assert answer["context"]["forming_candle_status"] == "included"
    assert answer["context"]["period_end"] == "2026-12-22T15:30Z"  # now, in the middle of the bar


def test_the_clock_of_the_broker_does_not_shift_the_period(market, moves):
    market("2026-07-07 15:30:20").draw(moves)
    assert correlations("A", "B")["context"]["period_end"] == "2026-07-07T15:00Z"
