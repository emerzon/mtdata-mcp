"""Whether the results of closed positions differ from what luck alone produces."""

import numpy as np
import pytest

from mtdata.utils.journal_stats import (
    LEAST_OF_EACH,
    chance_of_a_lucky_group,
    describe_results,
    judge_results,
)


def _verdict(results, recommended=1):
    return judge_results(results, recommended=recommended)


@pytest.mark.parametrize("payoff", [1.0, 2.0, 0.5])
def test_random_trades_rarely_look_like_skill(payoff):
    """100 closed positions were called robust, although 40% of random traders are in profit by then."""
    draw = np.random.default_rng(11)
    in_profit = unlikely = 0
    for _ in range(300):
        won = draw.random(100) < 1.0 / (1.0 + payoff)  # Targets and stops without an edge.
        results = np.where(won, payoff, -1.0) + draw.normal(0.0, 0.05, 100) - 0.02
        in_profit += results.mean() > 0
        unlikely += "profit" in _verdict(results.tolist())
    assert in_profit > 100
    assert unlikely <= 12  # 2.5% of them are expected.


def test_a_clear_edge_and_a_clear_loss_are_told_from_luck():
    draw = np.random.default_rng(3)
    results = np.where(draw.random(200) < 0.65, 1.0, -1.0).tolist()
    assert _verdict(results).startswith("Luck alone seldom produces such a profit")
    assert _verdict([-value for value in results]).startswith("Luck alone seldom produces such a loss")


@pytest.mark.parametrize("sign, did, kind", [(1.0, "lost", "losses"), (-1.0, "made", "profits")])
def test_a_few_losses_and_profits_are_needed_to_judge(sign, did, kind):
    """Without large losses so far, a strategy that wins often looks good, whatever it is worth."""
    results = [sign] * 40 + [-sign / 2] * (LEAST_OF_EACH - 1)
    assert _verdict(results).startswith(f"Only 4 of 44 position(s) {did} money. That is too few to tell how large {kind} get")
    assert describe_results(results)["expectancy_range"] is None
    assert _verdict([sign, 2 * sign]).startswith(f"None of 2 position(s) {did} money")
    low, high = describe_results([*results, -sign / 2])["expectancy_range"]
    assert low * high > 0


@pytest.mark.parametrize("win_rate", [0.94, 0.06])
def test_one_sided_strategies_without_an_edge_are_not_taken_for_skill_or_bad_luck(win_rate):
    """The range of the average misses the rare large results that have not happened yet."""
    draw = np.random.default_rng(5)
    won = draw.random((300, 30)) < win_rate
    results = np.where(won, 1.0 / win_rate, -1.0 / (1.0 - win_rate)) * (1.0 + draw.normal(0.0, 0.1, won.shape))
    assert sum("Luck alone" in _verdict(sample) for sample in results.tolist()) <= 6  # Without the rule, there are 45.


def test_small_samples_ask_for_more():
    results = [3.0, -1.0] * 10
    assert _verdict(results, recommended=30).endswith("30 or more closed positions tell more than these 20.")
    assert "tell more" not in _verdict(results, recommended=20)


@pytest.mark.parametrize("results", [[], [5.0], [-5.0], [-5.0] * 8, [0.0, 0.0]])
def test_special_samples_have_a_sentence_of_their_own(results):
    found = describe_results(results)
    assert found["expectancy_range"] is None
    assert "judge" in _verdict(results)
    assert found["wins"] + found["losses"] + found["flats"] == len(results)


def test_the_ranges_are_those_of_the_text_books():
    found = describe_results([10.0] * 6 + [-5.0] * 6)
    assert found["win_rate_range"] == pytest.approx((0.2538, 0.7462), abs=1e-4)  # Wilson
    # Average 2.5, standard deviation 7.8335, t(11) = 2.201: 2.5 -+ 2.201 * 7.8335 / sqrt(12)
    assert found["expectancy_range"] == pytest.approx((-2.4771, 7.4771), abs=1e-3)
    assert (found["avg_win"], found["avg_loss"], found["best"], found["worst"]) == (10.0, 5.0, 10.0, -5.0)


def test_among_ten_groups_one_is_often_lucky():
    assert chance_of_a_lucky_group(1) == pytest.approx(0.05)
    assert chance_of_a_lucky_group(10) == pytest.approx(0.40, abs=0.005)
