"""cointegration_test: pairs and baskets whose prices return to each other, and prices that cannot be tested."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller, coint

from ._market import cointegration, messages, returning


def _wander(seed, count=510):
    return 1e-3 * np.cumsum(np.random.default_rng(seed).normal(size=count))


def _distance(seed, keeps=0.8, count=510):
    return 1e-3 * returning(np.random.default_rng([seed, 1]).normal(size=count), keeps)


@pytest.fixture
def prices():
    """B follows A, and C goes its own way."""
    logs = _wander(1)
    return {"A": 100 * np.exp(logs), "B": 50 * np.exp(0.8 * logs + _distance(1)), "C": 80 * np.exp(_wander(2))}


def test_a_pair_that_belongs_together_comes_first(market, prices):
    market().draw(prices, prices=True)
    answer = cointegration(*prices)
    first, *others = answer["items"]
    assert " ".join(first) == "dependent hedge relationship p_value log_price_beta spread_zscore samples"
    assert ({first["dependent"], first["hedge"]}, first["relationship"]) == ({"A", "B"}, "cointegrated")
    assert [row["relationship"] for row in others] == ["no_cointegration"] * 2
    assert answer["message"].startswith("Cointegrated: 1 of 3 pairs. In this window")
    assert "did not return faster afterwards than others" in answer["message"]
    assert answer["context"]["unit_root_level"] == 0.01 and answer["context"]["significance"] == 0.05


@pytest.mark.parametrize("keeps, surely", [(0.93, False), (0.0, True)])
def test_the_names_of_the_symbols_decide_nothing(market, keeps, surely):
    """The first one in the alphabet was always explained by the other. So 10 of 25 results depended on the names."""
    market, found = market(), []
    logs = _wander(3)
    # The noise makes it matter which of the two is explained.
    pair = [np.exp(logs), np.exp(0.8 * logs + 1.5 * _distance(3, keeps))]
    for names in (("AAA", "ZZZ"), ("ZZZ", "AAA")):
        market.draw(dict(zip(names, pair)), prices=True)
        for order in (names, names[::-1]):
            row, = cointegration(*order, detail="full")["items"]
            place = names.index(row["dependent"])
            found.append((place, row["p_value"], row["log_price_beta"], row["test_stat"], row["spread_zscore"]))
    assert len(set(found)) == 1
    assert (found[0][1] == 0) == surely  # Then both directions have the same p-value.


def test_the_better_direction_counts_with_twice_its_p_value(market, prices):
    market().draw(prices, prices=True)
    rows = cointegration(*prices, detail="full")["items"]
    logs = {name: np.log(np.round(values, 12))[-500:] for name, values in prices.items()}
    for row in rows:
        names = row["dependent"], row["hedge"]
        both = [coint(logs[y], logs[x])[1] for y, x in (names, names[::-1])]
        assert both[0] == min(both)
        assert row["p_value_raw"] == pytest.approx(min(1, 2 * both[0]), rel=0.01)
    stepwise = np.maximum.accumulate([min(1, row["p_value_raw"] * (3 - place)) for place, row in enumerate(rows)])
    assert [row["p_value"] for row in rows] == pytest.approx(stepwise, rel=0.02)


@pytest.mark.parametrize("transform", ["level", "log_level"])
@pytest.mark.parametrize("trend", ["n", "c", "ct", "ctt"])
def test_the_spread_can_be_calculated_from_the_answer(market, prices, trend, transform):
    prices = {"A": prices["A"] / 100, "B": prices["B"] / 50}
    market().draw(prices, prices=True)
    answer = cointegration("A", "B", trend=trend, transform=transform, detail="full")
    row, = answer["items"]
    y, x = (prices[row[side]][-500:] for side in ("dependent", "hedge"))
    if transform == "log_level":
        y, x = np.log(y), np.log(x)
    names = {
        "log(dependent)": "y", "log(hedge)": "x", "dependent": "y", "hedge": "x",
        "log_price_beta": "beta", "hedge_ratio": "beta", "^": "**",
    }
    longest_first = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
    code = re.sub(longest_first, lambda found: names[found[0]], answer["context"]["spread_formula"])
    rest = code.split(" = ")[1].removesuffix(" + spread")
    values = {"x": x, "t": np.arange(1, 501), "beta": row.get("log_price_beta", row.get("hedge_ratio")), **row}
    spread = y - eval(rest, {}, values)
    assert row["samples"] == 500 and ("quadratic_trend" in row) == (trend == "ctt")
    assert spread[-1] == pytest.approx(row["spread_last"], abs=0.01 * spread.std())
    assert (spread[-1] - spread.mean()) / spread.std() == pytest.approx(row["spread_zscore"], abs=0.02)


def test_the_check_of_single_prices_has_a_level_of_its_own(market):
    """Whoever raised the significance to see weaker candidates lost pairs, because more prices counted as unusable."""
    market, tested = market(), {0.01: 0, 0.2: 0}
    for seed in range(15):
        market.draw({name: np.exp(_wander([seed, place])) for place, name in enumerate("ABC")}, prices=True)
        for significance in tested:
            tested[significance] += len(cointegration("A", "B", "C", significance=significance)["items"])
    assert tested[0.01] == tested[0.2] >= 35


def test_two_straight_trends_with_noise_do_not_belong_together(market):
    """The check of single prices ignored the trend, so 9 of 10 such pairs were called cointegrated."""
    steps = np.arange(510)
    market().draw({
        "RISES": np.exp(5e-5 * steps + _distance(1)), "FALLS": np.exp(-3e-5 * steps + _distance(2)),
        "WANDERS": np.exp(_wander(4)),
    }, prices=True)
    answer = cointegration("RISES", "FALLS", "WANDERS", trend="ct", detail="full")
    assert answer["items"] == []
    assert answer["message"].startswith("In this window, RISES, FALLS returned to a trend by themselves")
    assert [row["symbol"] for row in answer["unit_roots"] if row["returns_by_itself"]] == ["RISES", "FALLS"]
    assert answer["data_quality"]["pairs_left_out"] == 3


def test_each_price_is_checked_once(market, prices):
    """Every pair repeated the seven numbers of both its symbols."""
    market().draw(prices, prices=True)
    answer = cointegration(*prices, detail="full")
    assert [row["symbol"] for row in answer["unit_roots"]] == ["A", "B", "C"]
    for row in answer["unit_roots"]:
        statistic, p_value, *_ = adfuller(np.log(prices[row["symbol"]])[-500:])
        assert row["adf_stat"] == pytest.approx(statistic, abs=1e-3)
        assert row["p_value"] == pytest.approx(p_value, rel=0.01)
    assert "unit_roots" not in cointegration(*prices)


@pytest.mark.parametrize("factor, beta", [(1.0, 1.0), (3.0, 1.0)])
def test_the_same_share_under_two_names_is_called_that(market, prices, factor, beta):
    """It ended in "Cointegration tests failed", and only a warning on the screen of the server gave the reason."""
    market().draw({"SHARE": prices["A"], "SHARE.EXT": factor * prices["A"], "C": prices["C"]}, prices=True)
    rows = cointegration("SHARE", "SHARE.EXT", "C")["items"]
    assert rows[-1] == {
        "dependent": "SHARE", "hedge": "SHARE.EXT", "relationship": "identical_series", "p_value": None,
        "log_price_beta": beta, "spread_zscore": None, "samples": 500,
    }
    message = "These prices are the same, up to a factor, so there is no spread to test."
    assert cointegration("SHARE", "SHARE.EXT")["message"] == message
    answer = cointegration("SHARE", "SHARE.EXT", "C", method="johansen")
    assert answer["error_code"] == "test_failed"
    assert answer["error"] == "SHARE and SHARE.EXT have the same price, up to a factor. Leave one of them out."


def test_only_tested_pairs_are_counted(market, prices):
    market().draw({**prices, "SAME": prices["C"]}, prices=True)
    answer = cointegration(*prices, "SAME")
    assert [row["relationship"] for row in answer["items"]].count("identical_series") == 1
    assert "of 5 pairs. In this window" in answer["message"] and "and for 5 pairs" in answer["context"]["p_value"]


def test_the_symbol_that_was_asked_for_must_be_compared(market, prices):
    """A price that returns by itself is an answer. But if one was in the group, too few bars of this symbol were, too."""
    market().draw({"CALM": np.exp(_distance(7)), "A": prices["A"], "B": prices["B"]}, prices=True)
    assert "CALM returned to a mean by itself" in messages(cointegration("CALM"))
    market().draw({"CALM": np.exp(_distance(7)), "A": prices["A"], "NEW": prices["C"][-20:]}, prices=True)
    answer = cointegration("NEW")
    assert answer["error_code"] == "insufficient_overlap" and answer["error"].startswith("No pair with NEW can be")


def test_a_currency_triangle_is_always_cointegrated(market):
    """EURGBP is EURUSD divided by GBPUSD. That is arithmetic and no discovery, as the guide says."""
    euro, pound = np.round(1.1 * np.exp(_wander(8)), 5), np.round(1.3 * np.exp(_wander(9)), 5)
    market().draw({"EURUSD": euro, "GBPUSD": pound, "EURGBP": np.round(euro / pound, 5)}, prices=True)
    vector, = cointegration("EURUSD", "GBPUSD", "EURGBP", method="johansen")["cointegrating_vectors"]
    assert vector["GBPUSD"] / vector["EURUSD"] == pytest.approx(-1, abs=1e-3)
    assert vector["EURGBP"] / vector["EURUSD"] == pytest.approx(-1, abs=1e-3)


def test_a_price_that_moves_along_a_line_is_not_compared_beside_a_trend(market, prices):
    market().draw({**prices, "LINE": np.exp(1e-4 * np.arange(510))}, prices=True)
    answer = cointegration("A", "B", "LINE", trend="ct")
    assert len(answer["items"]) == 1
    assert "Not compared: A-LINE, B-LINE. One of these prices moved along a line without any noise." in messages(answer)


def test_a_pair_without_a_result_does_not_spoil_the_others(market, prices, monkeypatch):
    def test_pair(y, x, trend):
        return (np.nan, np.nan, [0, 0, 0]) if "C" in (y.name, x.name) else coint(y, x, trend=trend)

    monkeypatch.setattr("statsmodels.tsa.stattools.coint", test_pair)
    market().draw(prices, prices=True)
    answer = cointegration(*prices)
    assert [row["relationship"] for row in answer["items"]] == ["cointegrated"]
    assert "Not compared: A-C, B-C. The test gave no number for these prices." in messages(answer)


def test_without_an_intercept_only_prices_near_zero_can_be_tested(market, prices):
    market().draw(prices, prices=True)
    answer = cointegration("A", "B", trend="n")
    assert answer["error_code"] == "test_failed" and "Use trend=c." in answer["error"]


def test_the_short_answer_has_ten_pairs_and_the_full_one_all(market):
    symbols = [f"S{number}" for number in range(6)]
    market().draw({name: np.exp(_wander(20 + place)) for place, name in enumerate(symbols)}, prices=True)
    short, full = cointegration(*symbols), cointegration(*symbols, detail="full")
    assert (len(short["items"]), short["pagination"]["total"]) == (10, 15) and len(full["items"]) == 15
    assert len(cointegration(*symbols, limit=3, offset=9)["items"]) == 3
    assert [row["p_value"] for row in full["items"]] == sorted(row["p_value"] for row in full["items"])


def test_the_ratio_is_not_sold_as_one_of_lots(market, prices):
    """The legend spoke of a quote symbol and a base symbol, which the answer does not have."""
    market().draw(prices, prices=True)
    legend = cointegration("A", "B", transform="level", detail="full")["legend"]
    assert "No lot ratio" in legend["hedge_ratio"] and "contract sizes" in legend["hedge_ratio"]
    assert "quote symbol" not in str(legend) and "log_price_beta" not in legend


def test_a_pair_with_a_constant_price_is_left_out(market, prices):
    market().draw({**prices, "FLAT": np.full(510, 7.0)}, prices=True)
    answer = cointegration("A", "B", "FLAT")
    assert len(answer["items"]) == 1
    assert messages(answer) == "Not compared: A-FLAT, B-FLAT. The price of FLAT did not change."
    assert cointegration("A", "FLAT", method="johansen")["error"] == "The price of FLAT did not change."


@pytest.mark.parametrize("trend", ["c", "ct"])
@pytest.mark.parametrize("method", ["engle_granger", "johansen"])
def test_the_libraries_say_nothing_to_the_caller(market, prices, method, trend):
    """The command line showed "divide by zero encountered in log" beside the result."""
    once = np.where(np.arange(510) < 20, 100.0, 101.0)
    market().draw({"A": prices["A"], "B": prices["B"], "ONCE": once}, prices=True)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        assert cointegration("A", "ONCE", method=method, trend=trend)["success"] is True
        assert cointegration("A", "B", method=method, trend=trend)["success"] is True
    assert [str(warning.message) for warning in shown if issubclass(warning.category, (RuntimeWarning, UserWarning))] == []


@pytest.mark.parametrize("request_, problem", [
    ({"window_bars": 49, "min_overlap": 49}, "must be at least 50 for engle_granger"),
    ({"window_bars": 60}, "min_overlap=80 needs a window_bars of at least 80, not 60"),
    ({"transform": "log_return"}, "'log_level' or 'level'"),
    ({"trend": "linear"}, "'c', 'ct', 'ctt' or 'n'"),
    ({"method": "johansen", "trend": "ctt"}, "johansen takes a trend of n, c or ct"),
    ({"method": "johansen", "significance": 0.03}, "johansen takes a significance of 0.01, 0.05 or 0.1"),
    ({"significance": 0.0}, "greater than 0"),
])
def test_a_wrong_request_is_explained(market, prices, request_, problem):
    market().draw(prices, prices=True)
    answer = cointegration("A", "B", **request_)
    assert answer["error_code"] == "invalid_input" and problem in answer["error"]


class TestJohansen:
    @staticmethod
    def _ask(*symbols, **request):
        return cointegration(*symbols, method="johansen", **request)

    @pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")  # The command line shows such warnings.
    def test_it_finds_the_relation_in_a_basket(self, market, prices):
        market().draw(prices, prices=True)
        answer = self._ask(*prices)
        assert (answer["relationship"], answer["cointegration_rank"]) == ("cointegrated", 1)
        assert answer["symbols"] == ["A", "B", "C"]
        weights, = answer["cointegrating_vectors"]
        assert max(map(abs, weights.values())) == 1 and weights["A"] / weights["B"] == pytest.approx(-0.8, abs=0.05)
        spread = sum(weight * np.log(prices[name])[-500:] for name, weight in weights.items())
        assert adfuller(spread)[1] < 0.01
        assert "items" not in answer and "unit_roots" not in answer

    def test_three_prices_with_one_common_path_have_two_relations(self, market):
        logs = _wander(5)
        market().draw({
            "A": np.exp(logs), "B": np.exp(0.8 * logs + _distance(5)), "C": np.exp(-0.5 * logs + _distance(6)),
        }, prices=True)
        answer = self._ask("A", "B", "C")
        assert answer["cointegration_rank"] == len(answer["cointegrating_vectors"]) == 2

    def test_the_full_answer_shows_the_tests(self, market, prices):
        market().draw(prices, prices=True)
        answer = self._ask("A", "C", detail="full")
        assert answer["relationship"] == "no_cointegration" and answer["cointegrating_vectors"] == []
        first = answer["items"][0]
        assert [row["rank_null"] for row in answer["items"]] == [0, 1] and len(answer["unit_roots"]) == 2
        assert any(first[f"{test}_statistic"] < first[f"{test}_critical_value"] for test in ("trace", "max_eigen"))

    def test_a_price_that_returns_by_itself_is_named(self, market, prices):
        market().draw({"A": prices["A"], "CALM": np.exp(_distance(7)), "QUIET": np.exp(_distance(8))}, prices=True)
        answer = self._ask("A", "CALM")
        assert answer["relationship"] == "prerequisite_failed" and "cointegration_rank" not in answer
        assert answer["message"].startswith("In this window, CALM returned to a mean by itself")
        assert answer["message"].endswith("Leave it out to test the others.")
        both = self._ask("A", "CALM", "QUIET")["message"]
        assert "CALM, QUIET returned to a mean by themselves" in both and "Leave them out" in both

    def test_a_price_that_follows_exactly_from_the_others_is_an_error(self, market, prices):
        noise = np.exp(1e-9 * np.random.default_rng(9).normal(size=510))
        market().draw({"A": prices["A"], "C": prices["C"], "EXACT": prices["A"] / prices["C"] * noise}, prices=True)
        answer = self._ask("A", "C", "EXACT")
        assert answer["error_code"] == "test_failed" and "follows exactly from the others" in answer["error"]

    def test_a_stricter_significance_finds_no_more(self, market, prices):
        market().draw(prices, prices=True)
        ranks = [self._ask(*prices, significance=level)["cointegration_rank"] for level in (0.01, 0.05, 0.1)]
        assert ranks == sorted(ranks)

    def test_it_takes_twelve_symbols_at_most(self, market):
        symbols = [f"S{number}" for number in range(13)]
        market = market().draw({name: np.exp(_wander(place)) for place, name in enumerate(symbols)}, prices=True)
        for answer in (self._ask(*symbols), self._ask("S0")):
            assert answer["error_code"] == "invalid_input" and "at most 12 symbols, not 13" in answer["error"]
        assert market.reads == []  # It loaded all their bars first.
        assert self._ask(*symbols[:12])["success"] is True

    @pytest.mark.parametrize("trend, needed", [("n", 11), ("c", 12), ("ct", 12)])
    def test_it_needs_more_bars_than_it_has_unknowns(self, market, prices, trend, needed):
        """With fewer, both sides of the regression span the same space, and any two prices seem related."""
        market().draw({name: prices[name] for name in "AC"}, "D1", prices=True)
        request = dict(timeframe="D1", trend=trend, k_ar_diff=2, min_overlap=2)
        answer = self._ask("A", "C", window_bars=needed - 1, **request)
        assert answer["error_code"] == "insufficient_overlap"
        assert f"share {needed - 1} bars, and {needed} are needed" in answer["error"]
        assert answer["remediation"].startswith("Raise window_bars")  # It named a lookback, which does not exist.
        assert self._ask("A", "C", window_bars=needed, **request)["success"] is True


def test_critical_values_and_numbers_are_rounded(market, prices):
    market().draw(prices, prices=True)
    row = cointegration("A", "C", detail="full")["items"][0]
    assert row["critical_values"] == pytest.approx({"1%": -3.919, "5%": -3.348, "10%": -3.053})
    assert len(str(row["log_price_beta"]).lstrip("-0.")) <= 7
    assert pd.Series(row["spread_zscore"]).round(2).iloc[0] == row["spread_zscore"]
