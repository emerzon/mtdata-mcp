"""method=all: every method in one table."""

import pytest

from mtdata.analytics import volatility_changes
from mtdata.core.regime.settings import METHODS

from ._market import Market, steps, warnings


@pytest.fixture(scope="module")
def market():
    return Market(steps((250, 1e-3), (250, 3e-3)), seed=5)


def test_there_is_a_row_for_every_method(market):
    """The answer had the names of the methods and an agreement in percent, but not one method's regime."""
    answer = market.ask("all")
    assert [row["method"] for row in answer["methods"]] == list(METHODS)
    assert all(set(row) == {"method", "label", "since", "volatility_pct"} for row in answer["methods"])
    by_name = {row["method"]: row for row in answer["methods"]}
    assert by_name["hmm"]["label"] == by_name["bocpd"]["label"] == "volatile"
    assert "details" not in answer


def test_each_method_has_one_vote_about_the_volatility(market):
    """A quiet_range had no vote about the direction, a bullish_quiet had one, and gmm had none at all."""
    answer = market.ask("all")
    labels = [row["label"] for row in answer["methods"]]
    assert answer["votes"] == {name: labels.count(name) for name in ("calm", "normal", "volatile")}


@pytest.mark.parametrize("method", METHODS)
def test_each_method_answers_as_it_does_alone(market, method):
    """Clustering had two states here and three alone, so its label differed in more than half of the windows."""
    together = market.ask("all", detail="full")["details"][method]
    alone = market.ask(method, detail="full")
    assert together == {key: alone[key] for key in together}


def test_a_method_that_fails_does_not_stop_the_others(market, monkeypatch):
    def fail(*_args):
        raise RuntimeError("no luck")

    monkeypatch.setattr(volatility_changes, "changes_in_hindsight", fail)
    answer = market.ask("all")
    assert "pelt cannot be fitted to these bars: no luck" in warnings(answer)
    assert [row["method"] for row in answer["methods"]] == [name for name in METHODS if name != "pelt"]


def test_a_warning_names_its_methods_and_comes_once():
    answer = Market(steps((250, 1e-3), (250, 3e-3)), seed=5).ask("all", lookback=200)
    assert "hmm, gmm, ms_ar, clustering: 200 bars are few to find phases that last." in warnings(answer)


def test_no_answer_at_all_is_an_error():
    answer = Market(steps((30, 1e-3))).ask("all", params={"n_states": 9})
    assert answer["error_code"] == "insufficient_data"
    assert answer["error"].startswith("No method has an answer. rule_based needs at least 61 bars; there are 31.")
