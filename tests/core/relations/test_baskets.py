"""Which symbols are compared, over which bars, and what happens to those that have none."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.core.causal import common
from mtdata.utils.mt5 import MT5ConnectionError
from tests._terminal import utc

from ._market import (
    CODES,
    answer,
    cointegration,
    correlation_matrix,
    correlations,
    lead,
    links,
    messages,
)

GROUPED = [correlations, cointegration, links]


@pytest.fixture
def basket(market):
    """Five forex pairs, one of which is hidden, and two coins."""
    market = market()
    moves = np.random.default_rng(1).normal(size=(7, 2_800))
    moves[1] += moves[0]
    market.draw(dict(zip(("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "HIDDEN"), moves)))
    market.draw(dict(zip(("BTCUSD", "ETHUSD"), moves[5:])), like="BTCUSD", path="Crypto\\Coins")
    market.symbols["HIDDEN"].visible = False
    return market


def _names(answer):
    return sorted({row[side] for row in answer["items"] for side in ("symbol1", "symbol2")})


@pytest.mark.parametrize("tool", [*GROUPED, lead])
@pytest.mark.parametrize("names", [("eurusd", "gbpusd"), ("EUR/USD", "GBP/USD"), (" EURUSD ", " gbp-usd")])
def test_symbols_are_found_in_any_spelling(basket, tool, names):
    """Other tools took eurusd, but these four answered that the broker does not have it."""
    answer = tool(*names, detail="full")
    assert answer["success"] is True
    assert "GBPUSD" in str(answer.get("symbols", answer["items"])) and names[1] not in str(answer)


def test_two_spellings_of_one_symbol_are_no_pair(basket):
    answer = correlations("EURUSD", "eur/usd")
    assert answer["error_code"] == "invalid_input"
    assert answer["error"] == "Name at least two different symbols: EURUSD, eur/usd all mean EURUSD."


def test_an_unknown_symbol_is_named_with_similar_ones(basket):
    answer = correlations("EURUSD", "GBPUSDX")
    assert answer["error_code"] == "symbol_not_found" and answer["error"] == "The broker has no symbol GBPUSDX."
    assert answer["details"]["missing_symbols"] == ["GBPUSDX"] and "did_you_mean" in answer["details"]


def test_the_others_are_compared_without_it_only_if_the_caller_wants_that(basket):
    answer = correlations("EURUSD", "NOPE", "GBPUSD", allow_partial=True)
    assert _names(answer) == ["EURUSD", "GBPUSD"]
    assert answer["data_quality"] == {"status": "partial", "symbols_left_out": 1, "pairs_left_out": 0}
    assert messages(answer) == "Left out: NOPE. The broker has no such symbol."
    assert correlations("EURUSD", "NOPE", allow_partial=True)["error_code"] == "symbol_not_found"


@pytest.mark.parametrize("tool", GROUPED)
def test_one_symbol_stands_for_the_visible_ones_of_its_group(basket, tool):
    answer = tool("eurusd", detail="full")
    assert answer["context"]["group"] == "Forex\\Majors"
    # With a page of the pairs, nobody could tell which symbols the group had.
    assert {"EURUSD", "GBPUSD"} <= set(answer["context"]["group_symbols"]) and "HIDDEN" not in answer["context"]["group_symbols"]
    assert len({frozenset(row[side] for side in list(row)[:2]) for row in answer["items"]}) == 6
    assert "HIDDEN" not in str(answer["items"])


def test_a_hidden_symbol_is_compared_if_it_is_named(basket):
    assert _names(correlations("EURUSD", "HIDDEN")) == ["EURUSD", "HIDDEN"]
    assert _names(correlations("HIDDEN")) == ["AUDUSD", "EURUSD", "GBPUSD", "HIDDEN", "USDJPY"]


@pytest.mark.parametrize("group", ["Forex\\Majors", "forex/majors", "Forex\\\\Majors", "Majors"])
def test_a_group_can_be_named_by_a_unique_part(basket, group):
    answer = correlations(group=group)
    assert answer["context"]["group"] == "Forex\\Majors" and len(answer["items"]) == 6


def test_a_group_that_nobody_can_guess_is_refused(basket):
    answer = correlations(group="Metals")
    assert answer["error_code"] == "symbol_group_error"
    assert answer["details"]["available_groups"] == ["Crypto\\Coins", "Forex\\Majors"]
    several = correlations(group="o")
    assert several["error"] == "'o' fits several groups: Crypto\\Coins, Forex\\Majors. Name one of them."


def test_a_terminal_that_lists_no_symbols_is_the_problem(basket, monkeypatch):
    monkeypatch.setattr(basket, "symbols_get", lambda *_: None)
    answer = correlations("EURUSD")
    assert answer["error_code"] == "symbol_group_error" and "did not list its symbols" in answer["error"]


def test_a_symbol_without_company_needs_a_second_name(market):
    market().draw({"ALONE": np.random.default_rng(2).normal(size=520)})
    answer = correlations("ALONE")
    assert answer["error_code"] == "symbol_group_error" and "fewer than two visible symbols" in answer["error"]


@pytest.mark.parametrize("request_, problem", [
    ({"symbols": "EURUSD,GBPUSD", "group": "Majors"}, "Give either symbols or group, not both"),
    ({}, "Name symbols such as EURUSD,GBPUSD, or a group"),
    ({"symbols": " , "}, "Name symbols such as EURUSD,GBPUSD, or a group"),
])
def test_symbols_or_a_group_must_be_given(basket, request_, problem):
    found = answer(correlation_matrix, **request_)
    assert found["error_code"] == "invalid_input" and problem in found["error"]


@pytest.mark.parametrize("tool", [*GROUPED, lead])
def test_standard_detail_is_the_short_answer(basket, tool):
    """The help promised more rows and highlights for it, but it was the same as compact."""
    short, standard, full = (tool("EURUSD", "GBPUSD", detail=detail) for detail in ("compact", "standard", "full"))
    assert standard == short and full["related_tools"] and full["context"] == short["context"]
    assert "timeframe" in tool("EURUSD", "GBPUSD", timeframe="H9")["error"]


def test_all_pairs_are_compared_since_the_same_bar(basket):
    """Each symbol got 500 bars, so a pair with a stock had 100, and every pair another period."""
    stock, other = np.random.default_rng(3).normal(size=(2, 700))
    basket.draw({"STOCK": stock, "SHARE": other}, like="TSLA.NAS", path="Stocks\\Nasdaq")
    found = correlations("EURUSD", "BTCUSD", "STOCK", "SHARE", detail="full")
    samples = {(row["symbol1"], row["symbol2"]): row["samples"] for row in found["items"]}
    assert {samples[pair] for pair in samples if "STOCK" in pair or "SHARE" in pair} == {500}
    assert 1_600 < samples["EURUSD", "BTCUSD"] < 1_900
    assert len({row["period_start"][:10] for row in found["items"]}) == 1
    assert "BTCUSD, EURUSD have bars at times when others have none." in messages(found)
    assert found["context"]["period_start"] == min(row["period_start"] for row in found["items"])


def test_a_new_listing_shortens_no_other_pair(basket):
    basket.draw({"NEW": np.random.default_rng(4).normal(size=60)})
    basket.reads.clear()
    found = correlations("EURUSD", "GBPUSD", "NEW")
    assert [row["samples"] for row in found["items"]] == [500, 60, 60]
    assert "too few common bars for 500 samples of EURUSD-NEW (60), GBPUSD-NEW (60)." in messages(found)
    assert max(bars for _kind, bars in basket.reads) < 600


def test_a_symbol_whose_first_bar_is_still_forming_is_named(basket):
    """The answer compared the others, and called that a success without a word."""
    basket.bars["USDJPY", CODES["H1"]] = basket.bars["USDJPY", CODES["H1"]][-1:]
    found = correlations("EURUSD", "GBPUSD", "USDJPY")
    assert found["error_code"] == "symbol_set_incomplete"
    partial = correlations("EURUSD", "GBPUSD", "USDJPY", allow_partial=True)
    assert messages(partial) == "Left out: USDJPY. No bar of USDJPY has closed in this period yet."


def test_a_symbol_that_trades_no_more_is_no_part_of_the_basket(basket):
    bars = basket.bars["USDJPY", CODES["H1"]]
    basket.bars["USDJPY", CODES["H1"]] = bars[bars["time"] < basket.raw(utc("2026-11-20 10:00"))]
    basket.symbols["USDJPY"].last_quote = utc("2026-11-20 10:00")
    found = correlations("EURUSD", "GBPUSD", "USDJPY")
    assert found["error_code"] == "symbol_set_incomplete"
    assert found["details"]["reasons"] == {"USDJPY": "USDJPY has had no bar since 2026-11-20."}
    assert "allow_partial=true" in found["remediation"]
    partial = correlations("EURUSD", "GBPUSD", "USDJPY", allow_partial=True)
    assert [row["samples"] for row in partial["items"]] == [500]
    alone = correlations("EURUSD", "USDJPY", allow_partial=True)
    assert (alone["error_code"], alone["remediation"]) == ("symbol_set_incomplete", "Name other symbols to compare.")
    assert correlations("USDJPY", allow_partial=True)["error_code"] == "anchor_symbol_missing"


def test_the_symbol_that_was_asked_for_must_be_compared(basket):
    """Its group had enough bars, so the answer looked like a success without it."""
    basket.draw({"NEW": np.random.default_rng(4).normal(size=20)})
    found = correlations("NEW")
    assert found["error_code"] == "insufficient_overlap"
    assert found["error"].startswith("No pair with NEW can be compared. NEW-EURUSD: They have 20 samples in common")
    assert len(found["details"]["reasons"]) == 4


@pytest.mark.parametrize("tool", GROUPED)
def test_a_group_with_thousands_of_pairs_is_refused_before_anything_is_loaded(basket, tool, monkeypatch):
    """The work grows with the square of the symbols: 100 of them took minutes, while the server went on."""
    catalog = [SimpleNamespace(name=f"S{number}", path="Stocks", visible=True) for number in range(70)]
    monkeypatch.setattr(basket, "symbols_get", lambda *_: tuple(catalog))
    basket.reads.clear()
    found = tool(group="Stocks")
    assert found["error_code"] == "candidate_limit_exceeded"
    assert "70 symbols make 2,415 pairs, and one call compares 2,000 at most" in found["error"]
    assert basket.reads == []


def test_a_search_that_would_take_hours_is_refused_before_anything_is_loaded(basket):
    """max_lag had no limit. A day of minutes kept the server busy for days, because a call cannot be stopped."""
    basket.reads.clear()
    found = links("EURUSD", "GBPUSD", max_lag=1_440, window_bars=100_000)
    assert found["error_code"] == "candidate_limit_exceeded"
    assert re.fullmatch(
        r"max_lag=1440 would take about [\d,]+ minutes here, and one call may take 2. Lower max_lag or window_bars.", found["error"],
    )
    many = links("EURUSD", "GBPUSD", "USDJPY", max_lag=100, window_bars=50_000)["error"]
    assert "or name fewer symbols" in many
    assert lead("EURUSD", "GBPUSD", max_lag=90_000, window_bars=100_000)["error_code"] == "candidate_limit_exceeded"
    # The correlations take 9 seconds, but a lead of 900 bars would then be tested for minutes, in 6 GB of memory.
    assert "about 3 minutes" in lead("EURUSD", "GBPUSD", max_lag=900, window_bars=100_000)["error"]
    assert basket.reads == []
    # These take seconds.
    for request in (links, 60), (lead, 500):
        assert request[0]("EURUSD", "GBPUSD", max_lag=request[1], window_bars=1_000).get("error_code") != "candidate_limit_exceeded"


def test_millions_of_bars_are_refused_before_anything_is_loaded(basket, monkeypatch):
    """window_bars=5,000,000 was passed on to MetaTrader, which answers no program while it downloads them."""
    basket.reads.clear()
    assert correlations("EURUSD", "GBPUSD", window_bars=5_000_000)["error_code"] == "invalid_input"
    monkeypatch.setattr(common, "MOST_BARS", 300_000)
    found = correlations("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", window_bars=100_000)
    assert found["error_code"] == "history_request_too_large"
    assert "4 symbols with 100,000 bars each are 400,000 bars" in found["error"]
    assert basket.reads == []


@pytest.mark.parametrize("tool", [*GROUPED, lead])
def test_a_terminal_that_does_not_answer_is_the_problem(basket, tool, monkeypatch):
    def fail():
        raise MT5ConnectionError("Failed to connect to MetaTrader5.")

    monkeypatch.setattr(common, "ensure_mt5_connection_or_raise", fail)
    found = tool("EURUSD", "GBPUSD")
    assert (found["error_code"], found["error"]) == ("mt5_connection_error", "Failed to connect to MetaTrader5.")
