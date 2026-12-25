"""Limits and presets of market_scan, and what it says if nothing is left."""

import inspect

import numpy as np
import pytest

from mtdata.core.symbols import market_scan, symbols_top_markets
from mtdata.shared.constants import MAX_HISTORY_BARS
from tests.core._terminal import json_answer

from ._market import ALL, names, rows


def _drift(here, name, step, timeframe="H1", count=400):
    """Let a symbol rise or fall in small steps, with some noise."""
    noise = np.random.default_rng(3).normal(0, 1e-5, count)
    here.closes(name, timeframe, *(1.1 + np.arange(count) * step + noise))


@pytest.fixture
def trends(market):
    """EURUSD has risen for days, US500 has fallen."""
    here = market()
    _drift(here, "EURUSD", 1e-4)
    _drift(here, "US500", -1e-4)
    return here


def test_strong_and_weak_symbols_are_found(trends):
    strong = trends.scan(symbols="EURUSD,US500", rsi_above=60, price_vs_sma="above", detail="full")
    weak = trends.scan(symbols="EURUSD,US500", rsi_below=40, price_vs_sma="below")

    assert (names(strong), names(weak)) == (["EURUSD"], ["US500"])
    assert rows(strong)[0]["rsi"] > 90 and rows(strong)[0]["sma_value"] < rows(strong)[0]["close"]
    assert rows(weak)[0]["rsi"] < 10 and rows(weak)[0]["sma_distance_pct"] < 0
    counts = strong["summary"]["counts"]
    assert (counts["matched_symbols"], counts["filtered_out_symbols"], counts["evaluated_symbols"]) == (1, 1, 2)
    assert set(rows(strong)[0]) == set(strong["columns"])


@pytest.mark.parametrize("closes, length, rsi", [
    ((1.0, 2.0, 3.0, 4.0), 2, 100.0), ((4.0, 3.0, 2.0, 1.0), 2, 0.0), ((2.0, 2.0, 2.0, 2.0), 2, 50.0),
    ((1.0, 2.0, 1.0, 2.0), 2, 75.0), ((1.0, 3.0, 2.0, 2.0), 1, 50.0),
])
def test_the_rsi_of_simple_prices(market, closes, length, rsi):
    """A market that stands still is not oversold."""
    here = market()
    here.bars["EURUSD", 16385] = here.complete("EURUSD", "H1")[-4:]
    here.closes("EURUSD", "H1", *closes)
    answer = here.scan(symbols="EURUSD", rank_by="rsi", rsi_length=length)
    assert rows(answer)[0]["rsi"] == rsi and answer["rank_order"] == "desc"


@pytest.mark.parametrize("option, winner", [("rsi_above", "EURUSD"), ("rsi_below", "US500")])
def test_a_limit_of_the_rsi_is_not_met_by_the_limit_itself(market, option, winner):
    here = market()
    for name, last in (("EURUSD", 100.0000001), ("US500", 99.9999999), ("BTCUSD", 100.0)):
        here.bars[name, 16385] = here.complete(name, "H1")[-3:]
        here.closes(name, "H1", 100.0, 101.0, last)

    answer = here.scan(symbols="EURUSD,US500,BTCUSD", rsi_length=2, **{option: 50})

    assert [(row["symbol"], row["rsi"]) for row in rows(answer)] == [(winner, 50.0)]


def test_an_average_is_compared_before_it_is_rounded(market):
    here = market()
    here.closes("EURUSD", "H1", 100.0000001, 100.0, 100.0000001)
    assert names(here.scan(symbols="EURUSD", sma_period=3, price_vs_sma="above")) == ["EURUSD"]


@pytest.mark.parametrize("setting", [
    {"price_vs_sma": "above", "sma_period": 200}, {"rank_by": "rsi", "rsi_length": 20}, {"detail": "full"},
])
def test_a_scan_loads_the_bars_that_it_needs(market, setting):
    """An average over 200 bars failed until the caller raised lookback, which changed no result otherwise."""
    here = market()
    here.reads.clear()

    answer = here.scan(symbols="EURUSD", **setting)

    assert answer["status"] in ("ok", "no_matches")
    needed = max(102, setting.get("sma_period", 20), 25 * setting.get("rsi_length", 14) + 1 if setting.keys() & {"rank_by", "detail"} else 0)
    assert [count for _kind, count in here.reads] == [needed + 1]  # and the running bar


@pytest.mark.parametrize("setting, culprit", [
    ({"rsi_length": 50_000, "rank_by": "rsi"}, "rsi_length=50000 needs 1,250,001 bars"),
    ({"sma_period": MAX_HISTORY_BARS + 1, "price_vs_sma": "above"}, "sma_period=100001 needs 100,001 bars"),
])
def test_no_setting_makes_the_terminal_load_years_of_bars(market, setting, culprit):
    """The terminal answers no other program while it does that."""
    here = market()
    here.reads.clear()
    answer = here.scan(symbols="EURUSD", **setting)
    assert answer["error_code"] == "invalid_input" and culprit in answer["error"]
    assert here.reads == []


def test_an_indicator_starts_anew_after_a_bar_without_prices(market):
    here = market()
    bars = here.complete("EURUSD", "H1")
    here.closes("EURUSD", "H1", *([100.0] * 10), 104.0, 104.0, 105.0, 105.0)
    bars["high"][-5] = 1.0  # below the low: this bar has no valid prices

    short = here.scan(symbols="EURUSD", detail="full", rsi_length=3, sma_period=4)["data"][0]
    longer = here.scan(symbols="EURUSD", detail="full", rsi_length=3, sma_period=5)["data"][0]

    assert (short["sma_value"], short["rsi"]) == (104.5, 100.0)
    assert longer["sma_value"] is None and longer["price_change_pct"] == 0.0


def test_no_change_bridges_a_bar_without_prices(market):
    here = market()
    here.complete("EURUSD", "H1")["low"][-2] = 1e9
    answer = here.scan(symbols=ALL)
    assert answer["failed_symbols"][0]["symbols"] == ["EURUSD"]
    assert "fewer than two complete H1 bars with valid prices" in answer["failed_symbols"][0]["reason"]
    assert "EURUSD" in names(here.leaders(rank_by="tick_volume"))


def test_limits_of_the_change_may_be_negative(market):
    here = market()
    here.closes("EURUSD", "H1", 100.0, 99.5)
    here.closes("US500", "H1", 100.0, 98.0)
    assert names(here.scan(symbols="EURUSD,US500", max_price_change_pct=-1.0)) == ["US500"]
    assert names(here.scan(symbols="EURUSD,US500", min_price_change_pct=-1.0)) == ["EURUSD"]


@pytest.mark.parametrize("timeframe", ["M1", "H1"])
def test_an_oversold_symbol_is_found_however_calm_it_is(market, timeframe):
    """The presets demanded 1,000 ticks in the last bar. On M1, only Bitcoin ever has so many."""
    here = market(timeframe=timeframe)
    _drift(here, "EURUSD", -1e-5, timeframe)
    here.complete("EURUSD", timeframe)["tick_volume"][-1] = 7

    answer = here.scan(symbols="EURUSD", preset="oversold", timeframe=timeframe)

    assert names(answer) == ["EURUSD"] and answer["preset_filters"] == {"rsi_below": 30.0}
    assert rows(answer)[0]["tick_volume"] == 7
    assert (answer["rank_by"], answer["rank_order"]) == ("rsi", "asc")
    assert here.scan(symbols="EURUSD", preset="oversold", timeframe=timeframe, min_tick_volume=8)["status"] == "no_matches"


@pytest.mark.parametrize("preset, ranking", [
    ("oversold", "rsi"), ("overbought", "rsi"), ("high-volume", "tick_volume"), ("tight_spread", "spread_pct"),
    ("gap-up", "gap_pct"), ("gap_down", "gap_pct"),
])
def test_a_preset_chooses_the_ranking_unless_the_caller_does(market, preset, ranking):
    here = market()
    assert here.scan(preset=preset)["rank_by"] == ranking
    chosen = here.scan(preset=preset, rank_by="abs_price_change", rank_order="desc")
    assert (chosen["rank_by"], chosen["rank_order"]) == ("abs_price_change_pct", "desc")
    assert chosen["quote_usable_only"] is (preset == "tight_spread")


@pytest.mark.parametrize("arguments, message, remedy", [
    ({"min_price_change_pct": 50}, "price_change_pct >= 50 stopped 4", "Relax --min-price-change-pct"),
    ({"max_spread_pct": 1e-9, "rsi_below": 100}, "spread_pct <= 1e-09 stopped 4", "Relax --max-spread-pct"),
    ({"preset": "gap_up"}, "gap_vs_usual >= 1 stopped 4", "Use --rank-by gap_pct instead of the preset"),
    ({"price_vs_sma": "above", "max_price_change_pct": -90}, "price_change_pct <= -90 stopped 4", "Relax --max-price-change-pct"),
])
def test_an_empty_answer_names_the_limit_that_stopped_most(market, arguments, message, remedy):
    """It always advised to relax --rsi-below or --min-tick-volume, also if neither was set."""
    answer = market(timeframe="D1").scan(symbols=ALL, timeframe="D1", **arguments)
    assert (answer["success"], answer["status"], answer["ranking_complete"]) == (True, "no_matches", True)
    assert answer["message"].startswith("No symbol is left of 4: ") and message in answer["message"]
    assert remedy in answer["remediation"]


def test_an_empty_answer_does_not_advise_what_the_caller_did_already(market, monkeypatch):
    """Without a bid or an ask there is no spread, so the advice to rank by the last quotes led nowhere."""
    here = market()
    ticks = here._ticks

    def half(name, epochs):
        quotes = ticks(name, epochs)
        quotes["ask"] = 0.0
        return quotes

    monkeypatch.setattr(here, "_ticks", half)
    for usable_only in (None, False):
        answer = here.scan(symbols=ALL, rank_by="spread", quote_usable_only=usable_only)
        assert answer["message"] == "No symbol is left of 4: 4 left out because their quote lacks a bid or an ask."
        assert "remediation" not in answer


def test_an_empty_answer_says_that_the_market_is_closed(market):
    here = market("2026-12-19 12:00")
    answer = here.scan(symbols="EURUSD,US500", rank_by="spread")
    assert answer["message"] == "No symbol is left of 2: 2 left out because their market is closed."
    assert answer["remediation"] == "Use --quote-usable-only false to rank these symbols by their last quotes."
    assert here.leaders(rank_by="spread", category="forex")["message"].endswith("1 left out because their market is closed.")


@pytest.mark.parametrize("arguments, code", [
    ({"min_price_change_pct": 2.0, "max_price_change_pct": 1.0}, "contradictory_filters"),
    ({"rsi_above": 70.0, "rsi_below": 30.0}, "contradictory_filters"), ({"rsi_above": 50, "rsi_below": 50}, "contradictory_filters"),
    ({"preset": "bargains"}, "invalid_input"), ({"universe": "all"}, "invalid_input"), ({"symbols": " , ;"}, "empty_symbol_selector"),
    ({"rsi_length": True}, "invalid_input"), ({"rsi_above": False}, "invalid_input"), ({"min_price_change_pct": True}, "invalid_input"),
])
def test_wrong_requests_are_refused_before_the_terminal_is_asked(market, arguments, code):
    here = market()
    here.calls.clear()
    answer = inspect.unwrap(market_scan)(**arguments)
    assert (answer["success"], answer["error_code"]) == (False, code)
    assert "symbols_get" not in here.calls and here.reads == []


@pytest.mark.parametrize("tool, arguments", [
    *(("market_scan", arguments) for arguments in (
        {"limit": 0}, {"limit": 1.5}, {"offset": -1}, {"max_spread_pct": -0.1}, {"min_tick_volume": -1}, {"min_tick_volume": 9.9},
        {"rsi_below": 101}, {"rsi_above": -1}, {"sma_period": 0}, {"sma_period": 2.4}, {"scan_budget_seconds": -1},
        {"rank_by": "beauty"}, {"lookback": 100},
    )),
    *(("symbols_top_markets", arguments) for arguments in (
        {"limit": 1.5}, {"candidate_offset": 1.5}, {"candidate_limit": 0}, {"candidate_limit": 251}, {"scan_budget_seconds": "nan"},
        {"rank_by": "beauty"}, {"timeframe": "H9"},
    )),
])
def test_wrong_values_are_refused_by_their_name(tool, arguments):
    answer = json_answer(tool, **arguments)
    assert (answer["success"], answer["error_code"]) == (False, "invalid_input")
    assert next(iter(arguments)) in answer["error"]


def test_a_flag_is_no_number_for_leaderboards_either(market):
    here = market()
    answer = inspect.unwrap(symbols_top_markets)(limit=True)
    assert answer["error"] == "limit must be a number." and here.reads == []
