"""Which bars of a period count, what is said about the others, and bars that MetaTrader is still loading."""

import numpy as np
import pytest

from tests._terminal import utc

from ._market import CODES, cointegration, correlations, lead, links, messages

TOOLS = [correlations, cointegration, links, lead]


@pytest.fixture
def pair(market):
    """A year of hourly bars."""
    moves = np.random.default_rng(1).normal(size=(2, 6_200))
    return market().draw({"EURUSD": moves[0], "GBPUSD": moves[0] + moves[1]})


@pytest.mark.parametrize("tool", TOOLS)
def test_a_period_with_more_bars_than_the_window_says_so(pair, tool):
    """A year was asked for, and the answer came from its last month without a word."""
    pair.reads.clear()
    answer = tool("EURUSD", "GBPUSD", start="2026-02-01", end="2026-12-01")
    assert answer["success"] is True
    assert answer["context"]["period_end"] == "2026-12-02T00:00Z"
    assert "Only the bars since 2026-11-03T" in messages(answer)
    assert "although the period begins at 2026-02-01T00:00Z. Raise window_bars to use more of them." in messages(answer)
    assert max(bars for _kind, bars in pair.reads) < 600


@pytest.mark.parametrize("tool", TOOLS)
def test_a_period_that_fits_is_used_as_a_whole(pair, tool):
    answer = tool("EURUSD", "GBPUSD", start="2026-11-10", end="2026-11-20")
    context = answer["context"]
    assert (context["period_start"][:10], context["period_end"]) == ("2026-11-10", "2026-11-20T22:00Z")
    assert "warnings" not in answer
    longer = tool("EURUSD", "GBPUSD", start="2026-02-01", end="2026-12-01", window_bars=6_000)
    assert longer["context"]["period_start"][:10] == "2026-02-01" and "warnings" not in longer


def test_a_start_alone_means_until_now(pair):
    answer = correlations("EURUSD", "GBPUSD", start="2026-12-14")
    assert answer["context"]["period_end"] == "2026-12-22T15:00Z" and answer["items"][0]["samples"] == 158


def test_an_end_alone_means_the_bars_before_it(pair):
    answer = correlations("EURUSD", "GBPUSD", end="2026-06-01T12:00Z")
    assert answer["context"]["period_end"] == "2026-06-01T12:00Z" and answer["items"][0]["samples"] == 500


@pytest.mark.parametrize("tool", TOOLS)
def test_a_period_in_which_the_markets_were_closed_has_a_code_of_its_own(pair, tool):
    """It was reported as a failure of MetaTrader, after three requests for each symbol."""
    answer = tool("EURUSD", "GBPUSD", start="2026-12-12T03:00", end="2026-12-13T12:00")
    assert answer["error_code"] == "insufficient_data" and "No data is available for EURUSD H1" in answer["error"]
    assert answer["remediation"] == "Choose a longer period, or one in which these markets were open."


@pytest.mark.parametrize("tool", TOOLS)
def test_a_period_in_which_no_bar_has_closed_yet_has_that_code_too(pair, tool):
    """Whoever asked for the period since 15:00 at 15:30 got an error without any text."""
    answer = tool("EURUSD", "GBPUSD", start="2026-12-22T15:00")
    assert answer["error_code"] == "insufficient_data"
    assert answer["error"] == "No bar of EURUSD has closed in this period yet."


def test_all_bars_of_a_stock_in_the_period_count_beside_markets_that_have_more(pair):
    """They have 500 bars since 23 November. Therefore only 135 of the 338 samples with the stock counted."""
    pair.draw({"STOCK": np.random.default_rng(4).normal(size=600)}, like="TSLA.NAS", path="Stocks")
    alone = correlations("EURUSD", "STOCK", start="2026-10-14")
    basket = correlations("EURUSD", "GBPUSD", "STOCK", start="2026-10-14")
    samples = {(row["symbol1"], row["symbol2"]): row["samples"] for row in basket["items"]}
    assert samples["EURUSD", "STOCK"] == samples["GBPUSD", "STOCK"] == alone["items"][0]["samples"] > 300
    assert samples["EURUSD", "GBPUSD"] > 1_000
    assert "Only the bars since" not in messages(basket)


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("period, code", [
    ({"start": "2100-01-01", "end": "2100-01-02"}, "future_date_range"),
    ({"start": "nonsense"}, "invalid_datetime"),
    ({"end": "nonsense"}, "invalid_datetime"),
    ({"start": "2026-12-02", "end": "2026-12-01"}, "invalid_date_range"),
])
def test_a_wrong_period_is_refused_before_anything_is_loaded(pair, tool, period, code):
    pair.reads.clear()
    assert tool("EURUSD", "GBPUSD", **period)["error_code"] == code
    assert pair.reads == []


def test_too_short_a_period_says_what_is_needed(pair):
    answer = cointegration("EURUSD", "GBPUSD", start="2026-12-10", end="2026-12-11")
    assert answer["error_code"] == "insufficient_overlap"
    assert answer["error"].endswith("samples in common, and 80 are needed.")
    assert "window_bars" in answer["remediation"] and "lookback" not in answer["remediation"]


def test_the_final_price_of_a_bar_is_not_used_for_a_time_when_it_was_still_forming(pair):
    """Nobody knew it then."""
    end = "2026-06-01T12:30Z"
    assert correlations("EURUSD", "GBPUSD", end=end)["context"]["period_end"] == "2026-06-01T12:00Z"
    answer = correlations("EURUSD", "GBPUSD", end=end, include_incomplete=True)
    assert answer["error_code"] == "historical_partial_candle_unavailable"
    assert "include_incomplete=false" in answer["remediation"]
    assert correlations("EURUSD", "GBPUSD", end="2026-06-01T11:59:59Z", include_incomplete=True)["error_code"]


def test_days_begin_at_the_midnight_of_the_broker(market):
    moves = np.random.default_rng(2).normal(size=(2, 300))
    market().draw(dict(zip(("EURUSD", "GBPUSD"), moves)), "D1")
    answer = correlations("EURUSD", "GBPUSD", timeframe="D1", start="2026-06-01", end="2026-11-30", min_overlap=20)
    context = answer["context"]
    assert (context["period_start"], context["period_end"]) == ("2026-06-01T21:00Z", "2026-11-30T22:00Z")


def test_bars_that_mt5_is_still_loading_are_awaited(pair):
    """With one stale symbol, its pairs ended hours earlier, and the answer spoke of holidays."""
    pair.lag(1, "2026-12-21 10:00")
    answer = correlations("EURUSD", "GBPUSD")
    assert answer["context"]["period_end"] == "2026-12-22T15:00Z" and "warnings" not in answer


def test_bars_that_never_arrive_are_named(pair):
    bars = pair.bars["GBPUSD", CODES["H1"]]
    pair.bars["GBPUSD", CODES["H1"]] = bars[bars["time"] < pair.raw(utc("2026-12-22 08:00"))]
    answer = correlations("EURUSD", "GBPUSD")
    assert answer["context"]["period_end"] == "2026-12-22T08:00Z"
    assert "MT5 has quotes for GBPUSD up to" in messages(answer)


def test_a_damaged_bar_is_named_and_no_move_leads_over_it_to_the_next_one(pair):
    bars = pair.bars["GBPUSD", CODES["H1"]]
    bars["high"][-50] = bars["low"][-50] / 2
    answer = lead("EURUSD", "GBPUSD", max_lag=1)
    assert "Removed 1 candle row(s) with inconsistent OHLC ranges" in messages(answer)
    # Of 500 moves, four lead over a weekend and one over the damaged bar.
    assert answer["zero_lag"]["samples"] == 495


def test_the_night_in_which_clocks_go_back_costs_one_bar(market):
    """The clock of the broker shows one hour twice, and has one bar for both. All other bars keep their places."""
    moves = np.random.default_rng(3).normal(size=(2, 300))
    market("2026-11-04 15:30:20").draw(dict(zip(("BTCUSD", "ETHUSD"), moves)), like="BTCUSD")
    assert lead("BTCUSD", "ETHUSD", window_bars=250, max_lag=1)["zero_lag"]["samples"] == 249
