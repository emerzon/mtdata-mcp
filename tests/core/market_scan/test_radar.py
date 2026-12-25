"""The watchlist radar on a made-up market."""

import pytest

from mtdata.core.web_api_radar import get_radar_response

from ._market import ALL, codes, names
from .test_time_and_failures import slow


@pytest.mark.parametrize("timeframe", ["H1", "D1"])
def test_the_watchlist_of_the_web_ui_gets_the_present_price(market, timeframe):
    here = market(timeframe=timeframe)
    here.quote("US500", 7307.0, points=60)

    rows = get_radar_response(symbols="EURUSD,US500", timeframe=timeframe, rank_by="watchlist", limit=20)["rows"]

    assert [row["symbol"] for row in rows] == ["EURUSD", "US500"]
    assert rows[1]["mid"] == 7307.3
    assert all(row["bid"] < row["mid"] < row["ask"] for row in rows)


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_a_ranked_watchlist_says_by_what_and_puts_outdated_bars_last(market, detail):
    here = market()
    here.closes("EURUSD", "H1", 1.0, 2.0)
    here.bars["EURUSD", 16385] = here.known("EURUSD", "H1")[:-8]
    here.closes("EURUSD", "H1", 2.0, 1.0)

    answer = here.radar(symbols="EURUSD,BTCUSD", rank_by="rsi", rank_order="asc", detail=detail)

    assert names(answer) == ["BTCUSD", "EURUSD"] and answer["rank_order"] == "asc"
    assert answer["ranking_policy"] == ["fresh_bars_first", "non_missing_values_first", "rsi_asc", "symbol_asc"]


def test_a_watchlist_keeps_its_order(market):
    answer = market().radar(symbols="US500,BTCUSD,EURUSD")
    assert names(answer) == ["US500", "BTCUSD", "EURUSD"]
    assert (answer["rank_order"], answer["ranking_policy"]) == ("input", ["watchlist_order"])


def test_a_quote_that_is_too_old_for_orders_is_marked(market):
    here = market("2026-12-22 03:00:20")
    here.symbols["EURUSD"].last_quote = here.now - 200

    for detail in ("compact", "full"):
        answer = here.radar(symbols="EURUSD,BTCUSD", limit=1, detail=detail)
        [row] = answer["rows"]
        assert (row["symbol"], row["quote_not_live_ready"], row["quote_usable_for_live_trading"]) == ("EURUSD", True, False)
        assert (answer["unsafe_quote_rows"], answer["stale_bar_rows"]) == (1, 0)


def test_nobody_is_told_that_the_broker_lacks_symbols_of_the_built_in_list(market):
    """The answer reported each of them up to five times, and called itself a partial failure."""
    here = market()

    answer = here.radar()

    assert names(answer) == ["EURUSD", "BTCUSD"] and answer["seeded"] is True
    assert not answer.keys() & {"missing_symbols", "failed_symbols", "unavailable_symbols", "partial_failure", "warnings"}
    asked = here.radar(symbols="EURUSD,XAUUSD")
    assert (asked["missing_symbols"], asked["partial_failure"]) == (["XAUUSD"], True)


def test_a_broker_without_any_symbol_of_the_built_in_list_shows_its_largest_moves(market):
    """Some brokers have EURUSD, but it is switched off, and all trading happens in EURUSD.r. That is no failure either."""
    here = market()
    here.closes("US500", "H1", 100.0, 101.0)
    here.closes("TSLA.NAS", "H1", 100.0, 102.0)
    del here.symbols["BTCUSD"]
    here.symbols["EURUSD"].trade_mode = 0

    answer = here.radar()

    assert names(answer) == ["TSLA.NAS", "US500"]
    assert answer["seeded"] is True and "partial_failure" not in answer


def test_symbols_that_were_not_reached_in_time_are_named(market):
    """The watchlist looked complete, and only listed them as unavailable."""
    here = market()
    slow(here, 12.0)

    answer = here.radar(symbols=ALL)

    assert len(names(answer)) == 3 and answer["unavailable_symbols"] == ["BTCUSD"]
    assert answer["partial_failure"] is True and codes(answer) == ["time_budget_exhausted"]
    assert "could be read: BTCUSD." in answer["warnings"][0]["message"]


def test_a_misspelt_symbol_gets_suggestions(market):
    answer = market().radar(symbols="EURUSB")
    assert answer["error_code"] == "symbol_not_found"
    assert [similar["symbol"] for similar in answer["details"]["did_you_mean"]] == ["EURUSD"]


def test_an_empty_live_ranking_says_why(market):
    answer = market("2026-12-19 12:00").radar(symbols="EURUSD,US500", rank_by="live_price_change_pct")
    assert (answer["success"], answer["error_code"]) == (False, "radar_empty")
    assert answer["error"] == "No symbol is left of 2: 2 left out because their market is closed."


def test_a_watchlist_does_not_warn_about_a_ranking_that_nobody_sees(market):
    here = market()
    here.closes("EURUSD", "H1", 1.0, 1.1)
    here.quote("EURUSD", 1.2)

    assert codes(here.radar(symbols="EURUSD")) == []
    assert codes(here.radar(symbols="EURUSD", rank_by="price_change_pct")) == ["prices_moved_since_ranking"]


def test_a_closed_market_is_no_failure_of_a_live_ranking(market):
    answer = market("2026-12-19 12:00").radar(symbols="EURUSD,BTCUSD", rank_by="abs_live_price_change_pct")

    assert names(answer) == ["BTCUSD"] and answer["unavailable_symbols"] == ["EURUSD"]
    assert answer["quote_eligibility"]["excluded_reasons"] == {"market_closed": 1}
    assert "partial_failure" not in answer and answer["ranking_complete"] is True
