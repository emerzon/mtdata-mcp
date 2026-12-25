"""The watchlist radar on a made-up market."""

import pytest

from mtdata.core.web_api_radar import get_radar_response

from ._market import names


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
