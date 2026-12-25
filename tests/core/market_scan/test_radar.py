"""The watchlist radar on a made-up market."""

import pytest

from mtdata.core.web_api_radar import get_radar_response


@pytest.mark.parametrize("timeframe", ["H1", "D1"])
def test_the_watchlist_of_the_web_ui_gets_the_present_price(market, timeframe):
    here = market(timeframe=timeframe)
    here.quote("US500", 7307.0, points=60)

    rows = get_radar_response(symbols="EURUSD,US500", timeframe=timeframe, rank_by="watchlist", limit=20)["rows"]

    assert [row["symbol"] for row in rows] == ["EURUSD", "US500"]
    assert rows[1]["mid"] == 7307.3
    assert all(row["bid"] < row["mid"] < row["ask"] for row in rows)
