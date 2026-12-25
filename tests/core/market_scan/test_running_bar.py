"""What the scan tools call the live change: how far the running bar has come since the last complete one."""

import pytest

from ._market import SYMBOLS, names


@pytest.mark.parametrize("timeframe", ["H1", "D1"])
def test_a_wide_spread_is_no_rise(market, timeframe):
    here = market(timeframe=timeframe)
    for name in SYMBOLS:
        here.quote(name, here.complete(name, timeframe)["close"][-1], points=2_000)

    for answer in (
        here.scan(timeframe=timeframe, rank_by="abs_live_price_change_pct"),
        here.leaders(timeframe=timeframe, rank_by="abs_live_price_change_pct"),
        here.radar(symbols=",".join(SYMBOLS), timeframe=timeframe),
    ):
        assert {row["live_price_change_pct"] for row in answer.get("data", answer.get("rows"))} == {0.0}


def test_the_live_change_starts_at_the_last_complete_close(market):
    here = market("2026-12-22 15:20", "D1")
    here.closes("EURUSD", "D1", 1.0, 1.1)
    here.quote("EURUSD", 1.1022)

    row = here.scan(symbols="EURUSD", timeframe="D1", detail="full")["data"][0]

    assert row["price_change_pct"] == 10.0  # yesterday
    assert row["live_price_change_pct"] == 0.2  # today
    assert row["live_price_change_basis"] == "latest_completed_close_to_live_bid"


def test_the_live_ranking_follows_the_running_bar(market):
    here = market()
    for name, before, now in (("EURUSD", 1.0, 1.001), ("US500", 7000.0, 7070.0), ("BTCUSD", 40_000.0, 39_800.0)):
        here.closes(name, "H1", before * 1.05, before)
        here.quote(name, now)
    symbols = "EURUSD,US500,BTCUSD"

    assert names(here.scan(symbols=symbols, rank_by="live_price_change_pct")) == ["US500", "EURUSD", "BTCUSD"]
    assert names(here.scan(symbols=symbols, rank_by="abs_live_price_change_pct")) == ["US500", "BTCUSD", "EURUSD"]
    assert names(here.leaders(rank_by="live_price_change_pct", category="forex")) == ["EURUSD"]


def test_bars_of_trades_are_compared_with_the_last_trade(market):
    here = market()
    here.symbols["TSLA.NAS"].chart_mode = 1  # SYMBOL_CHART_MODE_LAST
    here.closes("TSLA.NAS", "H1", 390.0, 400.0)
    here.quote("TSLA.NAS", 399.0, last=402.0)

    row = here.scan(symbols="TSLA.NAS")["data"][0]
    assert (row["last"], row["live_price_change_pct"]) == (402.0, 0.5)
    assert here.scan(symbols="TSLA.NAS")["live_price_change_basis"] == "latest_completed_close_to_live_last"

    here.quote("TSLA.NAS", 399.0)  # nobody has traded yet
    assert here.scan(symbols="TSLA.NAS")["data"][0]["live_price_change_pct"] == -0.25


@pytest.mark.parametrize("bid, warned", [(1.1016, False), (1.1017, True)])
def test_a_ranking_of_complete_bars_tells_that_prices_have_moved_since(market, bid, warned):
    here = market()
    here.closes("EURUSD", "H1", 1.0, 1.1)
    here.quote("EURUSD", bid, points=900)

    warnings = here.scan(symbols="EURUSD").get("warnings", [])

    assert any("0.15% or more since then" in warning for warning in warnings) is warned
