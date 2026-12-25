"""Gaps are those of the current trading day, however long the bars of the scan are."""

import pytest

from mtdata.analytics.market_scan import Reading
from mtdata.core.symbols import scan
from tests._terminal import utc

from ._market import CODES, codes, names, rows

THURSDAY = "2026-12-17"


def _midnight(day: str) -> int:
    return int(utc(f"{day} 00:00"))  # Bars have the times of the broker.


@pytest.fixture
def gapped(market):
    """TSLA.NAS usually moves by about 0.1% a day and opened 1% higher on 17 December. Its H1 and D1 bars are loaded."""

    def make(now, timeframe="H1"):
        here = market(now, timeframe)
        if timeframe != "D1":
            here.load("TSLA.NAS", "D1", 400)
        days = here.bars["TSLA.NAS", CODES["D1"]]
        today = days["time"].tolist().index(_midnight(THURSDAY))
        days["open"][today] = round(days["close"][today - 1] * 1.01, 2)
        days["high"][today] = days["open"][today] * 1.01
        return here

    return make


@pytest.mark.parametrize("now, timeframe", [
    ("14:31", "H1"), ("14:50", "H1"), ("15:55", "H1"), ("16:05", "H1"), ("20:30", "H1"), ("18:00", "D1"), ("15:10", "M5"),
])
def test_a_gap_is_seen_all_day_and_on_every_timeframe(gapped, now, timeframe):
    """It showed for the one hour in which the first bar of the session was the last complete one, and never on D1."""
    here = gapped(f"{THURSDAY} {now}", timeframe)

    answer = here.scan(symbols="TSLA.NAS", preset="gap_up", timeframe=timeframe)

    row = rows(answer)[0]
    assert (row["symbol"], row["gap_date"], row["gap_pct"]) == ("TSLA.NAS", THURSDAY, pytest.approx(1.0, abs=0.01))
    assert row["gap_vs_usual"] > 5 and "tick_volume" in row
    assert answer["preset_filters"] == {"min_gap_vs_usual": 1.0}
    assert answer["gap_basis"] == answer["ranking_basis"] == "previous_daily_close_to_first_price_of_gap_date"


def test_before_the_first_quote_of_a_day_the_gap_is_that_of_the_day_before(gapped):
    here = gapped("2026-12-18 09:00")
    days = here.bars["TSLA.NAS", CODES["D1"]]
    here.bars["TSLA.NAS", CODES["D1"]] = days[days["time"] < _midnight("2026-12-18")]
    assert rows(here.scan(symbols="TSLA.NAS", rank_by="gap_pct"))[0]["gap_date"] == THURSDAY


def test_the_gap_of_an_older_day_is_marked_and_ranks_last(market):
    """While MetaTrader still loads the daily bars of a symbol, its newest gap can be a week old. It led the list of today."""
    here = market()
    for name in ("EURUSD", "BTCUSD"):
        here.load(name, "D1", 400)
    days = here.known("EURUSD", "D1")[:-6]
    days["open"][-1], days["high"][-1] = days["close"][-2] * 1.05, days["close"][-2] * 1.06
    here.bars["EURUSD", CODES["D1"]] = days

    answer = here.scan(symbols="EURUSD,BTCUSD", rank_by="gap_pct")

    assert [(row["symbol"], row["gap_date"], row["bar_stale"]) for row in rows(answer)] == [
        ("BTCUSD", "2026-12-22", False), ("EURUSD", "2026-12-14", True),
    ]
    assert "newest_bars_missing" in codes(answer) and answer["stale_bar_rows"] == 1


def test_the_largest_fall_comes_first_among_gaps_down(market):
    here = market(timeframe="D1")
    for name, gap in (("EURUSD", 0.975), ("US500", 0.92), ("BTCUSD", 1.03)):
        days = here.known(name, "D1")
        days["open"][-1] = opened = days["close"][-2] * gap
        days["low"][-1], days["high"][-1] = opened * 0.8, opened * 1.2

    down = here.scan(symbols="EURUSD,US500,BTCUSD", preset="gap_down", timeframe="D1")
    up = here.scan(symbols="EURUSD,US500,BTCUSD", preset="gap_up", timeframe="D1")
    ranked = here.scan(symbols="EURUSD,US500,BTCUSD", rank_by="gap_pct", timeframe="D1", detail="full")

    assert (names(down), down["rank_order"]) == (["US500", "EURUSD"], "asc")
    assert [row["gap_pct"] for row in rows(down)] == [pytest.approx(-8.0), pytest.approx(-2.5)]
    assert all(row["gap_vs_usual"] <= -1 for row in rows(down))
    assert names(up) == ["BTCUSD"] and names(ranked) == ["BTCUSD", "EURUSD", "US500"]


def _opens_at(here, share):
    """TSLA.NAS opens today at this share of its last close."""
    days = here.known("TSLA.NAS", "D1")
    days["open"][-1] = days["close"][-1] = opened = days["close"][-2] * share
    days["low"][-1], days["high"][-1] = opened * 0.99, opened * 1.01
    here.quote("TSLA.NAS", round(float(opened), 2))


@pytest.mark.parametrize("timeframe", ["D1", "H1"])
def test_a_crash_that_looks_like_a_split_is_named(market, timeframe):
    """The loader takes splits out. A fall of 80% then was in no list of gaps, and nothing said why."""
    here = market("2026-12-17 16:05", timeframe)
    if timeframe != "D1":
        here.load("TSLA.NAS", "D1", 400)
    _opens_at(here, 0.2)

    for answer in (
        here.scan(symbols="TSLA.NAS,US500", preset="gap_down", timeframe=timeframe),
        here.scan(symbols="TSLA.NAS,US500", rank_by="gap_pct", timeframe=timeframe),
    ):
        text, = [warning["message"] for warning in answer["warnings"] if warning["code"] == "possible_stock_split"]
        assert text.startswith("TSLA.NAS: On 2026-12-17, the price fell to 20% overnight, as after a stock split.")
        assert text.endswith("If there was no split, that hides a real fall.")


def test_all_scans_name_a_jump(market):
    """A split of 2:1 stays in the prices, because stocks do lose half of their value on bad news."""
    here = market("2026-12-17 16:05", "D1")
    _opens_at(here, 0.5)

    for answer in (
        here.scan(symbols="TSLA.NAS,US500", timeframe="D1"), here.leaders(timeframe="D1"),
        here.radar(symbols="TSLA.NAS,US500", timeframe="D1"),
    ):
        text, = [warning["message"] for warning in answer["warnings"] if warning["code"] == "possible_stock_split"]
        assert text == (
            "TSLA.NAS: On 2026-12-17, the price fell to 50% overnight. If that was a stock split, older prices are too high."
        )


def test_of_many_jumps_the_latest_come_first():
    """One of today can explain a change in the list, and one of last month hardly."""
    readings = [
        Reading({"symbol": f"S{day}"}, jumps=[f"On 2026-11-{day:02}, the price fell to 50% overnight."]) for day in range(1, 14)
    ]
    answer = {}
    scan._warn_about_jumps(answer, readings)
    texts = [warning["message"] for warning in answer["warnings"]]
    assert [text.split(":")[0] for text in texts[:10]] == [f"S{day}" for day in range(13, 3, -1)]
    assert texts[10:] == ["There are 3 older jumps of this kind. Scan fewer symbols to see them."]


def test_an_ordinary_gap_is_no_split(market):
    here = market("2026-12-17 16:05", "D1")
    _opens_at(here, 0.92)

    answer = here.scan(symbols="TSLA.NAS,US500", preset="gap_down", timeframe="D1")

    assert rows(answer)[0]["gap_pct"] == pytest.approx(-8.0, abs=0.01)
    assert "possible_stock_split" not in codes(answer)


def test_a_calm_symbol_has_a_gap_that_a_volatile_one_has_every_day(market):
    """2% was the limit for all symbols, which no forex pair ever reached."""
    here = market(timeframe="D1")
    for name, usual in (("EURUSD", 0.002), ("BTCUSD", 0.05)):
        days = here.known(name, "D1")
        steps = [1 + usual if i % 2 else 1 / (1 + usual) for i in range(len(days))]
        price = 100.0
        for day, step in zip(days, steps):
            day["open"], price = price, price * step
            day["close"], day["low"], day["high"] = price, 1.0, 1e6
        days["open"][-1] = days["close"][-2] * 1.02

    assert names(here.scan(symbols="EURUSD,BTCUSD", preset="gap_up", timeframe="D1")) == ["EURUSD"]


def test_the_usual_move_does_not_contain_that_of_today(gapped):
    here = gapped(f"{THURSDAY} 16:05")
    before = rows(here.scan(symbols="TSLA.NAS", rank_by="gap_pct"))[0]
    today = here.known("TSLA.NAS", "D1")[-1:]
    today["close"] = today["high"] = today["open"] * 1.5
    assert rows(here.scan(symbols="TSLA.NAS", rank_by="gap_pct"))[0]["gap_vs_usual"] == before["gap_vs_usual"]


def test_daily_bars_that_come_a_moment_later_are_waited_for(market):
    here = market(timeframe="D1")
    read, asked = here.copy_rates_from, []

    def copy_rates_from(name, *args):
        asked.append(name)
        answer = read(name, *args)
        return answer[:-3] if len(asked) == 2 else answer  # The second request is the one for the gap.

    here.copy_rates_from = copy_rates_from
    assert rows(here.scan(symbols="EURUSD", rank_by="gap_pct", timeframe="D1"))[0]["gap_date"] == "2026-12-22"
    assert len(asked) == 4


def test_only_scans_for_gaps_read_daily_bars(market):
    here = market()
    here.reads.clear()
    assert "gap_pct" not in rows(here.scan(symbols="EURUSD", detail="full"))[0]
    assert len(here.reads) == 1


def test_a_symbol_without_daily_bars_is_named(market):
    here = market()
    answer = here.scan(symbols="EURUSD", rank_by="gap_pct")
    assert (answer["success"], answer["error_code"]) == (False, "market_scan_incomplete")
    assert answer["failed_symbols"][0]["reason"] == "MetaTrader has fewer than two daily bars with valid prices."
    assert "ranking_incomplete" in codes(answer)
