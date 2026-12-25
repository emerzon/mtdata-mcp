"""Which bars the scan tools rank by. After every break, the last complete bar is old, although nothing is missing."""

import numpy as np
import pytest

from tests._terminal import RATES, utc

from ._market import ALL, SYMBOLS, codes, names, rows

TOOLS = {
    "market_scan": lambda here, **more: here.scan(symbols=ALL, **more),
    "symbols_top_markets": lambda here, **more: here.leaders(**more),
    "market_radar": lambda here, **more: here.radar(symbols=ALL, **more),
}


@pytest.fixture(params=TOOLS)
def ask(request):
    return TOOLS[request.param]


@pytest.mark.parametrize("now, timeframe, latest", [
    ("2026-12-21 15:00", "D1", {"EURUSD": "2026-12-17T22:00:00Z", "BTCUSD": "2026-12-19T22:00:00Z"}),  # a Monday
    ("2026-12-20 22:30", "H4", {"EURUSD": "2026-12-18T18:00:00Z"}),  # the first hours of the week
    ("2026-12-22 14:45", "H1", {"TSLA.NAS": "2026-12-21T20:00:00Z"}),  # right after the opening bell
    ("2026-12-22 14:45", "H4", {"TSLA.NAS": "2026-12-21T18:00:00Z"}),
    ("2026-12-22 23:30", "H1", {"US500": "2026-12-22T21:00:00Z"}),  # after the daily pause of index CFDs
    ("2026-12-19 12:00", "H1", {"EURUSD": "2026-12-18T21:00:00Z"}),  # a weekend
])
def test_a_symbol_counts_with_the_last_bar_before_a_break(market, ask, now, timeframe, latest):
    """On Mondays, a scan of daily bars listed nothing but crypto, because the bars of Friday counted as outdated."""
    here = market(now, timeframe)
    before = here.now

    answer = ask(here, timeframe=timeframe)

    assert sorted(names(answer)) == sorted(SYMBOLS)
    assert {row["symbol"]: row["time"] for row in rows(answer)}.items() >= latest.items()
    assert not any(row["bar_stale"] for row in rows(answer))
    assert "partial_failure" not in answer and "newest_bars_missing" not in codes(answer)
    assert here.now - before < 0.2  # Nobody waited for bars that do not exist.


@pytest.mark.parametrize("now", ["2026-10-30 12:00", "2026-10-31 12:00"])
def test_a_month_has_31_days(market, ask, now):
    here = market(now)
    starts = [f"{year}-{month:02d}-01" for year in range(2023, 2027) for month in range(1, 13)]
    months = np.zeros(len(starts), RATES)
    months["time"] = [utc(start) for start in starts]
    for field in ("open", "high", "low", "close"):
        months[field] = 1.1
    here.bars = {**here.bars, **{(name, 49153): months for name in SYMBOLS}}

    answer = ask(here, timeframe="MN1")

    assert sorted(names(answer)) == sorted(SYMBOLS)
    assert {row["time"] for row in rows(answer)} == {"2026-08-31T21:00:00Z"}


def test_bars_that_come_a_moment_later_are_waited_for(market, ask):
    """MetaTrader answers from its own files first, and then downloads what is missing."""
    here = market()
    here.lag(4, "2026-12-22 03:00")
    before = here.now

    answer = ask(here)

    assert {row["time"] for row in rows(answer) if row["symbol"] != "TSLA.NAS"} == {"2026-12-22T14:00:00Z"}
    assert codes(answer) == [] or codes(answer) == ["prices_moved_since_ranking"]
    assert here.now - before < 0.4  # one pause for all symbols


def test_outdated_bars_are_marked_and_rank_last(market, ask):
    """They were thrown away, with the false reason that there were fewer than two."""
    here = market()
    here.closes("EURUSD", "H1", 1.0, 1.5)
    here.bars["EURUSD", 16385] = here.known("EURUSD", "H1")[:-8]
    here.closes("EURUSD", "H1", 1.0, 1.5)
    before = here.now

    answer = ask(here, rank_by="abs_price_change_pct")

    assert names(answer)[-1] == "EURUSD"
    assert [row["bar_stale"] for row in rows(answer)] == [False, False, False, True]
    assert rows(answer)[-1]["price_change_pct"] == 50.0
    assert answer["stale_bar_rows"] == 1 and "newest_bars_missing" in codes(answer)
    assert "EURUSD" in next(warning["message"] for warning in answer["warnings"] if warning["code"] == "newest_bars_missing")
    assert here.now - before < 1.5


def test_a_calm_symbol_can_lack_a_few_bars(market, ask):
    """Minutes in which the bid does not change have no bar, although the ask can move."""
    here = market(timeframe="M1")
    here.bars["EURUSD", 1] = here.known("EURUSD", "M1")[:-3]

    answer = ask(here, timeframe="M1")

    assert not any(row["bar_stale"] for row in rows(answer)) and "newest_bars_missing" not in codes(answer)


def test_a_symbol_without_bars_is_named_with_the_reason(market):
    here = market()
    here.bars["EURUSD", 16385] = here.bars["EURUSD", 16385][:0]
    here.bars["US500", 16385] = here.complete("US500", "H1")[-1:]

    answer = here.scan(symbols=ALL)
    leaders = here.leaders(rank_by="tick_volume")

    assert answer["failed_symbols"] == [{
        "reason": "MetaTrader has fewer than two complete H1 bars with valid prices.", "count": 2,
        "symbols": ["EURUSD", "US500"],
    }]
    assert (answer["success"], answer["status"], answer["ranking_complete"]) == (True, "partial", False)
    assert "US500" in names(leaders)  # One bar is enough to count its ticks.
    assert leaders["evaluation_failures"]["highest_tick_volume"][0]["symbols"] == ["EURUSD"]
