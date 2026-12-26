"""In which order the scan tools list symbols, and when that order is worth something."""

import inspect

import numpy as np
import pytest

from mtdata.analytics.market_scan import RANKINGS
from mtdata.core.symbols import market_scan
from mtdata.core.symbols.scan import _compare_quote_times, _ranking_label

from ._market import ALL, SYMBOLS, codes, names, rows

THREE = "EURUSD,US500,BTCUSD"


@pytest.fixture
def three(market):
    """Changes of the last bar in percent: EURUSD +1, US500 -3, BTCUSD +2."""
    here = market()
    for name, closes in (("EURUSD", (1.0, 1.01)), ("US500", (100.0, 97.0)), ("BTCUSD", (100.0, 102.0))):
        here.closes(name, "H1", *closes)
    del here.symbols["TSLA.NAS"]
    return here


@pytest.mark.parametrize("rank_by, order, expected", [
    (None, "auto", ["US500", "BTCUSD", "EURUSD"]),
    ("abs_price_change", "ascending", ["EURUSD", "BTCUSD", "US500"]),
    ("price_change_pct", "auto", ["BTCUSD", "EURUSD", "US500"]),
    ("price_change", "asc", ["US500", "EURUSD", "BTCUSD"]),
])
def test_changes_rank_by_size_or_by_sign(three, rank_by, order, expected):
    answer = three.scan(symbols=THREE, rank_by=rank_by, rank_order=order)
    assert names(answer) == expected
    assert answer["ranking"] == _ranking_label(answer["rank_by"], answer["rank_order"])
    if order == "auto":
        assert names(three.leaders(**({"rank_by": rank_by} if rank_by else {}))) == expected


@pytest.mark.parametrize("rank_by, order, label", [
    ("abs_price_change_pct", "asc", "smallest_abs_price_change_pct"), ("abs_price_change_pct", "desc", "largest_abs_price_change_pct"),
    ("spread_pct", "asc", "lowest_spread_pct"), ("move_vs_usual", "desc", "highest_move_vs_usual"),
])
def test_a_ranking_is_called_what_it_is(rank_by, order, label):
    assert _ranking_label(rank_by, order) == label


def test_both_tools_find_the_same_leaders(market):
    here = market()
    for rank_by in ("abs_price_change_pct", "move_vs_usual", "tick_volume", "spread_pct", "abs_live_price_change_pct"):
        scan, leaders = here.scan(rank_by=rank_by, detail="full"), here.leaders(rank_by=rank_by, detail="full")
        assert names(scan) == names(leaders)
        for one, other in zip(rows(scan), rows(leaders)):
            assert {name: one[name] for name in other.keys() - {"quote_age_seconds", "data_age", "quote_as_of"}} == {
                name: value for name, value in other.items() if name not in {"quote_age_seconds", "data_age", "quote_as_of"}
            }


def test_the_order_counts_what_is_rounded_away(three):
    three.closes("EURUSD", "H1", 100.0, 101.0000001)
    three.closes("BTCUSD", "H1", 100.0, 101.0000002)
    for answer in (three.scan(symbols="EURUSD,BTCUSD", limit=1), three.leaders(rank_by="price_change", limit=1)):
        assert [(row["symbol"], row["price_change_pct"]) for row in rows(answer)] == [("BTCUSD", 1.0)]
    assert three.scan(symbols="EURUSD,BTCUSD", max_price_change_pct=1)["status"] == "no_matches"


def test_an_unusual_move_of_a_calm_symbol_leads(market):
    """Ranked by percent, crypto and single stocks lead in 94% of all hours, and a rare move of a forex pair is not seen."""
    here = market()
    noise = np.where(np.arange(400) % 2, 1.0, -1.0)
    for name, start, usual, move in (("EURUSD", 1.0, 0.001, 0.005), ("BTCUSD", 100.0, 0.01, 0.012)):
        closes = start * np.cumprod(1 + usual * noise)
        here.closes(name, "H1", *closes, closes[-1] * (1 + move))

    by_percent, by_usual = here.scan(symbols="EURUSD,BTCUSD"), here.scan(symbols="EURUSD,BTCUSD", rank_by="move_vs_usual")

    assert (names(by_percent), names(by_usual)) == (["BTCUSD", "EURUSD"], ["EURUSD", "BTCUSD"])
    assert [(row["price_change_pct"], row["usual_change_pct"]) for row in rows(by_usual)] == [
        (pytest.approx(0.5), pytest.approx(0.1, abs=1e-3)), (pytest.approx(1.2), pytest.approx(1.0, abs=1e-2)),
    ]
    assert [row["move_vs_usual"] for row in rows(by_usual)] == [5.0, 1.2]
    assert "move_vs_usual" not in rows(by_percent)[0]  # The two changes tell it already.
    assert names(here.leaders(rank_by="move_vs_usual"))[0] == "EURUSD"
    assert names(here.radar(symbols="BTCUSD,EURUSD", rank_by="move_vs_usual")) == ["EURUSD", "BTCUSD"]


@pytest.mark.parametrize("bars, known", [(31, False), (32, True)])
def test_a_symbol_with_a_short_history_ranks_last(market, bars, known):
    here = market()
    here.bars["EURUSD", 16385] = here.complete("EURUSD", "H1")[-bars:]
    here.closes("EURUSD", "H1", 1.0, 2.0)

    answer = here.scan(symbols="EURUSD,BTCUSD", rank_by="move_vs_usual")

    if not known:
        assert names(here.scan(symbols="EURUSD,BTCUSD", rank_by="move_vs_usual", rank_order="asc"))[-1] == "EURUSD"
    assert (names(answer)[0] == "EURUSD") is known
    assert (rows(answer)[0 if known else 1].get("usual_change_pct") is not None) is known
    assert answer["ranking_complete"] and "failed_symbols" not in answer


def test_equal_values_are_in_the_order_of_the_names(three):
    for name in SYMBOLS:
        if name in three.symbols:
            three.closes(name, "H1", 100.0, 101.0)
    assert names(three.scan(symbols=THREE)) == sorted(THREE.split(","))


@pytest.mark.parametrize("order, change, complete", [
    ("desc", 0.5, True), ("desc", 1.0, True), ("desc", 9.0, False), ("asc", 0.5, False), ("asc", 9.0, True),
])
def test_an_outdated_symbol_that_would_lead_makes_the_page_incomplete(three, order, change, complete):
    three.closes("BTCUSD", "H1", 100.0, 101.0)
    three.bars["EURUSD", 16385] = three.known("EURUSD", "H1")[:-9]
    three.closes("EURUSD", "H1", 100.0, 100.0 + change)

    page = three.scan(symbols="EURUSD,BTCUSD", rank_order=order, limit=1)

    assert names(page) == ["BTCUSD"] and page["ranking_complete"] is complete
    assert three.scan(symbols="EURUSD,BTCUSD", rank_order=order)["ranking_complete"]


def test_pages_add_up_and_say_how_many_there_are(three):
    pages = [three.scan(symbols=THREE, limit=1, offset=offset) for offset in range(3)]
    assert [name for page in pages for name in names(page)] == names(three.scan(symbols=THREE))
    assert pages[1]["pagination"] == {
        "total": 3, "returned": 1, "offset": 1, "limit": 1, "has_more": True, "more_available": 1,
    }
    assert pages[1]["message"] == "Showing 1 of 3 symbols matching the requested market scan filters."


def test_the_default_page_is_short():
    assert inspect.signature(inspect.unwrap(market_scan)).parameters["limit"].default == 10


def test_exact_tick_counts_decide(three):
    for name, ticks in (("EURUSD", 2**53), ("US500", 2**53 + 1), ("BTCUSD", 0)):
        three.complete(name, "H1")["tick_volume"][-1] = ticks
    for answer in (three.scan(symbols=THREE, rank_by="tick_volume"), three.leaders(rank_by="tick_volume")):
        assert names(answer) == ["US500", "EURUSD", "BTCUSD"]
        assert (answer["volume_type"], answer["units"]["tick_volume"]) == ("tick_volume", "bid_update_count")
    assert "bid" not in rows(three.leaders(rank_by="tick_volume"))[0]  # Nobody has to read quotes for that.


@pytest.mark.parametrize("limit", [1, 3])
def test_tick_counts_are_compared_among_all_ranked_symbols(three, limit):
    """With a page full of coins, the ranking called itself comparable, although forex pairs had lost against them."""
    for answer, remedy in (
        (three.scan(rank_by="tick_volume", limit=limit), "Use --group to rank symbols of one kind."),
        (three.leaders(rank_by="tick_volume", limit=limit), "Use --category or --group to rank symbols of one kind."),
    ):
        assert answer["rank_comparable"] is False
        assert answer["ranking_asset_classes"] == ["crypto", "forex", "indices"]
        assert "tick_counts_not_comparable" in codes(answer) and answer["ranking_remediation"] == remedy


def test_tick_counts_of_one_kind_can_be_compared(three):
    for answer in (three.scan(symbols="EURUSD", rank_by="tick_volume"), three.leaders(rank_by="tick_volume", category="forex")):
        assert answer["rank_comparable"] is True and "tick_counts_not_comparable" not in codes(answer)


def test_four_leaderboards_in_one_answer(three):
    answer = three.leaders(rank_by="all", limit=2, detail="full")
    leaders = {row["rank_category"]: row["symbol"] for row in rows(answer) if row["rank"] == 1}
    assert leaders["highest_price_change_pct"] == "BTCUSD" and leaders["largest_abs_price_change_pct"] == "US500"
    assert answer["rank_categories"] == list(leaders) == [
        "lowest_spread", "highest_tick_volume", "highest_price_change_pct", "largest_abs_price_change_pct",
    ]
    assert set(answer["returned_counts"].values()) == {2} and set(answer["available_counts"].values()) == {3}
    assert (answer["ranking"], answer["timeframe"], answer["row_key"]) == ("all", "H1", "data")


def test_each_symbol_counts_once_in_the_times_of_four_leaderboards(market):
    alignment = market("2026-12-22 23:30").leaders(rank_by="all", detail="full")["bar_time_alignment"]
    assert [(group["time"], sorted(group["symbols"])) for group in alignment["groups"]] == [
        ("2026-12-22T20:00:00Z", ["TSLA.NAS"]), ("2026-12-22T21:00:00Z", ["US500"]), ("2026-12-22T22:00:00Z", ["BTCUSD", "EURUSD"]),
    ]


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_bars_of_different_hours_are_told(market, detail):
    here = market("2026-12-22 23:30")  # The stock exchange has closed at 21:00.

    for answer in (here.scan(symbols=ALL, limit=2, detail=detail), here.leaders(limit=2, detail=detail)):
        assert answer["bar_rank_comparable"] is False
        assert answer["bar_as_of_range"] == {"oldest": "2026-12-22T20:00:00Z", "newest": "2026-12-22T22:00:00Z"}
        assert "bar_as_of" not in answer and "not clock-aligned" in answer["comparison_warning"]
    same_hour = here.scan(symbols="EURUSD,BTCUSD")
    assert same_hour["bar_rank_comparable"] is True and same_hour["bar_as_of"] == "2026-12-22T22:00:00Z"


@pytest.mark.parametrize("timeframe, opened, closed", [
    ("H1", "2026-12-22T22:00:00Z", "2026-12-22T23:00:00Z"), ("D1", "2026-12-21T22:00:00Z", "2026-12-22T22:00:00Z"),
])
def test_the_data_of_a_scan_reach_until_its_last_bar_closed(market, timeframe, opened, closed):
    """data_as_of was the time at which that bar opened, so scans looked a day older than the candles of the same bar."""
    here = market("2026-12-22 23:30", timeframe)
    for ask in (here.scan, here.radar):
        answer = ask(symbols="EURUSD,BTCUSD", timeframe=timeframe, detail="full")
        assert (answer["bar_as_of"], answer["data_as_of"]) == (opened, closed)


def test_every_ranking_has_a_short_name_or_needs_none():
    declared = inspect.signature(inspect.unwrap(market_scan)).parameters["rank_by"].annotation
    choices = set(str(declared).replace("'", " ").replace(",", " ").split())
    assert choices >= set(RANKINGS)


@pytest.mark.parametrize("ticks, counts", [(-1, False), (2.5, False), (float("nan"), False), (float("inf"), False), (0, True)])
def test_an_unknown_tick_count_is_no_small_one(market, ticks, counts):
    here = market()
    bars = here.bars["EURUSD", 16385]
    here.bars["EURUSD", 16385] = bars = bars.astype([(name, "f8" if name == "tick_volume" else kind) for name, kind in bars.dtype.descr])
    bars["tick_volume"][len(here.complete("EURUSD", "H1")) - 1] = ticks

    answer = here.scan(symbols="EURUSD,BTCUSD", rank_by="tick_volume")

    assert names(answer) == ["BTCUSD", "EURUSD"][:1 + counts]
    if not counts:
        assert answer["failed_symbols"][0]["reason"] == "The last complete bar has no valid tick count."
    assert len(names(here.scan(symbols="EURUSD,BTCUSD"))) == 2  # The prices are fine.


def test_quotes_of_different_moments_are_told(market):
    here = market("2026-12-22 03:00:20")
    here.symbols["EURUSD"].last_quote = here.now - 45

    answer = here.leaders(rank_by="spread", category="forex", detail="full")
    assert (answer["quote_time_alignment"]["status"], answer["quote_rank_comparable"]) == ("aligned", True)

    answer = here.scan(symbols="EURUSD,BTCUSD", rank_by="spread", detail="full")
    assert (answer["quote_time_alignment"]["status"], answer["quote_rank_comparable"]) == ("mixed", False)
    assert answer["quote_as_of_range"] == {"oldest": "2026-12-22T02:59:35Z", "newest": "2026-12-22T03:00:20Z"}
    assert answer["quote_as_of"] == "2026-12-22T03:00:20Z"


@pytest.mark.parametrize("stamps, oldest", [(["2026-12-22T03:00:20.001Z", "2026-12-22T03:00:20Z"], "2026-12-22T03:00:20Z")])
def test_a_whole_second_comes_before_its_fractions(stamps, oldest):
    assert _compare_quote_times([{"quote_as_of": stamp} for stamp in stamps])["quote_as_of_range"]["oldest"] == oldest
    incomplete = _compare_quote_times([{"quote_as_of": oldest}, {}])
    assert (incomplete["quote_time_alignment"]["status"], incomplete["quote_rank_comparable"]) == ("incomplete", False)
