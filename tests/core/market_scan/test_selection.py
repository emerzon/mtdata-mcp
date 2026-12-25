"""Which symbols are scanned: by name, by group, or from Market Watch."""

from contextlib import contextmanager

import pytest

from mtdata.analytics import market_scan as engine
from mtdata.core.symbols.scan import _market_scan_group_matches_query

from ._market import ALL, codes, names, rows


@pytest.fixture
def broker(market):
    """The usual symbols and a minor pair, a hidden pair and a hidden stock."""
    here = market()
    here.symbols["US500"].description = "US SP 500 Index"
    here.symbols["TSLA.NAS"].description = "Tesla Inc CFD"
    for name, path, visible in (("AUDCAD", "Forex\\Minors", True), ("USDJPY", "Forex\\Majors", False), ("0066.HK", "Stocks\\HK", False)):
        here.add(name, path=path, visible=visible)
        here.bars[name, 16385] = here.bars["EURUSD", 16385]
    return here


def test_a_watchlist_can_be_written_in_many_ways(broker):
    answer = broker.scan(symbols="us500; EUR/USD, EURUSD, eur.usd", rank_by="price_change_pct")
    assert sorted(names(answer)) == ["EURUSD", "US500"] and answer["universe_size"] == 2
    assert answer["symbol_aliases"] == {"us500": "US500", "EUR/USD": "EURUSD", "eur.usd": "EURUSD"}
    assert answer["meta"]["request"]["symbols_input"] == ["us500", "EUR/USD", "EURUSD", "eur.usd"]
    radar = broker.radar(symbols="us500,EUR/USD")
    assert names(radar) == ["US500", "EURUSD"] and "missing_symbols" not in radar


@pytest.mark.parametrize("name, meant", [("SP500", "US500"), ("TESLA", "TSLA.NAS"), ("EURUSB", "EURUSD"), ("BTC-USDT", "BTCUSD")])
def test_an_unknown_name_gets_the_suggestions_of_the_other_tools(broker, name, meant):
    """market_scan compared only the beginnings of names, and had no idea for any of these."""
    answer = broker.scan(symbols=name)
    assert (answer["success"], answer["error_code"]) == (False, "symbol_not_found")
    assert answer["details"]["missing_symbols"] == [name]
    assert meant in [suggestion["symbol"] for suggestion in answer["details"]["did_you_mean"]]


def test_known_symbols_are_ranked_although_others_are_unknown(broker):
    answer = broker.scan(symbols="EURUSD,NOPE")
    assert (answer["success"], answer["status"], answer["partial_failure"]) == (True, "partial", True)
    assert answer["missing_symbols"] == ["NOPE"] and answer["ranking_complete"] is False
    assert answer["failed_symbols"] == [{"reason": "Requested symbol not found.", "count": 1, "symbols": ["NOPE"]}]
    assert codes(answer) == ["symbols_not_found", "ranking_incomplete"] and "Correct the names" in answer["remediation"]
    strict = broker.scan(symbols="EURUSD,NOPE", allow_partial=False)
    assert (strict["success"], strict["error_code"], strict["details"]["missing_symbols"]) == (False, "missing_symbols", ["NOPE"])
    nothing = broker.scan(symbols="NOPE,NEITHER")
    assert nothing["details"]["missing_symbols"] == ["NOPE", "NEITHER"]


def test_a_name_that_fits_two_symbols_is_not_guessed(broker):
    broker.add("eurusd", path="Forex\\Majors")
    broker.bars["eurusd", 16385] = broker.bars["EURUSD", 16385]

    answer = broker.scan(symbols="EURUSD,eurusd,EurUsd,EUR-USD,NOPE")

    assert sorted(names(answer)) == ["EURUSD", "eurusd"]
    assert answer["ambiguous_symbols"] == {"EurUsd": ["EURUSD", "eurusd"], "EUR-USD": ["EURUSD", "eurusd"]}
    assert answer["partial_failure"] and not answer["ranking_complete"]
    for symbols, allow_partial in (("EurUsd", True), ("US500,EurUsd", False)):
        failed = broker.scan(symbols=symbols, allow_partial=allow_partial)
        assert failed["error_code"] == "ambiguous_symbols"
        assert failed["details"]["ambiguous_symbols"] == {"EurUsd": ["EURUSD", "eurusd"]}


def test_a_switched_off_symbol_is_not_replaced_by_a_similar_one(broker):
    broker.add("eurusd", trade_mode=0)
    answer = broker.scan(symbols="eurusd,US500")
    assert names(answer) == ["US500"] and answer["ineligible_symbols"] == ["eurusd"] and "missing_symbols" not in answer
    assert broker.scan(symbols="eurusd")["error_code"] == "ineligible_symbols"


@pytest.mark.parametrize("mode", [None, True, "0", "disabled", "not full", 1.5, -1, 5])
def test_only_a_known_trade_mode_lets_a_symbol_in(broker, mode):
    broker.symbols["EURUSD"].trade_mode = mode
    assert "EURUSD" not in names(broker.leaders(rank_by="tick_volume"))
    answer = broker.scan(symbols="EURUSD,US500")
    assert answer["ineligible_symbols"] == ["EURUSD"] and names(answer) == ["US500"]


@pytest.mark.parametrize("group, groups, found", [
    ("Forex\\Majors", ["Forex\\Majors"], ["EURUSD"]), ("Forex\\\\Majors", ["Forex\\Majors"], ["EURUSD"]),
    ("forex_major", ["Forex\\Majors"], ["EURUSD"]), ("Forex", ["Forex\\Majors", "Forex\\Minors"], ["AUDCAD", "EURUSD"]),
])
def test_a_group_can_be_named_in_many_ways(broker, group, groups, found):
    answer, leaders = broker.scan(group=group), broker.leaders(group=group)
    assert answer["meta"]["request"]["groups"] == groups
    assert sorted(names(answer)) == sorted(names(leaders)) == found
    assert leaders["universe_size"] == len(found)


def test_unknown_groups_and_kinds_are_refused(broker):
    answer = broker.scan(group="Bonds")
    assert answer["error_code"] == "symbol_group_error" and "Available groups:" in answer["error"]
    assert "No symbol group matched" in broker.leaders(group="Bonds")["error"]
    assert broker.leaders(category="gems")["error_code"] == "invalid_category"


@pytest.mark.parametrize("path, group, matches", [
    ("Stock CFD's\\Nasdaq", "Stock CFD's\\HK", False), ("Stock CFD's\\Nasdaq", "stock", False), ("Forex\\Majors", "forex_major", True),
])
def test_general_words_name_no_group(path, group, matches):
    assert _market_scan_group_matches_query(path, group) is matches


def test_a_kind_of_symbols_can_be_ranked_alone(broker):
    leaders = broker.leaders(category="forex")
    assert sorted(names(leaders)) == ["AUDCAD", "EURUSD"] and leaders["filters"] == {"category": "forex"}
    both = broker.leaders(category="forex", group="Forex")
    assert both["filters"] == {"group": "Forex", "category": "forex", "groups": ["Forex\\Majors", "Forex\\Minors"]}


def test_a_hidden_group_is_not_replaced_by_a_visible_one(broker):
    leaders = broker.leaders(group="Stocks\\HK", rank_by="spread")
    assert (leaders["success"], leaders["data"], leaders["status"]) == (True, [], "no_group_members_in_universe")
    assert "--universe all" in leaders["remediation"]


def test_hidden_symbols_are_switched_on_only_for_their_turn(broker):
    seen = []
    read = broker.copy_rates_from

    def copy_rates_from(name, *args):
        seen.append((name, broker.symbols["USDJPY"].visible))
        return read(name, *args)

    broker.copy_rates_from = copy_rates_from

    assert sorted(names(broker.scan(group="Forex\\Majors", universe="all"))) == ["EURUSD", "USDJPY"]
    assert sorted(names(broker.leaders(category="forex", universe="all"))) == ["AUDCAD", "EURUSD", "USDJPY"]
    assert set(seen) == {("EURUSD", False), ("AUDCAD", False), ("USDJPY", True)}
    assert broker.symbols["USDJPY"].visible is False
    assert "USDJPY" not in names(broker.scan())


def test_other_programs_get_a_turn_between_two_hidden_symbols(broker, monkeypatch):
    """While a hidden symbol is switched on, no other program can read bars or quotes. A long scan kept them all out."""
    broker.add("USDCHF", visible=False)
    guard, turns = engine._symbol_ready_guard, []

    @contextmanager
    def noted(name, **options):
        begun = broker.now
        with guard(name, **options) as ready:
            yield ready
        turns.append((begun, broker.now))

    monkeypatch.setattr(engine, "_symbol_ready_guard", noted)
    broker.leaders(category="forex", universe="all", rank_by="spread")

    assert len(turns) == 2 and turns[1][0] - turns[0][1] == pytest.approx(0.02, abs=1e-3)


@pytest.mark.parametrize("visible", [None, "false", 2, False])
def test_a_symbol_that_cannot_be_switched_on_is_left_alone(broker, monkeypatch, visible):
    """Whoever does not know whether a symbol was hidden cannot restore it."""
    broker.symbols["EURUSD"].visible = visible
    tried = []

    def fail(name, **_options):
        tried.append(name)
        raise RuntimeError("selection failed")

    monkeypatch.setattr(engine, "_symbol_ready_guard", fail)

    answer, leaders = broker.scan(symbols="EURUSD,US500"), broker.leaders(rank_by="all", universe="all", category="forex")

    assert names(answer) == ["US500"] and answer["failed_symbols"][0]["symbols"] == ["EURUSD"]
    assert set(leaders["evaluation_failures"]) == set(leaders["rank_categories"])
    assert set(tried) == ({"EURUSD", "USDJPY"} if visible is False else {"USDJPY"})


def test_an_empty_market_watch_is_explained(broker):
    for symbol in broker.symbols.values():
        symbol.visible = False
    answer = broker.scan()
    assert (answer["success"], answer["status"]) == (True, "no_matches")
    assert "Market Watch has 0 visible symbol(s) out of 7 broker symbol(s)." in answer["message"]
    assert "--symbols/--group" in answer["remediation"]


def test_the_leaders_say_how_much_of_the_catalog_they_cover(broker):
    leaders = broker.leaders()
    assert (leaders["broker_symbol_count"], leaders["tradable_symbol_count"], leaders["visible_count"]) == (7, 7, 5)
    assert "pass --universe all" in leaders["note"] and leaders["universe"] == "visible"
    assert "note" not in broker.leaders(universe="all")


def test_the_quotes_of_a_named_symbol_have_its_details(broker):
    row = rows(broker.scan(symbols="TSLA.NAS", detail="full"))[0]
    assert (row["asset_class"], row["group"], row["description"]) == ("stocks", "Stocks\\Nasdaq", "Tesla Inc CFD")
    assert (row["price_currency"], row["price_point"], row["timeframe"]) == ("USD", 0.01, "H1")
    assert sorted(names(broker.scan(symbols=ALL))) == sorted(ALL.split(","))
