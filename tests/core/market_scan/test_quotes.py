"""What quotes mean for the scan tools: when a symbol can be ranked by them, and what they show of a symbol."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.analytics import market_scan
from mtdata.analytics.market_scan import quote_problem
from tests._terminal import TICKS

from ._market import ALL, SYMBOLS, codes, names, rows

BY_QUOTE = ("spread_pct", "live_price_change_pct", "abs_live_price_change_pct")


def test_the_tightest_spread_leads_also_if_it_is_zero(market):
    """Symbols with a spread of zero were left out, or listed behind the widest spread."""
    here = market()
    for name, points in (("EURUSD", 0), ("US500", 60), ("TSLA.NAS", 10), ("BTCUSD", 1_500)):
        here.quote(name, here.symbols[name].price, points=points)

    for answer in (here.scan(rank_by="spread"), here.leaders(rank_by="spread"), here.scan(preset="tight_spread")):
        assert names(answer)[0] == "EURUSD"
        assert rows(answer)[0]["spread_pct"] == 0.0 and rows(answer)[0]["quote_usable_for_live_trading"] is True
    assert (here.scan(rank_by="spread")["ranking"], here.scan(rank_by="spread")["rank_order"]) == ("lowest_spread_pct", "asc")
    assert names(here.scan(rank_by="spread", rank_order="descending"))[-1] == "EURUSD"


@pytest.mark.parametrize("rank_by", BY_QUOTE)
@pytest.mark.parametrize("age, ranked, for_orders", [(5, True, True), (45, True, True), (200, True, False), (400, False, False)])
def test_a_calm_symbol_can_be_ranked_by_a_quote_that_is_too_old_for_orders(market, rank_by, age, ranked, for_orders):
    """A quiet market sends no quotes, but its last one holds. Such symbols came and went from one call to the next."""
    here = market("2026-12-22 03:00:20")
    here.symbols["EURUSD"].last_quote = here.now - age

    scan, leaders = here.scan(symbols="EURUSD,BTCUSD", rank_by=rank_by), here.leaders(rank_by=rank_by)

    for answer in (scan, leaders):
        assert ("EURUSD" in names(answer)) is ranked
        assert answer["ranking_complete"] is True and "partial_failure" not in answer
        if ranked:
            row = next(row for row in rows(answer) if row["symbol"] == "EURUSD")
            assert row["quote_usable_for_live_trading"] is for_orders
        else:
            assert {"symbol": "EURUSD", "reason": "stale_age"} in answer["quote_eligibility"]["excluded_examples"]


def test_closed_markets_are_left_out_of_rankings_by_quotes(market):
    here = market("2026-12-19 12:00")  # a Saturday

    for answer in (here.scan(symbols=ALL, rank_by="spread"), here.leaders(rank_by="spread")):
        assert names(answer) == ["BTCUSD"]
        assert answer["quote_eligibility"]["excluded_reasons"] == {"market_closed": 3}
        assert answer["ranking_complete"] is True and "partial_failure" not in answer
    everything = here.scan(symbols=ALL, rank_by="spread", quote_usable_only=False)
    assert names(everything)[0] == "BTCUSD" and len(names(everything)) == 4  # The open market comes first.
    assert everything["quote_usable_only"] is False
    here.quote("BTCUSD", 40_000.0, points=100_000)
    first = here.scan(symbols=ALL, rank_by="spread", quote_usable_only=False, limit=1)
    assert names(first) == ["BTCUSD"] and first["ranking_complete"] is False  # The others were tighter when they closed.
    assert len(names(here.scan(symbols=ALL))) == 4  # Bars can be compared at any time.
    assert names(here.scan(symbols=ALL, quote_usable_only=True)) == ["BTCUSD"]


@pytest.mark.parametrize("bid, ask, problem", [(0.0, 390.2, "quote_one_sided"), (390.0, 0.0, "quote_one_sided"), (390.0, 389.0, "quote_inverted")])
def test_a_symbol_with_half_a_quote_is_still_ranked_by_its_bars(market, monkeypatch, bid, ask, problem):
    """market_scan gave up on such a symbol, and symbols_top_markets ranked it: two leaders for one ranking."""
    here = market()
    here.closes("TSLA.NAS", "H1", 100.0, 200.0)
    ticks = here._ticks

    def half(name, epochs):
        quotes = ticks(name, epochs)
        if name == "TSLA.NAS":
            quotes["bid"], quotes["ask"] = bid, ask
        return quotes

    monkeypatch.setattr(here, "_ticks", half)

    for answer in (here.scan(symbols=ALL), here.leaders()):
        assert names(answer)[0] == "TSLA.NAS" and answer["ranking_complete"] is True
        assert rows(answer)[0]["quote_usable_for_live_trading"] is False
    for answer in (here.scan(symbols=ALL, rank_by="spread"), here.leaders(rank_by="spread")):
        assert "TSLA.NAS" not in names(answer)
        assert answer["quote_eligibility"]["excluded_reasons"] == {problem: 1}
    filtered = here.scan(symbols=ALL, max_spread_pct=50)
    assert "TSLA.NAS" not in names(filtered) and filtered["ranking_complete"] is True


def test_a_quote_that_cannot_be_read_fails_only_what_needs_it(market, monkeypatch):
    here, read = market(), market_scan.resolve_quote_tick

    def fail(gateway, name, **options):
        if name == "EURUSD":
            raise RuntimeError("The quote of EURUSD is out of reach.")
        return read(gateway, name, **options)

    monkeypatch.setattr(market_scan, "resolve_quote_tick", fail)

    leaders = here.leaders(rank_by="all")

    assert leaders["available_counts"] == {
        "lowest_spread": 3, "highest_tick_volume": 4, "highest_price_change_pct": 4, "largest_abs_price_change_pct": 4,
    }
    failure = {"reason": "The quote of the symbol is out of reach.", "count": 1, "symbols": ["EURUSD"]}
    assert leaders["evaluation_failures"] == {"lowest_spread": [failure]} and leaders["success"] is True
    assert here.scan(symbols=ALL)["ranking_complete"] is True
    spreads = here.scan(symbols=ALL, rank_by="spread")
    assert (spreads["failed_symbols"], spreads["ranking_complete"]) == ([failure], False)


def test_a_failed_read_is_not_taken_for_a_symbol_without_quotes(market, monkeypatch):
    """MetaTrader answers with an empty quote if the broker sends none, and with nothing at all if something went wrong."""
    here = market()
    read, empty = here.symbol_info_tick, namedtuple("Tick", TICKS.names)(*np.zeros(1, TICKS)[0].tolist())
    monkeypatch.setattr(here, "_info", lambda name: here.symbols[name])
    monkeypatch.setattr(here, "symbol_info_tick", lambda name: {"EURUSD": None, "US500": empty}.get(name, read(name)))
    monkeypatch.setattr(here, "copy_ticks_range", lambda *_args: None)

    for answer in (here.scan(symbols=ALL, rank_by="spread"), here.leaders(rank_by="spread")):
        assert names(answer) == ["BTCUSD", "TSLA.NAS"] and answer["ranking_complete"] is False
        [failure] = answer.get("failed_symbols") or answer["evaluation_failures"]["lowest_spread"]
        assert failure == {"reason": "MetaTrader did not return a quote.", "count": 1, "symbols": ["EURUSD"]}
        assert answer["quote_eligibility"]["excluded_reasons"] == {"no_quote": 1}
    assert len(names(here.scan(symbols=ALL))) == 4  # Bars are ranked without a quote.
    assert here.scan(symbols=ALL, quote_usable_only=True)["failed_symbols"] == [failure]


@pytest.mark.parametrize("row, problem", [
    ({"quote_freshness_reason": "live_quote", "spread_valid": True}, None),
    ({"quote_freshness_reason": "clock_skew_within_tolerance", "spread_valid": True}, None),
    ({"quote_freshness_reason": "future_timestamp", "spread_valid": True}, "future_timestamp"),
    ({"quote_freshness_reason": "no_broker_connection", "spread_valid": True}, "no_broker_connection"),
    ({"spread_valid": True}, "quote_without_time"),
    ({"quote_freshness_reason": "live_quote", "spread_valid": True, "quote_source_conflict": {"reason": "x"}}, "quote_source_conflict"),
    ({"quote_freshness_reason": "live_quote", "spread_valid": True, "quote_source_conflict": {"material": False}}, None),
    ({"bid": None}, "no_quote"),
])
def test_what_a_quote_lacks_has_a_name(row, problem):
    assert quote_problem({"bid": 1.1, "ask": None, **row}) == problem


@pytest.mark.parametrize("age, words, warning", [
    (30, "30s", None), (400, "6m 40s", "older than 300 seconds"), (-60, "1m 0s ahead of wall clock", "ahead of the PC clock"),
])
def test_the_age_of_a_quote_in_words(market, monkeypatch, age, words, warning):
    now = market().now
    monkeypatch.setattr(market_scan, "broker_now_epoch", lambda: now)
    fields = market_scan.quote_age_fields(now - age, symbol="EURUSD", symbol_info=None)
    assert fields["data_age"] == words
    assert warning in fields["warning"] if warning else "warning" not in fields


def test_a_fresh_quote_costs_no_look_at_the_ticks(market, monkeypatch):
    here = market()
    asked = []
    monkeypatch.setattr(here, "copy_ticks_range", lambda *args: asked.append(args))

    row = here.scan(symbols="EURUSD", detail="full")["data"][0]

    assert asked == [] and row["quote_refresh_attempted"] is False
    assert row["quote_as_of"] == "2026-12-22T15:30:20Z"


def test_ticks_stand_in_for_a_quote_that_the_terminal_does_not_give(market, monkeypatch):
    """Such a symbol can be ranked, but an order would still get the old quote of the terminal."""
    here, read = market(), market_scan.resolve_quote_tick
    terminal = SimpleNamespace(symbol_info_tick=lambda _name: None, copy_ticks_range=here.copy_ticks_range, COPY_TICKS_ALL=-1)
    monkeypatch.setattr(
        market_scan, "resolve_quote_tick",
        lambda gateway, name, **options: read(terminal if name == "BTCUSD" else gateway, name, **options),
    )

    row = rows(here.scan(symbols="BTCUSD", rank_by="spread", detail="full"))[0]

    assert (row["quote_source"], row["send_path_tick_fresh"]) == ("mt5.copy_ticks_range", False)
    assert row["quote_usable_for_live_trading"] is False


@pytest.mark.parametrize("digits", [None, True, -1, 2.5, "bad"])
def test_prices_of_unknown_precision_are_not_rounded(market, digits):
    here = market()
    here.quote("EURUSD", 1.23214, points=3)
    here.closes("EURUSD", "H1", 1.23, 1.22222)
    here.symbols["EURUSD"].digits = digits
    row = rows(here.scan(symbols="EURUSD", detail="full"))[0]
    assert (row["bid"], row["close"]) == (1.23214, 1.22222)


def test_a_spread_has_a_price_in_the_currency_of_the_account(market):
    here = market()
    here.quote("EURUSD", 1.1, points=3)
    here.symbols["EURUSD"].trade_tick_value = 0.75

    row = here.scan(symbols="EURUSD", detail="full")["data"][0]

    assert (row["bid"], row["ask"], row["mid"]) == (1.1, 1.10003, 1.100015)
    assert (row["spread_points"], row["spread_pips"], row["spread_cost_per_lot"]) == (3, 0.3, 2.25)
    assert row["spread_cost_currency"] == "USD"
    assert "spread_pips" not in here.scan(symbols="BTCUSD")["data"][0]  # Pips are for forex pairs.


@pytest.mark.parametrize("now, status", [
    ("2026-12-19 12:00", "mixed, 3/4 closed_weekend"), ("2026-12-22 22:30", "mixed, 2/4 closed"),
    ("2026-12-22 03:00", "mixed, 1/4 closed_outside_regular_session"), ("2026-12-22 15:30", None),
])
def test_the_answer_says_why_markets_are_closed(market, now, status):
    here = market(now)
    for answer in (here.scan(symbols=ALL), here.leaders(), here.leaders(rank_by="tick_volume")):
        assert answer.get("session_status") == status


def test_a_coin_that_only_the_broker_knows_as_one_trades_on_weekends(market):
    here = market("2026-12-19 12:00")
    here.symbols["TRUMPUSD"] = here.symbols.pop("BTCUSD")
    here.symbols["TRUMPUSD"].name = "TRUMPUSD"
    here.bars["TRUMPUSD", 16385] = here.bars["BTCUSD", 16385]

    assert names(here.leaders(rank_by="spread")) == ["TRUMPUSD"]


def test_a_symbol_that_cannot_be_opened_is_scanned_only_if_it_is_named(market):
    """Symbols that a broker is about to remove led rankings, and nothing told that they accept closing orders only."""
    here = market()
    here.symbols["EURUSD"].trade_mode = 3  # SYMBOL_TRADE_MODE_CLOSEONLY
    here.symbols["US500"].trade_mode = 1  # SYMBOL_TRADE_MODE_LONGONLY

    leaders, visible, named = here.leaders(), here.scan(), here.scan(symbols=ALL)

    assert "EURUSD" not in names(leaders) and "EURUSD" not in names(visible)
    assert leaders["tradable_symbol_count"] == 3
    assert {row["symbol"]: row["allowed_direction"] for row in rows(named)} == {
        "EURUSD": "close_only", "US500": "long", "TSLA.NAS": None, "BTCUSD": None,
    }
    assert "allowed_direction" not in here.scan(symbols="BTCUSD")["data"][0]
    radar = {row["symbol"]: row.get("allowed_direction") for row in rows(here.radar(symbols="EURUSD,BTCUSD"))}
    assert radar == {"EURUSD": "close_only", "BTCUSD": None}
