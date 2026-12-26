"""The short answer of market_status says first whether a position can be opened, and in which direction."""

from inspect import unwrap

import numpy as np
import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.core.market_status import market_status
from tests._terminal import DAY, HOUR, Terminal, utc

PATHS = {
    "EURUSD": "Forex\\Majors", "US500": "Indices", "TSLA.NAS": "Stocks\\US", "ETHUSD": "Crypto", "XAUUSD": "Metals",
}
SHORT_FIELDS = {
    "success", "symbol", "status", "can_open_new_positions", "allowed_direction", "reason", "holiday",
    "quote_as_of", "quote_age_seconds", "next_open", "next_close", "source",
}


def _status(monkeypatch, now: str, detail: str = "compact", **symbols):
    terminal = Terminal(now).add("BTCUSD", path="Crypto")
    for name, info in symbols.items():
        terminal.add(name, **info)
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    answer = unwrap(market_status)(symbol=",".join(symbols), detail=detail)
    return shape_public_tool_output(answer, tool_name="market_status", detail=detail)


def test_the_answer_holds_what_a_trader_asks_and_nothing_twice(monkeypatch):
    quoted = {"path": PATHS["EURUSD"], "last_quote": "2026-12-08 13:20:18"}
    assert _status(monkeypatch, "2026-12-08 13:20:30", EURUSD=quoted) == {
        "success": True,
        "symbol": "EURUSD",
        "status": "probably_open",
        "can_open_new_positions": True,
        "allowed_direction": "both",
        "quote_as_of": "2026-12-08T13:20:18Z",
        "quote_age_seconds": 12.0,
        "next_close": "2026-12-11T22:00:00Z",
        "source": {"provider": "mt5"},
    }


def test_a_hidden_symbol_has_the_status_of_a_visible_one(monkeypatch):
    """It was closed because its quote was old, although MetaTrader only has no quote of a symbol that it does not show."""
    shown, hidden = (
        _status(monkeypatch, "2026-12-08 13:20:30", EURUSD={"path": PATHS["EURUSD"], "visible": visible, "every": 5.0})
        for visible in (True, False)
    )
    assert hidden.pop("quote_age_seconds") - shown.pop("quote_age_seconds") < 0.5  # The first quote takes a moment.
    assert hidden == shown and hidden["can_open_new_positions"] is True


@pytest.mark.parametrize(("trade_mode", "status", "can_open", "direction"), [
    (0, "disabled", False, "none"),
    (1, "probably_open", True, "long"),
    (2, "probably_open", True, "short"),
    (3, "close_only", False, "close_only"),
    (4, "probably_open", True, "both"),
])
def test_limits_of_the_broker_show(monkeypatch, trade_mode, status, can_open, direction):
    answer = _status(monkeypatch, "2026-12-08 13:20", EURUSD={"path": PATHS["EURUSD"], "trade_mode": trade_mode})
    assert (answer["status"], answer["can_open_new_positions"], answer["allowed_direction"]) == (
        status, can_open, direction)


@pytest.mark.parametrize(("now", "last_quote", "symbol", "reason", "next_open"), [
    ("2026-12-12 12:00", "2026-12-11 21:59:59", "EURUSD", "weekend", "2026-12-13T22:00:00Z"),
    ("2026-12-25 12:00", "2026-12-24 21:59:59", "EURUSD", "holiday", "2026-12-27T22:00:00Z"),
    ("2026-12-08 22:20", "2026-12-08 21:59:59", "US500", "daily_break", "2026-12-08T23:00:00Z"),
    ("2026-12-08 13:20", "2026-12-07 20:59:59", "TSLA.NAS", "outside_regular_session", "2026-12-08T14:30:00Z"),
])
def test_a_closed_market_says_why_and_until_when(monkeypatch, now, last_quote, symbol, reason, next_open):
    answer = _status(monkeypatch, now, **{symbol: {"path": PATHS[symbol], "last_quote": last_quote}})
    assert answer["can_open_new_positions"] is False
    assert (answer["reason"], answer["next_open"]) == (reason, next_open)
    assert "next_close" not in answer and "warnings" not in answer


@pytest.mark.parametrize(("symbol", "reopens"), [("EURUSD", "2026-12-27T22:00:00Z"), ("US500", "2026-12-27T23:00:00Z")])
def test_bars_of_last_week_do_not_open_a_market_on_a_holiday(monkeypatch, symbol, reopens):
    """Christmas is a Friday in 2026, and the symbol was traded on the Friday before."""
    terminal = Terminal("2026-12-25 12:00").add(symbol, path=PATHS[symbol], last_quote="2026-12-24 21:59:59")
    terminal.add_bars(symbol, terminal.TIMEFRAME_M1, list(np.arange(terminal.now - 7 * DAY - HOUR, terminal.now - 7 * DAY + HOUR, 60)))
    terminal.install(monkeypatch, server_tz="America/New_York+7")

    answer = unwrap(market_status)(symbol=symbol)

    assert (answer["status"], answer["reason"], answer["holiday"]) == ("holiday_closed", "holiday", "Christmas Day")
    assert answer["next_open"] == reopens
    assert utc(answer["quote_as_of"].rstrip("Z")) == utc("2026-12-24 21:59:59")


@pytest.mark.parametrize(("now", "symbol", "next_close"), [
    ("2026-12-06 23:00", "EURUSD", "2026-12-11T22:00:00Z"),
    ("2026-12-24 12:00", "EURUSD", "2026-12-24T22:00:00Z"),
    ("2026-12-07 23:30", "US500", "2026-12-08T22:00:00Z"),
    ("2026-11-27 15:00", "TSLA.NAS", "2026-11-27T18:00:00Z"),
    ("2026-12-12 12:00", "ETHUSD", None),
    ("2026-12-08 13:20", "XAUUSD", None),
])
def test_an_open_market_says_when_it_closes(monkeypatch, now, symbol, next_close):
    answer = _status(monkeypatch, now, **{symbol: {"path": PATHS[symbol]}})
    assert answer["can_open_new_positions"] is True
    assert answer.get("next_close") == next_close


def test_no_opening_is_named_if_nothing_shows_the_hours(monkeypatch):
    gold = {"path": PATHS["XAUUSD"], "last_quote": "2026-12-11 21:54"}
    answer = _status(monkeypatch, "2026-12-12 12:00", XAUUSD=gold)
    assert (answer["status"], answer["reason"]) == ("weekend_closed", "weekend")
    assert "next_open" not in answer


@pytest.mark.parametrize(("now", "last_quote", "status", "next_open"), [
    ("2026-12-12 12:00", "2026-12-11 21:59", "weekend_closed", "2026-12-13T23:00:00Z"),
    ("2026-12-13 22:30", "2026-12-11 21:59", "session_closed", "2026-12-13T23:00:00Z"),
    ("2026-12-08 22:20", "2026-12-08 21:59", "session_closed", "2026-12-08T23:00:00Z"),
    ("2026-12-25 12:00", "2026-12-24 21:59", "holiday_closed", "2026-12-27T23:00:00Z"),
    ("2026-12-08 13:20", "2026-12-08 13:10", "quote_not_live_ready", None),
])
@pytest.mark.parametrize("visible", [True, False])
def test_the_bars_show_when_gold_opens(monkeypatch, now, last_quote, status, next_open, visible):
    """It pauses from 22:00 to 23:00 UTC like an index, which no list here knows. There was no next_open at all."""
    terminal = Terminal(now).add("XAUUSD", path=PATHS["XAUUSD"], price=2_600.0, last_quote=last_quote, visible=visible)

    def traded(epoch):
        day, hour = int(epoch // DAY + 3) % 7, epoch % DAY // HOUR  # Monday is 0.
        return hour != 22 and not (day == 5 or day == 4 and hour > 21 or day == 6 and hour < 23) and epoch <= utc(last_quote)

    for timeframe, days, step in ((terminal.TIMEFRAME_H1, 30, HOUR), (terminal.TIMEFRAME_M1, 9, 60.0)):
        times = np.arange(terminal.now // HOUR * HOUR - days * DAY, terminal.now, step)
        terminal.add_bars("XAUUSD", timeframe, [epoch for epoch in times if traded(epoch)])
    terminal.install(monkeypatch, server_tz="America/New_York+7")

    answer = unwrap(market_status)(symbol="XAUUSD")

    assert (answer["status"], answer.get("next_open")) == (status, next_open)
    assert terminal.symbols["XAUUSD"].visible is visible


def test_an_old_quote_stands_with_its_age(monkeypatch):
    answer = _status(monkeypatch, "2026-12-08 13:20", EURUSD={"path": PATHS["EURUSD"], "last_quote": "2026-12-08 13:10"})
    assert (answer["status"], answer["reason"]) == ("quote_not_live_ready", "stale_age")
    assert answer["quote_age_seconds"] == 600
    assert "next_open" not in answer and "next_close" not in answer


def test_every_row_of_a_list_says_whether_a_position_can_be_opened(monkeypatch):
    answer = _status(
        monkeypatch, "2026-12-08 13:20",
        **{
            "EURUSD": {"path": PATHS["EURUSD"], "trade_mode": 1},
            "US500": {"path": PATHS["US500"]},
            "TSLA.NAS": {"path": PATHS["TSLA.NAS"], "last_quote": "2026-12-07 20:59:59"},
        },
    )
    assert [(row["symbol"], row["can_open_new_positions"], row["allowed_direction"]) for row in answer["data"]] == [
        ("EURUSD", True, "long"), ("US500", True, "both"), ("TSLA.NAS", False, "both"),
    ]
    assert set().union(*answer["data"]) <= SHORT_FIELDS
    assert set(answer) == {"success", "data", "source"}


def test_the_full_answer_tells_how_the_status_was_found(monkeypatch):
    answer = _status(monkeypatch, "2026-12-08 13:20", "full", EURUSD={"path": PATHS["EURUSD"], "trade_mode": 1})
    assert answer["status_source"] == "trade_mode_and_tick_freshness"
    assert answer["heuristic_note"] and answer["inferred_schedule"] and answer["trade_mode_label"]
    assert answer["tick"]["usable_for_live_trading"] is True
    assert (answer["allowed_direction"], answer["next_close"]) == ("long", "2026-12-11T22:00:00Z")
