"""MetaTrader answers from its local history first and then downloads what is missing. Analyses wait for that."""

import numpy as np
import pytest

from mtdata.services.data_service import NoHistory, candles, fetch_history_frame
from mtdata.utils.time import format_epoch_utc
from tests._terminal import HOUR, Terminal, utc

NOW = "2026-12-16 15:30:20"  # a Wednesday
H1, H4 = 16385, 16388


class Loading(Terminal):
    """Its local history ends some time ago until ``delay`` seconds after the first request for bars."""

    def __init__(self, now: str = NOW):
        super().__init__(now)
        self.local_until, self.delay, self.asked_at, self.reads = utc("2026-12-16 06:00"), 0.2, None, []

    def _known_bars(self, name, timeframe):
        rows = super()._known_bars(name, timeframe)
        self.asked_at = self.now if self.asked_at is None else self.asked_at
        return rows if self.now >= self.asked_at + self.delay else rows[rows["time"] < self.raw(self.local_until)]

    def copy_rates_from(self, name, timeframe, until, count):
        self.reads.append(count)
        return super().copy_rates_from(name, timeframe, until, count)


@pytest.fixture
def terminal(monkeypatch):
    # Bitcoin is always quoted, which shows mtdata the clock of the terminal.
    terminal = Loading().add("EURUSD").add("BTCUSD").install(monkeypatch, server_tz="America/New_York+7")
    hours = np.arange(utc("2026-11-02 00:00"), utc("2026-12-19 00:00"), HOUR)
    terminal.add_bars("EURUSD", H1, list(hours))
    terminal.add_bars("EURUSD", H4, list(hours))
    return terminal


def _last(frame) -> str:
    return format_epoch_utc(frame["time"].iloc[-1], timespec="minutes")


@pytest.mark.parametrize(("period", "last"), [
    ({}, "2026-12-16T14:00Z"),
    ({"end": "now"}, "2026-12-16T14:00Z"),
    ({"start": "2026-12-15"}, "2026-12-16T14:00Z"),
    ({"as_of": "2026-12-16T15:29:00Z"}, "2026-12-16T14:00Z"),
    ({"as_of": "2026-12-16T13:30:00Z"}, "2026-12-16T12:00Z"),
    ({"start": "2026-12-15", "end": "2026-12-16T13:30:00Z"}, "2026-12-16T12:00Z"),
    ({"start": "2026-12-16T08:00Z", "end": "2026-12-16T12:00:00Z"}, "2026-12-16T11:00Z"),
])
def test_every_period_with_missing_bars_waits_for_them(terminal, period, last):
    """A test or forecast as of two hours ago once ran on bars that ended nine hours ago, without a word."""
    began = terminal.now
    frame = fetch_history_frame("EURUSD", "H1", 50, **period)
    assert _last(frame) == last
    assert terminal.now - began == pytest.approx(0.2, abs=0.1)
    assert frame.attrs["warnings"] == []
    # Whoever looks for the next bar must know up to when they are complete.
    until = period.get("as_of") or period.get("end", "now")
    assert frame.attrs["asked_at"] == pytest.approx(began if until == "now" else utc(until), abs=0.3)


@pytest.mark.parametrize(("as_of", "reads"), [
    ("2026-12-16T05:00:00Z", 1),  # The local history reaches that far.
    ("2026-12-13T12:00:00Z", 2),  # It has no bar on a weekend, but later ones.
])
@pytest.mark.parametrize("retry", [True, False])
def test_an_older_period_does_not_wait(terminal, as_of, reads, retry):
    """Without retry, the days off before the end once passed for bars that are missing now."""
    rows = terminal.bars["EURUSD", H1]
    clock = rows["time"] - terminal.offset(terminal.now)
    terminal.bars["EURUSD", H1] = rows[(clock < utc("2026-12-11 22:00")) | (clock >= utc("2026-12-13 22:00"))]
    began = terminal.now
    frame = fetch_history_frame("EURUSD", "H1", 50, as_of=as_of, retry=retry)
    assert (frame.attrs["newest_bars_missing"], frame.attrs["warnings"]) == (None, [])
    assert terminal.now - began < 0.05
    assert len(terminal.reads) == reads


def test_a_hidden_symbol_waits_for_its_first_quote(terminal):
    """Nothing shows that bars are missing until it comes. These are the symbols with the oldest local history."""
    terminal.symbols["EURUSD"].visible = False
    assert _last(fetch_history_frame("EURUSD", "H1", 50)) == "2026-12-16T14:00Z"
    assert terminal.symbols["EURUSD"].visible is False


def test_who_does_not_wait_learns_that_a_hidden_symbol_needs_another_look(terminal):
    """Its quote comes a moment later. So its old bars passed for the newest ones, and no scan came back for others."""
    terminal.symbols["EURUSD"].visible = False
    frame = fetch_history_frame("EURUSD", "H1", 50, retry=False)
    assert (_last(frame), frame.attrs["newest_bars_missing"], frame.attrs["warnings"]) == ("2026-12-16T05:00Z", "few", [])
    terminal.wait(0.3)
    assert _last(fetch_history_frame("EURUSD", "H1", 50, retry=False)) == "2026-12-16T14:00Z"


def test_many_missing_bars_are_no_pause_of_the_market(terminal):
    """A forecast leaves out hours that have passed without a bar, and here nobody can know whether they had one."""
    terminal.delay = 1e9
    frame = fetch_history_frame("EURUSD", "H1", 50)
    assert (_last(frame), frame.attrs["newest_bars_missing"]) == ("2026-12-16T05:00Z", "many")
    assert "asked_at" not in frame.attrs


def test_one_bar_is_enough_to_see_that_more_have_arrived(terminal):
    fetch_history_frame("EURUSD", "H1", 700)
    first, *polls, again = terminal.reads
    assert first == again == 701
    assert set(polls) == {1}


def test_waiting_in_vain_is_not_repeated(terminal):
    """A last quote that changes only the ask makes no bar. Every request then waited a second until the next session."""
    terminal.delay, terminal.local_until = 1e9, utc("2026-12-16 10:00")
    terminal.symbols["EURUSD"].last_quote = utc("2026-12-16 10:05")
    waited = []
    for _ in range(3):
        began = terminal.now
        fetch_history_frame("EURUSD", "H1", 50)
        waited.append(terminal.now - began)
    assert waited[0] == pytest.approx(candles.HISTORY_SYNC_TIMEOUT, abs=0.1)
    assert max(waited[1:]) < 0.1

    # The next quote is worth another look.
    terminal.symbols["EURUSD"].last_quote, terminal.asked_at, terminal.delay = None, None, 0.2
    assert _last(fetch_history_frame("EURUSD", "H1", 50)) == "2026-12-16T14:00Z"


@pytest.mark.parametrize(("timeframe", "newest", "reported"), [
    ("H1", "2026-12-16 14:00", False),  # Only the forming bar is missing.
    ("H1", "2026-12-16 13:00", True),
    ("H4", "2026-12-16 10:00", False),
    ("H4", "2026-12-16 06:00", True),
])
def test_a_missing_hour_is_reported(terminal, timeframe, newest, reported):
    """On H4, up to three missing bars, twelve hours, once were not worth a word."""
    terminal.delay, terminal.local_until = 1e9, utc(newest) + 1
    warnings = fetch_history_frame("EURUSD", timeframe, 50).attrs["warnings"]
    assert any(f"latest {timeframe} bar opened" in text for text in warnings) is reported


def test_a_past_period_whose_bars_never_arrive_says_so(terminal):
    terminal.delay = 1e9
    frame = fetch_history_frame("EURUSD", "H1", 50, as_of="2026-12-16T13:30:00Z")
    assert _last(frame) == "2026-12-16T05:00Z"
    assert "latest H1 bar opened at 2026-12-16T05:00:00Z" in frame.attrs["warnings"][0]
    missing = {"start": "2026-12-16T08:00Z", "end": "2026-12-16T12:00:00Z"}
    with pytest.raises(NoHistory, match="No data is available yet for EURUSD H1 .* bar opened at 2026-12-16T05:00:00Z"):
        fetch_history_frame("EURUSD", "H1", 50, **missing)
    # The advice was an earlier start, which leads to old candles.
    answer = candles.fetch_candles("EURUSD", "H1", **missing)
    assert answer["error"].startswith("No data available yet.") and answer["remediation"] == "Try again in a few seconds."
    assert answer["error_code"] == "stale_data" and "suggestion" not in answer["details"]


def test_a_period_without_trading_is_not_blamed_on_the_terminal(terminal):
    """The last quote of the week changes only the ask, so it has no bar."""
    terminal.now, terminal.delay = utc("2026-12-19 12:00"), 0
    rows = terminal.bars["EURUSD", H1]
    terminal.bars["EURUSD", H1] = rows[rows["time"] < terminal.raw(utc("2026-12-18 21:00"))]
    terminal.symbols["EURUSD"].last_quote = utc("2026-12-18 21:59")
    with pytest.raises(NoHistory, match="Widen or correct the historical range"):
        fetch_history_frame("EURUSD", "H1", 50, start="2026-12-19")
