"""Every two symbols share enough bars, and MetaTrader is asked for no more than that takes."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.shared_history import load_histories, load_shared_history
from mtdata.shared.constants import MAX_HISTORY_BARS
from mtdata.utils.mt5 import MT5ConnectionError

HOUR, DAY = 3_600, 86_400
NOW = 1_797_984_000  # 2026-12-23 00:00 UTC, a Wednesday
ALWAYS = np.arange(NOW - 5 * 365 * DAY, NOW, HOUR, dtype=float)
CLOCK, WEEKDAY = ALWAYS // HOUR % 24, (ALWAYS // DAY + 3) % 7
MARKETS = {
    "COIN": ALWAYS,
    "EURUSD": ALWAYS[WEEKDAY < 5],
    "GBPUSD": ALWAYS[WEEKDAY < 5][np.arange((WEEKDAY < 5).sum()) % 97 != 5],  # It lacks some bars.
    "NEW YORK": ALWAYS[(WEEKDAY < 5) & (CLOCK >= 14) & (CLOCK < 21)],
    "FRANKFURT": ALWAYS[(WEEKDAY < 5) & (CLOCK >= 7) & (CLOCK < 16)],
    "TOKYO": ALWAYS[(WEEKDAY < 5) & (CLOCK < 6)],
    "NEW": ALWAYS[-300:],
    "LATEST": ALWAYS[-10:],
    "RARE": ALWAYS[::40][-300:],
    "HALTED": ALWAYS[ALWAYS < NOW - 300 * DAY],
}


class Terminal:
    """Hands out bars and notes how many it had to load."""

    def __init__(self, earliest: float = -np.inf):
        self.earliest, self.asked = earliest, []

    def load(self, symbol, count=None, since=None):
        times = MARKETS[symbol][MARKETS[symbol] >= max(self.earliest, since if since is not None else -np.inf)]
        times = times if count is None else times[-count:]
        self.asked.append((symbol, len(times)))
        return pd.DataFrame({"time": times, "close": 1.0})

    def shared(self, *symbols, needed=501):
        """The number of shared bars of each pair since the common start."""
        self.history = load_shared_history(symbols, needed, self.load, seconds=HOUR, earliest=self.earliest)
        times = {name: bars["time"][bars["time"] >= self.history.since] for name, bars in self.history.bars.items()}
        return {
            (first, second): len(np.intersect1d(times[first], times[second]))
            for place, first in enumerate(times) for second in list(times)[place + 1:]
        }


@pytest.fixture
def terminal():
    return Terminal()


def test_symbols_with_the_same_hours_are_read_once(terminal):
    assert terminal.shared("EURUSD", "GBPUSD") == {("EURUSD", "GBPUSD"): 501}
    assert terminal.asked == [("EURUSD", 511), ("GBPUSD", 511)]


def test_all_pairs_count_from_the_same_bar_on(terminal):
    """Each pair had another period, and a pair with a stock got 100 of 500 bars."""
    shared = terminal.shared("COIN", "NEW YORK", "EURUSD")
    assert shared[("COIN", "NEW YORK")] == shared[("NEW YORK", "EURUSD")] == 501
    assert 1_600 < shared[("COIN", "EURUSD")] < 1_900
    assert [symbol for symbol, _bars in terminal.asked] == ["COIN", "NEW YORK", "EURUSD", "COIN", "EURUSD"]


def test_every_pair_has_all_the_bars_that_it_shares_since_then():
    """EURUSD shared enough bars with New York and Frankfurt in 102 days. These two needed 350, so all pairs were said to
    begin then, but EURUSD was not read again."""
    for names in combinations(MARKETS, 3):
        terminal = Terminal()
        for pair, found in terminal.shared(*names).items():
            times = [MARKETS[symbol][MARKETS[symbol] >= terminal.history.since] for symbol in pair]
            assert found == len(np.intersect1d(*times)), (names, pair)


def test_markets_that_overlap_for_two_hours_a_day_are_read_much_further_back(terminal):
    assert terminal.shared("NEW YORK", "FRANKFURT") == {("NEW YORK", "FRANKFURT"): 501}
    assert max(bars for _symbol, bars in terminal.asked) < 3_000


def test_markets_that_are_never_open_together_are_not_read_forever(terminal):
    assert terminal.shared("TOKYO", "NEW YORK") == {("TOKYO", "NEW YORK"): 0}
    assert sum(bars for _symbol, bars in terminal.asked) < 2_000


@pytest.mark.parametrize("name, bars", [("NEW", 300), ("LATEST", 10)])
def test_a_new_listing_does_not_make_others_load_years(terminal, name, bars):
    """With one symbol of 300 bars, the other was read in nine steps, up to 100,001 bars, though no more could match."""
    shared = terminal.shared("COIN", "EURUSD", name)
    assert shared[("COIN", name)] == bars and shared[("COIN", "EURUSD")] == 501
    # It is asked once more, because a short answer can also mean that the terminal is still loading.
    assert terminal.asked.count((name, bars)) == 2
    assert max(read for symbol, read in terminal.asked if symbol != name) < 1_000


def test_a_rarely_traded_symbol_is_compared_over_all_of_its_bars(terminal):
    assert terminal.shared("COIN", "RARE") == {("COIN", "RARE"): 300}
    assert max(bars for _symbol, bars in terminal.asked) == pytest.approx(300 * 40, abs=50)


@pytest.mark.parametrize("name, days, bars", [("RARE", None, 300), ("NEW YORK", 60, 60 * 5 // 7 * 7)])
def test_a_symbol_with_few_bars_is_compared_over_all_of_them_beside_others_too(name, days, bars):
    """In a period of 60 days, a stock has 294 hourly bars. Beside two others with enough bars, only 147 of them counted."""
    terminal = Terminal(-np.inf if days is None else NOW - days * DAY)
    shared = terminal.shared("COIN", "EURUSD", name)
    assert shared[("COIN", name)] == pytest.approx(bars, abs=10)
    assert shared[("COIN", "EURUSD")] > 900  # They count from the same bar on.


def test_an_older_bar_that_arrives_late_is_used(terminal):
    answers = iter([200])

    def load(symbol, count=None, since=None):
        bars = terminal.load(symbol, count, since)
        return bars.iloc[-next(answers, count or len(bars)):]

    history = load_shared_history(["COIN", "EURUSD"], 501, load, seconds=HOUR)
    assert len(history.bars["COIN"]) > 501


def test_no_bar_before_the_start_of_the_period_is_asked_for():
    terminal = Terminal(earliest=NOW - 30 * DAY)
    shared = terminal.shared("COIN", "NEW YORK")
    assert 100 < shared[("COIN", "NEW YORK")] < 160
    assert terminal.history.bars["COIN"]["time"].min() >= NOW - 30 * DAY


def test_a_symbol_that_trades_no_more_does_not_take_the_others_back(terminal):
    assert terminal.shared("COIN", "HALTED", "EURUSD") == {("COIN", "EURUSD"): 501}
    assert terminal.history.failures["HALTED"].startswith("HALTED has had no bar since 2026-02-")
    assert max(bars for _symbol, bars in terminal.asked) < 1_000


def test_no_symbol_is_asked_for_more_than_a_request_may_load():
    minutes = {
        "BUSY": np.arange(NOW - 200 * DAY, NOW, 60, dtype=float),
        "QUIET": np.arange(NOW - 400 * DAY, NOW, 1_200, dtype=float),
    }
    asked = []

    def load(symbol, count=None, since=None):
        times = minutes[symbol][minutes[symbol] >= (since or 0)]
        asked.append(len(times) if count is None else count)
        return pd.DataFrame({"time": times if count is None else times[-count:], "close": 1.0})

    load_shared_history(["BUSY", "QUIET"], 50_000, load, seconds=60)
    assert max(asked) <= MAX_HISTORY_BARS


def test_a_lost_connection_is_not_taken_for_a_short_history(terminal):
    def load(symbol, count=None, since=None):
        if since is not None:
            raise MT5ConnectionError("Failed to connect to MetaTrader5.")
        return terminal.load(symbol, count)

    with pytest.raises(MT5ConnectionError):
        load_shared_history(["COIN", "NEW YORK"], 501, load, seconds=HOUR)


def test_bars_that_arrive_late_do_not_change_the_order_of_the_symbols(terminal):
    """The first of two symbols decides what a positive lag means."""
    refused = iter(["COIN"])

    def load(symbol):
        if symbol == next(refused, None):
            raise RuntimeError("Not loaded yet.")
        return terminal.load(symbol, 10)

    histories, failures = load_histories(["COIN", "EURUSD"], load)
    assert list(histories) == ["COIN", "EURUSD"] and failures == {}


def test_a_symbol_whose_first_bar_is_still_forming_is_named(terminal):
    """The loader has no closed bar of it, and it was missing in the answer without a word."""
    def load(symbol, count=None, since=None):
        bars = terminal.load(symbol, count, since)
        return bars.iloc[:0] if symbol == "LATEST" else bars

    history = load_shared_history(["COIN", "LATEST", "EURUSD"], 501, load, seconds=HOUR)
    assert list(history.bars) == ["COIN", "EURUSD"]
    assert history.failures == {"LATEST": "No bar of LATEST has closed in this period yet."}


def test_bars_count_although_a_second_look_for_newer_ones_fails(terminal):
    def load(symbol):
        if terminal.asked:
            raise RuntimeError("The terminal is busy.")
        bars = terminal.load(symbol, 10)
        bars.attrs["newest_bars_missing"] = "few"
        return bars

    histories, failures = load_histories(["COIN"], load)
    assert len(histories["COIN"]) == 10 and failures == {}


def test_a_symbol_without_bars_is_named_and_a_failed_second_request_costs_nothing(terminal):
    def load(symbol, count=None, since=None):
        if symbol == "EURUSD" or since is not None:
            raise RuntimeError(f"No bars of {symbol}.")
        return terminal.load(symbol, count)

    history = load_shared_history(["COIN", "EURUSD", "NEW YORK"], 501, load, seconds=HOUR)
    assert history.failures == {"EURUSD": "No bars of EURUSD."}
    assert len(history.bars["COIN"]) == 511
