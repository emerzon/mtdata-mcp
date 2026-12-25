"""The present time of the broker: as exact as its newest quote and never ahead of it, whatever the PC clock says."""

import threading
import time

import numpy as np
import pytest

from mtdata.utils import mt5
from mtdata.utils.mt5 import broker_now_epoch
from tests._terminal import HOUR, Terminal, utc

EXACT = 1e-6  # Times have rounding errors in the seventh decimal.


class Broker(Terminal):
    """Quotes come at any fraction of a second. Those of the symbols in ``wrong`` are so many seconds ahead of the time."""

    def __init__(self, now: str = "2026-12-08 14:00:00", **settings):  # a Tuesday
        super().__init__(now, **settings)
        self.wrong: dict[str, float] = {}

    def symbol_info_tick(self, name):
        tick, seconds = super().symbol_info_tick(name), self.wrong.get(name, 0.0)
        return tick._replace(time=tick.time + int(seconds), time_msc=tick.time_msc + int(seconds * 1000))

    def late(self, after: float = 0.0) -> float:
        """How far mtdata's present is behind that of the broker, so many seconds later."""
        self.wait(after)
        present = broker_now_epoch()  # It can wait for a quote.
        return self.now - present


def quoted(monkeypatch, *args, every: float = 0.35, last_quote=None, **settings) -> Broker:
    broker = Broker(*args, **settings)
    broker.add("EURUSD", every=every, last_quote=last_quote).add("USDJPY", every=2 * every, last_quote=last_quote)
    return broker.install(monkeypatch, server_tz="America/New_York+7")


@pytest.mark.parametrize("pc_error", [-6.0, -2.7, -0.4, 0.0, 0.4, 0.9])
def test_a_new_process_knows_the_present_as_exactly_as_the_newest_quote(monkeypatch, pc_error):
    """The list of symbols has whole seconds only. So the present was up to a second behind, and old events passed for new."""
    late = [quoted(monkeypatch, pc_error=pc_error).late(after=moment) for moment in np.arange(0.0, 5.0, 0.21)]

    assert -EXACT < min(late) and max(late) <= 0.35 + EXACT


@pytest.mark.parametrize("pc_error", [-2.7, 0.0, 0.9, 3.0, 8.0])
def test_further_looks_make_it_more_exact(monkeypatch, pc_error):
    """Also with a PC clock that is some seconds fast, which nobody can tell from a quiet market at first."""
    broker = quoted(monkeypatch, pc_error=pc_error)
    late = [broker.late(after=0.21) for _ in range(300)][12:]

    assert -EXACT < min(late) and max(late) <= 0.1


@pytest.mark.parametrize("seconds", [5.0, 45.0, HOUR, 5 * HOUR])
@pytest.mark.parametrize("since", [0.0, 7.0])
def test_a_symbol_with_wrong_times_does_not_move_the_present(monkeypatch, seconds, since):
    """One quote from the next hour was enough to refuse all others."""
    broker = quoted(monkeypatch, pc_error=-2.7).add("ODDUSD", every=60.0)
    broker.late(after=since)
    broker.wrong["ODDUSD"] = seconds

    late = [broker.late(after=0.5) for _ in range(200)]

    assert -EXACT < min(late) and max(late) <= 0.35 + EXACT
    assert mt5.MT5Adapter().symbol_info_tick("EURUSD").time == pytest.approx(broker.now, abs=1.0)


def test_a_wrong_quote_of_the_only_symbol_does_not_count_either(monkeypatch):
    broker = Broker(pc_error=-2.7).add("EURUSD", every=0.35).install(monkeypatch, server_tz="America/New_York+7")
    broker.late()
    broker.wrong["EURUSD"] = 5.0
    late = [broker.late()]
    broker.wrong.clear()
    late += [broker.late(after=0.35) for _ in range(20)]

    assert -EXACT < min(late) and max(late) <= 0.35 + EXACT


def test_custom_symbols_show_no_time(monkeypatch):
    """The program that makes them also makes their times, for example those of Renko charts. Here the market is closed."""
    broker = quoted(monkeypatch, "2026-12-12 12:00:00", last_quote="2026-12-11 21:59:59")
    broker.add("RENKO", path="Custom", custom=True)
    broker.wrong["RENKO"] = 5 * HOUR

    assert broker.late() == pytest.approx(0.0)
    assert mt5.MT5Adapter().symbol_info_tick("EURUSD").time == utc("2026-12-11 21:59:59")


def test_two_quotes_of_a_quiet_market_show_that_the_pc_clock_is_slow(monkeypatch):
    broker = Broker("2026-12-08 14:00:03", pc_error=-6.0).add("USDSEK", every=20.0)
    broker.install(monkeypatch, server_tz="America/New_York+7")

    late = [broker.late(after=0.5) for _ in range(100)]

    assert -EXACT < min(late) and late[-1] < 1.0


def drift(monkeypatch, broker: Broker, gain: float, *, starts: float = 0.0):
    """Let the PC gain ``gain`` seconds in each. Windows corrects its clock with the function that this returns."""
    began, wrong = broker.now, [starts]

    def gained() -> float:
        return (broker.now - began) * gain

    def synchronise() -> None:
        wrong[0] = -gained()

    monkeypatch.setattr(time, "monotonic", lambda: broker.now + gained())
    monkeypatch.setattr(time, "time", lambda: broker.now + gained() + wrong[0])
    return synchronise


@pytest.mark.parametrize("gain", [2.5e-4, 5e-5, -5e-5, -2.5e-4])
@pytest.mark.parametrize("hours", [6, 1_000])
def test_the_present_stays_right_for_days(monkeypatch, gain, hours):
    """Servers run for weeks. A PC gains or loses 4 to 22 s a day here, and Windows corrects it every few hours or never.
    With a clock that gains time, the present was up to 10 s ahead of the broker.
    """
    broker = quoted(monkeypatch)
    synchronise, late = drift(monkeypatch, broker, gain), []
    for number in range(1, 3 * 24 * 6):
        broker.wait(600)
        if number % (6 * hours) == 0:
            synchronise()
        late += [broker.late(), broker.late(after=0.21)]

    assert -0.2 < min(late) and max(late) <= 0.4


@pytest.mark.parametrize("gain", [5e-5, -5e-5])
@pytest.mark.parametrize("starts", [-2.0, 0.4])
def test_a_weekend_without_quotes_makes_no_error_of_what_windows_corrects(monkeypatch, gain, starts):
    """If the clock was wrong on Friday, each correction counted as another error. That made 8 s until Sunday."""
    broker = quoted(monkeypatch, "2026-12-11 21:59:50", last_quote="2026-12-11 21:59:59")
    synchronise = drift(monkeypatch, broker, gain, starts=starts)
    broker.late()

    for _ in range(47):
        broker.wait(HOUR)
        synchronise()
        assert abs(broker.late()) <= 0.6


@pytest.mark.parametrize("speed", [0.002, 0.01])
@pytest.mark.parametrize("pause", [0.5, 5.0])
def test_a_slow_correction_of_the_pc_clock_does_not_move_the_present_either(monkeypatch, speed, pause):
    """In company networks, Windows lets a clock run faster until it is right. The present was up to 3.7 s too late then."""
    broker = quoted(monkeypatch)
    began = broker.now
    monkeypatch.setattr(time, "time", lambda: broker.now + min(0.0, speed * (broker.now - began) - 5.0))

    late = [broker.late(after=pause) for _ in range(300)]

    assert -EXACT < min(late) and max(late) <= 0.35 + EXACT


def test_a_quote_that_came_while_the_terminal_was_busy_does_not_set_the_time_back(monkeypatch):
    """Other programs can block the terminal for seconds. An older quote passed for one that has just arrived."""
    broker = quoted(monkeypatch, last_quote="2026-12-08 14:00:10.300")
    broker.late(after=10.0)
    read, busy = broker.symbol_info_tick, iter([2.0])
    broker.symbol_info_tick = lambda name: (broker.wait(next(busy, 0.0)), read(name))[1]

    assert -EXACT < broker.late(after=0.1) <= 0.4


def test_two_threads_can_ask_at_the_same_moment(monkeypatch):
    """If each took the last look of the other for its own, a quote from before would pass for one that has just arrived."""
    broker = quoted(monkeypatch, last_quote="2026-12-08 14:00:08.400")
    broker.late()
    read, other = broker.symbol_info_tick, threading.Thread(target=broker_now_epoch)

    def symbol_info_tick(name):
        if other.ident is None:
            other.start()
            other.join(0.2)
        return read(name)

    broker.symbol_info_tick = symbol_info_tick
    late = [broker.late(after=10.0)]
    other.join()

    assert -EXACT < min(late := [*late, broker.late()]) and max(late) <= 0.4


def test_a_correction_of_the_pc_clock_does_not_move_the_present(monkeypatch):
    broker = quoted(monkeypatch, pc_error=-0.8)
    assert 0 <= broker.late() <= 0.35 + EXACT

    broker.pc_error = 0.0

    assert -EXACT < broker.late(after=0.01) <= 0.36
