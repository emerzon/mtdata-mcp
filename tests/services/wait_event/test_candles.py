"""Waits for the end of a candle: the right moment, the finished candle, and closed markets."""

import numpy as np
import pytest

from tests.services.wait_event._broker import Broker


def rising(broker, symbol="EURUSD", *, first=-600.0, last=900.0, every=0.4):
    """A price that rises all the time, so that a candle that is read too early has another close."""
    seconds = np.arange(first, last, every)
    broker.tape(symbol, seconds, 1.1 + 1e-6 * (seconds + 600))


def finished(broker, symbol="EURUSD", *, start=0.0, length=60.0):
    """Close and number of ticks of the finished candle."""
    tape = broker.tapes[symbol]
    at = tape["time_msc"] / 1000 - broker.start
    inside = tape[(at >= start) & (at < start + length)]
    return round(inside["bid"][-1], 8), len(inside)


def shape(candle: dict) -> tuple:
    return candle["close"], candle["tick_volume"]


@pytest.fixture
def broker(broker):
    rising(broker)
    return broker


@pytest.mark.parametrize("watchers", [{}, {"watch_for": [{"type": "sl_hit"}]}])
@pytest.mark.parametrize("pc_error", [0.0, 1.5, 9.0, 40.0, -9.0, -40.0])
def test_the_candle_is_finished_whatever_the_pc_clock_says(monkeypatch, pc_error, watchers):
    """A clock that is a few seconds fast looks right, and then the candle was read before its end."""
    broker = Broker("2026-03-18 12:00:20", pc_error=pc_error)
    rising(broker)
    broker.install(monkeypatch)
    began = broker.now

    answer = broker.ask(timeframe="M1", **watchers)

    assert shape(answer["closed_candle"]) == finished(broker, start=-20.0)
    assert answer["closed_candle"]["open_time_utc"] == "2026-03-18T12:00:00Z"
    assert 40.0 <= broker.now - began <= 45.0


@pytest.mark.parametrize("pc_error", [2.0, 9.0])
def test_a_fast_pc_clock_skips_no_candle(monkeypatch, pc_error):
    """It showed the next minute already, so the wait lasted a whole candle longer. On H1 that is an hour."""
    broker = Broker("2026-03-18 12:00:59", pc_error=pc_error)
    rising(broker)
    broker.install(monkeypatch)
    began = broker.now

    answer = broker.ask(timeframe="M1")

    assert shape(answer["closed_candle"]) == finished(broker, start=-59.0)
    assert broker.now - began <= 3.0
    assert broker.ask(timeframe="M1")["closed_candle"]["open_time_utc"] == "2026-03-18T12:01:00Z"


@pytest.mark.parametrize("watchers", [{}, {"watch_for": [{"type": "sl_hit"}]}])
@pytest.mark.parametrize("pc_error, pause, bars_lag", [(25.0, (-1.0, 5.0), 0.0), (9.5, (57.6, 59.5), 2.0)])
def test_the_pc_clock_ends_no_candle_while_quotes_arrive(monkeypatch, pc_error, pause, bars_lag, watchers):
    """If nothing is quoted when a wait begins, nothing shows that the PC clock is 25 s fast. The candle was then read
    15 s before its end. With 9.5 s, half a second without a quote after the end was enough to take a bar that was still
    being loaded.
    """
    broker = Broker("2026-03-18 12:00:02", pc_error=pc_error)
    seconds = np.arange(-600.0, 900.0, 0.4)
    seconds = seconds[(seconds < pause[0]) | (seconds > pause[1])]
    broker.tape("EURUSD", seconds, 1.1 + 1e-6 * (seconds + 600))
    broker.bars_lag = bars_lag
    broker.install(monkeypatch)

    answer = broker.ask(timeframe="M1", **watchers)

    assert shape(answer["closed_candle"]) == finished(broker, start=-2.0)
    assert broker.passed <= 62.0


def test_a_quiet_symbol_does_not_hold_up_the_answer_while_others_show_the_time(broker):
    broker.add("GBPUSD")
    rising(broker, last=59.0)

    assert shape(broker.ask(timeframe="M1")["closed_candle"]) == finished(broker)
    assert broker.passed <= 61.5


def test_without_any_quote_the_candle_ends_when_the_pc_clock_cannot_be_wrong_any_more(broker):
    rising(broker, last=57.0)

    assert shape(broker.ask(timeframe="M1")["closed_candle"]) == finished(broker)
    assert broker.passed == pytest.approx(70.0, abs=3.5)


def test_bars_that_arrive_a_moment_later_are_waited_for(broker):
    """MetaTrader answers from its own files first and loads what is missing then."""
    broker.bars_lag = 120.0
    broker.happen(62.5, lambda: setattr(broker, "bars_lag", 0.0))

    assert shape(broker.ask(timeframe="M1")["closed_candle"]) == finished(broker)
    assert broker.passed < 64.0


def test_a_bar_that_is_still_being_loaded_is_not_taken_for_the_finished_one(broker):
    """The bars lack the last seconds, and a quote from after the close shows it."""
    broker.bars_lag = 2.5

    assert shape(broker.ask(timeframe="M1")["closed_candle"]) == finished(broker)
    assert broker.passed <= 64.0


@pytest.mark.parametrize("chart_mode, passed", [(0, 65.0), (1, 61.5)])
def test_a_candle_without_a_successor_is_taken_in_the_end(broker, chart_mode, passed):
    """The bars of exchanges are made of trades, which can pause while quotes go on."""
    broker.symbols["EURUSD"].chart_mode = chart_mode
    rates = broker.copy_rates_from
    broker.copy_rates_from = lambda *args: (rows := rates(*args))[rows["time"] < broker.raw(broker.start + 60)]

    assert shape(broker.ask(timeframe="M1")["closed_candle"]) == finished(broker)
    assert broker.passed <= passed


@pytest.mark.parametrize("scope", [{"symbol": "EURUSD"}, {"symbol": None, "symbols": ["EURUSD"]}])
def test_a_candle_that_does_not_come_is_named(broker, scope):
    """A single symbol got a success without a candle and without a word about it."""
    broker.bars_lag = 1000.0

    answer = broker.ask(timeframe="M1", **scope)

    assert answer["success"] and answer["partial_failure"]
    failure, = answer["candle_failures"]
    assert (failure["symbol"], failure["error_code"]) == ("EURUSD", "wait_event_closed_candle_unavailable")
    assert "closed_candle" not in answer
    assert broker.passed < 70.0


def test_a_failed_read_of_the_candle_is_named(broker):
    broker.fail("copy_rates_from", 1000)

    failure, = broker.ask(timeframe="M1")["candle_failures"]

    assert failure["error"].startswith("The last M1 candle of EURUSD could not be read")


def test_a_minute_without_quotes_has_no_candle(broker):
    seconds = np.r_[np.arange(-600, -15.0), np.arange(60.5, 200)]
    broker.tape("EURUSD", seconds, 1.1)

    failure, = broker.ask(timeframe="M1")["candle_failures"]

    assert failure["error_code"] == "no_quotes_in_candle"
    assert failure["error"] == (
        f"EURUSD was not quoted between {broker.time(0)} and {broker.time(60)}, so there is no M1 candle."
    )


@pytest.mark.parametrize("buffer, passed", [(0.0, 60.0), (1.0, 61.0), (30.0, 90.0)])
@pytest.mark.parametrize("watchers", [{}, {"watch_for": [{"type": "sl_hit"}]}])
def test_a_longer_buffer_makes_the_wait_longer(broker, buffer, passed, watchers):
    """With more than a second, waits were refused at the start of a candle, or ended as a timeout."""
    answer = broker.ask(
        timeframe="M1", end_on=[{"type": "candle_close", "buffer_seconds": buffer}], **watchers,
    )

    assert shape(answer["closed_candle"]) == finished(broker)
    assert broker.passed == pytest.approx(passed, abs=0.7)


@pytest.mark.parametrize("now, timeframe, closes", [
    ("2026-10-01 00:30", "MN1", "2026-10-31T21:00:00Z"),  # 31 days, in the time of the broker
    ("2026-10-31 21:30", "D1", "2026-11-01T22:00:00Z"),  # New York sets its clocks back, so the day has 25 hours
    ("2026-11-01 05:30", "H4", "2026-11-01T06:00:00Z"),
])
def test_long_months_and_long_days_are_waited_for(monkeypatch, now, timeframe, closes):
    broker = Broker(now).add("BTCUSD", path="Crypto", every=3600.0).install(monkeypatch)

    answer = broker.ask("BTCUSD", timeframe=timeframe)

    assert (answer["status"], answer["boundary_utc"]) == ("boundary_reached", closes)


def test_time_that_the_start_takes_is_not_added_to_the_wait(broker):
    select, delays = broker.symbol_select, iter([8.0])
    broker.symbol_select = lambda *args: (broker.wait(next(delays, 0.0)), select(*args))[1]

    assert shape(broker.ask(timeframe="M1")["closed_candle"]) == finished(broker)
    assert broker.passed <= 61.5


TOUCH = {"type": "price_touch_level", "level": 1.0850}


@pytest.mark.parametrize("watcher, seconds, status", [
    (TOUCH, 50.0, "matched"), (TOUCH, 60.5, "matched"), (TOUCH, 65.0, "boundary_reached"),
    ("order_cancelled", 50.0, "matched"), ("order_cancelled", 65.0, "matched"),
])
def test_a_late_look_tells_the_prices_of_the_candle_and_all_news_of_orders(broker, watcher, seconds, status):
    """Something blocks the terminal from 40 s after the start on. The candle ends after 60 s and the wait a second later."""
    broker.path("EURUSD", {0: 1.0840, seconds: 1.0855})
    broker.order(700)
    broker.finish(700, after=seconds)
    broker.happen(40, lambda: broker.wait(60))

    answer = broker.ask(timeframe="M1", watch_for=[watcher])

    assert (answer["status"], shape(answer["closed_candle"])) == (status, finished(broker))
    assert broker.passed > 99


@pytest.mark.parametrize("after", [61.1, 61.5, 61.9])
@pytest.mark.parametrize("delay", [0.0, 0.4])
@pytest.mark.parametrize("named", [{}, {"position_ticket": 600}])
def test_a_stop_that_is_hit_while_the_candle_ends_is_told_with_the_candle(broker, after, delay, named):
    """From a second after the close until the answer was ready, what happened was kept back. The next wait did not tell it
    either, because it had happened before."""
    broker.position(600, sl=1.0950)
    broker.delay, broker.bars_lag = delay, 2.5
    broker.close(600, after=after, reason="SL")

    answer = broker.ask(timeframe="M1", watch_for=[{"type": "sl_hit", **named}], detail="full")

    assert (answer["success"], answer["status"], answer["matched"], answer["event"]) == (True, "matched", True, "sl_hit")
    assert answer["event_time_utc"] == broker.time(after, "milliseconds")
    assert (answer["boundary_utc"], shape(answer["closed_candle"])) == (broker.time(60), finished(broker))


def test_a_second_stop_is_told_too_if_it_is_hit_while_the_candle_is_read(broker):
    """Only the first one was, and the next wait did not tell the second."""
    for ticket in (600, 601):
        broker.position(ticket, sl=1.0950)
    broker.bars_lag, broker.oversleep = 2.5, 0.01
    broker.close(600, after=60.9, reason="SL")
    broker.close(601, after=61.6, reason="SL")

    answer = broker.ask(timeframe="M1", watch_for=["sl_hit"])

    assert (answer["status"], answer["position_ticket"], shape(answer["closed_candle"])) == ("matched", 600, finished(broker))
    assert answer["also"] == [{"event": "sl_hit", "position_ticket": 601}]


def test_the_candle_is_told_if_metatrader_fails_right_after_it(broker):
    broker.position(600)
    broker.fail("positions_get", 100, after=61.1)

    answer = broker.ask(timeframe="M1", watch_for=["sl_hit"])

    assert (answer["status"], shape(answer["closed_candle"])) == ("boundary_reached", finished(broker))


def test_the_candle_comes_first_if_the_position_is_closed_in_another_way(broker):
    """Its end is a success. The next wait for the stop says that the position is gone."""
    broker.position(600)
    broker.close(600, after=60.9)
    broker.oversleep = 0.01
    stop = [{"type": "sl_hit", "position_ticket": 600}]

    assert broker.ask(timeframe="M1", watch_for=stop)["status"] == "boundary_reached"
    assert broker.ask(timeframe="M1", watch_for=stop)["error_code"] == "wait_event_position_ended"


def test_a_close_without_a_deal_right_before_the_end_is_told(broker):
    """Nothing shows its time, and it counts at the second look, which is the last one here."""
    broker.position(600)
    broker.oversleep = 0.01
    broker.happen(60.45, broker.positions.clear)

    assert broker.ask(timeframe="M1", watch_for=["position_closed"])["event"] == "position_closed"


def test_a_wait_notices_that_windows_has_set_the_clock(broker):
    """The PC was 3 minutes fast and is right again after a minute."""
    broker.pc_error = 180.0
    broker.happen(60, lambda: setattr(broker, "pc_error", 0.0))

    assert shape(broker.ask(timeframe="M5")["closed_candle"]) == finished(broker, length=300.0)


SATURDAY = "2026-03-21 12:20:00"
FRIDAY = "2026-03-20 21:00:00"


@pytest.fixture
def weekend(monkeypatch):
    """Forex pairs are closed, and coins are quoted."""
    broker = Broker(SATURDAY)
    for name in ("EURUSD", "GBPUSD"):
        broker.add(name, last_quote=FRIDAY[:-3])
    broker.add("BTCUSD", path="Crypto\\Majors").add("SHIBUSD", path="Crypto\\Others")
    seconds = np.arange(-1200.0, 7200.0)
    for name in ("BTCUSD", "SHIBUSD"):
        broker.tape(name, seconds, 1.1)
    return broker.install(monkeypatch)


@pytest.mark.parametrize("request_", [
    {"timeframe": "H1"},
    {"timeframe": "H1", "watch_for": [{"type": "price_touch_level", "level": 1.2}]},
    {"max_wait_seconds": 14_400, "watch_for": [{"type": "price_touch_level", "level": 1.2}]},
])
@pytest.mark.parametrize("scope", [{"symbol": "EURUSD"}, {"symbol": None, "symbols": ["EURUSD", "GBPUSD"]}])
def test_a_closed_market_is_told_at_once(weekend, scope, request_):
    """With a price to watch, the wait looked 7,200 times an hour and only said so at its end."""
    answer = weekend.ask(**scope, **request_)

    assert weekend.passed == 0.0
    assert (answer["success"], answer["status"], answer["error_code"]) == (False, "market_closed", "market_closed")
    assert answer["assumed_closure_end"] == "2026-03-22T21:00:00Z"
    assert "closed until 2026-03-22T21:00:00Z" in answer["error"]


@pytest.mark.parametrize("symbols", [["EURUSD", "BTCUSD"], ["BTCUSD", "EURUSD"]])
def test_a_basket_waits_while_one_of_its_markets_is_open(weekend, symbols):
    """The first symbol decided for all, so the order of the symbols changed the outcome."""
    answer = weekend.ask(None, symbols=symbols, timeframe="H1")

    assert (answer["status"], weekend.passed) == ("boundary_reached", pytest.approx(2401.0, abs=0.5))
    assert [candle["symbol"] for candle in answer["closed_candles"]] == ["BTCUSD"]
    failure, = answer["candle_failures"]
    assert (failure["symbol"], failure["error_code"]) == ("EURUSD", "market_closed")


@pytest.mark.parametrize("scope", [{"symbol": "BTCUSD"}, {"symbol": None, "symbols": ["EURUSD", "BTCUSD"]}])
def test_a_candle_is_waited_for_although_the_watched_market_is_closed(weekend, scope):
    level = {"type": "price_touch_level", "symbol": "EURUSD", "level": 1.2}

    answer = weekend.ask(**scope, timeframe="H1", watch_for=[level])

    assert (answer["status"], weekend.passed) == ("boundary_reached", 2401.0)
    assert weekend.ask(**scope, max_wait_seconds=60, watch_for=[level])["status"] == "market_closed"


def test_a_coin_that_only_its_group_shows_as_one_trades_on_weekends(weekend):
    assert weekend.ask("SHIBUSD", timeframe="M1")["status"] == "boundary_reached"


def test_orders_can_change_while_the_market_is_closed(weekend):
    weekend.order(700)
    weekend.finish(700, after=30)
    assert weekend.ask(timeframe="H1", watch_for=[{"type": "order_cancelled"}])["event"] == "order_cancelled"

    answer = weekend.watch("order_cancelled", seconds=60)
    assert (answer["status"], answer["market_status"]) == ("timeout", "closed")
    assert "EURUSD is closed until 2026-03-22T21:00:00Z." in answer["error"]


def test_a_quote_of_the_last_minutes_counts_more_than_the_usual_hours(monkeypatch):
    """Nobody knows the hours of every symbol. This one is quoted on Saturday."""
    broker = Broker(SATURDAY).add("TONUSD", path="Other", last_quote="2026-03-21 12:17").install(monkeypatch)
    answer = broker.watch({"type": "price_touch_level", "level": 1.2}, symbol="TONUSD", seconds=30)
    assert (answer["status"], broker.passed) == ("timeout", 30.0)
