"""When clocks change, one hour of broker time occurs twice and another one never. Neither may block anything."""

from datetime import datetime, timezone
from inspect import unwrap
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mtdata.core.data import data_fetch_candles
from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.core.trading import account, context, positions
from mtdata.core.trading.requests import (
    TradeGetOpenRequest,
    TradeGetPendingRequest,
    TradeHistoryRequest,
    TradeSessionContextRequest,
)
from mtdata.services.data_service import candles
from mtdata.utils import mt5
from tests._terminal import DAY, HOUR, Terminal, new_york_plus_7, utc

M5, H1 = 5, 16385
AUTUMN = "2026-11-01"  # New York goes back from 02:00 to 01:00, broker time from 09:00 to 08:00, at 06:00 UTC


def _ten_minutes_late(epoch: float) -> float:
    """This broker changed its clock about ten minutes after New York."""
    return new_york_plus_7(epoch - 600)


def _athens_ten_minutes_late(epoch: float) -> float:
    return datetime.fromtimestamp(epoch - 600, ZoneInfo("Europe/Athens")).utcoffset().total_seconds()


def _crypto(monkeypatch, now: str, *, offset=new_york_plus_7, server_tz="America/New_York+7", **quote) -> Terminal:
    terminal = Terminal(now, offset=offset).add("BTCUSD", path="Crypto", price=90_000.0, digits=2, point=0.01, **quote)
    return terminal.install(monkeypatch, server_tz=server_tz)


@pytest.mark.parametrize(("server_tz", "clock", "skipped"), [
    ("America/New_York+7", _ten_minutes_late, "2026-03-08 07:00"),
    ("Europe/Athens", _athens_ten_minutes_late, "2026-03-29 01:00"),
])
def test_crypto_bars_load_across_the_hour_that_the_zone_skips(monkeypatch, server_tz, clock, skipped):
    terminal = _crypto(monkeypatch, "2026-04-02 00:30", offset=clock, server_tz=server_tz)
    # The ten late minutes make a bar of their own in an hour that the zone does not have.
    terminal.add_bars("BTCUSD", H1, list(np.arange(utc("2026-03-01"), utc("2026-04-02"), 600)))

    frame = candles.fetch_history_frame("BTCUSD", "H1", 700)

    times = frame["time"].to_numpy()
    assert list(times) == list(np.arange(times[0], utc("2026-04-02"), HOUR))
    assert times[0] < utc(skipped)
    assert frame.attrs["warnings"] == ["Removed 1 duplicate candle timestamp(s)."]


@pytest.mark.parametrize(("now", "newest"), [
    ("2026-03-08 07:40", "2026-03-08T06:00Z"),  # Two bars open at 07:00, one of them in the late minutes.
    (f"{AUTUMN} 05:50", f"{AUTUMN}T04:00Z"),  # The bar from 05:00 is not one from 06:00.
])
def test_the_newest_bars_are_not_taken_for_bars_from_the_future(monkeypatch, now, newest):
    terminal = _crypto(monkeypatch, now, offset=_ten_minutes_late)
    terminal.add_bars("BTCUSD", H1, list(np.arange(terminal.now - 5 * DAY, terminal.now, 600)))

    answer = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="BTCUSD", timeframe="H1", limit=2))

    assert answer["data"][-1]["time"] == newest
    assert answer["data_stale"] is False


def test_in_the_late_minutes_the_error_does_not_blame_the_setting(monkeypatch):
    """For ten minutes nobody can tell a late broker from a wrong PC clock. Quotes and closes still work."""
    terminal = _crypto(monkeypatch, "2026-03-08 07:05", offset=_ten_minutes_late)
    for name in ("EURUSD", "GBPUSD"):
        terminal.add(name, last_quote="2026-03-06 21:59:59")
        terminal.add_bars(name, H1, [utc("2026-03-01 22:00"), utc("2025-10-26 21:00"), utc("2025-10-19 21:00")])

    with pytest.raises(mt5.MT5TimestampConfigurationError, match="PC clock is wrong.*wait some minutes"):
        mt5.MT5Adapter().copy_rates_from_pos("BTCUSD", H1, 0, 1)
    assert mt5.MT5Adapter().symbol_info_tick("BTCUSD").time == pytest.approx(terminal.now, abs=1)

    terminal.wait(400)
    mt5.MT5Adapter().copy_rates_from_pos("BTCUSD", H1, 0, 1)


@pytest.mark.parametrize("server_tz", ["America/New_York+7", "Europe/Athens", "Europe/London", "UTC"])
def test_a_thousand_ticks_and_a_single_time_are_converted_alike(monkeypatch, server_tz):
    monkeypatch.setattr(mt5.mt5_config, "server_tz_name", server_tz)
    changes = [utc(day) for day in ("2026-03-08", "2026-03-29", "2026-10-25", "2026-11-01", "2026-07-01")]
    raw = np.concatenate([change + np.arange(0, DAY, 97) for change in changes])

    converted, uncertain = mt5._server_times_to_utc(raw, in_order=False)

    assert [(time, bool(doubt)) for time, doubt in zip(converted, uncertain)] == [mt5._server_epoch_to_utc(time) for time in raw]
    assert uncertain.any() is np.bool_(server_tz != "UTC")


def test_bars_from_the_late_minutes_get_their_exact_times(monkeypatch):
    terminal = _crypto(monkeypatch, "2026-03-08 08:00", offset=_ten_minutes_late)
    opens = list(np.arange(utc("2026-03-08 06:30"), utc("2026-03-08 07:30"), 300))
    terminal.add_bars("BTCUSD", M5, opens)

    assert list(mt5.MT5Adapter().copy_rates_from_pos("BTCUSD", M5, 0, 100)["time"]) == opens


@pytest.mark.parametrize("moment", [f"{AUTUMN} 06:30", "2026-03-08 07:05"])
def test_positions_orders_and_deals_from_such_an_hour_are_marked(monkeypatch, moment):
    terminal = _crypto(monkeypatch, "2026-12-01 12:00", offset=_ten_minutes_late).add("EURUSD")
    opened, normal = utc(moment), utc("2026-11-30 10:00")
    terminal.positions = [
        terminal.row("Position", ticket=1, symbol="BTCUSD", time=opened),
        terminal.row("Position", ticket=2, symbol="EURUSD", time=normal),
    ]
    terminal.orders = [terminal.row("Order", ticket=3, symbol="BTCUSD", time=0, time_setup=opened)]
    terminal.deals = [terminal.row("Deal", ticket=4, symbol="BTCUSD", time=opened)]
    adapter = mt5.MT5Adapter()

    doubtful, certain = adapter.positions_get()
    assert (doubtful.time, doubtful.time_msc, doubtful.time_ambiguous) == (opened, opened * 1000, True)
    assert certain.time == normal
    assert not hasattr(certain, "time_ambiguous")
    assert (adapter.orders_get()[0].time_setup, adapter.orders_get()[0].time_ambiguous) == (opened, True)
    deal, = adapter.history_deals_get(opened - DAY, terminal.now)
    assert (deal.time, deal.time_ambiguous) == (opened, True)


def test_the_first_pass_of_the_repeated_hour_is_read_as_standard_time(monkeypatch):
    """Nothing tells the two passes apart, so one fixed choice is made. It is at most one hour off."""
    terminal = _crypto(monkeypatch, "2026-12-01 12:00")
    terminal.deals = [terminal.row("Deal", ticket=1, symbol="BTCUSD", time=utc(f"{AUTUMN} 05:30"))]

    deal, = mt5.MT5Adapter().history_deals_get(utc(AUTUMN), terminal.now)

    assert (deal.time, deal.time_ambiguous) == (utc(f"{AUTUMN} 06:30"), True)


@pytest.mark.parametrize("now", [f"{AUTUMN} 05:30", f"{AUTUMN} 06:30"])
def test_a_live_quote_in_the_repeated_hour_is_not_from_the_future(monkeypatch, now):
    terminal = _crypto(monkeypatch, now)
    adapter = mt5.MT5Adapter()

    assert adapter.symbol_info_tick("BTCUSD").time == terminal.now
    assert adapter.symbol_info("BTCUSD").time == terminal.now
    start, end = (datetime.fromtimestamp(terminal.now + shift, timezone.utc) for shift in (-5, 0))
    ticks = adapter.copy_ticks_range("BTCUSD", start, end, terminal.COPY_TICKS_ALL)
    assert list(ticks["time"]) == [terminal.now + shift for shift in range(-5, 1)]
    assert ticks["time_ambiguous"].all()


def test_trade_lists_show_the_mark(monkeypatch):
    terminal = _crypto(monkeypatch, "2026-11-02 12:00")
    opened = utc(f"{AUTUMN} 06:30")
    common = dict(symbol="BTCUSD", magic=0, comment="", volume=0.1, sl=0.0, tp=0.0, swap=0.0, profit=-5.0)
    terminal.positions = [terminal.row(
        "Position", ticket=1, identifier=1, time=opened, type=0, price_open=9e4, price_current=9e4, **common,
    )]
    terminal.orders = [terminal.row(
        "Order", ticket=2, time=0, time_setup=opened, type=2, type_time=0, price_open=8e4, price_current=9e4,
        volume_initial=0.1, volume_current=0.1, **common,
    )]
    terminal.deals = [terminal.row(
        "Deal", ticket=3, order=3, position_id=3, time=opened, type=1, entry=1, reason=4, price=9e4,
        commission=0.0, fee=0.0, **common,
    )]

    lists = [
        unwrap(positions.trade_get_open)(TradeGetOpenRequest()),
        unwrap(positions.trade_get_pending)(TradeGetPendingRequest()),
        account._run_trade_history_request(TradeHistoryRequest(start="2026-10-01", end="2026-11-02")),
    ]

    for answer in lists:
        assert [row["time_ambiguous"] for row in answer["items"]] == [True]
    session = unwrap(context.trade_session_context)(TradeSessionContextRequest(symbol="BTCUSD"))
    assert [session[rows][0]["time_ambiguous"] for rows in ("open_positions", "pending_orders")] == [True, True]
