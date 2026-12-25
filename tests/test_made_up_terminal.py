"""The made-up terminal answers like MetaTrader 5 did in December 2026, also where that is odd."""

import time

import pytest

from tests._terminal import Terminal, utc

SUCCESS, UNKNOWN_ORDER, NOT_FOUND = (1, "Success"), (-2, "Terminal: Invalid params"), (-4, "Terminal: Not found")


@pytest.fixture
def terminal(monkeypatch):
    """EURUSD is quoted 2.7 times a second, and the clock of the PC is 2.7 s slow."""
    return Terminal("2026-12-22 14:00", pc_error=-2.7).add("EURUSD", every=0.37).install(monkeypatch)


def placed_at_nine(terminal, ticket, **fields):
    return terminal.row(
        "TradeOrder", ticket=ticket, symbol="EURUSD", time_setup=utc("2026-12-22 09:00"), position_id=ticket, **fields,
    )


@pytest.fixture
def ended(terminal):
    """Order 5 has ended at 13:00."""
    terminal.old_orders = [placed_at_nine(terminal, 5, time_done=utc("2026-12-22 13:00"))]


def test_past_orders_are_found_by_their_end(terminal, ended):
    for hour, found in ((9, []), (13, [5])):
        window = [terminal.raw(utc(f"2026-12-22 {hour:02d}:00")) + shift for shift in (-60, 60)]
        assert [row.ticket for row in terminal.history_orders_get(*window)] == found


def test_the_number_of_an_order_that_has_not_ended_is_an_error_and_that_of_a_position_is_not(terminal, ended):
    terminal.orders = [placed_at_nine(terminal, 6)]
    for read in (terminal.history_orders_get, terminal.history_deals_get):
        for ticket in (6, 4711):
            assert (read(ticket=ticket), terminal.last_error()) == (None, UNKNOWN_ORDER)
        assert (read(position=4711), terminal.last_error()) == ((), SUCCESS)
    assert terminal.history_orders_get(ticket=5)[0].ticket == 5
    assert (terminal.history_deals_get(ticket=5), terminal.last_error()) == (None, UNKNOWN_ORDER)


def test_a_deal_is_found_by_its_own_number_and_not_by_that_of_its_order(terminal, ended):
    """The documentation of the package says the opposite."""
    terminal.deals = [terminal.row(ticket=7, order=5, position_id=5, time=utc("2026-12-22 13:00"))]
    assert [deal.order for deal in terminal.history_deals_get(ticket=7)] == [5]
    assert (terminal.history_deals_get(ticket=5), terminal.last_error()) == (None, UNKNOWN_ORDER)


def test_a_hidden_symbol_has_no_quote_and_right_after_it_is_shown_only_zeros(terminal):
    terminal.add("GBPUSD", visible=False)
    assert (terminal.symbol_info_tick("GBPUSD"), terminal.last_error()) == (None, NOT_FOUND)
    info = terminal.symbol_info("GBPUSD")
    assert (info.bid, info.ask, info.time) == (0, 0, 0) and terminal.last_error() == SUCCESS
    terminal.symbol_select("GBPUSD", True)
    assert not any(terminal.symbol_info_tick("GBPUSD"))
    terminal.wait(0.05)
    assert terminal.symbol_info_tick("GBPUSD").bid == 1.1


def test_positions_of_an_unknown_symbol_are_an_error(terminal):
    assert terminal.positions_get(symbol="EURUSD") == ()
    assert (terminal.positions_get(symbol="NOPE"), terminal.last_error()) == (None, NOT_FOUND)


def test_only_a_quote_has_milliseconds_and_what_is_new_lies_in_the_future_of_the_pc(terminal):
    tick, info = terminal.symbol_info_tick("EURUSD"), terminal.symbol_info("EURUSD")
    assert tick.time_msc % 1000 and info.time == tick.time == tick.time_msc // 1000
    terminal.deals = [terminal.row(ticket=7, order=5, position_id=5, time=terminal.now)]
    assert terminal.history_deals_get(position=5)[0].time - terminal.raw(time.time()) == pytest.approx(2.7)


def test_rows_are_no_named_tuples(terminal):
    terminal.orders = [placed_at_nine(terminal, 6)]
    (row,) = terminal.orders_get()
    assert row._asdict()["ticket"] == row.ticket == 6 and not hasattr(row, "_replace")
