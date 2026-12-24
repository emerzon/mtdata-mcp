"""In which order several positions are closed, and what counts as profit or loss for that."""

from types import SimpleNamespace

import pytest

from mtdata.core.trading import trade_get_open
from mtdata.core.trading.closing import Scope
from mtdata.core.trading.requests import TradeGetOpenRequest
from mtdata.core.trading.use_cases.common import _sort_close_positions
from tests.trading._broker import BUY, close


def _positions(*values, **more):
    return [SimpleNamespace(ticket=number, **{"volume": 0.1, **row}, **more) for number, row in enumerate(values, 1)]


@pytest.mark.parametrize("priority, order", [
    ("loss_first", [2, 3, 1, 4]), ("profit_first", [1, 3, 2, 4]), (None, [1, 2, 3, 4]),
])
def test_positions_are_sorted_by_their_result_and_unknown_ones_come_last(priority, order):
    rows = _positions({"profit": 50.0}, {"profit": -100.0}, {"profit": 90.0, "swap": -95.0}, {})
    assert [row.ticket for row in _sort_close_positions(rows, priority)] == order


def test_without_prices_the_largest_position_is_the_one_with_the_most_lots():
    rows = _positions({"volume": 0.01}, {"volume": 1.0}, {"volume": 0.5})
    assert [row.ticket for row in _sort_close_positions(rows, "largest_first")] == [2, 3, 1]


def test_the_largest_position_is_the_one_with_the_most_money_in_it():
    rows = _positions(
        {"symbol": "EURUSD", "volume": 2.0, "price_current": 1.1},
        {"symbol": "INDEX.CFD", "volume": 0.5, "price_current": 18_000.0},
    )
    infos = {
        "EURUSD": SimpleNamespace(trade_tick_size=0.0001, trade_tick_value=10.0),
        "INDEX.CFD": SimpleNamespace(trade_tick_size=1.0, trade_tick_value=100.0),
    }
    broker = SimpleNamespace(symbol_info=infos.get)
    assert [row.ticket for row in _sort_close_positions(rows, "largest_first", broker)] == [2, 1]


@pytest.mark.parametrize("profit, swap, wins, loses", [
    (5.0, 0.0, True, False), (-5.0, 0.0, False, True), (20.0, -45.0, False, True), (-1.0, 3.0, True, False),
    (0.0, 0.0, False, False), (2.0, -2.0, False, False), (None, 5.0, False, False), (float("nan"), 0.0, False, False),
])
def test_swap_counts_and_what_is_neither_profit_nor_loss_matches_no_filter(profit, swap, wins, loses):
    row = SimpleNamespace(symbol="EURUSD", type=0, magic=1, profit=profit, swap=swap)
    broker = SimpleNamespace(POSITION_TYPE_BUY=0)
    assert [Scope(pnl=pnl).excludes(broker, "positions", row) is None for pnl in ("profit", "loss", "all")] == [wins, loses, True]


@pytest.mark.parametrize("choice, tickets", [
    ({"pnl_filter": "profit"}, [1001]), ({"pnl_filter": "loss"}, [1002, 1003]), ({"close_priority": "loss_first"}, [1002, 1003, 1001]),
])
def test_the_list_of_positions_and_a_close_choose_alike(broker, choice, tickets):
    """trade_get_open listed a position as a winner that has lost money after weeks of swap."""
    broker.open(BUY, 1.0, 1.0998)  # 20 USD in profit
    broker.open(BUY, 1.0, 1.0998, swap=-45.0)
    broker.open(BUY, 1.0, 1.1001)
    listed = trade_get_open(request=TradeGetOpenRequest(**choice), __cli_raw=True)["items"]
    assert [row["ticket"] for row in listed] == tickets
    assert {row["ticket"]: row["net_profit"] for row in listed} == {
        ticket: {1001: 20.0, 1002: -25.0, 1003: -10.0}[ticket] for ticket in tickets
    }
    close(close_all=True, confirm_close_all=True, **choice)
    assert sorted(request["position"] for request in broker.sent) == sorted(tickets)
    if "close_priority" in choice:
        assert [request["position"] for request in broker.sent] == tickets
