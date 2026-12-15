from time import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import execution


def _target(**changes):
    return SimpleNamespace(**{
        "ticket": 7, "symbol": "EURUSD.m", "type": 0, "profit": 5., "magic": 11, "volume": .1, **changes,
    })


@pytest.fixture
def broker(monkeypatch):
    monkeypatch.setattr(execution, "trading_connection_error", lambda _: None)
    return SimpleNamespace(
        TRADE_ACTION_DEAL=1, TRADE_ACTION_REMOVE=8, ORDER_TIME_GTC=0,
        positions_get=Mock(), orders_get=Mock(), symbol_info=Mock(return_value=SimpleNamespace()),
        symbol_info_tick=Mock(return_value=SimpleNamespace(bid=100., ask=101., time=time())),
        order_send=Mock(return_value=SimpleNamespace(
            retcode=10009, order=4, deal=27, volume=.1, price=100., profit=5., comment="Done",
        )), retcode_name=str,
    )


@pytest.mark.parametrize("changes", [
    {"symbol": "GBPUSD"}, {"type": 1}, {"magic": 22}, {"profit": -1.}, {"profit": None},
])
def test_close_rechecks_selected_scope_before_sending(broker, changes):
    broker.positions_get.side_effect = [[_target()], [_target(**changes)]]
    result = execution._close_positions(symbol="EURUSD.m", magic=11, profit_only=True, gateway=broker)
    assert result["closed_count"] == 0
    assert result["results"][0]["error_code"] == "close_scope_changed"
    broker.order_send.assert_not_called()


@pytest.mark.parametrize("pending", [True, False])
def test_bulk_selection_checks_actual_symbol_even_if_gateway_ignores_filter(broker, pending):
    rows = [_target(), _target(ticket=9, symbol="GBPUSD")]
    broker.positions_get.return_value = broker.orders_get.return_value = rows
    operation = execution._cancel_pending if pending else execution._close_positions
    result = operation(symbol="EURUSD.m", gateway=broker)
    assert result["attempted_count"] == 1
    broker.order_send.assert_called_once()
    assert broker.order_send.call_args.args[0]["order" if pending else "position"] == 7


def test_pending_preview_cannot_match_wrong_symbol_in_either_lookup(broker):
    broker.orders_get.return_value = [_target(symbol="GBPUSD")]
    result = execution._resolve_close_dry_run_target(ticket=7, symbol="EURUSD.m", target="pending", gateway=broker)
    assert result["error_code"] == "ticket_not_found"
    broker.order_send.assert_not_called()
