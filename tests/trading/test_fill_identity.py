from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import orders


def _position(**changes):
    return SimpleNamespace(**{
        "ticket": 77, "symbol": "EURUSD", "magic": 9, "type": 0, "volume": .1, "sl": 95., **changes,
    })


def _deal(**changes):
    return SimpleNamespace(**{
        "ticket": 41, "order": 23, "symbol": "EURUSD", "position_id": 77, "type": 0, "entry": 0, **changes,
    })


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr(orders, "_POSITION_RESOLUTION_WAIT_SCHEDULE_SECONDS", ())
    return SimpleNamespace(
        positions_get=Mock(return_value=[_position()]), history_deals_get=Mock(return_value=[_deal()]),
        TRADE_ACTION_SLTP=6, order_send=Mock(),
    )


def _protect(gateway, order=23, deal=41):
    return orders._attach_post_fill_protection(
        gateway, symbol="EURUSD", side="BUY", volume=.1, magic=9,
        position_ticket_candidates=[order] if order else [], deal_ticket=deal,
        stop_loss=95., take_profit=None, symbol_info=SimpleNamespace(point=.01),
        comment=None, request_comment="test",
    )


@pytest.mark.parametrize("history", [
    [_deal(ticket=23, order=41)], [_deal(order=24)], [_deal(entry=1)], [_deal(type=1)],
    [_deal(symbol="USDJPY")], [_deal(position_id=78, position_by_id=77)],
    [_deal(position_id=78), _deal()], [_deal(position_id=77.0)],
])
def test_conflicting_execution_history_cannot_authorize_protection(gateway, history):
    gateway.history_deals_get.return_value = history
    gateway.positions_get.return_value = [_position(sl=0.)]
    result = _protect(gateway)
    assert result["position_ticket"] is None
    assert result["sl_tp_result"]["status"] == "unverified"
    gateway.order_send.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"type": True}, {"type": 1}, {"magic": 8}, {"volume": .2}, {"identifier": 88},
    {"symbol": "USDJPY"}, {"ticket": None}, {"order": 33}, {"deal": 31},
])
def test_symbol_fallback_rechecks_entire_fill_identity(gateway, changes):
    gateway.positions_get.side_effect = [[], [_position(sl=0., **changes)]]
    assert _protect(gateway)["position_ticket"] is None
    gateway.order_send.assert_not_called()


def test_deal_number_alone_is_not_a_position_ticket(gateway):
    gateway.history_deals_get.return_value = []
    gateway.positions_get.return_value = [_position(ticket=41, sl=0.)]
    assert _protect(gateway, order=None)["position_ticket"] is None
    assert _protect(gateway, order=None, deal=None)["position_ticket"] is None
    gateway.order_send.assert_not_called()


def test_lagging_history_resolves_changed_ticket_without_reusing_deal_ids(monkeypatch, gateway):
    monkeypatch.setattr(orders, "_POSITION_RESOLUTION_WAIT_SCHEDULE_SECONDS", (0.,))
    gateway.history_deals_get.side_effect = [[], [_deal()], [_deal(ticket=77, position_id=99)]]
    gateway.positions_get.return_value = [_position(ticket=89, identifier=77)]
    result = _protect(gateway)
    assert result["position_ticket"] == 89 and result["position_ticket_resolution"]["attempts"] == 2
    assert result["sl_tp_result"]["status"] == "applied"
    gateway.order_send.assert_not_called()
