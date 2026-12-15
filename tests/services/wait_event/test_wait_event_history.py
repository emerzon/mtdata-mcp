from types import SimpleNamespace

import pytest

from mtdata.core.data.wait_events import account

GATEWAY = SimpleNamespace(
    DEAL_ENTRY_IN=0, DEAL_ENTRY_OUT=1, DEAL_ENTRY_INOUT=2, DEAL_ENTRY_OUT_BY=3,
    ORDER_STATE_CANCELED=4, DEAL_REASON_SL=6, ORDER_TYPE_BUY_LIMIT=2,
)


@pytest.mark.parametrize("entry", ["DEAL_ENTRY_INOUT", "entry_inout", "inout", 2])
def test_reversal_has_exit_but_not_new_entry_semantics(entry):
    row = {"entry": entry, "volume": 1}
    assert account._is_deal_entry_out(row, gateway=GATEWAY)
    assert not account._is_deal_entry_in(row, gateway=GATEWAY)
    assert account._evaluate_order_filled_event({}, {"history_deals": [row]}, gateway=GATEWAY) is None


@pytest.mark.parametrize("entry", [False, True, 0.9, 1.1, "pending", "invalid", "not out", "deal_entry_incomplete"])
def test_malformed_deal_entries_do_not_trigger_events(entry):
    assert not account._is_deal_entry_in({"entry": entry}, gateway=GATEWAY)
    assert not account._is_deal_entry_out({"entry": entry}, gateway=GATEWAY)


def test_state_reason_and_side_use_complete_broker_enum_values():
    for state in ("not cancelled", "uncanceled", 4.5):
        assert not account._is_order_cancelled({"state": state}, gateway=GATEWAY)
    assert account._is_order_cancelled({"state": "ORDER_STATE_CANCELLED"}, gateway=GATEWAY)
    assert not account._is_exit_trigger({"reason": 6.2}, gateway=GATEWAY, trigger="sl")
    assert account._row_side({"type": "ORDER_TYPE_BUY_STOP_LIMIT"}, gateway=GATEWAY) == "buy"
    assert account._row_side({"type": 2}, gateway=GATEWAY) == "buy"
    for value in (2, False, 1.1, "not_buy", "DEAL_TYPE_SELL_CANCELED"):
        assert account._row_side({"entry": 0, "type": value}, gateway=GATEWAY) is None
