from unittest.mock import patch

from mtdata.core.trading import account


def test_ticket_lookup_reads_latest_compact_exit_before_earlier_entry():
    history = {"order": "desc", "items": [
        {"position_side": "long", "deal_effect": "close", "fill_time": "2024-02-01T10:30Z"},
        {"position_side": "long", "deal_effect": "open", "fill_time": "2024-02-01T09:30Z"},
    ]}
    with patch.object(account, "_run_trade_history_request", return_value=history):
        result = account.lookup_trade_ticket_history(123)
    assert "long position" in result["message"]
    assert "10:30Z" in result["message"]
    assert result["no_action"]


def test_ticket_lookup_does_not_treat_an_entry_as_closure_evidence():
    with patch.object(account, "_run_trade_history_request", return_value={"items": [{"deal_effect": "open"}]}):
        result = account.lookup_trade_ticket_history(123)
    assert "already been closed" not in result["message"]
    assert result["no_action"]


def test_ticket_lookup_prefers_order_completion_to_placement_time():
    order = {"order_type": "buy_limit", "state": "Canceled", "done_time": "10:30Z", "placed_time": "09:30Z"}
    with patch.object(account, "_run_trade_history_request", side_effect=[{"items": []}, {"items": [order]}]):
        result = account.lookup_trade_ticket_history(123)
    assert "buy_limit" in result["message"]
    assert "10:30Z" in result["message"]
    assert "09:30Z" not in result["message"]
