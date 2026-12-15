from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from mtdata.core.trading import account
from mtdata.core.trading.requests import TradeHistoryRequest, TradeJournalAnalyzeRequest
from mtdata.core.trading.use_cases.common import _trade_rows_to_dataframe
from mtdata.core.trading.use_cases.query import _filter_trade_query_magic
from mtdata.utils import mt5, mt5_enums


def test_history_converts_broker_seconds_and_milliseconds_exactly_once(monkeypatch):
    server = 1_704_110_400 + 3 * 3600
    deal = SimpleNamespace(
        ticket=1, symbol="TEST", time=server, time_msc=server * 1000 + 123, profit=1,
    )
    module = SimpleNamespace(history_deals_get=lambda *_: [deal], account_info=lambda: None)
    monkeypatch.setattr(mt5.MT5Adapter, "_module", lambda *_: module)
    monkeypatch.setattr(mt5, "_timestamp_mode_for_history_query", lambda *_: "server_clock")
    monkeypatch.setattr(mt5, "_valid_cached_timestamp_mode", lambda *_: "server_clock")
    monkeypatch.setattr(mt5, "_server_epoch_to_utc", lambda t: t - 3 * 3600)
    with (
        patch.object(account, "ensure_mt5_connection_or_raise"),
        patch.object(account, "_use_client_tz", return_value=False),
    ):
        result = account._run_trade_history_request(TradeHistoryRequest(detail="full", minutes_back=120))
    row = result["items"][0]
    assert row["fill_time"] == "2024-01-01T12:00:00Z"
    assert row["fill_time_msc"] == 1_704_110_400_123


def _history(rows, **request):
    with (
        patch.object(account, "create_trading_gateway") as create,
        patch.object(account, "_use_client_tz", return_value=False),
    ):
        create.return_value.history_deals_get.return_value = [
            SimpleNamespace(**{"symbol": "TEST", "time": 1_704_110_400, **row}) for row in rows
        ]
        return account._run_trade_history_request(TradeHistoryRequest(minutes_back=120, **request))


@pytest.mark.parametrize("bad", [True, 1.2, "1.00000000000000001", float("inf"), 2**65])
def test_malformed_enum_cannot_inherit_valid_label_or_break_history_page(bad):
    broker = SimpleNamespace(DEAL_ENTRY_OUT=1)
    assert mt5_enums.decode_mt5_enum_label(broker, bad, prefix="DEAL_ENTRY_") is None
    assert mt5_enums.decode_mt5_bitmask_labels(broker, bad, prefix="DEAL_ENTRY_") == []
    rows = [{"ticket": 1, "entry": bad}, {"ticket": 2, "entry": "Out", "profit": 7.}]
    result = _history(rows)
    assert result["items"][0]["deal_effect"] == "close"
    assert "deal_effect" not in result["items"][1]


def test_history_filters_match_exact_deal_actions_and_fill_types():
    rows = [
        {"ticket": 1, "entry": 0, "type": 0},
        {"ticket": 2, "entry": "DEAL_ENTRY_OUT_BY", "type": "DEAL_TYPE_SELL"},
        {"ticket": 3, "entry": "timeout", "type": "Sell", "comment": "[sl 99]"},
        {"ticket": 4, "entry": "Out", "type": "Sell Canceled"},
        {"ticket": 5, "entry": "invest", "type": "Buyback"},
    ]
    assert [row["deal_ticket"] for row in _history(rows, side="long")["items"]] == [2, 1]
    assert [row["deal_ticket"] for row in _history(rows, side="sell")["items"]] == [3, 2]
    assert _history(rows, detail="full")["items"][1]["deal_type"] == "Sell Canceled"
    for row in _history(rows)["items"][:3]:
        assert "position_side" not in row
        assert "exit_trigger" not in row
    assert not account._is_exit_deal_row(rows[2])
    assert not account._is_entry_deal_row(rows[4])


@pytest.mark.parametrize("field, selector", [
    ("position_id", "position_ticket"), ("order", "order_ticket"), ("magic", "magic"),
])
def test_missing_identifiers_do_not_merge_adjacent_uint64_values(field, selector):
    target = 2**53 + 1
    result = _history([
        {"ticket": 1, field: target - 1},
        {"ticket": 2, field: target},
        {"ticket": 3},
    ], **{selector: target})
    assert [row["deal_ticket"] for row in result["items"]] == [2]
    assert result["items"][0][selector] == target


@pytest.mark.parametrize("bad", [7., "7.0", "7e0", "+7"])
def test_history_filters_cannot_select_inexact_broker_identifiers(bad):
    rows = [{"ticket": 1, "order": bad, "magic": bad}, {"ticket": 2, "order": 7, "magic": 7}]
    for selector in ("order_ticket", "magic"):
        assert [row["deal_ticket"] for row in _history(rows, **{selector: 7})["items"]] == [2]


def test_strategy_attribution_follows_position_chronology_and_reversal_boundaries():
    position = 2**63 + 17
    rows = [
        {"ticket": 50, "position_id": position, "magic": 0, "entry": "Out", "time_msc": 1003},
        {"ticket": 40, "position_id": position, "magic": 19, "entry": "InOut", "time_msc": 1002},
        {"ticket": 39, "position_id": position, "magic": 0, "entry": "Out", "time_msc": 1002},
        {"ticket": 36, "position_id": position, "magic": 0, "entry": "Out", "time_msc": 1000},
        {"ticket": 20, "position_id": position, "magic": 13, "entry": "In", "time_msc": 1001},
        {"ticket": 10, "position_by_id": position, "magic": 0, "entry": "Out By", "time_msc": 1002},
        {"ticket": 60, "position_id": position, "magic": 0, "entry": "Out", "time": None},
    ]
    for magic, expected in [(13, [20, 39, 40]), (19, [50]), (0, [36, 10, 60])]:
        page = _history(rows, detail="full", magic=magic, order="asc")
        assert [item["deal_ticket"] for item in page["items"]] == expected
    reversal = _history(rows, detail="full", deal_ticket=40)["items"][0]
    assert reversal["deal_magic"] == 19 and reversal["attributed_magic"] == 13


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_history_never_selects_or_attributes_the_opposing_close_by_leg(detail):
    counter = 2**64 - 1
    rows = [
        {"ticket": 1, "position_id": 77, "position_by_id": counter, "entry": "Out By"},
        {"ticket": 2, "position_by_id": counter, "entry": "Out By"},
    ]
    assert _history(rows, position_ticket=counter, detail=detail)["items"] == []
    missing, primary = _history(rows, detail=detail)["items"]
    assert "position_ticket" not in missing
    assert primary["position_ticket"] == 77
    assert missing["counter_position_ticket"] == primary["counter_position_ticket"] == counter
    assert account._trade_journal_position_key(rows[1]) is None


def test_open_and_pending_magic_filter_keeps_large_identifiers_exact():
    target = 2**53 + 1
    frame = _trade_rows_to_dataframe(
        [{"ticket": 1, "magic": target - 1}, {"ticket": 2, "magic": target}, {"ticket": 3}],
        pd_module=pd,
    )
    selected = _filter_trade_query_magic(frame, SimpleNamespace(magic=target))
    assert selected["ticket"].tolist() == [2]


def test_magic_filter_cannot_match_unattributed_rows_even_for_zero():
    frame = pd.DataFrame([{"ticket": 1}])
    assert _filter_trade_query_magic(frame, SimpleNamespace(magic=0)).empty
    assert len(_filter_trade_query_magic(frame, SimpleNamespace(magic=None))) == 1


@pytest.mark.parametrize("order, expected", [("asc", [1, 2, 3, 4]), ("desc", [2, 1, 4, 3])])
def test_history_cursor_handles_nonfinite_and_missing_clocks(order, expected):
    rows = [
        {"ticket": 1, "time_msc": float("inf")},
        {"ticket": 2, "time": None, "time_msc": 1_704_110_401_123},
        {"ticket": 3, "time": float("inf")},
        {"ticket": 4, "time": 0},
    ]
    cursor = None
    for ticket in expected:
        page = _history(rows, limit=1, order=order, cursor=cursor)
        item = page["items"][0]
        assert item["deal_ticket"] == ticket
        if ticket == 2:
            assert item["fill_time"] == "2024-01-01T12:00:01Z"
        cursor = page["pagination"].get("next_cursor")
    assert cursor is None


@pytest.mark.parametrize("other", [None, 2., True, "001", 0])
def test_history_refuses_ambiguous_ticket_pages(other):
    page = _history([{"ticket": 1}, {"ticket": other}], limit=1)
    assert page["error_code"] == "trade_pagination_ambiguous_tickets"


def test_history_cursor_preserves_adjacent_unsigned_tickets_above_int64():
    tickets = [2**64 - 1, 2**64 - 2, 2**63 + 1]
    rows = [{"ticket": ticket} for ticket in tickets]
    first = _history(rows, limit=2)
    last = _history(rows, limit=2, cursor=first["pagination"]["next_cursor"])
    assert [row["deal_ticket"] for row in first["items"] + last["items"]] == tickets


@pytest.mark.parametrize("invalid", [float("inf"), float("nan"), "bad", True])
def test_history_withholds_partial_net_when_cost_observation_is_invalid(invalid):
    rows = [
        {"ticket": 1, "entry": "In", "fee": 0},
        {"ticket": 2, "entry": "Out", "profit": 10, "commission": invalid},
        {"ticket": 3, "entry": "Out", "profit": 5},
    ]
    items = _history(rows)["items"]
    assert [row["net_pnl"] for row in items] == [5, None, 0]
    assert items[1]["invalid_money_fields"] == ["commission"]
    summary = _history(rows, detail="summary")["summary"]
    assert summary["net_pnl"] is None
    assert summary["deals_without_net_pnl"] == 1


def test_history_cost_only_entry_is_distinct_from_unobserved_exit_profit():
    rows = [{"ticket": 1, "entry": "In", "fee": -1}, {"ticket": 2, "entry": "Out", "fee": -1}]
    assert [row["net_pnl"] for row in _history(rows)["items"]] == [None, -1]
    assert _history(rows, detail="summary")["summary"]["net_pnl"] is None


def test_history_and_journal_net_before_rounding_individual_components():
    rows = [{"ticket": 1, "entry": "Out", "profit": 1.004, "fee": -0.006}]
    history = _history(rows)
    item = history["items"][0]
    assert item["profit"] == 1 and item["fee"] == -0.01
    assert item["net_pnl"] == 1
    assert _history(rows, detail="full")["items"][0]["net_pnl"] == 1
    assert _history(rows, detail="summary")["summary"]["net_pnl"] == 1
    with patch.object(account, "_run_trade_history_request", return_value=history):
        journal = account._run_trade_journal_request(TradeJournalAnalyzeRequest())
    assert journal["summary"]["net_pnl"] == 1
