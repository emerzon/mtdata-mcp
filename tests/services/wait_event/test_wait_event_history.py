from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from mtdata.core.data.wait_events import account, loop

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


def test_fill_filters_and_result_use_explicit_order_and_position_identifiers():
    deal = {"ticket": 31, "order_ticket": 42, "position_ticket": 53, "entry": 0, "volume": 1}
    spec = {"type": "order_filled", "order_ticket": 42, "position_ticket": 53}
    result = account._evaluate_order_filled_event(spec, {"history_deals": [deal]}, gateway=GATEWAY)
    for field in ("order_ticket", "position_ticket"):
        assert result["observed"][field] == spec[field]
        assert not account._matches_account_filters(deal, {**spec, field: 31}, gateway=GATEWAY)
    assert not account._matches_account_filters(
        {"ticket": 31, "order": 3.5}, {"type": "order_filled", "order_ticket": 31}, gateway=GATEWAY,
    )


@pytest.mark.parametrize("event,row,unrelated", [
    ("position_closed", {"entry": 1}, "position_ticket"),
    ("position_opened", {}, "order_ticket"),
    ("order_created", {}, "position_ticket"),
    ("order_cancelled", {"position_by_id": 31}, "position_ticket"),
])
def test_generic_tickets_do_not_match_unrelated_account_filters(event, row, unrelated):
    row = {"ticket": 31, **row}
    assert not account._matches_account_filters(row, {"type": event, unrelated: 31}, gateway=GATEWAY)
    assert account._format_account_match(event, row, gateway=GATEWAY)["observed"][unrelated] is None


def test_history_order_setup_precision_does_not_override_completion_time():
    order = {"time_done_msc": 0, "time_done": 30, "time_setup_msc": 15123}
    assert account._row_event_time_millis(order) == 30000
    assert account._row_time_iso(order) == "1970-01-01T00:00:30Z"
    created = account._format_account_match("order_created", order, gateway=GATEWAY)
    assert created["observed"]["time_utc"] == "1970-01-01T00:00:15.123000Z"
    order["time_done_msc"] = 30123
    assert account._collect_new_account_history_rows(
        fetch_impl=lambda *args: [order], started_at_utc=datetime.fromtimestamp(10, tz=timezone.utc),
        observed_at_utc=datetime.fromtimestamp(30.1229, tz=timezone.utc), state={}, row_kind="order", label="orders",
    ) == []


@pytest.mark.parametrize("value", [False, 0, -1, float("nan"), 2**64 - 1])
def test_invalid_history_timestamps_never_turn_into_1970_events(value):
    row = {"time_msc": value, "time": value}
    assert account._row_time_iso(row) is None
    assert account._row_event_time_millis(row) is None


def test_history_respects_poll_bounds_and_accepts_late_rows_in_the_overlap_once():
    started = datetime.fromtimestamp(100.3, tz=timezone.utc)
    rows = [{"ticket": 1, "time_msc": 100701}]
    args = dict(fetch_impl=lambda *args: rows, started_at_utc=started, row_kind="deal", label="deals")
    state = account._seed_account_history_state(**args)

    def poll(epoch):
        result = account._collect_new_account_history_rows(
            **args, observed_at_utc=datetime.fromtimestamp(epoch, tz=timezone.utc), state=state,
        )
        return [row["ticket"] for row in result]

    rows.extend([{"ticket": 2, "time": 0}, {"ticket": 3, "time": 100.2}])
    assert poll(100.7009) == []
    rows.extend([{"ticket": 5, "time_msc": 100600}, {"ticket": 4, "time_msc": 100600}])
    assert poll(100.8) == [4, 5, 1]
    assert poll(100.9) == []


def test_coarse_rows_are_compared_to_the_startup_watermark_as_a_batch():
    start = datetime.fromtimestamp(100.4, tz=timezone.utc)
    rows = [{"ticket": 10, "time": 100}]
    args = dict(fetch_impl=lambda *args: rows, started_at_utc=start, row_kind="deal", label="deals")
    state = account._seed_account_history_state(**args)
    rows[:] = [{"ticket": ticket, "time": 100} for ticket in (14, 9, 12)]
    rows.append({"ticket": 15})
    result = account._collect_new_account_history_rows(
        **args, state=state, observed_at_utc=start, require_timestamp=True,
    )
    assert [row["ticket"] for row in result] == [12, 14]


@pytest.mark.parametrize("setup,existing", [(99, False), (None, False), (100, True)])
def test_order_completion_cannot_replay_a_placement(setup, existing):
    row = {"ticket": 5, "time_setup": setup, "time_done": 101, "state": 4}
    snapshot = {
        "started_at_utc": datetime.fromtimestamp(100, tz=timezone.utc),
        "observed_at_utc": datetime.fromtimestamp(101, tz=timezone.utc),
        "baseline": {"orders": [{"ticket": 5}] if existing else []},
        "history_orders": [row],
    }
    result = loop._evaluate_watch_events(
        watch_for=[{"type": "order_created"}, {"type": "order_cancelled"}], snapshot=snapshot, gateway=GATEWAY,
    )
    assert result["type"] == "order_cancelled"
    assert result["observed"]["time_utc"] == "1970-01-01T00:01:41Z"


def test_interleaved_orders_match_the_first_completion_and_filter_the_completing_deal():
    snapshot = {
        "baseline": {"orders": [{"ticket": order, "volume_initial": 1} for order in (7, 8)]},
        "history_deals": [
            {"ticket": 1, "order": 7, "position_id": 41, "entry": 0, "volume": 0.5},
            {"ticket": 2, "order": 8, "position_id": 42, "entry": 0, "volume": 1},
            {"ticket": 3, "order": 7, "position_id": 43, "entry": 0, "volume": 0.5},
        ],
    }
    account._update_order_filled_snapshot_state(snapshot=snapshot, history_state={}, gateway=GATEWAY)
    spec = {"type": "order_filled"}
    assert account._evaluate_order_filled_event(spec, snapshot, gateway=GATEWAY)["observed"]["ticket"] == 2
    spec["position_ticket"] = 41
    assert account._evaluate_order_filled_event(spec, snapshot, gateway=GATEWAY) is None


def test_replayed_deal_with_refined_timestamp_is_not_a_second_fill():
    start = datetime.fromtimestamp(100, tz=timezone.utc)
    rows = [{"ticket": 31, "time": 100, "entry": 0, "volume": 0.5}]
    args = dict(fetch_impl=lambda *args: rows, started_at_utc=start, row_kind="deal", label="deals")
    state = account._seed_account_history_state(**args)
    rows[0].update(time_msc=100125, type="buy")
    assert account._collect_new_account_history_rows(
        **args, state=state, observed_at_utc=datetime.fromtimestamp(101, tz=timezone.utc),
    ) == []
