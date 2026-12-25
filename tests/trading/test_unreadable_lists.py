"""A list of positions or orders that cannot be read is no empty list. An agent that believes so stops managing its trades."""

import pytest

from tests.trading._broker import BUY, close, modify, place

LISTS = {"positions_get": "positions_snapshot_unavailable", "orders_get": "orders_snapshot_unavailable"}


def unreadable(broker, monkeypatch, name, failure=None, times=10**6):
    """Let the next reads of a list fail: without a word, or with an exception."""
    known, left = getattr(broker, name), [times]

    def read(**filters):
        if left[0] <= 0:
            return known(**filters)
        left[0] -= 1
        if failure:
            raise failure
        return None

    monkeypatch.setattr(broker, name, read)


@pytest.fixture
def position(broker):
    return broker.open(BUY, 0.1, sl=1.09)


@pytest.fixture
def order(broker):
    return place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"]


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_stop_is_not_said_to_belong_to_no_position(broker, position, monkeypatch, dry_run):
    """The answer was 'not found as position or pending order', while the position was open."""
    unreadable(broker, monkeypatch, "positions_get")
    answer = modify(position, stop_loss=1.095, dry_run=dry_run)
    assert (answer["success"], answer["error_code"], broker.sent) == (False, "positions_snapshot_unavailable", [])


@pytest.mark.parametrize("change", [{"price": 1.085}, {"stop_loss": 1.075}])
def test_a_waiting_order_is_not_said_to_be_gone(broker, order, monkeypatch, change):
    broker.sent.clear()
    unreadable(broker, monkeypatch, "orders_get")
    answer = modify(order, **change)
    assert (answer["error_code"], broker.sent) == ("orders_snapshot_unavailable", [])


def test_a_waiting_order_can_be_changed_while_the_positions_cannot_be_read(broker, order, monkeypatch):
    unreadable(broker, monkeypatch, "positions_get")
    assert modify(order, stop_loss=1.075)["success"] is True and broker.orders[0].sl == 1.075


@pytest.mark.parametrize("change", [{"stop_loss": 1.09}, {"price": 1.09}])
def test_a_ticket_is_only_unknown_if_everything_was_read(broker, change):
    answer = modify(4711, **change)
    assert (answer["error_code"], answer["checked_scopes"]) == (
        "ticket_not_found", ["positions", "pending_orders", "history"],
    )
    assert "trade_get_open or trade_get_pending" in answer["remediation"]


@pytest.mark.parametrize("name", LISTS)
def test_the_answer_gives_the_reason(broker, position, order, monkeypatch, name):
    """The user read 'Unable to read', and not which setting was missing."""
    unreadable(broker, monkeypatch, name, RuntimeError("MT5_SERVER_TZ is missing."))
    for answer in (
        close(ticket=position if name == "positions_get" else order, target="positions" if name == "positions_get" else "pending"),
        close(ticket=position if name == "positions_get" else order, target="positions" if name == "positions_get" else "pending",
              dry_run=True),
        modify(position if name == "positions_get" else order, stop_loss=1.07),
    ):
        assert answer["error_code"] == LISTS[name] and "MT5_SERVER_TZ is missing." in answer["error"]


def test_a_single_failed_read_is_repeated(broker, position, order, monkeypatch):
    unreadable(broker, monkeypatch, "positions_get", times=2)
    assert modify(position, stop_loss=1.095)["success"] is True
    unreadable(broker, monkeypatch, "orders_get", times=2)
    assert close(ticket=order, target="pending")["success"] is True


def test_a_position_is_found_by_its_lasting_identifier_when_its_stop_is_moved(broker, position):
    broker._change(position, ticket=60001)
    assert modify(position, stop_loss=1.095)["success"] is True
    assert broker.sent[0]["position"] == 60001 and broker.book[0][2] == 1.095


@pytest.mark.parametrize("target, name", [("positions", "positions_get"), ("pending", "orders_get"), ("all_exposure", "positions_get")])
@pytest.mark.parametrize("dry_run", [True, False])
def test_an_account_that_cannot_be_read_is_not_called_empty(broker, position, monkeypatch, target, name, dry_run):
    unreadable(broker, monkeypatch, name)
    answer = close(close_all=True, target=target, dry_run=dry_run, confirm_close_all=True)
    assert (answer["success"], answer["error_code"], broker.sent) == (False, LISTS[name], [])
    assert "last_error" not in answer  # It says "Success".


def test_a_position_that_cannot_be_read_right_before_the_send_stays_open(broker, position, monkeypatch):
    known, reads = broker.positions_get, []

    def only_the_first_read_works(**filters):
        reads.append(filters)
        return known(**filters) if len(reads) == 1 else None

    monkeypatch.setattr(broker, "positions_get", only_the_first_read_works)
    answer = close(ticket=position)
    assert (answer["error_code"], answer["result"], broker.sent) == ("positions_snapshot_unavailable", "not_closed", [])


def test_a_ticket_that_is_listed_twice_is_not_acted_on(broker, position):
    broker.positions.append(broker.positions[0]._replace(type=1))
    for answer in (close(ticket=position), modify(position, stop_loss=1.095)):
        assert (answer["success"], answer["error_code"]) == (False, "positions_snapshot_unavailable")
        assert "twice" in answer["error"]
    assert not broker.sent
