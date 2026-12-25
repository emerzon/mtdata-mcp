"""Which strategy a past trade belongs to, and its costs, if the position was opened before the period."""

import pytest

from tests.trading._broker import history


@pytest.fixture
def broker(broker):
    broker.commission = 5.0
    broker.traded("2026-12-20 12:00", -200.0, opened="2026-12-11 12:00", magic=77, exit_magic=0, volume=0.7)
    broker.lookups.clear()
    return broker


def test_a_position_that_was_opened_before_the_period_keeps_its_strategy(broker):
    """Closed by hand, it counted as a manual trade, and there were 'no deals found with magic 77'."""
    (row,) = history(magic=77, detail="full")["items"]
    assert (row["profit"], row["deal_magic"], row["attributed_magic"]) == (-200.0, 0, 77)
    assert history(magic=0)["items"] == []
    assert len(history()["items"]) == 1  # The deal that opened it is not in the period.


def test_only_positions_without_their_opening_are_looked_up(broker):
    late = [row.position_id for row in broker.deals]
    broker.traded("2026-12-21 12:00", 10.0, magic=77)
    history()
    assert broker.lookups == [None, late[0]]


def test_many_positions_are_looked_up_with_one_read_of_the_history(broker):
    for number in range(50):
        broker.traded("2026-12-21 12:00", 1.0, opened="2026-12-01 12:00", magic=77, exit_magic=0)
    answer = history(magic=77, limit=500)
    assert len(answer["items"]) == 51 and broker.lookups == [None, None]


def test_deals_after_the_period_do_not_count(broker):
    ticket = broker.traded("2026-12-20 18:00", 1.0, 2.0, opened="2026-12-11 12:00", magic=77, exit_magic=0)
    last = broker.deals[-1]
    broker.deals[-1] = last._replace(time=last.time + 86_400, time_msc=last.time_msc + 86_400_000)
    rows = history(position_ticket=ticket, start="2026-12-20", end="2026-12-20")["items"]
    assert [row["profit"] for row in rows] == [1.0]


def test_a_failed_look_up_costs_only_the_strategy(broker, monkeypatch):
    read = broker.history_deals_get
    monkeypatch.setattr(broker, "history_deals_get", lambda *window, **selector: None if selector else read(*window))
    (row,) = history(detail="full")["items"]
    assert (row["attributed_magic"], row["attribution_method"]) == (0, "deal_magic")
