"""What trade_get_open, trade_get_pending and trade_session_context show of each position and order."""

import pytest

from tests._terminal import utc
from tests.core._terminal import json_answer, text_answer
from tests.trading._broker import BUY, SELL, Broker, close, place

MINUTE, DAY = 60, 86_400
OPENED = "2026-12-22T14:00:00Z"


def rows(tool="trade_get_open", **request):
    return json_answer(tool, **request)["items"]


# --- times and order


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_a_partial_close_does_not_change_when_a_position_was_opened(broker, detail):
    """After a partial close, a position that is days old looked as if it had just been opened."""
    ticket = broker.open(BUY, 1.0)
    (row,) = rows(detail=detail)
    assert row["open_time"] == OPENED and "last_volume_change" not in row and "time" not in row
    broker.now += 2 * DAY
    close(ticket=ticket, volume=0.5)
    (row,) = rows(detail=detail)
    assert (row["open_time"], row["last_volume_change"], row["volume"]) == (OPENED, "2026-12-24T14:00:00Z", 0.5)


def test_only_the_position_that_changed_has_a_time_of_change(broker):
    changed, other = broker.open(BUY, 1.0), broker.open(BUY, 1.0)
    broker.now += MINUTE
    close(ticket=changed, volume=0.5)
    assert {row["ticket"]: row["last_volume_change"] for row in rows()} == {changed: "2026-12-22T14:01:00Z", other: None}


def test_an_order_shows_when_it_was_placed(broker):
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)
    broker.now += DAY
    (row,) = rows("trade_get_pending")
    assert row["placed_time"] == OPENED and "time" not in row


@pytest.mark.parametrize("now, expiration, end", [
    ("2026-12-24 04:15", "DAY", "2026-12-24T22:00:00Z"), ("2026-12-24 22:30", "DAY", "2026-12-25T22:00:00Z"),
    ("2026-12-24 04:15", "2026-12-27", "2026-12-27T22:00:00Z"), ("2026-12-24 04:15", "2 hours", "2026-12-24T06:15:00Z"),
])
def test_an_order_for_the_day_ends_after_it_was_placed(monkeypatch, now, expiration, end):
    """MetaTrader stores the start of the day, so the order seemed to have ended before it was placed."""
    days = 15 if expiration != "2026-12-27" else 8  # a broker that knows only dates
    broker = Broker(now).add(expiration_mode=days).install(monkeypatch)
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08, expiration=expiration)
    (row,) = rows("trade_get_pending")
    assert row["expiration"] == end
    assert json_answer("trade_session_context", symbol="EURUSD")["pending_orders"][0]["expiration"] == end
    broker.wait(utc(end[:-1]) - broker.now - 1)
    assert len(rows("trade_get_pending")) == 1
    broker.wait(2)
    assert not broker.orders  # The made-up broker has ended it then.


@pytest.mark.parametrize("now, end", [
    ("2026-03-07 23:00", "2026-03-08T21:00:00Z"), ("2026-10-31 23:00", "2026-11-01T22:00:00Z"),
])
def test_a_day_on_which_the_clock_of_the_broker_changes_has_23_or_25_hours(broker, now, end):
    broker.now = utc(now)
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08, expiration="DAY")
    assert rows("trade_get_pending")[0]["expiration"] == end


@pytest.mark.parametrize("kind, shown", [("GTC", "GTC"), ("DAY", "DAY")])
def test_an_order_without_a_stored_end_shows_its_kind(broker, kind, shown):
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)
    broker.orders[0] = broker.orders[0]._replace(type_time=getattr(broker, f"ORDER_TIME_{kind}"), time_expiration=0)
    assert rows("trade_get_pending")[0]["expiration"] == shown


def test_positions_come_in_the_order_in_which_they_were_opened(broker):
    tickets = []
    for _ in range(4):
        tickets.append(broker.open(BUY, 0.1))
        broker.now += MINUTE
    close(ticket=tickets[0], volume=0.05)
    broker.positions.reverse()
    assert [row["ticket"] for row in rows()] == tickets
    assert [row["ticket"] for row in rows(limit=2)] == tickets[2:]


def test_no_position_is_missing_when_its_volume_changes_between_two_pages(broker):
    """It moved to the newest end, behind the reader, and total_count still counted it."""
    tickets = []
    for _ in range(6):
        tickets.append(broker.open(BUY, 0.1))
        broker.now += MINUTE
    seen, cursor = [], None
    while True:
        page = json_answer("trade_get_open", limit=2, **({"cursor": cursor} if cursor else {}))
        seen += [row["ticket"] for row in page["items"]]
        if not page["pagination"]["has_more"]:
            break
        cursor = page["pagination"]["next_cursor"]
        close(ticket=tickets[0], volume=0.01)
    assert sorted(seen) == tickets


def test_the_lists_are_read_without_touching_the_symbol(broker):
    """Reading them switched the symbol on, and waited for the downloads of other tools to do so."""
    broker.open(BUY, 0.1)
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)
    broker.symbols["EURUSD"].visible = False
    assert len(rows(symbol="EURUSD")) == len(rows("trade_get_pending", symbol="EURUSD")) == 1
    assert broker.symbols["EURUSD"].visible is False


@pytest.mark.parametrize("tool", ["trade_get_open", "trade_get_pending", "trade_history"])
def test_the_full_answer_says_what_showed_the_clock_of_the_broker(broker, tool):
    assert json_answer(tool, detail="full")["clock_basis"] == "quotes"
    assert "clock_basis" not in json_answer(tool)


# --- protection


def test_every_page_counts_the_positions_without_a_stop_of_all_pages(broker):
    """The first page said nothing, although ten older positions had no stop."""
    for number in range(60):
        broker.open(BUY, 0.01, sl=1.09 if number >= 10 else 0.0, tp=1.2)
        broker.now += MINUTE
    first = json_answer("trade_get_open")
    second = json_answer("trade_get_open", cursor=first["pagination"]["next_cursor"])
    assert (len(first["items"]), len(second["items"])) == (50, 10)
    for page in (first, second):
        assert (page["protection_summary"]["positions"], page["protection_summary"]["positions_without_stop_loss"]) == (60, 10)
        assert page["protection_warning"].startswith("10 of 60 positions have no stop loss, so nothing limits their loss: 1001, 1002,")
        assert page["protection_warning"].endswith(" 1010.")  # They are on the second page.


@pytest.mark.parametrize("stops, warning", [
    ([1.09, 1.09], None), ([1.09, 0.0], "Position 1002 has no stop loss, so nothing limits its loss."),
    ([0.0] * 12, "12 of 12 positions have no stop loss, so nothing limits their loss: 1001, 1002, 1003, 1004, 1005, 1006, "
                 "1007, 1008, 1009, 1010 and 2 more."),
])
def test_positions_without_a_stop_are_named_before_the_rows(broker, stops, warning):
    """'2 of 2 are missing a stop-loss, take-profit, or both', at the end and without a ticket, also if both had a stop."""
    for stop in stops:
        broker.open(BUY, 0.1, sl=stop)
    answer = json_answer("trade_get_open")
    assert answer.get("protection_warning") == warning and answer["protection_summary"]["positions_without_take_profit"] == len(stops)
    text, session = text_answer("trade_get_open"), text_answer("trade_session_context", symbol="EURUSD")
    if warning:
        assert text.splitlines()[1] == f"protection_warning: {warning}" or f'"{warning}"' in text.splitlines()[1]
        assert session.index(warning[:20]) < session.index("open_positions[")
    else:
        assert "protection_warning" not in text + session


# --- columns


def test_rows_leave_out_what_is_the_same_everywhere(broker):
    """25 columns for each position, half of them constant."""
    broker.open(BUY, 1.0, sl=1.09, tp=1.2)
    answer = json_answer("trade_get_open")
    assert list(answer["items"][0]) == [
        "ticket", "symbol", "open_time", "side", "volume", "contract_units", "notional_account", "entry_price", "sl", "tp",
        "price_current", "swap", "profit", "net_profit", "magic", "comment",
    ]
    assert list(answer["units"]) == ["volume", "profit", "net_profit", "swap", "notional_account"]
    (full,) = rows(detail="full")
    assert {"position_identifier", "contract_size", "notional_account_currency", "quote_time"} <= set(full)


@pytest.mark.parametrize("quote, columns", [
    ({"last_quote": "2026-12-22 13:00"}, {"quote_time": "2026-12-22T13:00:00Z", "quote_stale": True}),
    ({"spread": -10}, {"quote_time": OPENED, "spread_quality": "inverted"}),
])
def test_rows_describe_a_quote_that_is_not_good_for_an_order(monkeypatch, quote, columns):
    Broker().add(**quote).install(monkeypatch).open(BUY, 1.0)
    (row,) = rows()
    extra = {name: row[name] for name in list(row)[list(row).index("comment") + 1:]}
    assert extra.pop("quote_age_seconds") == pytest.approx(3_600 if "last_quote" in quote else 0, abs=5)
    assert extra == columns


def test_the_lasting_number_of_a_position_is_shown_once_it_differs(broker):
    old = broker.open(BUY, 1.0)
    assert "position_identifier" not in rows()[0]
    new = broker.reopen(old)
    assert [(row["ticket"], row["position_identifier"]) for row in rows()] == [(new, old)]


@pytest.mark.parametrize("field, value", [("open_time", OPENED), ("side", "SELL"), ("entry_price", 1.101)])
def test_the_session_context_says_which_way_a_position_goes(broker, field, value):
    """Its rows had no side and no entry price, because it looked for them under old names."""
    broker.open(SELL, 0.5, 1.101)
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)
    answer = json_answer("trade_session_context", symbol="EURUSD")
    assert answer["open_positions"][0][field] == value
    assert {"placed_time", "side", "order_type", "trigger_price"} <= set(answer["pending_orders"][0])
