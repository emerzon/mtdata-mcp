"""Pending orders of trade_place: entry prices, levels and when they end."""

from datetime import datetime, timezone

import pytest

from tests.trading._broker import Broker, codes, modify, place, preview

ORDERS = {
    "BUY_LIMIT": {"price": 1.095, "stop_loss": 1.09, "take_profit": 1.12},
    "SELL_LIMIT": {"price": 1.105, "stop_loss": 1.12, "take_profit": 1.09},
    "BUY_STOP": {"price": 1.105, "stop_loss": 1.09, "take_profit": 1.12},
    "SELL_STOP": {"price": 1.095, "stop_loss": 1.12, "take_profit": 1.09},
}
WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085}


@pytest.mark.parametrize("kind", ORDERS)
def test_an_accepted_order_waits_and_is_not_called_filled(broker, kind):
    answer = place(order_type=kind, **ORDERS[kind])
    (order,) = broker.orders
    assert (order.price_open, order.sl, order.tp) == tuple(ORDERS[kind].values())
    assert (answer["success"], answer["order"]) == (True, order.ticket)
    assert (answer["order_status"], answer["fill_status"], answer["price"]) == ("working", "not_filled", ORDERS[kind]["price"])
    assert not broker.book and not {"deal", "slippage_points"} & {name for name, value in answer.items() if value is not None}


@pytest.mark.parametrize("kind, price, words", [
    ("BUY_LIMIT", 1.10011, "not be above the ask 1.1001"), ("SELL_LIMIT", 1.09999, "not be below the bid 1.1"),
    ("BUY_STOP", 1.10009, "not be below the ask 1.1001"), ("SELL_STOP", 1.10001, "not be above the bid 1.1"),
    ("BUY_STOP_LIMIT", 1.10009, "not be below the ask 1.1001"),
])
def test_an_entry_on_the_wrong_side_of_the_market_is_refused(broker, kind, price, words):
    levels = ORDERS.get(kind) or {**ORDERS["BUY_STOP"], "stop_limit_price": 1.1}
    answer = place(order_type=kind, **{**levels, "price": price, "take_profit": None})
    assert answer["error_code"] == "invalid_pending_price" and f"price {price} must {words}" in answer["error"] and not broker.sent


@pytest.mark.parametrize("kind", ORDERS)
def test_an_entry_exactly_at_the_market_waits_for_the_next_quote(monkeypatch, kind):
    """Where brokers fill market orders at their own price, a limit at the ask is the way to cap it. It was refused."""
    price = 1.1001 if "BUY" in kind else 1.1
    for distance, taken in ((0, True), (10, False)):
        broker = Broker().add(trade_stops_level=distance).install(monkeypatch)
        for call in (preview, place):
            answer = call(order_type=kind, **{**ORDERS[kind], "price": price})
            assert answer["success"] is taken, answer
        assert len(broker.orders) == taken
    assert f"price {price} must be " in answer["error"] and answer["error_code"] == "invalid_pending_price"


@pytest.mark.parametrize("change", [False, True])
@pytest.mark.parametrize("kind, before, bid, words", [
    ("BUY_LIMIT", 1.093, 1.0948, "The ask is 1.0949 now and has reached price 1.095."),
    ("SELL_LIMIT", 1.107, 1.1052, "The bid is 1.1052 now and has reached price 1.105."),
    ("BUY_STOP", 1.107, 1.1052, "The ask is 1.1053 now and has reached price 1.105."),
    ("SELL_STOP", 1.093, 1.0948, "The bid is 1.0948 now and has reached price 1.095."),
])
def test_an_entry_that_the_market_has_reached_by_now_is_named_with_the_quote(broker, kind, before, bid, words, change):
    """'The price is not allowed', for a limit at the ask, which had moved on in the last instant."""
    ticket = place(order_type=kind, **{**ORDERS[kind], "price": before})["ticket"] if change else None
    broker.meanwhile(lambda: broker.quote(bid, round(bid + 0.0001, 5)))
    answer = modify(ticket, price=ORDERS[kind]["price"]) if change else place(order_type=kind, **ORDERS[kind])
    assert answer["error_code"] == "invalid_price" and words in answer["error"], answer


@pytest.mark.parametrize("kind, wrong, code", [
    ("BUY_LIMIT", {"stop_loss": 1.1}, "invalid_stop_loss"), ("BUY_LIMIT", {"take_profit": 1.09}, "invalid_take_profit"),
    ("SELL_LIMIT", {"stop_loss": 1.1}, "invalid_stop_loss"), ("SELL_LIMIT", {"take_profit": 1.11}, "invalid_take_profit"),
])
def test_levels_are_measured_from_the_entry(broker, kind, wrong, code):
    answer = place(order_type=kind, **{**ORDERS[kind], **wrong})
    assert answer["error_code"] == code and f"entry price {ORDERS[kind]['price']}" in answer["error"]


@pytest.mark.parametrize("kind", ORDERS)
def test_margin_is_that_of_the_position_after_the_fill(broker, kind):
    shown = preview(order_type=kind, **ORDERS[kind])
    assert shown["margin_required"] == pytest.approx(0.1 * 100_000 * ORDERS[kind]["price"] / broker.leverage)


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_a_price_that_is_none_is_refused(broker, price):
    assert place(order_type="BUY_LIMIT", price=price, stop_loss=1.085)["error_code"] == "invalid_pending_price"
    assert not broker.sent


def test_a_missing_price_needs_no_terminal():
    assert place(order_type="BUY_LIMIT", stop_loss=1.085)["error_code"] == "invalid_pending_price"


def test_a_stop_limit_order_sends_both_prices(broker):
    order = {"order_type": "BUY_STOP_LIMIT", "price": 1.105, "stop_loss": 1.09, "take_profit": 1.12}
    assert place(**order)["error_code"] == "invalid_stop_limit_price"
    assert "must not be above price 1.105" in place(**order, stop_limit_price=1.106)["error"]
    shown = preview(**order, stop_limit_price=1.103)
    assert (shown["price"], shown["stop_limit_price"], shown["sl_distance_pips"]) == (1.105, 1.103, 130)
    assert place(**order, stop_limit_price=1.103)["success"] is True
    assert (broker.sent[0]["price"], broker.sent[0]["stoplimit"]) == (1.105, 1.103)


def test_an_old_quote_is_only_a_warning(monkeypatch):
    """The preview refused what the live order did. A broker judges a pending order by its own prices."""
    broker = Broker("2026-12-19 12:00").add(last_quote="2026-12-18 21:59").install(monkeypatch)
    for answer in (preview(**WAITING), place(**WAITING)):
        assert answer["success"] is True and "market_closed_weekend" in codes(answer)
    assert len(broker.orders) == 1


@pytest.mark.parametrize("expiration, ends", [
    (None, None), ("GTC", None), ("2 hours", "2026-12-22 16:00:00"), ("90 min", "2026-12-22 15:30:00"),
    ("1 hour 30 minutes", "2026-12-22 15:30:00"), ("2026-12-23 09:00", "2026-12-23 14:00:00"),
    ("2026-12-23T09:00:00Z", "2026-12-23 09:00:00"), ("18:00 UTC", "2026-12-22 18:00:00"), (1798459200, "2026-12-28 12:00:00"),
    *((text, "2027-01-01 05:00:00") for text in ("2026-12-31", "12/31/2026", "31.12.2026", "Dec 31 2026", "2026/12/31")),
    *((text, "2027-01-06 05:00:00") for text in ("05.01.2027", "5.1.2027", "01/05/2027", "2027.01.05", "5 Jan 2027")),
    ("05.01.2027 18:00", "2027-01-05 23:00:00"), ("January 2027", "2027-02-01 05:00:00"),
    ("in 1 month", "2027-01-23 05:00:00"), ("a month from now", "2027-01-23 05:00:00"), ("Q1 2027", "2027-04-01 04:00:00"),
    ("friday", "2026-12-26 05:00:00"), ("tomorrow", "2026-12-24 05:00:00"), ("tomorrow 17:00", "2026-12-23 22:00:00"),
    ("eod", "2026-12-23 05:00:00"), ("end of day", "2026-12-23 05:00:00"),
])
def test_a_date_lasts_until_its_end_in_every_spelling(broker, monkeypatch, expiration, ends):
    """'2026-12-31' lasted until the end of that day, and '12/31/2026' or 'friday' only until its start."""
    from mtdata.bootstrap.settings import mt5_config

    monkeypatch.setattr(mt5_config, "client_tz_name", "America/New_York")
    answer = place(**WAITING, expiration=expiration)
    assert answer["success"] is True, answer
    assert answer["expiration"] == (ends.replace(" ", "T") + "Z" if ends else "GTC")
    assert broker.sent[0]["type_time"] == (broker.ORDER_TIME_SPECIFIED if ends else broker.ORDER_TIME_GTC)
    assert "requested_expiration" not in answer


@pytest.mark.parametrize("second", [0, 0.4, 29, 58.9, 59.5])
@pytest.mark.parametrize("expiration, least", [("1 minute", 60), ("90 seconds", 90), ("2 hours", 7200)])
def test_an_end_lies_at_the_next_full_minute_that_the_broker_takes(broker, expiration, least, second):
    """The broker cuts the seconds, so '1 minute' was refused in every second, although the preview had said yes."""
    broker.now += second
    shown, answer = preview(**WAITING, expiration=expiration), place(**WAITING, expiration=expiration)
    assert shown["preview_ok"] is answer["success"] is True, answer
    ends = broker.orders[0].time_expiration
    assert shown["expiration"] == answer["expiration"] == (
        f"{datetime.fromtimestamp(ends, timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    )
    # The quotes show mtdata the present, and those of the made-up terminal have whole seconds.
    assert ends % 60 == 0 and least - 1 < ends - broker.now <= least + 61


@pytest.mark.parametrize("expiration", ["10 s", "30 seconds", "2026-12-22T14:01:00Z", 1797948060, "today"])
def test_an_end_that_is_too_soon_for_the_broker_is_refused_with_the_earliest(broker, expiration):
    broker.now += 5 if expiration != "today" else 35_960  # A minute before midnight, less five seconds.
    earliest = "2026-12-22T14:02:00Z" if expiration != "today" else "2026-12-23T00:01:00Z"
    for answer in (preview(**WAITING, expiration=expiration), place(**WAITING, expiration=expiration)):
        assert answer["error_code"] == "invalid_pending_expiration" and not broker.sent
        assert answer["error"] == f"Brokers end orders at full minutes, at least one minute ahead. The earliest is {earliest}."


def test_an_end_that_the_broker_refuses_all_the_same_is_explained(broker):
    """The advice was DAY, which trade_modify refused."""
    broker.refuses = lambda _request: broker.TRADE_RETCODE_INVALID_EXPIRATION
    answer = place(**WAITING, expiration="5 minutes")
    assert answer["error_code"] == "expiration_not_allowed" and "at least one minute ahead" in answer["remediation"]


def test_an_order_for_the_day_says_when_the_day_ends(broker):
    """No answer said that, and the lists showed an end before the order was placed."""
    for answer in (preview(**WAITING, expiration="DAY"), place(**WAITING, expiration="DAY")):
        assert answer["expiration_policy"] == "day"
        assert (answer["expiration"], answer["expiration_broker_time"]) == (
            "2026-12-22T22:00:00Z", "2026-12-23T00:00:00+02:00",
        )
    broker.wait(8 * 3600 - 1)
    assert len(broker.orders) == 1
    broker.wait(1)
    assert not broker.orders


@pytest.mark.parametrize("expiration", ["2020-01-01", "2027-13-01", "gibberish", "-5", "nan", 0, "now"])
def test_an_expiration_that_makes_no_sense_never_becomes_an_order_without_one(broker, expiration):
    for answer in (preview(**WAITING, expiration=expiration), place(**WAITING, expiration=expiration)):
        assert answer["error_code"] == "invalid_pending_expiration"
    assert not broker.sent


@pytest.mark.parametrize("allowed, expiration, sent", [
    (15, "DAY", "ORDER_TIME_DAY"), (2, None, "ORDER_TIME_DAY"), (2, "GTC", None), (2, "2 hours", None),
    (1, "2 hours", None), (8, "2026-12-31", "ORDER_TIME_SPECIFIED_DAY"), (4, "2026-12-31", "ORDER_TIME_SPECIFIED"),
])
def test_only_expirations_that_the_symbol_allows_are_sent(monkeypatch, allowed, expiration, sent):
    """A symbol that takes only day orders could not be used at all, and the preview called every order fine."""
    broker = Broker().add(expiration_mode=allowed).install(monkeypatch)
    shown, done = preview(**WAITING, expiration=expiration), place(**WAITING, expiration=expiration)
    assert shown["preview_ok"] is done["success"] is bool(sent)
    if sent:
        assert broker.sent[0]["type_time"] == getattr(broker, sent)
    else:
        assert done["error_code"] == "expiration_not_allowed" and "It allows" in done["remediation"]
    assert ("order_ends_today" in codes(done)) is (allowed == 2 and expiration is None)


@pytest.mark.parametrize("zone", ["America/Chicago", "Asia/Tokyo"])
def test_a_broker_that_ends_orders_with_a_date_gets_the_date_as_written(monkeypatch, zone):
    """The end of the day in Chicago is the next morning at the broker, so the order lasted for another day."""
    from mtdata.bootstrap.settings import mt5_config

    broker = Broker().add(expiration_mode=8).install(monkeypatch)
    monkeypatch.setattr(mt5_config, "client_tz_name", zone)
    answer = place(**WAITING, expiration="2026-12-31")
    assert answer["expiration_broker_time"] == "2027-01-01T00:00:00+02:00"
    assert answer["expiration"] == "2026-12-31T22:00:00Z"
    assert modify(answer["order"], price=1.091)["success"] is True
    assert {request["type_time"] for request in broker.sent} == {broker.ORDER_TIME_SPECIFIED_DAY}
    # The broker keeps only the date, and shows the start of that day.
    assert {str(datetime.fromtimestamp(request["expiration"], timezone.utc).date()) for request in broker.sent} == {"2026-12-31"}


def test_a_day_that_is_over_at_the_broker_is_refused(monkeypatch):
    from mtdata.bootstrap.settings import mt5_config

    broker = Broker("2026-12-22 23:00").add(expiration_mode=8).install(monkeypatch)
    monkeypatch.setattr(mt5_config, "client_tz_name", "America/Chicago")
    answer = place(**WAITING, expiration="today")
    assert answer["error_code"] == "invalid_pending_expiration" and "already ended on the clock of the broker" in answer["error"]
    assert not broker.sent


def test_an_assumed_clock_is_named_with_both_times(monkeypatch):
    """At the weekend nothing shows which clock the terminal keeps. The order could end hours off without a word."""
    broker = Broker("2026-12-22 14:00").add(last_quote="2026-12-21 20:00").install(monkeypatch)
    answer = place(**WAITING, expiration="2026-12-28 12:00Z")
    (warning,) = [row["message"] for row in answer["warnings"] if "code" in row and row["code"] == "expiration_clock_assumed"]
    assert "2026-12-28T12:00:00Z" in warning and "2026-12-28T14:00:00Z if it keeps UTC" in warning
    assert broker.orders[0].time_expiration == 1798459200


def test_a_broker_that_takes_only_so_many_orders(broker, monkeypatch):
    full = broker.account_info
    monkeypatch.setattr(broker, "account_info", lambda: type(full())(**{**vars(full()), "limit_orders": 1}))
    assert place(**WAITING)["success"] is True
    assert place(**WAITING)["error_code"] == preview(**WAITING)["error_code"] == "too_many_pending_orders"
