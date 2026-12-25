"""Market orders, pending orders, stops and targets are measured against different prices, and never mixed."""

from __future__ import annotations

import pytest

from tests.trading._broker import history

from ._desk import BUY, SELL, SL, SO, TP, report, rows_of

BUY_LIMIT, SELL_STOP = 2, 5


def _kinds(answer):
    return rows_of(answer, "slippage", "kind")


def test_a_stop_is_measured_against_its_level(desk):
    """The old report compared it with the quote at that moment, so that a fill far beyond the stop looked perfect."""
    desk.quote_every(1, 60, 1.0995, 1.0996)
    for seconds in range(10, 50):
        desk.fill_at(seconds, 1.0995, SELL, entry=1, reason=SL, asked=1.1, comment="[sl 1.10000]")
        desk.fill_at(seconds, 1.0996, BUY)

    kinds = _kinds(report())

    assert (kinds["stop"]["fills"], kinds["market"]["fills"]) == (40, 40)
    assert kinds["stop"]["mean_bps"] == pytest.approx(4.55, abs=0.01)
    assert kinds["market"]["mean_bps"] == 0


@pytest.mark.parametrize("asked, comment", [(1.1, ""), (0.0, "[sl 1.10000]")])
def test_the_level_stands_in_the_order_or_in_the_comment(desk, asked, comment):
    desk.quote_every(1, 20, 1.0999).fill_at(10, 1.0999, SELL, entry=1, reason=SL, asked=asked, comment=comment)

    fill, = report(detail="full")["items"]

    assert (fill["kind"], fill["benchmark"], fill["benchmark_price"]) == ("stop", "level", 1.1)


def test_a_target_can_be_filled_better_than_its_level(desk):
    desk.quote_every(1, 20, 1.1012).fill_at(10, 1.1012, SELL, entry=1, reason=TP, asked=1.1010)

    assert _kinds(report())["target"]["mean_bps"] == pytest.approx(-1.82, abs=0.01)


def test_a_stop_out_is_none_of_the_traders_orders(desk):
    desk.quote_every(1, 20).fill_at(10, 1.1, SELL, entry=1, reason=SO)

    assert list(_kinds(report())) == ["forced"]


def test_a_pending_order_is_measured_against_its_price(desk):
    desk.quote_every(1, 700, 1.0999, 1.1)
    desk.fill_at(600, 1.1, BUY, kind=BUY_LIMIT, asked=1.1, sent=590)
    desk.fill_at(601, 1.0997, SELL, kind=SELL_STOP, asked=1.0999, sent=60)

    answer = report(detail="standard")

    row = _kinds(answer)["pending"]
    assert (row["fills"], row["worst_bps"], row["median_bps"]) == (2, 1.82, 0.909)
    assert answer["pending_wait_seconds"]["max"] == 590
    assert "market_order_latency_ms" not in answer
    assert set(rows_of(answer["breakdowns"], "pending_orders_by_type", "order_type")) == {"BUY_LIMIT", "SELL_STOP"}


def test_positions_that_close_each_other_are_no_fills(desk):
    """The broker books them at each other's opening prices. The old report took that for slippage of pending orders."""
    desk.quote_every(1, 60)
    for side, price in ((SELL, 1.0900), (BUY, 1.1200)):
        desk.fill_at(10, price, side, entry=3, kind=8, comment="#1 by #2")
    desk.fill_at(20, 1.1001)

    answer = report()

    assert answer["fills"] == 1
    assert answer["skipped"] == {"close_by": 2}
    assert list(_kinds(answer)) == ["market"]


def test_a_fill_without_its_order_is_not_called_a_market_order(desk):
    desk.quote_every(1, 60).fill_at(20, 1.1005, sent=None, commission=-1.0)

    answer = report()

    assert answer["slippage"] == [{"kind": "unknown", "fills": 1, "amount": None, "measured": 0}]
    assert rows_of(answer, "costs", "part").keys() == {"spread", "commission_and_fees"}


@pytest.mark.parametrize("bad", [{"price": float("nan")}, {"price": 0.0}, {"price": 1.1, "volume": 0.0}])
def test_deals_without_a_price_or_volume_are_left_out_and_counted(desk, bad):
    desk.quote_every(1, 60).fill_at(20, 1.1001)
    desk.fill_at(21, **bad)

    answer = report()

    assert (answer["fills"], answer["skipped"]) == (1, {"invalid": 1})


def test_deals_from_the_future_are_left_out_and_counted(desk):
    """They come from a wrong clock, and there are no quotes to compare them with."""
    desk.quote_every(1, 60).fill_at(20, 1.1001)
    desk.fill_at(4 * 3_600 + 400, 1.1001)
    shown = tuple(deal._replace(time_msc=round(desk.raw(deal.time) * 1_000)) for deal in desk.deals)
    desk.history_deals_get = lambda *_window, **_selector: shown

    answer = report()

    assert (answer["fills"], answer["skipped"]) == (1, {"future_time": 1})


def test_deposits_are_not_mentioned(desk):
    desk.quote_every(1, 60).fill_at(20, 1.1001)
    desk.booked(2, 1_000.0)

    answer = report()

    assert answer["fills"] == 1 and "skipped" not in answer


def test_tables_by_symbol_and_hour_only_hold_market_orders(desk):
    """The old ones mixed in pending orders, so that they contradicted the headline."""
    desk.quote_every(1, 60)
    for seconds in range(10, 30):
        desk.fill_at(seconds, 1.1002, BUY)
        desk.fill_at(seconds, 1.1, BUY, kind=BUY_LIMIT, asked=1.1)

    answer = report(detail="standard")

    headline = _kinds(answer)["market"]["mean_bps"]
    assert headline == pytest.approx(0.909, abs=0.001)
    for table in ("market_orders_by_symbol_and_side", "market_orders_by_session", "market_orders_by_hour_utc"):
        (row,) = answer["breakdowns"][table]
        assert (row["fills"], row["mean_bps"]) == (20, headline)
    assert answer["breakdowns"]["market_orders_by_hour_utc"][0]["hour_utc"] == 10
    assert answer["breakdowns"]["market_orders_by_session"][0]["session"] == "london"
    assert rows_of(answer["breakdowns"], "pending_orders_by_type", "order_type")["BUY_LIMIT"]["mean_bps"] == 0


def test_markets_that_never_close_have_hours_but_no_sessions(desk):
    desk.add("BTCUSD", price=60_000.0, digits=2, point=0.01, trade_tick_size=0.01, trade_tick_value=0.01,
             trade_contract_size=1.0, path="Crypto\\BTCUSD")
    desk.quote_every(1, 60, 60_000.0, 60_010.0, name="BTCUSD").fill_at(20, 60_010.0, name="BTCUSD")

    answer = report(detail="full")

    assert "session_definition" not in answer and "session" not in answer["items"][0]
    assert answer["breakdowns"].keys() == {"market_orders_by_symbol_and_side", "market_orders_by_hour_utc"}


def test_a_strategy_owns_the_exits_of_its_positions(desk):
    """The old report compared the number of each deal, and missed exits by hand."""
    desk.quote_every(1, 60)
    position = desk.fill_at(10, 1.1001, BUY, magic=7)
    desk.fill_at(20, 1.1, SELL, entry=1, position=position, magic=0)
    desk.fill_at(30, 1.1, SELL, magic=0)

    assert report(magic=7)["fills"] == history(magic=7, minutes_back=600)["count"] == 2
    assert report(magic=0)["fills"] == 1


def test_even_if_the_position_was_opened_before_the_period(desk):
    desk.quote_every(1, 60)
    position = desk.fill_at(-86_400 * 30, 1.1001, BUY, magic=7)
    desk.fill_at(20, 1.1, SELL, entry=1, position=position)

    assert report(magic=7)["fills"] == 1


@pytest.mark.parametrize("left, partly", [(0.0, None), (0.4, 1)])
def test_an_order_is_partly_filled_if_it_says_so(desk, left, partly):
    """The old report added up the deals of the period, and missed those before it."""
    desk.quote_every(1, 60).fill_at(20, 1.1001, volume=0.6, left=left)

    assert report().get("partly_filled_orders") == partly


@pytest.mark.parametrize("asked, request_, benchmark", [
    (1.1, {"benchmark": "order_price"}, "order_price"),
    (0.0, {"benchmark": "order_price"}, None),  # MetaTrader stores no price for market orders.
    (1.1, {"benchmark_fallback": "order_price"}, "order_price"),
    (1.1, {}, None),
])
def test_the_price_that_was_asked_for_can_replace_the_quote(desk, asked, request_, benchmark):
    desk.fill_at(20, 1.1002, asked=asked)

    answer = report(detail="full", **request_)

    assert answer["items"][0].get("benchmark") == benchmark
    assert ("slippage of market orders cannot be told" in answer["message"]) is (benchmark is None)
    named = any("compared with the price that they asked for" in warning for warning in answer.get("warnings", ()))
    assert named is ("benchmark_fallback" in request_)
