"""What trade_history says about each deal, and in its sums."""

import pytest

from tests.trading._broker import history, journal


def test_deals_that_are_no_trades_say_what_they_are(broker):
    """A deposit, a commission and interest looked the same: non_trade with a profit. Dividends and taxes were numbers."""
    for kind, amount in ((2, 5_000.0), (8, -50.0), (12, -45.0), (15, 20.0), (16, 5.0), (17, -3.0)):
        broker.booked(kind, amount)
    broker.wait(60)
    expected = {
        "Balance": 5_000.0, "Commission Daily": -50.0, "Interest": -45.0, "Dividend": 20.0, "Dividend Franked": 5.0, "Tax": -3.0,
    }
    for detail in ("compact", "full"):
        rows = history(order="asc", detail=detail)["items"]
        assert {row["deal_type"]: row["profit"] for row in rows} == expected
    summary = history(detail="summary")["summary"]
    assert (summary["non_trade_count"], summary["non_trade_amounts"], summary["net_pnl"]) == (6, expected, 0.0)


def test_deals_that_are_trades_have_no_type_of_their_own(broker):
    broker.traded("2026-12-20 12:00", 10.0)
    assert not any("deal_type" in row for row in history()["items"])
    assert "non_trade_amounts" not in history(detail="summary")["summary"]


@pytest.mark.parametrize("reason, trigger", [
    (0, "manual"), (1, "manual"), (2, "manual"), (3, "expert"), (4, "SL"), (5, "TP"), (6, "SO"), (7, "rollover"),
    (8, "variation_margin"), (9, "split"), (10, "corporate_action"), (99, None),
])
def test_a_closing_deal_says_what_closed_the_position(broker, reason, trigger):
    """Only stops and targets were named. A stop-out looked like a position that was closed by hand."""
    broker.traded("2026-12-20 12:00", 10.0, reason=reason)
    closing, opening = history()["items"]
    assert (closing.get("exit_trigger"), "exit_trigger" in opening) == (trigger, False)
    assert journal(detail="full")["breakdowns"]["by_exit_trigger"][0]["exit_trigger"] == (trigger or "Unspecified")


@pytest.mark.parametrize("reason, trigger, price", [(0, "SL", 1.09), (3, "SL", 1.09), (4, "SL", 1.09), (5, "TP", None), (6, "SO", None)])
def test_a_tag_in_the_comment_names_the_stop_unless_the_broker_does(broker, reason, trigger, price):
    broker.traded("2026-12-20 12:00", 10.0, reason=reason)
    broker.deals[-1] = broker.deals[-1]._replace(comment="[sl 1.09]")
    row = history()["items"][0]
    assert (row["exit_trigger"], row.get("exit_trigger_price")) == (trigger, price)


def test_the_journal_warns_about_stop_outs(broker):
    broker.traded("2026-12-20 12:00", -10.0, reason=6)
    broker.traded("2026-12-20 12:00", -10.0, reason=4)
    assert "1 closing deal(s) were stop-outs" in journal()["warnings"][0]
