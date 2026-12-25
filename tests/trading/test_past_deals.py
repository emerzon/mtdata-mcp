"""What trade_history says about each deal, and in its sums."""

from tests.trading._broker import history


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
