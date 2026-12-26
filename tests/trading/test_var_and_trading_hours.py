"""VaR expects the price gaps that come next, whatever hours a market keeps."""

import pytest

from tests._terminal import DAY, HOUR, utc
from tests.trading._prices import (
    add_prices,
    by_pause,
    index_hours,
    stock_hours,
    value_at_risk,
)


def _hourly_loss() -> float:
    answer = value_at_risk(timeframe="H1")
    assert answer["success"], answer
    return answer["summary"]["var"]


def test_a_weekend_ahead_counts_more_than_a_night(broker):
    """US500 stops for an hour each night. Its weekend gaps once were expected to be as small as the moves of a night."""
    broker.now = utc("2026-12-17 22:05")  # The market has just closed on Thursday.
    broker.add("US500", price=6_000.0, trade_contract_size=1.0)
    broker.open(0, 1.0, 6_000.0, symbol="US500")
    add_prices(
        broker, "US500", "H1", "2026-08-31 00:00", "2026-12-23 00:00", index_hours,
        moves=by_pause(usual=0.001, night=0.002, weekend=0.01),
    )
    thursday = _hourly_loss()
    broker.wait(DAY)
    assert _hourly_loss() > 3 * thursday


@pytest.mark.parametrize(("before", "after"), [
    pytest.param("2026-03-03 21:05", "2026-03-10 20:05", id="spring"),
    pytest.param("2026-10-27 20:05", "2026-11-03 21:05", id="autumn"),
])
def test_the_coming_night_counts_in_the_week_after_a_clock_change(broker, before, after):
    """In UTC, the session of a US stock moves by an hour. The gap of the night then came as a surprise for a week."""
    broker.now = utc(before)  # Five minutes after the close in New York.
    broker.add("TSLA", price=400.0, trade_contract_size=1.0, path="Stocks\\US")
    broker.open(0, 10.0, 400.0, symbol="TSLA")
    add_prices(
        broker, "TSLA", "H1", "2025-06-02 00:00", "2026-11-05 00:00", stock_hours, moves=by_pause(usual=0.001, night=0.02),
    )
    week_before = _hourly_loss()
    broker.now = utc(after) - 3 * HOUR  # In the middle of the session, no gap is ahead.
    assert _hourly_loss() < week_before / 5
    broker.now = utc(after)
    assert _hourly_loss() == pytest.approx(week_before, rel=0.1)
