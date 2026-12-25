"""What the shared loader of bars says about the one that still runs, where live forecasts start."""

import pytest

from mtdata.services.data_service import fetch_history_frame
from tests._terminal import utc


@pytest.mark.parametrize("now, request_, opened", [
    ("2026-12-22 15:30:20", {}, "2026-12-22 15:00"),
    ("2026-12-22 15:30:20", {"start": "2026-12-21"}, "2026-12-22 15:00"),
    ("2026-12-22 15:30:20", {"start": "2026-12-21", "range_selection": "first_n"}, None),  # They end long before it.
    ("2026-12-22 15:30:20", {"end": "2026-12-22T15:10Z"}, None),  # The bar runs then, too, but its price is of now.
    ("2026-12-22 15:30:20", {"as_of": "2026-12-22T15:10Z"}, None),
    ("2026-12-19 12:00", {}, None),  # a Saturday
])
def test_the_loader_knows_the_price_of_the_bar_that_still_runs(market, now, request_, opened):
    market = market(now)
    rows = market.load("EURUSD", "H1", 10)

    frame = fetch_history_frame("EURUSD", "H1", 20, **request_)

    if opened is None:
        assert frame.attrs["running_bar"] is None
    else:
        close = rows["close"][rows["time"] == market.raw(utc(opened))][0]
        assert frame.attrs["running_bar"] == (utc(opened), close, pytest.approx(utc(now), abs=1))
        assert frame["time"].iloc[-1] == utc(opened) - 3600
