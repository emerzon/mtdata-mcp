from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mtdata.core import market_depth


def _book(rows, *, require_dom=True, symbol="TEST", digits=2, quote=None):
    with patch.object(market_depth, "create_mt5_gateway") as factory, patch.object(
        market_depth, "resolve_public_symbol", return_value=(symbol, None),
    ):
        gateway = factory.return_value
        gateway.symbol_info.return_value = SimpleNamespace(digits=digits, point=10**-digits)
        gateway.market_book_get.return_value = rows
        gateway.symbol_info_tick.return_value = quote
        return market_depth._market_depth_fetch_impl(symbol, spread=True, require_dom=require_dom)


@pytest.mark.parametrize("has_book", [True, False])
def test_the_spread_of_a_forex_pair_is_also_given_in_pips(has_book):
    """The tool promised pips and never returned them, and it printed 17 digits of the percentage."""
    book = [{"type": kind, "price": price, "volume": 1, "volume_real": 1} for kind, price in ((2, 1.07056), (1, 1.07059))]
    quote = SimpleNamespace(bid=1.07056, ask=1.07059, last=0.0, volume=0, time=1_700_000_000)

    result = _book(book if has_book else [], require_dom=False, symbol="EURUSD", digits=5, quote=quote)

    data = result["data"]
    assert (data["spread"], data["spread_points"], data["spread_pips"], data["spread_pct"]) == (0.00003, 3.0, 0.3, 0.002802)
    assert result["units"]["spread_pips"] == "pips"


@pytest.mark.parametrize("bad", [
    {"price": float("nan")}, {"volume": float("inf")}, {"volume_real": -1},
    {"volume": 0, "volume_real": 0}, {"type": float("inf")}, {"type": 1.5},
])
def test_invalid_book_observations_cannot_determine_the_spread(bad):
    bid = {"type": 2, "price": 100, "volume": 1, "volume_real": 1}
    offer = {"type": 1, "price": 101, "volume": 0, "volume_dbl": 0.25}
    result = _book([{**bid, "price": 100.9, **bad}, bid, offer])
    assert result["data"]["best_bid"] == 100
    assert result["data"]["best_ask"] == 101
    assert result["data"]["depth_levels"]["total"] == 2
    assert result["capabilities"]["discarded_depth_levels"] == 1


def test_unusable_snapshot_does_not_satisfy_required_depth():
    result = _book([{"type": 1, "price": 0, "volume": 1, "volume_real": 1}])
    assert result["error_code"] == "dom_unavailable"
    assert result["capabilities"]["dom_available"] is False


def test_market_orders_retain_their_side_but_do_not_set_the_quoted_spread():
    rows = [{"type": kind, "price": price, "volume": 1, "volume_real": 1}
            for kind, price in [(1, 101), (2, 100), (3, 0), (4, 102)]]
    data = _book(rows)["data"]
    assert data["depth_levels"]["total"] == 4
    assert data["best_ask"] == 101
    assert data["best_bid"] == 100
    assert data["spread"] == 1
    assert "spread" not in _book(rows[2:])["data"]
