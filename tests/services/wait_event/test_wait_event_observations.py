import pytest

from mtdata.core.data.wait_events import market


@pytest.mark.parametrize("fields", [
    {"price_open": 100}, {"price_current": 100}, {"price": 100},
    {"price_open": 0, "price_current": 0},
])
def test_near_fill_needs_two_independent_prices(fields):
    spec = {"type": "pending_near_fill", "symbol": "TEST", "price_source": "auto"}
    order = {"type": "buy_limit", "symbol": "TEST", **fields}
    assert market._evaluate_pending_near_fill(spec, [order], {}, gateway=None) is None


def test_stop_threat_does_not_use_entry_or_substitute_a_different_requested_source():
    spec = {"type": "stop_threat", "symbol": "TEST", "price_source": "auto"}
    position = {"symbol": "TEST", "type": "buy", "sl": 100, "price_open": 99}
    assert market._evaluate_stop_threat(spec, [position], {}, gateway=None) is None
    position["price_current"] = 99
    assert market._evaluate_stop_threat(spec, [position], {}, gateway=None)
    spec["price_source"] = "last"
    assert market._evaluate_stop_threat(spec, [position], {}, gateway=None) is None
