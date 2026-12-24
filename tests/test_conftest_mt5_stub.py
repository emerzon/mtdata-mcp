import pytest

from mtdata.utils import mt5
from mtdata.utils.mt5 import MT5Adapter
from tests import conftest
from tests._terminal import Terminal


def test_default_mt5_stub_models_disconnected_empty_state(mt5_module):
    adapter = MT5Adapter()

    assert adapter.initialize() is False
    assert adapter.account_info() is None
    assert adapter.symbol_info("UNKNOWN") is None
    assert adapter.positions_get() == ()
    assert adapter.orders_get() == ()
    assert adapter.copy_rates_from_pos("EURUSD", 60, 0, 10) is None
    assert adapter.order_send({"symbol": "EURUSD"}) is None


def test_a_test_does_not_talk_to_the_terminal_of_an_earlier_one(monkeypatch, request):
    with pytest.MonkeyPatch.context() as earlier_test:
        Terminal("2026-12-08 14:00").add("OLD").install(earlier_test)
        earlier_test.setattr(mt5.mt5, "symbols_get", tuple)

    conftest.pytest_runtest_setup(request.node)
    Terminal("2026-12-08 14:00").add("NEW").install(monkeypatch)

    assert [row.name for row in mt5.mt5.symbols_get()] == ["NEW"]
