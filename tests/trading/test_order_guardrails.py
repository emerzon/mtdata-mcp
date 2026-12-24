"""Guardrails of live orders, checked against the account that the order goes to."""

import pytest

from tests.trading._broker import BUY, Broker, place


@pytest.mark.parametrize("setting, order", [
    ({"SAFETY_REDUCE_ONLY": "true"}, {"order_type": "SELL"}),
    ({"MAX_VOLUME": "0.01", "GUARDRAILS_IGNORE_ON_DEMO": "true"}, {"order_type": "BUY"}),
])
def test_the_first_order_of_a_process_knows_the_account(monkeypatch, limits, setting, order):
    """Every command of the CLI is a new process. Its order was refused, because the limits were checked before
    anything had connected to the terminal: no position could be seen, and a demo account did not look like one."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 0.5)
    broker.answers = False
    limits(**setting)
    answer = place(**order, require_sl_tp=False)
    assert answer["success"] is True and len(broker.sent) == 1, answer
