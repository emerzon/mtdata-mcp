"""Names of symbols in orders. MetaTrader's names are case-sensitive, and tool calls bring them in upper case."""

import pytest

from tests.core._terminal import json_answer
from tests.trading._broker import Broker

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}


@pytest.mark.parametrize("name", ["EURUSDm", "EURUSD.raw", "EURUSD_i"])
@pytest.mark.parametrize("dry_run", [True, False])
def test_symbols_with_lower_case_letters_can_be_traded(monkeypatch, name, dry_run):
    """EURUSDm was not found, however it was written. Only names with punctuation were looked up."""
    broker = Broker().add(name).install(monkeypatch)
    for written in (name, name.upper(), name.lower()):
        answer = json_answer("trade_place", symbol=written, volume=0.1, order_type="BUY", dry_run=dry_run, **LEVELS)
        assert (answer["success"], answer["symbol"]) == (True, name), answer
        assert "symbol_input" not in answer
    assert {request["symbol"] for request in broker.sent} == (set() if dry_run else {name})
