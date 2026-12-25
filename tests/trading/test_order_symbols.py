"""Names of symbols in orders. MetaTrader's names are case-sensitive, and tool calls bring them in upper case."""

import pytest

from tests.core._terminal import json_answer
from tests.trading._broker import BUY, Broker, place, preview, session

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


def test_names_that_differ_only_in_case_are_not_mixed_up(monkeypatch):
    """Tool calls turned every symbol into capitals, so an order for EURUSDm bought EURUSDM."""
    broker = Broker().add("EURUSDM", price=2.0).add("EURUSDm").install(monkeypatch)
    for name in ("EURUSDm", "EURUSDM"):
        assert place(symbol=name, stop_loss=1.09 if name == "EURUSDm" else 1.95)["symbol"] == name
    assert [request["symbol"] for request in broker.sent] == ["EURUSDm", "EURUSDM"]
    answer = place(symbol="eurusdm", stop_loss=1.09)
    assert answer["error_code"] == "symbol_not_found" and "EURUSDM, EURUSDm" in answer["error"] and len(broker.sent) == 2


@pytest.mark.parametrize("waiting", [False, True])
def test_a_wallet_limit_finds_the_settings_of_every_open_symbol(monkeypatch, limits, waiting):
    """It asked for US500.CASH and then refused every new order, whatever its symbol."""
    index = {"digits": 2, "point": 0.01, "trade_tick_size": 0.01, "trade_tick_value": 0.01, "trade_contract_size": 1.0}
    broker = Broker().add().add("US500.cash", price=6000.0, **index).install(monkeypatch)
    if waiting:
        assert place("US500.cash", 10.0, "BUY_LIMIT", price=5990.0, stop_loss=5980.0)["success"] is True
    else:
        broker.open(BUY, 10.0, 6000.0, sl=5990.0, symbol="US500.cash")
    limits(MAX_RISK_PCT_OF_EQUITY="1.5")  # 1% is at risk already.
    assert preview(stop_loss=1.099)["preview_ok"] is True
    answer = preview(stop_loss=1.09)
    assert answer["guardrail_rule"] == "wallet_risk" and "2.01% of the equity" in answer["error"]


@pytest.mark.parametrize("name", ["EURUSDm", "US500.cash"])
def test_every_view_of_the_account_finds_symbols_with_lower_case_letters(monkeypatch, name):
    broker = Broker().add(name).install(monkeypatch)
    ticket = broker.open(BUY, 0.1, symbol=name)
    for written in (name, name.upper(), name.lower()):
        answer = session(written)
        assert (answer["symbol"], answer["state"]) == (name, "open_position"), answer
        assert [row["ticket"] for row in json_answer("trade_get_open", symbol=written)["items"]] == [ticket]


def test_a_view_does_not_mix_up_names_that_differ_only_in_case(monkeypatch):
    broker = Broker().add("EURUSDM").add("EURUSDm").install(monkeypatch)
    small, large = (broker.open(BUY, 0.1, symbol=name) for name in ("EURUSDm", "EURUSDM"))
    for name, ticket in (("EURUSDm", small), ("EURUSDM", large)):
        assert [row["ticket"] for row in json_answer("trade_session_context", symbol=name)["open_positions"]] == [ticket]
        assert [row["ticket"] for row in json_answer("trade_get_open", symbol=name)["items"]] == [ticket]
