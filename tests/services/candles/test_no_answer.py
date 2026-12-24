"""What does the tool say if MetaTrader fails, and which name does it use?"""

import pytest

from ._market import codes


@pytest.mark.parametrize(("error", "reads"), [((-10005, "IPC timeout"), 3), ((-1, "Terminal: Call failed"), 2)])
@pytest.mark.parametrize("period", [{}, {"start": "2026-12-01"}, {"end": "2026-12-01"}])
def test_a_failure_of_metatrader_has_a_code_and_an_advice(market, monkeypatch, error, reads, period):
    """It was a tool_error after nine reads. Scripts could not tell it from other errors."""
    market = market()
    market.load("EURUSD", "H1", 10)
    asked = []
    for name in ("copy_rates_from", "copy_rates_range", "copy_rates_from_pos"):
        monkeypatch.setattr(market, name, lambda *_arguments, name=name: asked.append(name))
    monkeypatch.setattr(market, "last_error", lambda: error)

    answer = market.ask(**period)

    assert answer["error_code"] == "data_fetch_candles_provider_failure"
    assert answer["details"]["mt5_error_code"] == error[0]
    assert str(error[1]) in answer["error"]
    assert "Check the MT5 connection" in answer["remediation"]
    assert ("history begins after the requested period" in answer["remediation"]) is bool(period)
    assert asked.count(asked[0]) == reads


@pytest.mark.parametrize("name", ["EURUSD", "eur/usd", "EUR/USD"])
def test_another_way_to_write_a_symbol_changes_nothing(market, name):
    market = market()
    market.load("EURUSD", "H1", 10)

    answer = market.ask(name, limit=3, include_incomplete=True)

    assert answer["symbol"] == "EURUSD"
    assert codes(answer) == ["forming_candle_included"]
    assert answer["market_tick_age_seconds"] < 5
    assert answer["data_as_of_basis"] == "forming_bar_snapshot"
    assert market.ask(name, start="2026-12-19", end="2026-12-19")["symbol"] == "EURUSD"


def test_a_broker_suffix_in_small_letters_is_found(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    market.add("EURUSDm", path="Forex\\Mini", price=1.07)
    market.bars["EURUSDm", 16385] = market.bars.pop(("EURUSD", 16385))
    answer = market.ask("EURUSDm", limit=3, include_incomplete=True)
    assert answer["symbol"] == "EURUSDm"
    assert answer["market_tick_age_seconds"] < 5
