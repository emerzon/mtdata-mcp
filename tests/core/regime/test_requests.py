"""Requests that regime_detect refuses, and which bars it reads."""

import pytest

from mtdata.core.regime import api

from ._market import STATISTICAL, Market, steps

PHASES = steps(*[(70, 1e-3), (50, 3e-3)] * 10)


@pytest.fixture
def no_terminal(monkeypatch):
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: pytest.fail("asked the terminal"))


@pytest.mark.parametrize("method", [*STATISTICAL, "all"])
def test_prices_are_no_input_for_statistical_methods(no_terminal, method):
    """Half of 30 random walks had a "price regime" with high reliability."""
    answer = api.regime_detect(symbol="BTCUSD", method=method, target="price", json=True)
    assert answer["error_code"] == "invalid_target"
    assert f"method={method} looks at returns" in answer["error"]


@pytest.mark.parametrize(("method", "request_"), [
    ("rule_based", {"params": {"window_bars": 5_000_000}}), ("hmm", {"params": {"lookback": 5_000_000}}),
    ("rule_based", {"params": {"window_bars": 19}}), ("bocpd", {"params": {"lookback": 0}}),
])
def test_no_request_asks_the_terminal_for_millions_of_bars(no_terminal, method, request_):
    """The two ways through params had no limit. A huge request blocks the terminal for all other programs."""
    answer = api.regime_detect(symbol="BTCUSD", method=method, json=True, **request_)
    assert answer["error_code"] == "cli_invalid_arguments"
    assert "and 100,000" in answer["error"]


@pytest.mark.parametrize("method", ["rule_based", *STATISTICAL])
def test_an_end_gives_the_answer_of_that_time(method):
    """With an end alone, 20 bars more were fitted, and every tenth label of hmm was another one."""
    market = Market(PHASES)
    then, replayed = market.until(-101).ask(method, detail="full"), market.ask(method, end=market.opened(-100), detail="full")
    assert then["success"], then
    assert replayed["current_regime"] == then["current_regime"]


def test_a_start_is_analysed_in_full():
    market = Market(PHASES)
    window = market.ask("hmm", start=market.opened(-701), detail="full")["analysis_window"]
    assert (window["bars_analyzed"], window["effective_start"]) == (700, market.opened(-701))
