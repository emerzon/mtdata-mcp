"""If a stock is closed, the quote tools suggest its version with extended hours, and no other company."""

from inspect import unwrap

import pytest

from mtdata.core.market_depth import market_ticker
from mtdata.utils import mt5
from mtdata.utils.symbol import find_live_extended_session_symbols
from tests._terminal import Terminal


@pytest.fixture
def terminal(monkeypatch):
    """03:00 in New York. Only the versions for 24 hours are quoted."""
    terminal = Terminal("2026-12-08 08:00")
    for name in ("T", "A", "TSLA.NAS", "XAUUSD"):
        terminal.add(name, path="Stocks\\US", last_quote="2026-12-07 20:59:59")
    for name in ("AAPL-24", "AMZN-24", "CAT-24", "TGT-24", "TM-24", "TSLA-24", "TSLA.NAS-24", "T-24", "XAUUSD-24_7"):
        terminal.add(name, path="Stocks\\US\\24HR", visible=name != "T-24")
    return terminal.install(monkeypatch, server_tz="America/New_York+7")


@pytest.mark.parametrize(("symbol", "suggested"), [
    ("T", ["T-24"]),
    ("A", []),
    ("TSLA.NAS", ["TSLA-24", "TSLA.NAS-24"]),
    ("XAUUSD", ["XAUUSD-24_7"]),
])
def test_only_the_same_company_is_suggested(terminal, symbol, suggested):
    found = find_live_extended_session_symbols(mt5.MT5Adapter(), symbol)
    assert [row["symbol"] for row in found] == suggested
    assert terminal.symbols["T-24"].visible is False


def test_the_ticker_names_it(terminal):
    answer = unwrap(market_ticker)(symbol="T", detail="full")
    assert "T-24" in str(answer) and "TGT" not in str(answer)
