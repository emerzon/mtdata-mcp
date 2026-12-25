"""Which quote a close needs. It must not be held to the rules for opening: whoever wants to get out has to get out."""

import re

import pytest

from tests.trading._broker import BUY, SELL, Broker, close, codes

INSTANT, MARKET, EXCHANGE = 1, 2, 3  # SYMBOL_TRADE_EXECUTION_INSTANT and so on


def preview_and_close(broker, side=BUY, **symbol):
    """Preview and live close of a new position. Both have to come to the same decision."""
    ticket = broker.open(side, 0.1, **symbol)
    shown, done = close(ticket=ticket, dry_run=True), close(ticket=ticket)
    assert shown["preview_ok"] is done["success"], (shown.get("error"), done.get("error"))
    return shown, done


@pytest.mark.parametrize("mode", [INSTANT, MARKET])
@pytest.mark.parametrize("side, bid, ask", [(BUY, 1.1, 1.1), (SELL, 1.1, 1.1), (BUY, 1.1, 0.0), (SELL, 0.0, 1.1)])
def test_a_close_needs_only_its_own_side_of_the_quote(monkeypatch, mode, side, bid, ask):
    """It was refused without the other side, and before that also at a spread of zero."""
    broker = Broker().add(trade_exemode=mode).install(monkeypatch)
    broker.quote(bid, ask)
    _shown, done = preview_and_close(broker, side)
    assert done["success"] is True and not broker.book
    assert broker.sent[0]["price"] == 1.1


@pytest.mark.parametrize("bid, ask, code", [(1.1, 1.0999, "invalid_market_quote"), (0.0, 1.1, "quote_unavailable")])
def test_without_a_price_only_instant_execution_has_to_wait(monkeypatch, bid, ask, code):
    broker = Broker().add(trade_exemode=INSTANT).install(monkeypatch)
    broker.quote(bid, ask)
    shown, done = preview_and_close(broker)
    assert (shown["error_code"], done["error_code"], broker.sent) == (code, code, [])
    assert shown["error"] == done["error"] and "EURUSD" in done["error"]


@pytest.mark.parametrize("mode", [MARKET, EXCHANGE])
def test_a_broker_that_fills_at_its_own_price_needs_none(monkeypatch, mode):
    broker = Broker().add(trade_exemode=mode).install(monkeypatch)
    broker.quote(0.0, 0.0)
    preview_and_close(broker)
    assert "price" not in broker.sent[0] and not broker.book


def test_a_quote_that_is_crossed_for_a_moment_is_read_again(monkeypatch):
    broker = Broker().add(trade_exemode=INSTANT, ask=1.0999).install(monkeypatch)
    ticket, known, start = broker.open(BUY, 0.1), broker.symbol_info_tick, broker.now

    def right_a_moment_later(name):
        if broker.now > start:
            broker.quote(1.1, 1.1001)
        return known(name)

    monkeypatch.setattr(broker, "symbol_info_tick", right_a_moment_later)
    assert close(ticket=ticket)["success"] is True and broker.now - start < 0.5


@pytest.mark.parametrize("last_quote", ["2026-12-22 13:59:46", "2026-12-22 13:55"])
def test_the_age_of_the_quote_is_a_warning_and_no_obstacle(monkeypatch, last_quote):
    """After ten seconds without a tick nobody could leave a position. In the first hour of the day that is usual."""
    broker = Broker().add(last_quote=last_quote).install(monkeypatch)
    for answer in preview_and_close(broker):
        assert answer["success"] is True and codes(answer) == ["quote_stale"]
        assert re.search(r"EURUSD is \d+ s old", answer["warnings"][0]["message"])
    assert not broker.book


@pytest.mark.parametrize("pc_error", [12.0, -45.0])
def test_a_wrong_pc_clock_does_not_keep_anybody_in_a_position(monkeypatch, pc_error):
    broker = Broker(pc_error=pc_error).add().install(monkeypatch)
    preview_and_close(broker)
    assert not broker.book


def test_only_the_preview_minds_that_the_market_is_closed(monkeypatch):
    """The broker knows its hours best, so a live close goes out."""
    broker = Broker("2026-12-19 12:00").add(last_quote="2026-12-18 21:59").install(monkeypatch)
    ticket = broker.open(BUY, 0.1)
    shown = close(ticket=ticket, dry_run=True)
    assert (shown["success"], shown["error_code"], shown["blockers"]) == (
        False, "market_closed_weekend", ["market_closed_weekend"],
    )
    assert "until 2026-12-20" in shown["error"]
    assert close(ticket=ticket)["success"] is True and len(broker.sent) == 1


def test_a_fresh_quote_counts_more_than_the_usual_hours_of_a_stock(monkeypatch):
    broker = Broker("2026-12-22 02:56").add(
        "TSLA.NAS", price=400.0, digits=2, point=0.01, trade_tick_size=0.01, trade_contract_size=1.0, path="Stocks\\NASDAQ",
    ).install(monkeypatch)
    preview_and_close(broker, symbol="TSLA.NAS", price=400.0)
    assert not broker.book
