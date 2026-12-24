"""Deals of a terminal that keeps broker time: the right ones, at the right time, and no others."""

from datetime import datetime, timezone
from inspect import unwrap

import pytest

from mtdata.core.data import use_cases as data_use_cases
from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.mt5_gateway import create_mt5_gateway
from mtdata.core.trading import account
from mtdata.core.trading.positions import trade_get_open
from mtdata.core.trading.requests import TradeGetOpenRequest, TradeHistoryRequest
from mtdata.utils.mt5 import MT5Adapter
from tests._terminal import Terminal, utc


def _stopped_out(terminal: Terminal, when: str, ticket: int = 77, profit: float = -500.0):
    return terminal.row(
        ticket=ticket, order=ticket, position_id=ticket, symbol="EURUSD", time=utc(when), type=terminal.DEAL_TYPE_SELL,
        entry=terminal.DEAL_ENTRY_OUT, reason=terminal.DEAL_REASON_SL, volume=0.1, price=1.1, profit=profit,
        commission=0.0, swap=0.0, fee=0.0, magic=0, comment="", external_id="",
    )


@pytest.fixture
def terminal(monkeypatch):
    terminal = Terminal("2026-12-22 10:30").add("EURUSD")
    return terminal.install(monkeypatch, offset_minutes=120)


def _history(**request):
    return unwrap(account.trade_history)(TradeHistoryRequest(**request))


def test_an_empty_hour_does_not_bring_back_deals_from_one_broker_offset_earlier(terminal):
    terminal.deals = [_stopped_out(terminal, "2026-12-22 08:05")]
    window = {"start": "2026-12-22T09:30:00Z", "end": "2026-12-22T10:30:00Z"}

    assert not _history(**window).get("items")

    day = _history(start="2026-12-22T00:00:00Z", end="2026-12-22T10:30:00Z")["items"]
    assert [(row["deal_ticket"], row["fill_time"]) for row in day] == [(77, "2026-12-22T08:05:00Z")]


def _wait(terminal: Terminal, event: str):
    return data_use_cases.run_wait_event(
        WaitEventRequest(symbol="EURUSD", watch_for=[{"type": event}], max_wait_seconds=600),
        gateway=create_mt5_gateway(adapter=MT5Adapter(), ensure_connection_impl=lambda: None),
        sleep_impl=terminal.wait,
        monotonic_impl=lambda: terminal.now,
        now_utc_impl=lambda: datetime.fromtimestamp(terminal.now, timezone.utc),
    )


def test_a_wait_does_not_take_an_old_stop_loss_for_a_new_one(terminal):
    terminal.deals = [_stopped_out(terminal, "2026-12-22 08:35")]
    assert _wait(terminal, "sl_hit")["status"] == "timeout"


def test_a_wait_ends_with_a_new_stop_loss(terminal):
    terminal.deals = [_stopped_out(terminal, "2026-12-22 10:35")]
    result = _wait(terminal, "sl_hit")
    assert result["status"] == "matched"
    assert terminal.now == pytest.approx(utc("2026-12-22 10:35"), abs=30)


@pytest.mark.parametrize(("state", "status"), [("CANCELED", "matched"), ("FILLED", "timeout")])
def test_a_wait_for_a_cancelled_order_ends(terminal, state, status):
    done = utc("2026-12-22 10:35")
    terminal.old_orders = [terminal.row(
        "Order", ticket=501, symbol="EURUSD", time=done, time_setup=utc("2026-12-22 09:00"), time_done=done,
        state=getattr(terminal, f"ORDER_STATE_{state}"), type=terminal.ORDER_TYPE_BUY_LIMIT, magic=0, comment="",
        volume_initial=0.1, volume_current=0.1, price_open=1.0, position_id=0, reason=0,
    )]
    assert _wait(terminal, "order_cancelled")["status"] == status


def test_lists_say_when_the_clock_is_only_assumed(monkeypatch):
    """The last quote of an index does not show whether MT5 keeps broker time."""
    terminal = Terminal("2026-12-19 12:00").add("DAX", path="Indices", last_quote="2026-12-18 20:59:59")
    terminal.install(monkeypatch, server_tz="Europe/Athens")
    terminal.deals = [_stopped_out(terminal, "2026-12-18 08:05")]
    terminal.positions = [terminal.row(
        "Position", ticket=1, symbol="DAX", time=utc("2026-12-18 08:00"), type=0, volume=0.1, price_open=1.1,
        price_current=1.1, sl=0.0, tp=0.0, profit=0.0, swap=0.0, magic=0, comment="", identifier=1,
    )]

    history = _history(start="2026-12-18T00:00:00Z", end="2026-12-19T00:00:00Z")
    positions = unwrap(trade_get_open)(TradeGetOpenRequest())

    assert history["items"][0]["fill_time"] == "2026-12-18T08:05:00Z"
    for answer in (history, positions):
        assert any("Europe/Athens" in warning for warning in answer["warnings"])
