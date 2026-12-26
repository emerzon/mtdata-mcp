"""Somebody logs in to another account while a wait runs. The positions of the first one are not listed any more then."""

from types import SimpleNamespace

import pytest

from mtdata.bootstrap.settings import mt5_config

TOUCH = {"type": "price_touch_level", "level": 1.0850, "price_source": "bid"}


@pytest.fixture
def broker(broker):
    broker.path("EURUSD", {0: 1.0840, 20: 1.0860})
    broker.position(600)
    return broker


def log_in(broker, after, **account):
    """Go to an account without positions after so many seconds. Without a login, the terminal shows none."""
    def change():
        broker.account = SimpleNamespace(currency="USD", margin_mode=2, **account) if account else None
        broker.positions = []
    broker.happen(after, change)


@pytest.mark.parametrize("watched", [
    "position_closed", {"type": "position_closed", "position_ticket": 600}, "order_filled", {"type": "stop_threat", "distance": 1},
])
def test_a_position_of_the_first_account_does_not_count_as_closed(broker, watched):
    """The wait said that it was closed, without a price and a reason, although it was still open there."""
    log_in(broker, 5, login=2, server="Broker-Live", trade_mode=2)
    answer = broker.watch(watched)
    assert (answer["success"], answer["status"], answer["error_code"], broker.passed) == (False, "error", "account_changed", 5.0)
    assert answer["error"].startswith(
        "The terminal is now on a real account at Broker-Live, before it was on a demo account at Made-Up."
    ) and "event" not in answer


@pytest.fixture
def pinned(broker, monkeypatch):
    """The settings name the first account, but no password, so that mtdata cannot read another one."""
    monkeypatch.setattr(mt5_config, "_login_value", broker.account.login)
    monkeypatch.setattr(mt5_config, "server", broker.account.server)


def test_a_wait_on_the_only_account_ends_like_that_as_well(broker, pinned):
    """It went on for 10 seconds, and then said that MetaTrader does not answer."""
    log_in(broker, 5, login=2, server="Broker-Live", trade_mode=2)
    answer = broker.watch("position_closed")
    assert (answer["success"], answer["error_code"], broker.passed) == (False, "account_changed", 5.0)
    assert answer["error"].startswith("The terminal is on a real account at Broker-Live, and not on the account that MT5_LOGIN")


def test_a_wait_for_a_price_goes_on(broker, pinned):
    log_in(broker, 5, login=2, server="Broker-Live", trade_mode=2)
    assert broker.watch(TOUCH)["status"] == "matched"


def test_a_moment_without_an_account_is_neither_a_change_nor_a_close(broker):
    held, account = list(broker.positions), broker.account
    log_in(broker, 5)
    broker.happen(9, lambda: vars(broker).update(account=account, positions=held))
    assert "event" not in broker.watch("position_closed", seconds=15)
    assert broker.passed == 15.0


def test_a_change_while_the_last_candle_is_read_counts_as_well(broker, monkeypatch):
    def read(*arguments, bars=broker.copy_rates_from_pos):
        broker.account = SimpleNamespace(login=2, server="Broker-Live", trade_mode=2, currency="USD", margin_mode=2)
        broker.positions = []
        return bars(*arguments)

    monkeypatch.setattr(broker, "copy_rates_from_pos", read)
    monkeypatch.setattr(broker, "copy_rates_from", lambda *arguments, read=read: read(arguments[0], arguments[1], 0, arguments[3]))
    answer = broker.ask(timeframe="M1", watch_for=[{"type": "position_closed"}])
    assert (answer["error_code"], broker.passed) == ("account_changed", 61.0)
