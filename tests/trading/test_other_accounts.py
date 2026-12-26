"""Somebody logs in to another account in the terminal while programs of the first one are still running."""

import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.trading import trade_account_info, trade_get_open
from mtdata.core.web_api_radar import get_session_strip_response
from mtdata.utils import mt5
from tests.core._terminal import json_answer
from tests.trading._broker import BUY, close, codes, modify, place, preview, session

ORDER = {"stop_loss": 1.095, "take_profit": 1.12}
CHANGED = "The terminal is now on a real account at Broker-Live, before it was on a demo account at Made-Up."


def go_live(broker, *held):
    """The real account of the user, with positions of its own."""
    broker.login, broker.server, broker.demo, broker.positions = 777, "Broker-Live", False, []
    return [broker.open(BUY, volume, sl=1.09, magic=0, ticket=5_000 + number) for number, volume in enumerate(held)]


def go_back(broker):
    broker.login, broker.server, broker.demo, broker.positions = 1, "Made-Up", True, []


# Everything that needs a look at a new account first, or goes to the account of the ticket only
REQUESTS = [
    lambda _ticket: place(**ORDER, idempotency_key="k"),
    lambda _ticket: place(order_type="BUY_LIMIT", price=1.099, **ORDER, idempotency_key="k"),
    lambda ticket: modify(ticket, stop_loss=1.097, idempotency_key="k"), lambda ticket: close(ticket=ticket, idempotency_key="k"),
    lambda _ticket: close(symbol="EURUSD", confirm_close_all=True, idempotency_key="k"),
]


@pytest.fixture
def seen(broker):
    """A client has previewed an order on the demo account."""
    assert preview(**ORDER)["account"] == "demo, Made-Up"
    return broker


@pytest.mark.parametrize("request_", [
    lambda _ticket: place(**ORDER, idempotency_key="k"), lambda _ticket: place(order_type="BUY_LIMIT", price=1.099, **ORDER),
    lambda ticket: modify(ticket, stop_loss=1.08), lambda _ticket: close(close_all=True, confirm_close_all=True),
    lambda _ticket: close(symbol="EURUSD", confirm_close_all=True),
])
@pytest.mark.parametrize("look", [lambda: preview(**ORDER), lambda: close(close_all=True, dry_run=True),
                                  lambda: modify(5_000, stop_loss=1.08, dry_run=True), lambda: trade_account_info(__cli_raw=True)])
def test_nothing_goes_to_another_account_before_a_client_has_seen_it(seen, request_, look):
    """The same call opened a position on the real account, or closed the ones that the user had opened there by hand."""
    (ticket,) = go_live(seen, 2.0)
    for _ in range(2):
        answer = request_(ticket)
        assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "account_changed", False)
        assert answer["error"] == f"{CHANGED} Nothing was sent." and answer["account"] == "real, Broker-Live"
    assert not seen.sent
    assert [row["message"] for row in look()["warnings"] if row["code"] == "account_changed"] == [CHANGED]
    answer = request_(ticket)
    assert (answer["success"], answer["account"], len(seen.sent)) == (True, "real, Broker-Live", 1), answer


def test_a_ticket_can_be_closed_and_its_stop_moved_closer_at_once(seen):
    """It belongs to one account only. On the other one, there is no such ticket, and the answer says why."""
    ticket = place(**ORDER)["ticket"]
    first, second = go_live(seen, 2.0, 1.0)
    seen.sent.clear()
    for answer in (close(ticket=ticket), modify(ticket, stop_loss=1.097)):
        assert (answer["error_code"], codes(answer)) == ("ticket_not_found", ["account_changed"])
    assert modify(first, stop_loss=1.097)["success"] is close(ticket=second)["success"] is True
    assert seen.book == [("BUY", 2.0, 1.097, 0.0)]


def test_other_tools_do_not_count_as_a_look_at_the_account(seen):
    """The page of the Web API asks for the account all the time, and shows only a part of the answer."""
    go_live(seen)
    context = session()
    assert context["trade_ready"]["blockers"] == ["account_changed"] and codes(context) == ["account_changed"]
    assert get_session_strip_response(symbol="EURUSD")["account"]["server"] == "Broker-Live"
    assert trade_get_open(__cli_raw=True)["success"] is True
    assert place(**ORDER)["error_code"] == "account_changed"


def test_a_way_back_and_a_moment_without_an_account_are_no_change(seen):
    go_live(seen)
    assert place(**ORDER)["error_code"] == "account_changed"
    seen.login, seen.server, seen.demo = 1, "Made-Up", True
    assert place(**ORDER)["success"] is True
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(seen, "account_info", lambda: None)
        assert trade_get_open(__cli_raw=True)["success"] is True
    assert place(**ORDER)["success"] is True


def test_a_change_is_logged_once_without_the_number_of_the_account(seen, caplog):
    go_live(seen)
    for _ in range(3):
        trade_get_open(__cli_raw=True)
    assert caplog.text.count(CHANGED) == 1 and "777" not in caplog.text


def test_two_accounts_of_one_kind_and_server_are_told_apart(seen):
    seen.login = 2
    assert place(**ORDER)["error"] == "The terminal is now on another demo account at Made-Up. Nothing was sent."


# --- while a call is on its way


@pytest.mark.parametrize("request_", REQUESTS)
def test_the_last_look_comes_right_before_the_request(seen, monkeypatch, request_):
    """An order that was checked on the demo account, which had no limits, went to the real one."""
    ticket = seen.open(BUY, 0.1, sl=1.09)

    def send(adapter, request, send=mt5.MT5Adapter.order_send):
        go_live(seen, 1.0)
        return send(adapter, request)

    monkeypatch.setattr(mt5.MT5Adapter, "order_send", send)
    answer = request_(ticket)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "account_changed", False), answer
    assert answer["error"] == f"{CHANGED} Nothing was sent." and answer["account"] == "demo, Made-Up"
    assert not seen.sent and seen.book == [("BUY", 1.0, 1.09, 0.0)]


@pytest.mark.parametrize("request_", REQUESTS)
def test_a_call_that_begins_during_the_login_does_not_go_to_the_new_account(seen, monkeypatch, request_):
    """The terminal shows no account for a moment then. So there was none to compare with, and the order went to the real one."""
    def connect(connection, connect=mt5.MT5Connection._ensure_connection):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(seen, "account_info", lambda: None)
            return connect(connection)

    (ticket,) = go_live(seen, 1.0)
    monkeypatch.setattr(mt5.MT5Connection, "_ensure_connection", connect)
    answer = request_(ticket)
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "account_changed", False), answer
    assert answer["account"] == "demo, Made-Up" and not seen.sent and seen.book == [("BUY", 1.0, 1.09, 0.0)]


def test_an_order_is_not_sent_again_after_a_requote_on_another_account(seen):
    """And its key was stored for the first account, so the same key opened a second position."""
    seen.replies = [lambda _request: seen.TRADE_RETCODE_REQUOTE if go_live(seen) == [] else None]
    for _ in range(2):
        assert place(**ORDER, idempotency_key="k")["error_code"] == "account_changed"
    assert len(seen.sent) == 1 and not seen.book


def test_a_close_of_several_does_not_take_the_rest_for_closed(seen):
    """They are not listed on the other account, so the answer said that something else had closed them."""
    for _ in range(3):
        seen.open(BUY, 0.1, sl=1.09)
    seen.on_send = lambda _request: go_live(seen, 1.0)
    answer = close(symbol="EURUSD", confirm_close_all=True, idempotency_key="k")
    assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "account_changed", True)
    assert "could not be checked to the end" in answer["error"] and answer["account"] == "demo, Made-Up"
    assert len(seen.sent) == 1 and seen.book == [("BUY", 1.0, 1.09, 0.0)]


def test_an_account_that_cannot_be_read_right_before_the_request_holds_nothing_back(seen, monkeypatch):
    """The request can be the stop of a position that is open already."""
    def send(adapter, request, send=mt5.MT5Adapter.order_send):
        monkeypatch.setattr(seen, "account_info", lambda: 1 / 0)
        return send(adapter, request)

    ticket = seen.open(BUY, 0.1, sl=1.09)
    monkeypatch.setattr(mt5.MT5Adapter, "order_send", send)
    assert modify(ticket, stop_loss=1.097)["success"] is True and len(seen.sent) == 1


# --- with an account in the settings


@pytest.fixture
def configured(broker, monkeypatch):
    """MT5_LOGIN names the demo account. With a password, the terminal moves there if mtdata logs in."""
    def _set(password):
        logins = []

        def initialize(login=None, **_more):
            logins.append(login)
            broker.answers = True
            if login:
                broker.login, broker.server, broker.demo = 1, "Made-Up", True
            return True

        for name, value in {"_login_value": 1, "server": "made-up", "password": password}.items():
            monkeypatch.setattr(mt5_config, name, value)
        monkeypatch.setattr(broker, "initialize", initialize)
        assert preview(**ORDER)["preview_ok"] is True
        assert logins == [1 if password else None]
        return logins
    return _set


def test_no_call_takes_the_terminal_away_from_somebody_who_trades_by_hand(broker, configured):
    """A harmless read logged in to the account of the settings again, and the next order by hand went there."""
    logins = configured("secret")
    go_live(broker, 1.0)
    for _ in range(3):
        for answer in (trade_get_open(__cli_raw=True), place(**ORDER), close(ticket=5_000), json_answer("market_ticker", symbol="EURUSD")):
            assert answer["success"] is False and "The terminal is on a real account at Broker-Live, and not on" in str(answer)
    assert (logins, broker.login, broker.sent) == ([1], 777, [])
    go_back(broker)
    assert place(**ORDER)["success"] is True and logins == [1]


@pytest.mark.parametrize("password", ["secret", None])
def test_the_way_back_to_the_account_of_the_settings_is_no_change(broker, configured, password):
    """The refused preview had named the other account, so the next live order was refused with account_changed."""
    configured(password)
    go_live(broker)
    assert preview(**ORDER)["account"] == "real, Broker-Live"
    go_back(broker)
    assert place(**ORDER)["success"] is True


@pytest.mark.parametrize("request_", REQUESTS)
@pytest.mark.parametrize("function", ["order_send", "positions_get"])
def test_a_request_that_only_the_own_account_may_get_is_not_said_to_have_gone_out(
    broker, configured, monkeypatch, request_, function,
):
    """Nothing had left the computer, but the answer said that it went to the first account, and its key was used up."""
    configured(None)
    ticket, real = broker.open(BUY, 0.3, sl=1.09), getattr(mt5.MT5Adapter, function)

    def change_first(adapter, *request, **filters):
        go_live(broker)
        return real(adapter, *request, **filters)

    with monkeypatch.context() as patch:
        patch.setattr(mt5.MT5Adapter, function, change_first)
        answer = request_(ticket)
    assert (answer["error_code"], answer["order_sent"]) == ("account_changed", False), answer
    assert answer["error"] == f"{CHANGED} Nothing was sent." and not broker.sent
    go_back(broker)
    broker.open(BUY, 0.3, sl=1.09, ticket=ticket)
    assert request_(ticket)["success"] is True


@pytest.mark.parametrize("online", [True, False])
def test_a_login_that_fails_is_not_repeated_in_the_same_call(broker, configured, monkeypatch, online):
    """If the terminal showed no account and had no broker, one call logged in 300 times, for up to half a minute each."""
    configured("secret")
    logins, broker.connected = [], online
    monkeypatch.setattr(broker, "initialize", lambda **_account: logins.append(1))
    monkeypatch.setattr(broker, "account_info", lambda: None)
    assert trade_get_open(__cli_raw=True)["success"] is False and not logins
    broker.wait(11)
    assert trade_get_open(__cli_raw=True)["success"] is False and len(logins) == 1


def test_a_terminal_that_was_closed_or_logged_out_gets_its_account_back(broker, configured, monkeypatch):
    """A computer without anybody in front of it has to go on managing its positions."""
    logins = configured("secret")
    go_live(broker)
    monkeypatch.setattr(broker, "terminal_info", lambda info=broker.terminal_info: info() if len(logins) > 1 else None)
    assert place(**ORDER)["account"] == "demo, Made-Up" and logins == [1, 1]
    monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: info() if len(logins) > 2 else None)
    assert "shows no account at the moment" in place(**ORDER)["error"] and len(logins) == 2
    broker.wait(11)
    assert place(**ORDER)["success"] is True and len(logins) == 3


@pytest.mark.parametrize("tool, arguments", [
    ("trade_account_info", {}), ("trade_session_context", {"symbol": "EURUSD"}), ("trade_get_open", {}), ("trade_get_pending", {}),
    ("trade_history", {}), ("trade_journal_analyze", {}), ("trade_risk_analyze", {}), ("trade_stress_test", {"shock_pct": -1}),
    ("trade_var_cvar_calculate", {}), ("trade_execution_quality", {}), ("portfolio_risk_decompose", {}),
    ("trade_idea_compose", {"symbol": "EURUSD"}), ("trade_place", {"symbol": "EURUSD", "order_type": "BUY", "volume": 0.1, **ORDER}),
    ("trade_modify", {"ticket": 5_000, "stop_loss": 1.097}), ("trade_close", {"ticket": 5_000}),
    ("trade_close", {"ticket": 5_000, "dry_run": False}),
    ("wait_event", {"watch_for": [{"type": "position_closed"}], "max_wait_seconds": 5}),
])
def test_without_a_password_no_other_account_is_read_or_changed(broker, configured, tool, arguments):
    bootstrap_tools()
    logins = configured(None)
    go_live(broker, 1.0)
    answer = json_answer(tool, **arguments)
    assert answer["success"] is False and "The terminal is on a real account at Broker-Live, and not on" in str(answer), answer
    assert broker.book == [("BUY", 1.0, 1.09, 0.0)] and not broker.sent and set(logins) == {None}


def test_without_a_password_prices_go_on_and_the_own_account_works(broker, configured):
    configured(None)
    go_live(broker)
    assert json_answer("market_ticker", symbol="EURUSD")["bid"] == 1.1
    broker.login, broker.server, broker.demo = 1, "Made-Up", True
    assert place(**ORDER)["success"] is True and close(ticket=1001)["success"] is True
