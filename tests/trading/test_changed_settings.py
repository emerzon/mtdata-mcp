"""The settings file changes while a server runs. Whoever writes the switch or a lower limit into it wants that at once."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from mtdata.bootstrap import settings
from mtdata.bootstrap.settings import load_environment
from mtdata.core.trading import trade_account_info
from tests.trading._broker import BUY, close, modify, place, preview
from tests.trading.test_risk_and_broker_rules import analyze

ORDER = {"stop_loss": 1.095, "take_profit": 1.12}
SWITCH = "MTDATA_TRADING_ENABLED"
SECRET = "made-up-secret"


@pytest.fixture
def server(broker, tmp_path, monkeypatch):
    """Start a program with a settings file and variables of its own. Return the function that writes the file."""
    path = tmp_path / "server.env"
    monkeypatch.setenv("MTDATA_ENV_FILE", str(path))

    def write(text, encoding="utf-8"):
        path.write_text(text, encoding=encoding)
        changed = path.stat().st_mtime_ns + 1_000_000 * next(moments)  # Files can change twice within one tick of the clock.
        os.utime(path, ns=(changed, changed))

    def start(text, **process):
        for name, value in process.items():
            monkeypatch.setenv(name, value)
        write(text)
        monkeypatch.setattr(settings, "_ENV_LOADED", False)
        load_environment()
        write.path = path
        return write

    moments = iter(range(1, 1000))
    return start


def rules():
    answer = trade_account_info(__cli_raw=True)
    return answer["guardrail_rules"], answer["new_exposure_allowed"]


def test_the_switch_in_the_file_stops_a_running_server(broker, server):
    """A new command said that trading was off, and all running servers went on."""
    write = server("MTDATA_TRADE_MAX_VOLUME=1\n")
    held = place(**ORDER)["ticket"]
    waiting = place(order_type="BUY_LIMIT", price=1.05, stop_loss=1.045)["ticket"]
    assert rules() == (["max_volume"], True)
    write(f"MTDATA_TRADE_MAX_VOLUME=1\n{SWITCH}=0\n")
    broker.sent.clear()
    for answer in (preview(**ORDER), place(**ORDER), modify(waiting, price=1.099), modify(held, stop_loss=1.08)):
        assert (answer["success"], answer["guardrail_rule"]) == (False, "trading_disabled")
    assert not broker.sent and rules() == (["trading_disabled", "max_volume"], False)
    assert modify(held, stop_loss=1.097)["success"] is close(ticket=held)["success"] is True
    assert close(ticket=waiting, target="pending")["success"] is True
    write("MTDATA_TRADE_MAX_VOLUME=1\n")
    assert place(**ORDER)["success"] is True


@pytest.mark.parametrize("request_", [
    lambda held, _waiting: modify(held, stop_loss=1.08), lambda _held, waiting: modify(waiting, price=1.099), lambda *_: place(**ORDER),
    lambda *_: analyze(direction="long", stop_loss=1.095), lambda *_: trade_account_info(__cli_raw=True),
])
def test_each_tool_notices_the_switch_by_itself(broker, server, request_):
    """Whichever comes first after the change."""
    write = server("MTDATA_TRADE_MAX_VOLUME=1\n")
    held = place(**ORDER)["ticket"]
    waiting = place(order_type="BUY_LIMIT", price=1.05, stop_loss=1.045)["ticket"]
    write(f"{SWITCH}=0\n")
    broker.sent.clear()
    assert "Orders are switched off" in str(request_(held, waiting)) and not broker.sent


@pytest.mark.parametrize("look", [preview, place])
def test_limits_that_come_and_go_count_with_the_next_order(server, look):
    write = server("MTDATA_TRADE_BLOCKED_SYMBOLS=EURUSD\n")
    assert look(**ORDER)["guardrail_rule"] == "symbol_policy"
    write("MTDATA_TRADE_MAX_VOLUME=0.05\n")
    assert "allows 0.05 lots" in look(**ORDER)["error"]
    write("# nothing any more\n")
    assert look(**ORDER)["success"] is True and rules() == ([], True)


def test_the_variables_of_a_program_go_on_counting_more_than_the_file(server):
    write = server("MTDATA_TRADE_MAX_VOLUME=5\n", MTDATA_TRADE_MAX_VOLUME="0.5", MTDATA_TRADE_BLOCKED_SYMBOLS="")
    write("MTDATA_TRADE_MAX_VOLUME=0.01\nMTDATA_TRADE_BLOCKED_SYMBOLS=GBPUSD\n")
    assert place(volume=0.5, **ORDER)["success"] is True and "allows 0.5 lots" in place(volume=0.6, **ORDER)["error"]
    assert rules()[0] == ["blocked_symbols", "max_volume"]


def test_only_a_switch_that_the_file_turns_off_later_counts_more_than_the_program(server):
    """It can be off in the file for all, and on for the one program that may trade."""
    write = server(f"{SWITCH}=0\n", **{SWITCH: "1"})
    assert place(**ORDER)["success"] is True
    write(f"{SWITCH}=0\nMTDATA_TRADE_MAX_VOLUME=1\n")
    assert place(**ORDER)["success"] is True
    write(f"{SWITCH}=1\n")
    assert place(**ORDER)["success"] is True
    for off in ("0", "off", ""):
        write(f"{SWITCH}={off}\n")
        assert place(**ORDER)["guardrail_rule"] == "trading_disabled"
        write(f"MTDATA_TRADE_MAX_VOLUME=1\n{SWITCH}={off}\n")
        assert place(**ORDER)["guardrail_rule"] == "trading_disabled"
        write(f"{SWITCH}=1\n")
        assert place(**ORDER)["success"] is True


def _delete(write):
    write.path.unlink()


def _append_as_windows_powershell(write):
    """With >> or Out-File. Its version 5, which Windows brings along, writes UTF-16 into every file."""
    with write.path.open("ab") as file:
        file.write(f"{SWITCH}=0\r\n".encode("utf-16-le"))


@pytest.mark.parametrize("spoil, said", [
    (lambda write: write("MTDATA_TRADE_MAX_VOLUME=0.5", encoding="utf-16"), "save the file as UTF-8"),
    (_append_as_windows_powershell, "save the file as UTF-8. A part of it is UTF-16."),
    (lambda write: write("MTDATA_TRADE_MAX_VOLUME=0,5"), "Invalid MTDATA_TRADE_MAX_VOLUME='0,5'"),
    (lambda write: write(f"\n{SWITCH} 0"), f"cannot be read. Write {SWITCH}=VALUE."), (lambda write: write(""), "are gone"),
    (lambda write: write(f'MT5_PASSWORD="{SECRET}"\nMT5_SERVER=Demo{SWITCH}=0'), f"holds MT5_SERVER and {SWITCH}."),
    (_delete, "are gone. If you want none any more, restart mtdata."),
])
def test_a_file_that_cannot_be_read_blocks_new_orders_until_it_can(broker, server, caplog, spoil, said):
    write = server("MTDATA_TRADE_MAX_VOLUME=0.5\n")
    held = place(**ORDER)["ticket"]
    spoil(write)
    for answer in (preview(**ORDER), place(**ORDER), place(**ORDER)):
        assert answer["success"] is False and said in answer["error"] and SECRET not in str(answer)
    assert caplog.text.count("Orders are blocked. ") == 1 and len(broker.sent) == 1
    assert close(ticket=held)["success"] is True
    write("MTDATA_TRADE_MAX_VOLUME=0.5\n")
    assert place(**ORDER)["success"] is True


def test_a_change_is_logged_once_and_an_unchanged_file_is_not_read(server, caplog, monkeypatch):
    write = server("MTDATA_TRADE_MAX_VOLUME=0.5\n")
    write("MTDATA_TRADE_MAX_VOLUME=0.5\nCLIENT_TZ=UTC\n")  # changes no limit
    place(**ORDER)
    write("MTDATA_TRADE_MAX_VOLUME=0.05\nMTDATA_TRADE_LOTS=1\n")
    place(**ORDER)
    monkeypatch.setattr(settings._SettingsFile, "read", lambda _file: 1 / 0)
    place(**ORDER)
    said = [row.getMessage() for row in caplog.records if row.name == "mtdata.bootstrap.settings"]
    assert said[0].endswith("server.env have changed. These limits count now: max_volume.")
    assert len(said) == 2 and said[1].startswith("MTDATA_TRADE_LOTS is no setting of mtdata")


def test_the_first_order_with_a_new_magic_number_can_be_repeated_with_its_key(broker, server):
    """It went out with the new number, but its key was stored with the old one, so the repetition was a conflict."""
    write = server("MTDATA_ORDER_MAGIC=1\n")
    write("MTDATA_ORDER_MAGIC=77\n")
    assert place(**ORDER, idempotency_key="k")["magic"] == 77
    assert place(**ORDER, idempotency_key="k")["duplicate"] is True and len(broker.sent) == 1


def test_an_order_waits_for_limits_that_another_call_is_reading(broker, server, monkeypatch):
    """It went out with the old ones."""
    def read(file, stamp, read=settings._SettingsFile.read_limits_again):
        reading.set()
        assert go_on.wait(10)
        return read(file, stamp)

    write = server("MTDATA_TRADE_MAX_VOLUME=1\n")
    reading, go_on = Event(), Event()
    monkeypatch.setattr(settings._SettingsFile, "read_limits_again", read)
    write(f"{SWITCH}=0\n")
    with ThreadPoolExecutor() as pool:
        look = pool.submit(rules)
        assert reading.wait(10)
        order = pool.submit(place, **ORDER)
        with pytest.raises(TimeoutError):
            order.result(timeout=0.2)
        go_on.set()
    assert order.result()["guardrail_rule"] == "trading_disabled" and look.result()[1] is False


def test_an_error_that_nobody_expects_blocks_orders_too(server, monkeypatch):
    write = server("MTDATA_TRADE_MAX_VOLUME=1\n")
    monkeypatch.setattr(settings, "read_trade_limits", lambda: 1 / 0)
    write("MTDATA_TRADE_MAX_VOLUME=0.05\n")
    for _ in range(2):
        assert place(**ORDER)["guardrail_rule"] == "trading_disabled"


def test_a_program_without_a_file_notices_the_first_one(broker, monkeypatch, tmp_path):
    path = tmp_path / ".env"
    monkeypatch.setattr(settings, "find_env_file", lambda: path if path.is_file() else None)
    monkeypatch.setattr(settings, "_ENV_LOADED", False)
    load_environment()
    assert place(**ORDER)["success"] is True
    path.write_text(f"{SWITCH}=0\n")
    assert place(**ORDER)["guardrail_rule"] == "trading_disabled"


def test_an_order_that_waited_for_its_turn_minds_the_switch(broker, server):
    """The file is read again for each try, also after the broker has asked for a new price."""
    write = server("MTDATA_TRADE_MAX_VOLUME=0.5\n")
    broker.replies = [lambda _request: write(f"{SWITCH}=0\n") or broker.TRADE_RETCODE_REQUOTE]
    assert place(**ORDER)["guardrail_rule"] == "trading_disabled" and len(broker.sent) == 1 and not broker.book
    assert broker.open(BUY, 0.1) and not broker.replies
