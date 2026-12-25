"""Ctrl+C ends what runs, and never lets a later order of a batch go out."""

from __future__ import annotations

from io import StringIO

import pytest

from mtdata.core.cli import api
from tests.core.cli._program import offer, run

ORDER = "trade_place EURUSD --volume 0.01 --order-type BUY --dry-run false --json\n"


@pytest.fixture
def orders(monkeypatch) -> list[str]:
    """What reaches a made-up trade_place. The made-up wait_event before it is interrupted."""
    sent: list[str] = []

    def wait_event(symbol: str, __cli_raw: bool = False) -> dict:
        raise KeyboardInterrupt

    def trade_place(symbol: str, volume: float, order_type: str, dry_run: bool = True, __cli_raw: bool = False) -> dict:
        sent.append(order_type)
        return {"success": True}

    offer(monkeypatch, wait_event=wait_event, trade_place=trade_place)
    return sent


def test_an_interrupted_wait_keeps_the_order_after_it_from_going_out(orders) -> None:
    batch = run("shell", stdin="wait_event EURUSD\n" + ORDER)

    assert orders == []
    assert batch.status == 1
    (record,) = batch.records
    assert (record["line"], record["command"], record["success"], record["status"]) == (1, "wait_event EURUSD", False, 1)
    assert record["result"]["error_code"] == "interrupted"
    assert "trade_get_open" in record["result"]["remediation"]


def test_an_interrupt_while_a_command_loads_its_modules_ends_the_batch(monkeypatch, orders) -> None:
    offered, loads = api.discover_tools, []

    def load(*modules):
        loads.append(modules)
        if len(loads) == 1:
            raise KeyboardInterrupt
        return offered()

    monkeypatch.setattr(api, "discover_tools", load)

    batch = run("shell", stdin=ORDER + ORDER)

    assert orders == []
    assert batch.status == 1
    assert [(row["line"], row["result"]["error_code"]) for row in batch.records] == [(1, "interrupted")]


def test_an_interrupt_between_two_lines_ends_the_batch(orders) -> None:
    class Keyboard(StringIO):
        def readline(self, *_size) -> str:
            line = super().readline()
            if self.tell() > len(ORDER):
                raise KeyboardInterrupt
            return line

    batch = run("shell", stdin=Keyboard(ORDER + ORDER))

    assert orders == ["BUY"]
    assert batch.status == 1
    assert [(row["line"], row["success"]) for row in batch.records] == [(1, True), (2, False)]
    assert batch.records[1]["command"] is None


@pytest.mark.parametrize("mode", ["single command", "batch", "prompt"])
def test_an_interrupted_order_says_that_it_may_have_gone_out(monkeypatch, capsys, mode) -> None:
    def trade_place(symbol: str, __cli_raw: bool = False) -> dict:
        interrupt = KeyboardInterrupt()
        interrupt.add_note("An order may have been carried out.")
        raise interrupt

    offer(monkeypatch, trade_place=trade_place)
    if mode == "prompt":
        typed = iter(["trade_place EURUSD", "exit"])
        monkeypatch.setattr("builtins.input", lambda _prompt: next(typed))
        api.run_shell()
        said = capsys.readouterr().err
    elif mode == "batch":
        (record,) = run("shell", stdin="trade_place EURUSD\n").records
        said = record["result"]["error"]
    else:
        said = run("trade_place", "EURUSD").err

    assert "An order may have been carried out." in said


def test_a_wrong_command_before_the_interrupt_still_decides_the_exit_status(orders) -> None:
    assert run("shell", stdin="nonsense\nwait_event EURUSD\n").status == 2


@pytest.mark.parametrize("interrupted", ["loading", "running"])
def test_an_interrupt_leads_back_to_the_prompt(monkeypatch, capsys, orders, interrupted) -> None:
    offered = api.discover_tools
    if interrupted == "loading":
        loads = iter([KeyboardInterrupt, None])

        def load(*modules):
            if (interrupt := next(loads)) is not None:
                raise interrupt
            return offered()

        monkeypatch.setattr(api, "discover_tools", load)
    typed = iter(["wait_event EURUSD", ORDER.strip(), "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(typed))

    assert api.run_shell() == 0
    assert orders == ["BUY"]
    assert "Aborted by user" in capsys.readouterr().err


@pytest.mark.parametrize("interrupted", ["loading", "running"])
def test_a_single_command_ends_without_a_traceback(monkeypatch, orders, interrupted) -> None:
    if interrupted == "loading":
        def load(*modules):
            raise KeyboardInterrupt

        monkeypatch.setattr(api, "discover_tools", load)

    ended = run("wait_event", "EURUSD")

    assert (ended.status, ended.out, ended.err.strip()) == (1, "", "Aborted by user")
