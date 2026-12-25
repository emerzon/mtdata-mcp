"""Waits on the command line: the examples of the help, and what a command behind ``&&`` can rely on."""

import shlex

import pytest

from mtdata.core.cli.help import EXAMPLES
from tests.core.cli._program import run


@pytest.fixture
def broker(monkeypatch, broker):
    """At five seconds, an order is filled and EURUSD reaches 1.16."""
    monkeypatch.setenv("MT5_SERVER_TZ", "America/New_York+7")  # The program reads its settings itself.
    broker.path("EURUSD", {0: 1.1, 5: 1.16}, last=3_700.0)
    broker.order(700)
    broker.fill(700, after=5)
    return broker


@pytest.mark.parametrize("line", EXAMPLES["wait_event"])
def test_the_examples_of_the_help_succeed(broker, line):
    ended = run("wait_event", *shlex.split(line), "--json")

    assert (ended.status, ended.answer["success"]) == (0, True), ended.answer
    assert ended.answer.get("matched") is (True if "--watch-for" in line else None)


def test_only_with_a_time_limit_does_success_mean_that_the_event_came(broker):
    """The guides put an order behind ``&&``, which goes on after status 0. The end of a candle is a success, too."""
    watching = ["wait_event", "EURUSD", "--watch-for", "sl_hit", "--json"]

    timed, candle = run(*watching, "--max-wait-seconds", "30"), run(*watching, "--timeframe", "M1")

    assert (timed.status, timed.answer["error_code"]) == (1, "wait_event_timeout")
    assert (candle.status, candle.answer["status"], candle.answer["matched"]) == (0, "boundary_reached", False)
