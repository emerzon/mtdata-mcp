"""The commands of the tuning guide work on made-up bars, with few test points so that they are quick."""

import re
import shlex
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run

pytest.importorskip("optuna")
_mt5_stub = Terminal()
GUIDE = (Path(__file__).resolve().parents[2] / "docs/forecast/TUNING.md").read_text(encoding="utf-8").replace("\\\n", " ")


def _commands() -> list[str]:
    commands = re.findall(r"^mtdata-cli (forecast_\w+ .+)$", GUIDE, re.MULTILINE)
    rows = re.search(r"\| You want to \| Add \|\n\|[-|]+\|\n(.*?)\n\n", GUIDE, re.DOTALL).group(1).splitlines()
    return [*commands, *(f"forecast_tune_optuna EURUSD {re.search(r'`(.+?)`', row).group(1)}" for row in rows)]


@pytest.mark.parametrize("command", _commands())
def test_a_command_of_the_tuning_guide_works(monkeypatch, command):
    connect(monkeypatch, _mt5_stub)
    # The made-up market is three months old.
    for shown, days in (("2026-01-01", 60), ("2026-06-30", 10)):
        command = command.replace(shown, str(datetime.now(timezone.utc).date() - timedelta(days)))
    words = shlex.split(re.sub(r" --steps \d+", "", command))
    words[1] = "BTCUSD"
    answer = run(*words, "--steps", "2", "--n-trials", "2", "--json").answer
    assert answer.get("success") is True, answer
