"""Libraries that a command does not need are not loaded. It starts faster, and works if one of them is broken."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ("matplotlib", "numba", "pandas_ta_classic", "PyEMD", "ruptures", "scipy", "sklearn", "statsmodels", "vmdpy")
_PROGRAM = """
import io, json, sys
from contextlib import redirect_stdout

import tests.conftest
from tests.core._terminal import Terminal

broken, commands = json.loads(sys.argv[1])

class Broken:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in broken:
            raise ImportError(f"{name} is broken")

sys.meta_path.insert(0, Broken())
sys.modules["MetaTrader5"] = terminal = Terminal()
from mtdata.core import cli

answers = []
for words in commands:
    out = io.StringIO()
    with redirect_stdout(out):
        status = cli.main([*words, "--json"])
    answers.append([status, json.loads(out.getvalue()), len(terminal.sent)])
print(json.dumps(answers))
"""


def _run_without(broken: tuple[str, ...], *commands: str) -> list[list]:
    """Run commands in a new process in which these libraries cannot be loaded. Return status, answer and orders sent."""
    process = subprocess.run(
        [sys.executable, "-c", _PROGRAM, json.dumps([broken, [command.split() for command in commands]])],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def test_positions_can_be_closed_if_the_libraries_for_analysis_are_broken() -> None:
    answers = _run_without(
        ANALYSIS,
        "trade_get_open",
        "trade_modify --ticket 70002 --stop-loss 70000 --dry-run false",
        "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.0 --take-profit 1.2",
        "trade_close --ticket 70001 --dry-run false",
    )

    assert [status for status, _answer, _sent in answers] == [0, 0, 0, 0]
    assert [sent for _status, _answer, sent in answers] == [0, 1, 1, 2]
