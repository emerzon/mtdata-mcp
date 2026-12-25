"""Libraries that a command does not need are not loaded. It starts faster, and works if one of them is broken."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = (
    "matplotlib", "numba", "pandas_ta_classic", "PyEMD", "pywt", "ruptures", "scipy", "skimage", "sklearn", "statsmodels",
    "tsdownsample", "vmdpy",
)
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
print(json.dumps([answers, [name for name in sys.modules if "." not in name]]))
"""


def _run(*commands: str, broken: tuple[str, ...] = ()) -> tuple[list[list], set[str]]:
    """Run commands in a new process. Return status, answer and orders sent of each, and what the process has loaded."""
    process = subprocess.run(
        [sys.executable, "-c", _PROGRAM, json.dumps([broken, [command.split() for command in commands]])],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 0, process.stderr
    answers, loaded = json.loads(process.stdout)
    return answers, set(loaded)


@pytest.mark.parametrize("broken", [(), ANALYSIS], ids=["installed", "broken"])
def test_trading_commands_do_without_the_libraries_for_analysis(broken) -> None:
    """Neither an order nor its size waits for them, and a position can be closed if one of them is broken."""
    answers, loaded = _run(
        "trade_get_open",
        'trade_risk_analyze XRPUSD --direction long --stop-loss 1.06 --sizing {"risk_pct":1}',
        "trade_modify --ticket 70002 --stop-loss 70000 --dry-run false",
        "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.0 --take-profit 1.2",
        "trade_close --ticket 70001 --dry-run false",
        broken=broken,
    )

    assert [status for status, _answer, _sent in answers] == [0, 0, 0, 0, 0]
    assert [sent for _status, _answer, sent in answers] == [0, 0, 1, 1, 2]
    assert answers[1][1]["trade_evaluation"]["commission_per_lot"] > 0
    assert loaded.isdisjoint(ANALYSIS)


def test_bars_load_no_libraries_for_indicators_filters_and_words_like_yesterday() -> None:
    [(status, answer, _sent)], loaded = _run("data_fetch_candles XRPUSD --limit 3 --start 2026-12-01")

    assert (status, len(answer["data"])) == (0, 3)
    assert loaded.isdisjoint({"dateparser", "matplotlib", "pandas_ta_classic", "PyEMD", "vmdpy"})


def test_an_indicator_says_which_library_is_broken() -> None:
    [(status, answer, _sent)], _loaded = _run(
        "data_fetch_candles XRPUSD --limit 3 --indicators rsi(3)", broken=("pandas_ta_classic",),
    )

    assert status == 1
    assert "pandas_ta_classic is broken" in answer["error"]
