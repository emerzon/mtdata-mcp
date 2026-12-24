"""Files with commands, as editors and Windows PowerShell save them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

COMMANDS = "nope_é\r\n# a comment\r\nnope_é\r\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_the_first_command_of_a_file_survives_its_encoding(tmp_path, encoding) -> None:
    """In a process of its own, because only a real stdin has an encoding."""
    path = tmp_path / "commands.txt"
    path.write_bytes(COMMANDS.encode(encoding))

    with path.open("rb") as commands:
        batch = subprocess.run(
            [sys.executable, "-c", "import tests.conftest; from mtdata.core.cli import main; main(['shell'])"],
            stdin=commands, capture_output=True, timeout=60, cwd=Path(__file__).resolve().parents[3],
        )

    records = [json.loads(line) for line in batch.stdout.decode("utf-8").splitlines()]
    assert [(record["line"], record["command"]) for record in records] == [(1, "nope_é"), (3, "nope_é")]
    assert records[0]["result"]["error"] == "Unknown command: nope_é"
