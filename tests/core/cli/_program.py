"""Runs the program mtdata-cli in this process, from its entry point on."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from typing import Any, Callable, NamedTuple, Optional, TextIO, Union
from unittest.mock import patch

from mtdata.core import cli


class Ended(NamedTuple):
    """How a run ended, and what it wrote."""

    status: int
    out: str
    err: str

    @property
    def answer(self) -> Any:
        return json.loads(self.out)

    @property
    def records(self) -> list[dict[str, Any]]:
        """The lines that a batch answers with."""
        return [json.loads(line) for line in self.out.splitlines()]


def run(*argv: str, stdin: Optional[Union[str, TextIO]] = None) -> Ended:
    """Run one command, or with the command ``shell`` a batch of lines from ``stdin``."""
    out, err = StringIO(), StringIO()
    with (
        patch.object(sys, "argv", ["mtdata-cli", *argv]),
        patch.object(sys, "stdin", StringIO(stdin) if isinstance(stdin, str) else stdin or StringIO()),
        redirect_stdout(out),
        redirect_stderr(err),
    ):
        try:
            status = cli.main()
        except SystemExit as exc:
            status = exc.code or 0
    return Ended(status, out.getvalue(), err.getvalue())


def offer(monkeypatch, **tools: Callable[..., Any]) -> None:
    """Put made-up tools in the place of all others. The entry point knows the names of real tools only."""
    from mtdata.core.cli import api

    found = {name: {"func": tool, "meta": {"description": f"Made-up {name}."}} for name, tool in tools.items()}
    monkeypatch.setattr(api, "discover_tools", lambda *_modules: found)
