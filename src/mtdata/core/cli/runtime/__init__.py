"""What surrounds the run of a tool: log, warnings, and everything that is written beside the answer."""

import io
import json
import logging
import os
import sys
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Iterator, List

from ....bootstrap.env import get_bool_env

# A free number of sys.monitoring. The low ones belong to debuggers, coverage and profilers.
_MONITOR = 4
_PACKAGE = str(Path(__file__).parents[3])
_QUIET_LIBRARIES = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TRANSFORMERS_VERBOSITY": "error",
    "TQDM_DISABLE": "1",
}


def _debug_enabled() -> bool:
    """Check if CLI debug mode is enabled."""
    return get_bool_env("MTDATA_CLI_DEBUG")


def _debug(msg: str) -> None:
    """Print debug message if enabled."""
    if _debug_enabled():
        print(f"[cli-debug] {msg}", file=sys.stderr)


def _argparse_color_enabled() -> bool:
    """Check if argparse color output is enabled."""
    if os.environ.get("NO_COLOR") is not None:
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:
        return False


def _configure_cli_logging() -> None:
    """Keep the log of mtdata quiet, or write all of it to stderr in debug mode."""
    log, debug = logging.getLogger("mtdata"), _debug_enabled()
    handler = logging.StreamHandler(sys.stderr) if debug else logging.NullHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    log.handlers[:] = [handler]
    log.setLevel(logging.DEBUG if debug else logging.WARNING)
    log.propagate = False


class _LinesThatStartWith(io.TextIOBase):
    """Passes on such lines at once and drops all others."""

    def __init__(self, beginnings: tuple[str, ...]) -> None:
        self._beginnings, self._target, self._line = beginnings, sys.stderr, ""

    def write(self, text: str) -> int:
        *lines, self._line = (self._line + text).split("\n")
        for line in lines:
            if line.startswith(self._beginnings):
                print(line, file=self._target, flush=True)
        return len(text)


@contextmanager
def _keep_answer_apart(progress: tuple[str, ...] = ()) -> Iterator[None]:
    """Keep what a tool and its libraries write out of the answer on stdout.

    It is dropped, apart from ``progress`` lines on stderr. In debug mode all of it goes to stderr.
    """
    if _debug_enabled():
        with redirect_stdout(sys.stderr):
            yield
        return
    disabled = logging.root.manager.disable
    environment = {name: os.environ.get(name) for name in _QUIET_LIBRARIES}
    logging.disable(logging.CRITICAL)
    os.environ.update(_QUIET_LIBRARIES)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(_LinesThatStartWith(progress)):
            yield
    finally:
        logging.disable(disabled)
        for name, value in environment.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


@contextmanager
def _caught_exceptions() -> Iterator[List[BaseException]]:
    """Collect what the code of mtdata catches in debug mode. Its tools turn exceptions into answers without a trace."""
    caught: List[BaseException] = []
    if not _debug_enabled() or sys.monitoring.get_tool(_MONITOR) is not None:
        yield caught
        return

    def note(code: Any, _offset: int, problem: BaseException) -> None:
        if code.co_filename.startswith(_PACKAGE):
            caught.append(problem)

    handled = sys.monitoring.events.EXCEPTION_HANDLED
    sys.monitoring.use_tool_id(_MONITOR, "mtdata-cli")
    try:
        sys.monitoring.register_callback(_MONITOR, handled, note)
        sys.monitoring.set_events(_MONITOR, handled)
        yield caught
    finally:
        sys.monitoring.free_tool_id(_MONITOR)


def _print_trace_of(error: Any, caught: List[BaseException]) -> None:
    """Print where the exception came from whose text stands in the error of an answer."""
    text = json.dumps(error, default=str)
    quoted = [problem for problem in caught if str(problem) and json.dumps(str(problem))[1:-1] in text]
    if quoted:  # The first of those that say most. Later ones only pass it on.
        traceback.print_exception(max(quoted, key=lambda problem: len(str(problem))))
