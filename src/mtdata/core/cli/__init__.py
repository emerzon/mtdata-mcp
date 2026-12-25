"""Lightweight command-line entry point."""

import sys
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Optional, Sequence

from mtdata.shared.error_envelope import build_error_payload

from ...shared.version import package_version as cli_version
from ..output_serialization import dumps_json
from . import io_safety as cli_io
from .catalog import (
    HELP_WORDS,
    VERSION_WORDS,
    display_program_name,
    format_root_help,
    known_command_names,
    split_global_options,
    unknown_command_error,
)
from .catalog_cache import (
    catalog_cache_fingerprint,
    is_cacheable_catalog_invocation,
    load_catalog_output,
    store_catalog_output,
)
from .formatting import _format_result_for_cli
from .output_format import (
    CLI_FORMAT_JSON,
    CLI_FORMAT_TOON,
    read_output_format_from_file,
    resolve_cli_output_format_env,
)


def _print_cli_version(*, as_json: bool) -> int:
    version = cli_version()
    if as_json:
        cli_io.write_cli_text(
            dumps_json({"name": "mtdata-cli", "version": version}, indent=None)
        )
    else:
        cli_io.write_cli_text(f"mtdata-cli {version}")
    return 0


def _print_missing_command_error(program: str, *, as_json: bool) -> int:
    payload = build_error_payload(
        "A command is required.",
        code="cli_missing_command",
        operation="cli",
        remediation=f"Run '{program} --help' to list commands.",
        documentation="docs/CLI.md",
    )
    rendered = (
        dumps_json(payload, indent=2)
        if as_json
        else format_root_help(program)
    )
    cli_io.write_cli_text(rendered)
    return 1


def quick_answer(argv: Sequence[str], program: str) -> Optional[int]:
    """Answer what is no command: a request for help on all of them or for the version, or none at all.

    Return the exit status, or None if there is a command to run or a word to look up.
    """
    _options, words = split_global_options(argv)
    rest = split_global_options(words[1:])[1]
    if words and words[0] in HELP_WORDS and all(word.startswith("-") for word in rest):
        cli_io.write_cli_text(format_root_help(program))
        return 0
    if (status := cli_io.invalid_output_format_status(argv)) is not None:
        return status
    if not words:
        return _print_missing_command_error(program, as_json=json_requested(argv))
    if words[0] in VERSION_WORDS and not rest:
        return _print_cli_version(as_json=json_requested(argv))
    return None


def json_requested(argv: Sequence[str]) -> bool:
    try:
        return "--json" in argv or resolve_cli_output_format_env() == CLI_FORMAT_JSON
    except ValueError:  # The setting names another format, and the answer says so.
        return True


def report(error: dict[str, Any], argv: Sequence[str]) -> None:
    """Write an error of the program itself as a tool would answer it."""
    fmt = CLI_FORMAT_JSON if json_requested(argv) else CLI_FORMAT_TOON
    cli_io.write_cli_text(_format_result_for_cli(error, fmt=fmt))


def say_aborted(interrupt: KeyboardInterrupt) -> None:
    """Also repeat what the interrupted tool has noted, such as that an order may have gone out."""
    print("\nAborted by user", *getattr(interrupt, "__notes__", ()), sep="\n", file=sys.stderr)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Handle cheap entry-point modes before importing the full tool graph."""
    try:
        return _main(argv)
    except KeyboardInterrupt as interrupt:
        # Also while the modules of a command are loaded, which takes longer than most commands.
        say_aborted(interrupt)
        return 1
    except Exception as exc:
        if cli_io.is_broken_pipe_error(exc):
            cli_io.silence_broken_pipe()
            return 0
        raise


def _main(argv: Optional[Sequence[str]] = None) -> int:
    """Handle cheap entry-point modes before importing the full tool graph."""
    words = list(sys.argv[1:] if argv is None else argv)
    program = display_program_name(sys.argv[0])
    read_output_format_from_file()
    if (status := quick_answer(words, program)) is not None:
        return status

    name = split_global_options(words)[1][0]
    command = name.replace("-", "_")
    if not name.startswith("-") and command not in {*known_command_names(), "shell", *HELP_WORDS}:
        report(unknown_command_error(name, program), words)
        return 2
    entry = None
    if is_cacheable_catalog_invocation(command, words):
        # Settings of the .env file are read later. The next process looks here before it has them, too.
        entry = {
            "command": command, "argv": words, "program": program, "fingerprint": catalog_cache_fingerprint(),
        }
        if (cached := load_catalog_output(**entry)) is not None:
            cli_io.write_cli_text(cached)
            return 0

    from . import api

    before, sys.argv = sys.argv, [sys.argv[0], *words]
    try:
        if entry is None:
            return api.main()
        written = StringIO()
        try:
            with redirect_stdout(written):
                status = api.main()
        except SystemExit as exc:
            status = exc.code or 0  # argparse ends help pages and errors this way.
        finally:
            if output := written.getvalue():
                cli_io.write_cli_text(output)
        if status == 0 and output:
            store_catalog_output(**entry, output=output)
        return status
    finally:
        sys.argv = before


__all__ = ["main"]
