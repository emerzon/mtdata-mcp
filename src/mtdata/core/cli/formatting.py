import re
from typing import Any

from ...utils.minimal_output import format_result_minimal
from ..output_serialization import dumps_json
from .catalog import current_cli_program_name
from .output_format import CLI_FORMAT_JSON, resolve_cli_output_format_env

# In JSON, a double quote inside a text comes with a backslash.
_SYMBOL_SEARCH_CALL_PATTERN = re.compile(
    r"""symbols_list\(search_term=(?P<quote>\\?['"])(?P<term>.*?)(?P=quote)\)"""
)


def _with_cli_commands(text: str) -> str:
    """Show the advice to search for a symbol as a command that can be typed."""
    program = current_cli_program_name()
    return _SYMBOL_SEARCH_CALL_PATTERN.sub(
        lambda match: (
            f"{program} symbols_list --search-term "
            f"{match.group('quote')}{match.group('term')}{match.group('quote')}"
        ),
        text,
    )


def _resolve_cli_formatter(args: Any) -> str:
    if bool(getattr(args, "json", False)):
        return CLI_FORMAT_JSON
    return resolve_cli_output_format_env()


def _format_result_for_cli(result: Any, *, fmt: str, cmd_name: str = "", precision: Any = None) -> str:
    """Write an answer as JSON or as text."""
    if fmt == CLI_FORMAT_JSON:
        text = dumps_json({"text": result} if isinstance(result, str) else result)
    else:
        text = format_result_minimal(result, tool_name=cmd_name, precision=precision)
    return _with_cli_commands(text)
