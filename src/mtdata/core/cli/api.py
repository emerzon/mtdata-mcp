"""The commands of mtdata-cli, one for each tool with options made from its parameters, and the shell."""

import argparse
import codecs
import contextvars
import json
import logging
import re
import shlex
import sys
import textwrap
import traceback
import warnings
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from itertools import takewhile
from typing import (
    Any,
    ContextManager,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from mtdata.shared.error_envelope import (
    build_error_payload,
    is_wrong_request,
    normalize_error_payload,
)
from mtdata.shared.output_contract import resolve_output_contract
from mtdata.shared.request_context import begin_client_call, ensure_request_id_scope

from ...bootstrap.settings import load_environment
from ...bootstrap.tools import bootstrap_tools, cli_tool_module_names
from ...shared.tool_policy import LIVE_TRADE_MUTATION_TOOLS, LIVE_TRADE_MUTATION_WARNING
from ...utils.coercion import parse_bool_like
from ...utils.security import redact_url_credentials
from .._mcp_server import advice_on_name
from .._mcp_tools import get_tool_functions, shape_public_tool_output
from ..output_serialization import dumps_json
from ..tool_texts import as_flags
from . import io_safety as cli_io
from . import quick_answer, report, say_aborted
from .catalog import (
    HELP_WORDS,
    SESSION_TIMEFRAME_COMMANDS,
    display_program_name,
    known_command_names,
    split_global_options,
    unknown_command_error,
)
from .formatting import (
    _format_result_for_cli,
    _resolve_cli_formatter,
)
from .help import (
    EXAMPLES,
    HelpFormatter,
    example_lines,
    find_commands,
    first_line,
    parameters_of,
    print_extended_help,
)
from .output_format import (
    CLI_FORMAT_JSON,
    resolve_cli_output_format_env,
)
from .parsing import discovery as cli_discovery
from .parsing.discovery import _case_insensitive_choice_parser
from .runtime import (
    _argparse_color_enabled,
    _caught_exceptions,
    _configure_cli_logging,
    _debug,
    _debug_enabled,
    _keep_answer_apart,
    _print_trace_of,
)
from .runtime import commands as cli_commands
from .runtime.commands import missing_argument_guidance

logger = logging.getLogger(__name__)


# A number in the place of the symbol is probably a ticket here. Some brokers have symbols like that, too.
_WITH_TICKET = frozenset({"trade_close", "trade_get_open", "trade_get_pending", "trade_history"})
# Warnings for the developers of a library, not for its users.
_FOR_DEVELOPERS = (DeprecationWarning, PendingDeprecationWarning, FutureWarning, ImportWarning, ResourceWarning)


def _local_clock(cmd_name: str) -> ContextManager[None]:
    """The user of the command line sees the clock of this computer, so the end of an order may count on it."""
    if cmd_name not in LIVE_TRADE_MUTATION_TOOLS:
        return nullcontext()
    from ..trading.time import local_clock

    return local_clock()


def _invoke_cli_tool_function(
    func: Any, *, args: Any, cmd_name: str, kwargs: Dict[str, Any]
) -> Any:
    progress = cmd_name == "report_generate" and getattr(kwargs.get("request"), "progress", False)
    with ensure_request_id_scope() as request_id:
        with (
            warnings.catch_warnings(record=True, action="always") as raised,
            _caught_exceptions() as caught,
            _keep_answer_apart(("report_generate progress ",) if progress else ()),
            _local_clock(cmd_name),
        ):
            own = contextvars.copy_context()  # so that the time of this command does not count for what comes after it
            own.run(begin_client_call, over_mcp=False)
            result = own.run(func, **kwargs)
        failed = _result_has_tool_error(result)
        # The log has the trace of an exception that left the tool.
        if failed and isinstance(result, dict) and result.get("error_code") != "tool_execution_error":
            _print_trace_of(result.get("error"), caught)
        (logger.warning if failed else logger.debug)(
            "transport=cli event=finish operation=%s success=%s request_id=%s", cmd_name, not failed, request_id
        )

    library_warnings: List[Dict[str, str]] = []
    for record in raised:
        # Only the message: the file, the line and the source in it are for developers, too.
        warning = {"code": "library_warning", "message": " ".join(str(record.message).split())}
        if warning["message"] and warning not in library_warnings and not issubclass(record.category, _FOR_DEVELOPERS):
            library_warnings.append(warning)

    if library_warnings:
        if not isinstance(result, dict):
            result = {"success": True, "data": result}
        own = result.get("warnings") or []
        result = {**result, "warnings": [*([own] if isinstance(own, str) else own), *library_warnings]}

    if isinstance(result, dict) and _result_has_tool_error(result):
        result = normalize_error_payload(
            result, default_code="tool_error", request_id=request_id, operation=cmd_name
        )
        symbol = str(getattr(kwargs.get("request"), "symbol", None) or "")
        if result.get("error_code") == "symbol_not_found" and symbol.isdigit() and cmd_name in _WITH_TICKET:
            result["remediation"] = f"If {symbol} is a ticket, write --ticket {symbol}."
    return result


from ...shared.constants import TIMEFRAME_MAP
from ..unified_params import add_global_args_to_parser

# Types for discovered metadata
ToolInfo = Dict[str, Any]

_INTERACTIVE_SHELL_SESSION_DEPTH = 0
_BACKGROUND_COMMAND_REMEDIATION = (
    "Use an interactive 'mtdata-cli shell', an MCP server, or the Web API so "
    "the training worker remains alive. Stdin shell batches cannot retain workers."
)


# With these options a command needs no time frame, or refuses one.
_INSTEAD_OF_A_TIMEFRAME = {"wait_event": {"max_wait_seconds"}, "volume_profile_levels": {"start", "end"}}


def _apply_session_timeframe(parser: argparse.ArgumentParser, args: Any, func_info: Dict[str, Any]) -> None:
    """Use the time frame that stands before the command, unless the command has one of its own."""
    timeframe = getattr(args, "_global_timeframe", None)
    if timeframe is None:
        return
    name = {"confluence_levels": "pivot_timeframe", "forecast_optimize_hints": "timeframes"}.get(
        args.command, "timeframe"
    )
    if name not in {param["name"] for param in func_info["params"]}:
        parser.error(f"--timeframe is not supported by command '{args.command}'.")
    given = getattr(args, "_given_options", {})
    if name not in given and not _INSTEAD_OF_A_TIMEFRAME.get(args.command, set()) & given.keys():
        setattr(args, name, [timeframe] if name == "timeframes" else timeframe)


def _render_cli_result(result: Any, *, args: Any, cmd_name: str) -> Any:
    if cmd_name == "tools_list":
        from .contract import add_command_line_forms

        result = add_command_line_forms(result)
    result = shape_public_tool_output(
        result,
        tool_name=cmd_name,
        contract_state=resolve_output_contract(args),
        output_fields=getattr(args, "output_fields", None),
    )
    output = _format_result_for_cli(
        result,
        fmt=_resolve_cli_formatter(args),
        precision=getattr(args, "precision", None),
    )
    if output:
        cli_io.write_cli_text(output)
    return result


def _result_has_tool_error(result: Any) -> bool:
    if isinstance(result, dict):
        if result.get("preview_ok") is False:
            return True
        preview = result.get("preview")
        if isinstance(preview, dict) and preview.get("preview_ok") is False:
            return True
        if result.get("success") is False:
            return True
        if bool(result.get("no_action", False)) and result.get("success") is not True:
            return True
        err = result.get("error")
        if isinstance(err, str):
            return bool(err.strip())
        return err not in (None, False)
    if isinstance(result, str):
        return result.strip().lower().startswith("error:")
    return False


def _result_exit_status(result: Any) -> int:
    if not _result_has_tool_error(result):
        return 0
    if isinstance(result, dict) and is_wrong_request(result.get("error_code")) and not result.get("order_sent"):
        return 2
    return 1


def _render_cli_result_status(result: Any, *, args: Any, cmd_name: str) -> int:
    rendered_result = _render_cli_result(result, args=args, cmd_name=cmd_name)
    return _result_exit_status(rendered_result)


_CLI_NEAR_MISS_REMEDIATIONS: Dict[tuple[str, str], str] = {
    ("trade_place", "--direction"): (
        "trade_place uses --order-type/--side (BUY/SELL), not --direction. "
        "--direction belongs to trade_idea_compose."
    ),
    ("patterns_detect", "--limit"): (
        "patterns_detect does not take --limit. Use --top-k for the number of rows "
        "and --lookback for how many bars back they may be."
    ),
    ("patterns_detect", "--pattern"): (
        "patterns_detect does not take --pattern. Use --mode to choose the detector "
        "family, and --whitelist to filter candlestick detector names."
    ),
    ("regime_detect", "--limit"): (
        "regime_detect does not take --limit. Use --lookback for the number of bars, and --max-regimes for the number of "
        "earlier regimes to list."
    ),
    ("regime_detect", "--threshold"): (
        "--threshold is gone. bocpd judges a change by all bars since then, not by the newest one alone, so leave this "
        "option out."
    ),
    ("regime_detect", "--target"): "--target is gone. All methods look at returns, so leave this option out.",
    ("trade_risk_analyze", "--volume"): (
        "trade_risk_analyze computes suggested_volume from --sizing and --stop-loss. "
        "Use trade_place --volume to preview a specific lot size."
    ),
    ("market_microstructure_analyze", "--timeframe"): (
        "market_microstructure_analyze is a tick-window tool. Use --minutes-back "
        "and --bucket-seconds, not a candle --timeframe."
    ),
    ("indicators_describe", "--indicator"): (
        "indicators_describe takes the catalog name positionally or with --name."
    ),
    **{
        (tool, flag): (
            f"{flag} only changed the score of levels, which said nothing about them. "
            "The score is gone, so leave this option out."
        )
        for tool in ("support_resistance_levels", "confluence_levels")
        for flag in ("--volume-weighting", "--reaction-bars", "--adx-period", "--decay-half-life-bars")
    },
    ("volume_profile_levels", "--reference-price"): (
        "--reference-price had next to no effect and is gone. The answer shows where the "
        "current price stands, so leave this option out."
    ),
    ("market_scan", "--lookback"): (
        "--lookback is gone. Each scan loads the bars that its settings need, so leave this option out."
    ),
}


def _as_parameter(option: str) -> str:
    return option.lstrip("-").replace("-", "_")


class _CLIArgumentParser(argparse.ArgumentParser):
    """Emit parse failures in the selected CLI transport format."""

    request_model: Any = None  # It explains the names that a command had before.

    def error(self, message: str) -> None:
        words = split_global_options(sys.argv[1:])[1]
        command = words[0].replace("-", "_") if words and not words[0].startswith("-") else "cli"
        program = display_program_name(sys.argv[0]) + ("" if command == "cli" else f" {command}")
        _start, needs, names = message.partition("the following arguments are required: ")
        missing = [name.split("/")[0].lstrip("-").replace("-", "_") for name in names.split(", ") if name]
        unknown = []
        options = [word.partition("=")[0] for word in words if word.startswith("--")]
        strangers = [option for option in dict.fromkeys(options) if option not in self._option_string_actions]
        if needs or message.startswith("unrecognized arguments:"):
            unknown = strangers
        elif strangers and message.startswith("argument ") and ": invalid " in message:
            # The value of a wrong option lands in the first argument of the command, which nobody has given.
            unknown, message = strangers, f"unrecognized arguments: {', '.join(strangers)}"
        example = None
        if needs:
            message = f"Missing required argument(s): {', '.join(missing)}."
            if unknown:
                message += f" Unrecognized argument(s): {', '.join(unknown)}."
            example = missing_argument_guidance(command, missing)[1]
        report(
            build_error_payload(
                message,
                code="invalid_input",
                operation=command,
                remediation=self._advice(command, words[1:], missing, unknown)
                or f"Run '{program} --help' to inspect valid arguments.",
                example=example,
                details={
                    key: value
                    for key, value in {"missing_arguments": missing, "unrecognized_arguments": unknown}.items()
                    if needs and value
                },
            ),
            sys.argv[1:],
        )
        self.exit(2)

    def _advice(self, command: str, words: List[str], missing: List[str], unknown: List[str]) -> Optional[str]:
        """What to write instead, if there is a good guess."""
        for option in unknown:
            if hint := _CLI_NEAR_MISS_REMEDIATIONS.get((command, option)):
                return hint
        if "ticket" in missing and words and words[0].isdigit():
            return f"Write --ticket {words[0]}."
        known = {
            _as_parameter(name)
            for action in self._actions if action.help != argparse.SUPPRESS
            for name in action.option_strings
        }

        def in_options(text: str) -> str:
            return re.sub(r"\w+", lambda word: f"--{word[0].replace('_', '-')}" if word[0] in known else word[0], text)

        advice = [(option, advice_on_name(_as_parameter(option), known, self.request_model)) for option in unknown]
        if any(text for _option, text in advice):
            texts = [f"{option}: {in_options(text)}" for option, text in advice if text]
            return " ".join(text if text.endswith(("?", ".")) else f"{text}." for text in texts)
        if missing:
            return missing_argument_guidance(command, missing)[0] or f"Provide: {', '.join(missing)}."
        return None


def discover_tools(module_names: Optional[Tuple[str, ...]] = None) -> Dict[str, ToolInfo]:
    """Load these tool modules, or all. Return the tools with what is published of each."""
    bootstrap_tools(module_names)
    return {
        name: {"func": func, "meta": cli_discovery.published_texts(func)}
        for name, func in get_tool_functions().items()
        if func.__module__.startswith("mtdata.")
    }


def _create_command_handler(func_info: Dict[str, Any], *, cmd_name: str):
    """Build the function that runs a command. Training in the background needs a process that goes on."""
    command_func = cli_commands.create_command_function(
        func_info,
        cmd_name=cmd_name,
        render_cli_result=_render_cli_result,
        result_exit_status=_result_exit_status,
        invoke_tool_function=_invoke_cli_tool_function,
        debug=_debug,
    )

    def run_command(args: Any) -> int:
        if _INTERACTIVE_SHELL_SESSION_DEPTH > 0:
            return command_func(args)
        problem = None
        if cmd_name == "forecast_train":
            if parse_bool_like(getattr(args, "wait", None)) is False:
                problem = (
                    "One-shot CLI and stdin batches cannot use --wait false because the process exits after the command."
                )
            args.wait = "true"
        elif cmd_name == "forecast_generate" and parse_bool_like(getattr(args, "async_mode", None)) is True:
            problem = "Asynchronous forecast generation cannot run in a one-shot CLI process."
        if problem is None:
            return command_func(args)
        return _render_cli_result_status(
            build_error_payload(
                problem,
                code="cli_background_process_required",
                operation=cmd_name,
                remediation=_BACKGROUND_COMMAND_REMEDIATION,
                documentation="docs/FORECAST.md#background-training--model-store",
            ),
            args=args,
            cmd_name=cmd_name,
        )

    return run_command


def _add_tool_command_arguments(
    parser: argparse.ArgumentParser,
    *,
    cmd_name: str,
    func_info: Dict[str, Any],
    param_docs: Optional[Dict[str, str]] = None,
) -> None:
    """Add the exact command-specific and universal CLI argument contract."""
    cli_discovery.refuse_repeated_options(parser)
    cli_discovery.add_dynamic_arguments(
        parser,
        func_info,
        param_docs=param_docs,
        cmd_name=cmd_name,
        debug=_debug,
    )
    add_global_args_to_parser(
        parser.add_argument_group("output options, the same for all commands"),
        exclude_params=[param["name"] for param in func_info["params"]],
        suppress_defaults=True,
    )


def main() -> int:
    """Run the command line in sys.argv."""
    try:
        return _main()
    except Exception as exc:
        if cli_io.is_broken_pipe_error(exc):
            cli_io.silence_broken_pipe()
            return 0
        raise


def _report_unavailable(command: str, problem: Exception) -> int:
    """Say that the tools of a command could not be loaded, which is no mistake in the command."""
    if _debug_enabled():
        traceback.print_exc()
    report(
        build_error_payload(
            f"{command} could not be loaded. {type(problem).__name__}: {problem}",
            code="tool_unavailable",
            operation=command,
            remediation=(
                "Install or repair the library that the error names. MTDATA_CLI_DEBUG=1 shows the whole traceback."
            ),
        ),
        sys.argv[1:],
    )
    return 1


_TIMEFRAMES = tuple(TIMEFRAME_MAP)


def _global_parser(program: str, *, prog: Optional[str] = None, **texts: Any) -> _CLIArgumentParser:
    """The parser of the options that stand before the command, or after `shell`."""
    parser = _CLIArgumentParser(
        prog=prog or program,
        allow_abbrev=False,
        suggest_on_error=True,
        color=_argparse_color_enabled(),
        **texts,
    )
    add_global_args_to_parser(parser, suppress_defaults=prog is not None)
    parser.add_argument(
        "--timeframe",
        dest="_global_timeframe",
        type=_case_insensitive_choice_parser(_TIMEFRAMES),
        choices=_TIMEFRAMES,
        default=argparse.SUPPRESS,
        metavar="TIMEFRAME",
        help=(
            "Default MT5 timeframe for shell child commands that accept a timeframe. For confluence_levels, "
            "this defaults --pivot-timeframe instead."
        ),
    )
    return parser


def _shell_parser(program: str) -> _CLIArgumentParser:
    return _global_parser(
        program,
        prog=f"{program} shell",
        description=(
            "Run an interactive mtdata-cli session or read a batch from stdin. Enter ordinary command lines without "
            "the mtdata-cli prefix; blank lines and comments are ignored, and exit or quit stops the session. Batch "
            "output is one JSON envelope per command (NDJSON) with a stable key set: line, command, success, status, "
            "and result. result is a parsed JSON object when the child printed JSON, otherwise the rendered stdout "
            "string."
        ),
    )


def _command_parser(program: str, command: str, tool: ToolInfo) -> tuple[_CLIArgumentParser, Dict[str, Any]]:
    """The parser of one command, and what is known of its parameters."""
    func_info = parameters_of(tool)
    meta, names = tool.get("meta") or {}, {param["name"] for param in func_info["params"]}
    summary = textwrap.fill(as_flags(meta.get("description") or first_line(func_info["doc"]), names), 100)
    if command in LIVE_TRADE_MUTATION_TOOLS:
        summary += f"\n\n{LIVE_TRADE_MUTATION_WARNING}"
    if command in EXAMPLES:
        summary += "\n\nExamples:\n  " + "\n  ".join(example_lines(program, command, func_info["params"]))
    parser = _CLIArgumentParser(
        prog=f"{program} {command}",
        description=summary,
        formatter_class=HelpFormatter,
        allow_abbrev=False,
        suggest_on_error=True,
        color=_argparse_color_enabled(),
    )
    parser.request_model = func_info.get("request_model")
    _add_tool_command_arguments(
        parser, cmd_name=command, func_info=func_info, param_docs=meta.get("param_docs")
    )
    for action in parser._actions:
        action.help = action.help and as_flags(action.help, names)
    return parser, func_info


def _main() -> int:
    """Run one command line. Only the tools and the parser of its command are loaded."""
    argv = sys.argv[1:]
    program = display_program_name(sys.argv[0])
    try:
        load_environment()
    except ValueError as exc:
        report(
            build_error_payload(
                exc,
                code="invalid_configuration",
                operation="cli",
                remediation="Correct the setting, in the environment or in the .env file, and run the command again.",
                documentation="docs/ENV_VARS.md",
            ),
            argv,
        )
        return 2
    if (status := quick_answer(argv, program)) is not None:
        return status

    options, words = split_global_options(argv)
    if words[0] in HELP_WORDS:
        query = " ".join(takewhile(lambda word: not word.startswith("-"), split_global_options(words[1:])[1]))
        if query == "shell":
            _shell_parser(program).print_help()
            return 0
        name = query.lower().replace("-", "_")
        try:
            # Any command can fit words that are no name.
            functions = discover_tools(cli_tool_module_names(name) if name in known_command_names() else None)
            names = find_commands(functions, query)
        except Exception as exc:
            return _report_unavailable("help", exc)
        print_extended_help(functions, names, query)
        return 0
    parser = _global_parser(program)
    if words[0].startswith("-"):
        parser.error(f"unrecognized arguments: {words[0]}")
    args = parser.parse_args(options)
    args.command = command = words[0].replace("-", "_")
    if command == "shell":
        _shell_parser(program).parse_args(words[1:], args)
        return run_shell(
            interactive=sys.stdin.isatty(),
            inherited_argv=_shell_inherited_argv(args),
            timeframe=getattr(args, "_global_timeframe", None),
        )

    try:
        tool = discover_tools(cli_tool_module_names(command)).get(command)
    except Exception as exc:
        return _report_unavailable(command, exc)
    if tool is None:
        report(unknown_command_error(words[0], program), argv)
        return 2
    try:
        parser, func_info = _command_parser(program, command, tool)
        if {"--help", "-h"} & set(words[1:]):
            parser.print_help()
            return 0
        parser.parse_args(words[1:], args)
        _apply_session_timeframe(parser, args, func_info)
        _configure_cli_logging()
        return _create_command_handler(func_info, cmd_name=command)(args)
    except Exception as e:
        if _debug_enabled():
            traceback.print_exc()
        report(
            build_error_payload(
                f"Unexpected {type(e).__name__}: {e}",
                code="unexpected_error",
                operation=command,
                remediation=(
                    "Retry with MTDATA_CLI_DEBUG=1 for a traceback; if the problem persists, report the request ID."
                ),
            ),
            argv,
        )
        return 1


def _split_shell_command(line: str) -> List[str]:
    """Split a warm-shell command using quote delimiters and Windows-safe paths."""
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    # Backslashes are ordinary Windows path characters in this shell grammar.
    # Quote characters delimit values but are not part of the resulting argv.
    lexer.escape = ""
    return list(lexer)


def _shell_batch_record(
    *,
    line_number: int,
    command: str,
    command_argv: List[str],
    program: str,
) -> Tuple[Dict[str, Any], int]:
    """Run one batch command and capture it in a single NDJSON record."""
    stdout_buffer = StringIO()
    stderr_buffer = StringIO()
    sys.argv = [program, *command_argv]
    with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
        try:
            raw_status = main()
        except SystemExit as exc:
            if isinstance(exc.code, int):
                raw_status = exc.code
            else:
                raw_status = 0 if exc.code is None else 1

    status = int(raw_status) if isinstance(raw_status, int) else 0
    record: Dict[str, Any] = {
        "line": line_number,
        "command": redact_url_credentials(command),
        "success": status == 0,
        "status": status,
    }
    record["result"] = None
    stdout = stdout_buffer.getvalue().strip()
    if stdout:
        try:
            record["result"] = json.loads(stdout)
        except (TypeError, ValueError):
            record["result"] = stdout
    stderr = stderr_buffer.getvalue().strip()
    if stderr:
        record["stderr"] = stderr
    return record, status


def _write_shell_batch_record(record: Dict[str, Any]) -> None:
    def _redact(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: _redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_redact(item) for item in value]
        if isinstance(value, str):
            return redact_url_credentials(value)
        return value

    cli_io.write_cli_text(
        dumps_json(
            _redact(record),
            separators=(",", ":"),
            indent=None,
        )
    )


def _shell_inherited_argv(args: Any) -> List[str]:
    """Serialize shell-level output/session options for child commands."""
    inherited: List[str] = []
    if bool(getattr(args, "json", False)):
        inherited.append("--json")
    precision = getattr(args, "precision", None)
    if precision not in (None, "auto"):
        inherited.extend(["--precision", str(precision)])
    output_fields = getattr(args, "output_fields", None)
    if output_fields:
        if isinstance(output_fields, (list, tuple)):
            output_fields = ",".join(str(item) for item in output_fields)
        inherited.extend(["--output-fields", str(output_fields)])
    return inherited


def _read_shell_line(
    line: str, *, inherited: Sequence[str], timeframe: Optional[str]
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Split a line into arguments. Return them and, if the line cannot run, the error that says why."""
    try:
        words = _split_shell_command(line)
    except ValueError as exc:
        return [], build_error_payload(
            f"Invalid command line: {exc}", code="invalid_input", operation="shell"
        )
    if operator := next((word for word in words if word in {"&&", "||", ";", "|"}), None):
        return words, build_error_payload(
            f"{operator} joins commands in Bash or PowerShell, but not here. Nothing has run.", code="invalid_input",
            operation="shell", remediation="Write each command on a line of its own.",
        )
    name = (split_global_options(words)[1] or [""])[0]
    command = name.replace("-", "_")
    argv = [*inherited, *words]
    if timeframe and command in SESSION_TIMEFRAME_COMMANDS:
        argv = ["--timeframe", timeframe, *argv]
    if command == "shell":
        return argv, build_error_payload(
            "A shell session is already active.", code="invalid_input", operation="shell"
        )
    if name and not name.startswith("-") and command not in {*known_command_names(), *HELP_WORDS}:
        return argv, unknown_command_error(name, display_program_name(sys.argv[0]))
    return argv, None


def _shell_error_record(line_number: int, command: Optional[str], status: int, error: Dict[str, Any]) -> Dict[str, Any]:
    return {"line": line_number, "command": command, "success": False, "status": status, "result": error}


def _read_as_unicode(stream: Any) -> None:
    """Read redirected files as editors and PowerShell save them, not in the code page of the computer."""
    if hasattr(stream, "reconfigure"):
        begins_utf16 = stream.buffer.peek(2)[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
        stream.reconfigure(encoding="utf-16" if begins_utf16 else "utf-8-sig", errors="replace")


def _run_batch(program: str, **session: Any) -> int:
    """Run the lines of stdin. An interrupt ends the batch, so that no order goes out after an aborted wait."""
    overall_status = line_number = 0
    running: Optional[str] = None
    try:
        _read_as_unicode(sys.stdin)
        for line_number, line in enumerate(iter(sys.stdin.readline, ""), start=1):
            command = line.strip()
            if not command or command.startswith("#"):
                continue
            if command.lower() in {"exit", "quit"}:
                break
            running = command
            argv, error = _read_shell_line(command, **session)
            if error is not None:
                status, record = 2, _shell_error_record(line_number, command, 2, error)
            else:
                record, status = _shell_batch_record(
                    line_number=line_number, command=command, command_argv=argv, program=program
                )
            _write_shell_batch_record(record)
            running = None
            # A wrong command counts more than a failed one, whichever comes first.
            overall_status = max(overall_status, status)
    except KeyboardInterrupt as interrupt:
        _write_shell_batch_record(_shell_error_record(
            line_number if running else line_number + 1,
            running,
            1,
            build_error_payload(
                " ".join(("The batch was interrupted.", *getattr(interrupt, "__notes__", ()))),
                code="interrupted",
                operation="shell",
                remediation=(
                    "No later line has run. Check what an interrupted command has done, for example with "
                    "trade_get_open, before you repeat it."
                ),
            ),
        ))
        return max(overall_status, 1)
    return overall_status


def _run_prompt(program: str, **session: Any) -> int:
    """Run what the user types. An interrupt ends the command and leads back to the prompt."""
    print("mtdata-cli shell (type 'exit' or 'quit' to stop)")
    while True:
        try:
            command = input("mtdata> ").strip()
        except EOFError:
            print("")
            return 0
        except KeyboardInterrupt:
            print("")
            continue
        if not command or command.startswith("#"):
            continue
        if command.lower() in {"exit", "quit"}:
            return 0
        try:
            argv, error = _read_shell_line(command, **session)
            if error is None:
                sys.argv = [program, *argv]
                main()
            elif "--json" in argv or resolve_cli_output_format_env() == CLI_FORMAT_JSON:
                cli_io.write_cli_text(dumps_json(error, indent=None))
            else:
                print(error["error"], file=sys.stderr)
                if "remediation" in error:
                    print(error["remediation"], file=sys.stderr)
        except SystemExit:
            continue  # argparse has written its error or help text.
        except KeyboardInterrupt as interrupt:
            say_aborted(interrupt)


def run_shell(*, interactive: bool = True, inherited_argv: Sequence[str] = (), timeframe: Optional[str] = None) -> int:
    """Run repeated CLI commands while reusing the initialized Python process."""
    global _INTERACTIVE_SHELL_SESSION_DEPTH

    original_argv = list(sys.argv)
    _INTERACTIVE_SHELL_SESSION_DEPTH += interactive
    try:
        run = _run_prompt if interactive else _run_batch
        return run(original_argv[0], inherited=inherited_argv, timeframe=timeframe)
    finally:
        _INTERACTIVE_SHELL_SESSION_DEPTH -= interactive
        sys.argv = original_argv
