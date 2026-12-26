import io
import json
import subprocess
import sys
from unittest.mock import patch

import pytest


def test_cli_module_execution_shows_root_help():
    completed = subprocess.run(
        [sys.executable, "-m", "mtdata", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()
    assert "forecast_generate" in completed.stdout
    assert "usage: python -m mtdata" in completed.stdout
    assert "__main__.py" not in completed.stdout
    assert completed.stderr == ""


def test_cli_runtime_import_does_not_register_data_tool_family():
    probe = (
        "import sys; import mtdata.core.cli.runtime.commands; "
        "assert 'mtdata.core.data' not in sys.modules"
    )

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_cli_formatting_import_does_not_load_trading_graph():
    probe = (
        "import sys; import mtdata.core.cli.formatting; "
        "assert 'mtdata.core.trading' not in sys.modules; "
        "assert 'mtdata.services.data_service' not in sys.modules; "
        "assert 'mtdata.utils.denoise' not in sys.modules"
    )

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_dynamic_tools_list_subprocess_has_clean_stderr():
    probe = (
        "from mtdata.core.cli import main; "
        "raise SystemExit(main(['tools_list', '--limit', '1', '--json']))"
    )

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["success"] is True
    assert completed.stderr == ""


def test_cli_version_reads_mtdata_mcp_distribution():
    from importlib.metadata import PackageNotFoundError

    from mtdata.shared.version import package_version as cli_version

    with patch(
        "mtdata.shared.version.importlib_metadata.version",
        return_value="0.1.0",
    ) as version_lookup:
        assert cli_version() == "0.1.0"
    version_lookup.assert_called_once_with("mtdata-mcp")

    with patch(
        "mtdata.shared.version.importlib_metadata.version",
        side_effect=PackageNotFoundError,
    ):
        assert cli_version() == "0.1.0"


def test_version_path_does_not_import_cli_api(capsys):
    from mtdata.core.cli import main

    with (
        patch("mtdata.core.cli.cli_version", return_value="9.8.7"),
        patch.dict("sys.modules", {"mtdata.core.cli.api": None}),
    ):
        status = main(["--version"])

    assert status == 0
    assert capsys.readouterr().out.strip() == "mtdata-cli 9.8.7"


def test_global_only_argv_uses_curated_root_help(capsys):
    from mtdata.core.cli import main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["--precision", "auto"])

    output = capsys.readouterr().out
    assert status == 1
    assert "Catalog categories" in output
    assert "Dynamic CLI for MetaTrader5 MCP tools" not in output


def test_root_help_path_does_not_import_cli_api(capsys):
    from mtdata.core.cli import main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["--help"])

    output = capsys.readouterr().out
    assert status == 0
    assert "forecast_generate" in output
    assert "command-level" in output
    assert "--timeframe overrides it" in output
    assert "bare command = major-equity exchange calendar" in output
    assert "pass a broker symbol for MT5 tradability" in output


def test_catalog_cache_hit_does_not_import_cli_api(monkeypatch, capsys):
    import mtdata.core.cli as cli

    monkeypatch.setattr(
        cli,
        "catalog_cache_fingerprint",
        lambda: "pre-bootstrap",
    )
    monkeypatch.setattr(
        cli,
        "load_catalog_output",
        lambda **_kwargs: (
            '{"success":true,"catalog_source":"cached","tools":[]}\n'
        ),
    )
    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = cli.main(["tools_list", "--json"])

    assert status == 0
    assert json.loads(capsys.readouterr().out)["catalog_source"] == "cached"


def test_catalog_cache_miss_stores_successful_rendered_output(
    monkeypatch,
    capsys,
):
    import mtdata.core.cli as cli
    from mtdata.core.cli import api

    stored = []
    monkeypatch.setattr(
        cli,
        "catalog_cache_fingerprint",
        lambda: "pre-bootstrap",
    )
    monkeypatch.setattr(cli, "load_catalog_output", lambda **_kwargs: None)
    monkeypatch.setattr(
        cli,
        "store_catalog_output",
        lambda **kwargs: stored.append(kwargs) or True,
    )
    monkeypatch.setattr(
        api,
        "main",
        lambda: print(
            '{"success":true,"catalog_source":"rebuilt","tools":[]}'
        )
        or 0,
    )

    status = cli.main(["tools_list", "--json"])

    rendered = capsys.readouterr().out
    assert status == 0
    assert json.loads(rendered)["catalog_source"] == "rebuilt"
    assert stored[0]["command"] == "tools_list"
    assert stored[0]["output"] == rendered
    assert stored[0]["fingerprint"] == "pre-bootstrap"


def test_cli_main_returns_zero_on_broken_pipe(monkeypatch):
    import mtdata.core.cli as cli

    def _raise_pipe(_argv=None):
        raise BrokenPipeError()

    monkeypatch.setattr(cli, "_main", _raise_pipe)
    monkeypatch.setattr(cli.cli_io, "silence_broken_pipe", lambda: None)
    assert cli.main(["--help"]) == 0


def test_unknown_command_candles_suggests_data_fetch_candles(capsys):
    from mtdata.core.cli import main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["candles"])

    captured = capsys.readouterr()
    assert status == 2
    assert "Unknown command: candles" in captured.out
    assert "Did you mean: data_fetch_candles" in captured.out


@pytest.mark.parametrize("typed, meant", [
    ("ticks", "data_fetch_ticks"), ("forcast_generate", "forecast_generate"), ("place-order", "trade_place"),
    ("list_symbols", "symbols_list"), ("frobnicate", None), ("notacommand", None),
])
def test_a_command_is_suggested_only_if_it_resembles_the_typed_one(typed, meant):
    """frobnicate was taken for report_generate."""
    from mtdata.core.cli.catalog import similar_commands

    found = similar_commands(typed)
    assert (meant in found) if meant else not found


def test_unknown_command_path_does_not_import_cli_api(capsys):
    from mtdata.core.cli import main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["market-tickr"])

    captured = capsys.readouterr()
    assert status == 2
    assert captured.err == ""
    assert "success: false" in captured.out
    assert "error_code: cli_unknown_command" in captured.out
    assert "market_ticker" in captured.out


def test_current_cli_program_name_uses_module_invocation():
    from mtdata.core.cli.catalog import current_cli_program_name

    assert current_cli_program_name(r"C:\code\mtdata\__main__.py") == "python -m mtdata"
    assert current_cli_program_name("mtdata-cli") == "mtdata-cli"
    assert current_cli_program_name(r"C:\envs\mtdata\Lib\site-packages\pytest\__main__.py") == "mtdata-cli"
    assert current_cli_program_name("pytest") == "mtdata-cli"


def test_root_help_groups_commands_by_tools_list_category():
    from mtdata.core.cli.catalog import format_root_help, known_command_names
    from mtdata.shared.tool_categories import TOOL_CATEGORY_IDS, tool_catalog_category

    rendered = format_root_help("mtdata-cli")
    lines = rendered.splitlines()
    names = known_command_names()
    assert "Exit codes: 0 ok; 1 it failed; 2 the command is wrong." in rendered

    for category in TOOL_CATEGORY_IDS:
        expected = [name for name in names if tool_catalog_category(name) == category]
        if not expected:
            continue
        heading = f"  {category.upper()} [tools_list --category {category}]:"
        index = lines.index(heading)
        assert lines[index + 1].strip().split() == expected


def test_unknown_command_json_uses_standard_error_envelope(capsys):
    from mtdata.core.cli import main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["no-such-command", "--json"])

    rendered = capsys.readouterr().out
    payload = json.loads(rendered)
    assert status == 2
    assert payload["success"] is False
    assert payload["error_code"] == "cli_unknown_command"
    assert payload["operation"] == "cli"
    assert payload["request_id"]
    assert payload["remediation"]
    assert payload["documentation"].endswith("/docs/CLI.md")
    assert rendered.startswith("{\n  \"success\": false")


def test_module_unknown_command_uses_invocable_remediation():
    completed = subprocess.run(
        [sys.executable, "-m", "mtdata", "no-such-command", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert completed.returncode == 2
    assert payload["remediation"] == "Run 'python -m mtdata --help' to list commands."
    assert "__main__.py" not in completed.stdout


def test_unknown_command_honors_json_output_environment(monkeypatch, capsys):
    from mtdata.core.cli import main

    monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "json")
    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["no-such-command"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert status == 2
    assert captured.err == ""
    assert payload["error_code"] == "cli_unknown_command"


def test_invalid_output_format_fails_in_lightweight_entrypoint(monkeypatch, capsys):
    from mtdata.core.cli import main

    monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "jsoon")
    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["no-such-command"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert status == 2
    assert captured.err == ""
    assert payload["error_code"] == "cli_invalid_output_format"
    assert payload["valid_values"] == {
        "MTDATA_OUTPUT_FORMAT": ["json", "toon"]
    }


def test_invalid_output_format_is_identical_across_entry_paths(monkeypatch, capsys):
    import mtdata.core.cli as cli
    from mtdata.core.cli import api

    monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "jsoon")
    monkeypatch.setattr(
        "mtdata.shared.error_envelope.new_request_id",
        lambda: "fixed-request",
    )

    assert cli.main(["tools_list"]) == 2
    lightweight_output = capsys.readouterr().out

    with patch("sys.argv", ["cli.py", "tools_list"]):
        assert api.main() == 2
    full_output = capsys.readouterr().out

    assert lightweight_output == full_output


def test_explicit_json_overrides_invalid_output_environment(monkeypatch, capsys):
    from mtdata.core.cli import main

    monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "jsoon")
    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(["--json", "no-such-command"])

    payload = json.loads(capsys.readouterr().out)
    assert status == 2
    assert payload["error_code"] == "cli_unknown_command"


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "no-such-command"],
        ["--precision", "auto", "--json", "no-such-command"],
        ["--output-fields", "success", "--json", "no-such-command"],
        ["--timeframe", "H1", "--json", "no-such-command"],
    ],
)
def test_unknown_command_json_skips_leading_global_options(argv, capsys):
    from mtdata.core.cli import main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = main(argv)

    payload = json.loads(capsys.readouterr().out)
    assert status == 2
    assert payload["error_code"] == "cli_unknown_command"
    assert payload["documentation"].endswith("/docs/CLI.md")


def test_json_without_command_returns_compact_error_envelope(capsys):
    from mtdata.core.cli import main as entry_main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = entry_main(["--json"])

    payload = json.loads(capsys.readouterr().out)
    assert status == 1
    assert payload["error_code"] == "cli_missing_command"
    assert payload["operation"] == "cli"
    assert payload["documentation"].endswith("/docs/CLI.md")


def test_json_help_stays_on_static_catalog(capsys):
    from mtdata.core.cli import main as entry_main

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        status = entry_main(["--json", "--help"])

    output = capsys.readouterr().out
    assert status == 0
    assert "Catalog categories" in output
    assert "Dynamic CLI for MetaTrader5 MCP tools" not in output
    assert len(output) < 20_000


def test_json_version_returns_small_object(capsys):
    from mtdata.core.cli import main as entry_main

    with (
        patch("mtdata.core.cli.cli_version", return_value="9.8.7"),
        patch.dict("sys.modules", {"mtdata.core.cli.api": None}),
    ):
        status = entry_main(["--json", "--version"])

    payload = json.loads(capsys.readouterr().out)
    assert status == 0
    assert payload == {"name": "mtdata-cli", "version": "9.8.7"}


def test_shell_reuses_process_and_runs_entered_commands(monkeypatch):
    from mtdata.core.cli import api

    commands = iter(["symbols_list --limit 2 --json", "quit"])
    observed = []
    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    monkeypatch.setattr(api, "main", lambda: observed.append(list(api.sys.argv)) or 0)

    status = api.run_shell()

    assert status == 0
    assert observed == [[api.sys.argv[0], "symbols_list", "--limit", "2", "--json"]]


def test_shell_inherits_json_for_child_commands(monkeypatch):
    from mtdata.core.cli import api

    commands = iter(["symbols_list --limit 2", "quit"])
    observed = []
    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    monkeypatch.setattr(api, "main", lambda: observed.append(list(api.sys.argv)) or 0)

    status = api.run_shell(inherited_argv=["--json"])

    assert status == 0
    assert observed == [
        [api.sys.argv[0], "--json", "symbols_list", "--limit", "2"]
    ]


def test_shell_removes_syntactic_quotes_and_preserves_windows_paths(monkeypatch):
    from mtdata.core.cli import api

    commands = iter([
        'data_fetch_candles EURUSD --indicators "rsi(14)" '
        '--params \'{"period": 14}\' --path C:\\MT5\\profiles\\default.ini',
        "quit",
    ])
    observed = []
    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    monkeypatch.setattr(api, "main", lambda: observed.append(list(api.sys.argv)) or 0)

    assert api.run_shell() == 0
    assert observed[0][1:] == [
        "data_fetch_candles",
        "EURUSD",
        "--indicators",
        "rsi(14)",
        "--params",
        '{"period": 14}',
        "--path",
        "C:\\MT5\\profiles\\default.ini",
    ]


def test_shell_continues_after_argparse_system_exit(monkeypatch):
    from mtdata.core.cli import api

    commands = iter(
        [
            "market_ticker EURUSD",
            "market_ticker BAD --flag",
            "market_ticker GBPUSD",
            "quit",
        ]
    )
    observed = []

    def _main():
        observed.append(list(api.sys.argv))
        if "--flag" in api.sys.argv:
            raise SystemExit(2)
        return 0

    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    monkeypatch.setattr(api, "main", _main)

    assert api.run_shell() == 0
    assert [argv[1:] for argv in observed] == [
        ["market_ticker", "EURUSD"],
        ["market_ticker", "BAD", "--flag"],
        ["market_ticker", "GBPUSD"],
    ]


def test_noninteractive_shell_reads_batch_and_aggregates_failures(monkeypatch, capsys):
    from mtdata.core.cli import api

    batch = (
        "# warm batch\nmarket_ticker EURUSD\n\n"
        "market_ticker BAD --flag\nmarket_ticker GBPUSD\n"
    )
    observed = []

    def _main():
        observed.append(list(api.sys.argv[1:]))
        if "--flag" in api.sys.argv:
            raise SystemExit(2)
        return 0

    monkeypatch.setattr(api.sys, "stdin", io.StringIO(batch))
    monkeypatch.setattr(api, "main", _main)

    assert api.run_shell(interactive=False) == 2
    assert observed == [
        ["market_ticker", "EURUSD"],
        ["market_ticker", "BAD", "--flag"],
        ["market_ticker", "GBPUSD"],
    ]
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records == [
        {
            "line": 2,
            "command": "market_ticker EURUSD",
            "result": None,
            "success": True,
            "status": 0,
        },
        {
            "line": 4,
            "command": "market_ticker BAD --flag",
            "result": None,
            "success": False,
            "status": 2,
        },
        {
            "line": 5,
            "command": "market_ticker GBPUSD",
            "result": None,
            "success": True,
            "status": 0,
        },
    ]


def test_noninteractive_shell_redacts_credentialed_urls(monkeypatch, capsys):
    from mtdata.core.cli import api

    secret_url = "postgresql://alice:REDACT_ME@db.example/studies"
    batch = f"forecast_tune_optuna --storage {secret_url} --json\n"

    def _main():
        print(json.dumps({"error": f"connection failed for {secret_url}"}))
        return 1

    monkeypatch.setattr(api.sys, "stdin", io.StringIO(batch))
    monkeypatch.setattr(api, "main", _main)

    assert api.run_shell(interactive=False) == 1
    output = capsys.readouterr().out
    assert "alice" not in output
    assert "REDACT_ME" not in output
    record = json.loads(output)
    assert record["command"] == (
        "forecast_tune_optuna --storage "
        "postgresql://***@db.example/studies --json"
    )
    assert record["result"]["error"].endswith(
        "postgresql://***@db.example/studies"
    )


@pytest.mark.parametrize(
    "nested_command",
    ["shell", "--json shell", "--timeframe H4 shell", "--precision 4 shell"],
)
def test_noninteractive_shell_rejects_nested_shell_after_global_options(
    monkeypatch,
    capsys,
    nested_command,
):
    from mtdata.core.cli import api

    observed = []

    def _main():
        observed.append(list(api.sys.argv[1:]))
        return 0

    monkeypatch.setattr(
        api.sys,
        "stdin",
        io.StringIO(f"{nested_command}\nmarket_ticker EURUSD\n"),
    )
    monkeypatch.setattr(api, "main", _main)

    assert api.run_shell(interactive=False) == 2
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(records) == 2
    assert records[0]["status"] == 2
    assert records[0]["result"]["error"] == "A shell session is already active."
    assert records[1]["line"] == 2
    assert records[1]["success"] is True
    assert observed == [["market_ticker", "EURUSD"]]


@pytest.mark.parametrize("operator", ["&&", "||", ";", "|"])
def test_a_line_of_a_batch_holds_one_command(monkeypatch, capsys, operator):
    """With --json on both sides, the error was that --json is given twice, and the second command was lost."""
    from mtdata.core.cli import api

    observed = []
    line = f"market_ticker EURUSD --json {operator} trade_place EURUSD --json\n"
    monkeypatch.setattr(api.sys, "stdin", io.StringIO(line + 'symbols_list --search-term "a && b"\n'))
    monkeypatch.setattr(api, "main", lambda: observed.append(list(api.sys.argv[1:])) or 0)
    assert api.run_shell(interactive=False) == 2
    refused, other = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert refused["result"]["error"] == f"{operator} joins commands in Bash or PowerShell, but not here. Nothing has run."
    assert refused["result"]["remediation"] == "Write each command on a line of its own."
    assert other["success"] is True and observed == [["symbols_list", "--search-term", "a && b"]]


@pytest.mark.parametrize(
    "batch",
    [
        "market_ticker TOOL_FAILURE\nmarket_ticker USAGE_FAILURE\n",
        "market_ticker USAGE_FAILURE\nmarket_ticker TOOL_FAILURE\n",
    ],
)
def test_noninteractive_shell_failure_precedence_is_order_independent(
    monkeypatch, capsys, batch
):
    from mtdata.core.cli import api

    def _main():
        return 2 if "USAGE_FAILURE" in api.sys.argv else 1

    monkeypatch.setattr(api.sys, "stdin", io.StringIO(batch))
    monkeypatch.setattr(api, "main", _main)

    assert api.run_shell(interactive=False) == 2
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sorted(record["status"] for record in records) == [1, 2]


def test_noninteractive_shell_unknown_command_is_short_and_actionable(
    monkeypatch, capsys
):
    from mtdata.core.cli import api

    monkeypatch.setattr(api.sys, "stdin", io.StringIO("echo\n"))
    monkeypatch.setattr(
        api,
        "main",
        lambda: pytest.fail("unknown shell commands must not reach argparse"),
    )

    assert api.run_shell(interactive=False) == 2
    record = json.loads(capsys.readouterr().out)
    payload = record["result"]
    assert payload["error_code"] == "cli_unknown_command"
    assert "choose from" not in payload["error"]
    assert "echo --help" not in payload["remediation"]
    assert payload["remediation"].endswith("--help' to list commands.")


def test_noninteractive_shell_frames_pretty_json_as_ndjson(monkeypatch, capsys):
    from mtdata.core.cli import api

    batch = "market_ticker EURUSD --json\nmarket_ticker GBPUSD --json\n"

    def _main():
        print(
            json.dumps(
                {"symbol": api.sys.argv[2], "prices": [1.1, 1.2]},
                indent=2,
            )
        )
        return 0

    monkeypatch.setattr(api.sys, "stdin", io.StringIO(batch))
    monkeypatch.setattr(api, "main", _main)

    assert api.run_shell(interactive=False) == 0
    output_lines = capsys.readouterr().out.splitlines()
    assert len(output_lines) == 2
    records = [json.loads(line) for line in output_lines]
    assert [record["line"] for record in records] == [1, 2]
    assert [record["result"]["symbol"] for record in records] == [
        "EURUSD",
        "GBPUSD",
    ]
    assert all(record["success"] for record in records)


def test_noninteractive_shell_uses_result_key_for_success_and_failure(
    monkeypatch, capsys
):
    from mtdata.core.cli import api

    batch = "ok_command\nbogus_command\n"

    def _main():
        command = api.sys.argv[1]
        if command == "ok_command":
            print("success: true\nsymbol: EURUSD")
            return 0
        print(
            json.dumps(
                {
                    "success": False,
                    "error": "Unknown command: bogus_command",
                    "error_code": "cli_unknown_command",
                }
            )
        )
        return 2

    monkeypatch.setattr(api.sys, "stdin", io.StringIO(batch))
    monkeypatch.setattr(api, "main", _main)
    monkeypatch.setattr(api, "known_command_names", lambda: {"ok_command", "bogus_command"})

    assert api.run_shell(interactive=False) == 2
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [set(record) for record in records] == [
        {"line", "command", "success", "status", "result"},
        {"line", "command", "success", "status", "result"},
    ]
    assert records[0]["success"] is True
    assert records[0]["result"] == "success: true\nsymbol: EURUSD"
    assert "output" not in records[0]
    assert records[1]["success"] is False
    assert records[1]["result"]["error_code"] == "cli_unknown_command"
    assert "output" not in records[1]


def test_static_command_catalog_matches_registered_tools():
    from mtdata.bootstrap.tools import bootstrap_tools
    from mtdata.core.cli.api import discover_tools
    from mtdata.core.cli.catalog import SESSION_TIMEFRAME_COMMANDS, known_command_names
    from mtdata.core.cli.parsing.discovery import get_function_info

    bootstrap_tools()
    tools = discover_tools()
    with_timeframe = {
        name for name, tool in tools.items()
        if {"timeframe", "timeframes", "pivot_timeframe"} & {param["name"] for param in get_function_info(tool["func"])["params"]}
    }

    assert set(known_command_names()) == set(tools)
    # There it is a filter: the time frame of a session would hide models without a word.
    assert SESSION_TIMEFRAME_COMMANDS == with_timeframe - {"forecast_models_list"}


def test_the_tools_have_no_private_names():
    from mtdata.bootstrap.tools import bootstrap_tools
    from mtdata.core._mcp_tools import get_tool_functions

    bootstrap_tools()

    assert [name for name in get_tool_functions() if name.startswith("_")] == []


def test_shell_is_registered_and_has_help(monkeypatch, capsys):
    from mtdata.core.cli import api

    monkeypatch.setattr(api, "load_environment", lambda: None)
    monkeypatch.setattr(api, "discover_tools", lambda *_args: {"sample": {
        "func": lambda: {},
        "meta": {"description": "Sample tool"},
    }})
    monkeypatch.setattr(api.sys, "argv", ["mtdata-cli", "shell", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        api.main()

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "Run an interactive mtdata-cli session" in output
    assert "batch from stdin" in output
    assert "--json" in output
    assert "--precision" in output
    assert "--output-fields" in output
    assert "--timeframe" in output
    assert "exit or quit" in output
    assert "NDJSON" in output


@pytest.mark.parametrize(
    "argv",
    [
        ["shell", "--json"],
        ["--json", "shell"],
        ["--precision", "full", "shell", "--precision", "auto", "--json"],
    ],
)
def test_shell_accepts_shared_options_before_or_after_command(
    monkeypatch, capsys, argv
):
    from mtdata.core.cli import api

    def sample_tool(**_kwargs) -> dict:
        return {"success": True, "value": 7}

    monkeypatch.setattr(api, "load_environment", lambda: None)
    monkeypatch.setattr(
        api,
        "discover_tools",
        lambda *_args: {
            "sample_tool": {
                "func": sample_tool,
                "meta": {"description": "Sample tool"},
            }
        },
    )
    monkeypatch.setattr(api, "known_command_names", lambda: ("sample_tool",))
    monkeypatch.setattr(api.sys, "stdin", io.StringIO("sample_tool\n"))
    monkeypatch.setattr(api.sys, "argv", ["mtdata-cli", *argv])

    status = api.main()

    assert status == 0
    record = json.loads(capsys.readouterr().out)
    assert record["result"] == {"success": True, "value": 7}


def test_environment_json_for_lightweight_modes(monkeypatch, capsys):
    import json

    from mtdata.core import cli

    monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "json")
    cli.main(["--version"])
    assert json.loads(capsys.readouterr().out)["version"]
    cli.main([])
    assert not json.loads(capsys.readouterr().out)["success"]


@pytest.mark.parametrize(("argv", "status"), [(["nope"], 2), (["--version"], 0), ([], 1)])
def test_the_format_in_the_settings_file_holds_for_the_first_answers(tmp_path, monkeypatch, capsys, argv, status):
    from mtdata.core.cli import main

    path = tmp_path / "settings.env"
    path.write_text("MTDATA_OUTPUT_FORMAT=json\n", encoding="utf-8")
    monkeypatch.setenv("MTDATA_ENV_FILE", str(path))
    monkeypatch.delenv("MTDATA_OUTPUT_FORMAT", raising=False)

    with patch.dict("sys.modules", {"mtdata.core.cli.api": None}):
        assert main(argv) == status

    assert isinstance(json.loads(capsys.readouterr().out), dict)


def test_shell_parse_errors_have_results(monkeypatch, capsys):
    import io
    import json

    from mtdata.core.cli import api

    monkeypatch.setattr(api.sys, "stdin", io.StringIO("bad '\nshell\n"))
    assert api.run_shell(interactive=False) == 2
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2 and all(not r["result"]["success"] for r in rows)
