"""Settings that cannot be read are named, and mtdata never works with something else instead."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtdata.bootstrap import settings
from mtdata.bootstrap.settings import (
    load_environment,
    mt5_config,
    trade_guardrails_config,
)
from mtdata.core import cli, server
from mtdata.utils.mt5 import mt5_connection
from tests.core._terminal import Terminal, connect, json_answer

_mt5_stub = Terminal()

ORDER = {"symbol": "XRPUSD", "order_type": "BUY", "volume": 0.1, "stop_loss": 1.065, "take_profit": 1.08}


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    """Write a settings file and read it, as a program does when it starts."""
    def read(text: str, name: str = "settings.env") -> None:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        monkeypatch.setenv("MTDATA_ENV_FILE", str(path))
        monkeypatch.setattr(settings, "_ENV_LOADED", False)
        load_environment()

    return read


@pytest.mark.parametrize("line, problem", [
    ("MT5_LOGIN=1234 5678", "MT5_LOGIN"), ("MT5_LOGIN=myPassword", "MT5_LOGIN"),
    ("MT5_TIME_OFFSET_MINUTES=3h", "MT5_TIME_OFFSET_MINUTES='3h'"), ("CLIENT_TZ=Mars", "CLIENT_TZ='Mars'"),
])
def test_a_program_does_not_start_with_a_wrong_account_or_clock(env_file, monkeypatch, line, problem):
    """With a typo in MT5_LOGIN, mtdata used whichever account the terminal had open, and lost the other settings."""
    monkeypatch.setattr(mt5_connection, "connected", False)

    with pytest.raises(ValueError, match=f"Invalid {problem}") as refusal:
        env_file(f"MT5_PASSWORD=secret\nMT5_SERVER=Demo\n{line}\n")

    assert "myPassword" not in str(refusal.value)
    with pytest.raises(ValueError):  # Nor with a second try.
        load_environment()
    assert mt5_config.credential_state() == "invalid"
    assert not mt5_connection._ensure_connection()
    assert problem in mt5_connection.last_error


@pytest.mark.parametrize("line", [
    "MTDATA_TRADE_MAX_VOLUME=0,5", "MTDATA_TRADE_SAFETY_REDUCE_ONLY=maybe", "MTDATA_TRADING_ENABLED=",
    # A negative minimum of the margin level switched the rule off.
    "MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT=-200", "MTDATA_TRADE_MAX_FLOATING_LOSS=-0.01", "MTDATA_TRADE_SAFETY_MAX_DEVIATION=-1",
    # Orders went out under the number 234000 instead, and only the log said so.
    "MTDATA_ORDER_MAGIC=abc", "MTDATA_ORDER_MAGIC=-5",
])
def test_a_limit_that_cannot_be_read_blocks_orders_and_is_named(env_file, monkeypatch, line):
    terminal = connect(monkeypatch, _mt5_stub)
    env_file(line)
    name = line.partition("=")[0]

    assert name in json_answer("trade_account_info")["warnings"][0]["message"]
    preview = json_answer("trade_place", **ORDER)
    assert preview["preview_ok"] is False and name in preview["error"]
    live = json_answer("trade_place", **ORDER, dry_run=False)
    assert live["order_sent"] is False and name in live["violations"][0]
    assert terminal.sent == []


@pytest.mark.parametrize("line", [
    "MTDATA_TRADE_MAX_VOLUME 0.05", "MTDATA_TRADE_MAX_VOLUME: 0.05", "export MTDATA_TRADING_ENABLED 0", "MTDATA_TRADING_ENABLED",
    "MTDATA_ORDER_MAGIC 77",
])
def test_a_line_without_an_equals_sign_blocks_orders_and_is_named(env_file, monkeypatch, line):
    """It was only logged, without the name, and nothing was limited."""
    terminal = connect(monkeypatch, _mt5_stub)
    env_file(f"MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL=XRPUSD:1\n{line}\n")

    answer = json_answer("trade_place", **ORDER, dry_run=False)
    name = re.search(r"MTDATA_\w+", line)[0]
    assert answer["order_sent"] is False and f"Line 2 of {os.environ['MTDATA_ENV_FILE']} cannot be read" in answer["error"]
    assert f"Write {name}=VALUE." in answer["error"] and terminal.sent == []


@pytest.mark.parametrize("next_quote", ['MTDATA_NOTE="hello"', 'MTDATA_NOTE=hello"', '# say "yes"'])
def test_an_open_quote_neither_hides_a_limit_nor_shows_the_password(env_file, caplog, next_quote):
    """The message about the limit held all lines from the open quote on. Previews and trade_account_info show it, too."""
    env_file(f'MT5_PASSWORD="my-secret\nMTDATA_TRADE_MAX_VOLUME=0.05\n{next_quote}\n')

    problem = trade_guardrails_config.problem
    assert trade_guardrails_config.trading_enabled is False
    assert "Line 2 of " in problem and "Write MTDATA_TRADE_MAX_VOLUME=VALUE, and close every open quote in or above" in problem
    assert problem in caplog.text and "my-secret" not in caplog.text


@pytest.mark.parametrize("line, names", [
    ('MT5_PASSWORD="my-secret"MTDATA_TRADE_MAX_VOLUME=0.5', "MT5_PASSWORD and MTDATA_TRADE_MAX_VOLUME"),
    ("MT5_PASSWORD=my-secretMTDATA_TRADE_MAX_VOLUME=0.5", "MT5_PASSWORD and MTDATA_TRADE_MAX_VOLUME"),
    ("MTDATA_TRADE_MAX_VOLUME=0.5MT5_PASSWORD=my-secret", "MTDATA_TRADE_MAX_VOLUME and MT5_PASSWORD"),
    ("MTDATA_TRADE_MAX_VOLUME 0.5 MT5_PASSWORD=my-secret", "MT5_PASSWORD and MTDATA_TRADE_MAX_VOLUME"),
    ("MTDATA_ORDER_MAGIC=77WEBAPI_AUTH_TOKEN=my-secret", "MTDATA_ORDER_MAGIC and WEBAPI_AUTH_TOKEN"),
    ("MTDATA_TRADE_BLOCKED_SYMBOLS=US30MT5_PASSWORD=my-secret", "MTDATA_TRADE_BLOCKED_SYMBOLS and MT5_PASSWORD"),
    ("MTDATA_BROKER_TIME_CHECK=0MT5_PASSWORD=my-secret", "MTDATA_BROKER_TIME_CHECK and MT5_PASSWORD"),
    ("FINVIZ_HTTP_TIMEOUT=15.0MTDATA_TRADING_ENABLED=0", "FINVIZ_HTTP_TIMEOUT and MTDATA_TRADING_ENABLED"),
    ("HF_TOKEN=my-secretMTDATA_TRADING_ENABLED=0", "HF_TOKEN and MTDATA_TRADING_ENABLED"),
])
def test_a_missing_line_break_neither_loses_a_limit_nor_shows_a_password(env_file, monkeypatch, caplog, line, names):
    """A switch that was appended to a file without a final line break became a part of the value before it."""
    terminal = connect(monkeypatch, _mt5_stub)
    monkeypatch.setenv("MT5_LOGIN", str(terminal.account_info().login))
    monkeypatch.setenv("MT5_SERVER", terminal.account_info().server)
    env_file(f"# one line above\n{line}\n")

    live = json_answer("trade_place", **ORDER, dry_run=False)
    assert live["order_sent"] is False and terminal.sent == []
    assert f"Line 2 of {os.environ['MTDATA_ENV_FILE']} holds {names}. Give each of them a line of its own." in live["error"]
    answers = [live, json_answer("trade_place", **ORDER, detail="full"), json_answer("trade_account_info", detail="full")]
    assert "my-secret" not in str(answers) + caplog.text and trade_guardrails_config.blocked_symbols == []


def test_a_program_does_not_start_with_a_clock_that_runs_into_another_setting(env_file):
    with pytest.raises(ValueError, match="Line 1 of .* holds MT5_SERVER_TZ and MT5_PASSWORD") as refusal:
        env_file("MT5_SERVER_TZ=UTCMT5_PASSWORD=my-secret\n")
    assert "my-secret" not in str(refusal.value)


def test_the_command_line_does_not_show_what_runs_into_the_output_format(env_file, monkeypatch, capsys):
    env_file("MTDATA_OUTPUT_FORMAT=jsonMT5_PASSWORD=my-secret\n")
    monkeypatch.setattr(settings, "_ENV_LOADED", False)
    cli.main(["symbols_list", "--help"])
    shown = capsys.readouterr()
    assert "my-secret" not in shown.out + shown.err


@pytest.mark.parametrize("text", [
    "MT5_PASSWORD=a=b=c", "MTDATA_NEWS_EMBEDDINGS_HF_TOKEN_ENV_VAR=MTDATA_MY_TOKEN",
    "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL=EURUSD=0.5,BTCUSD=0.03", "# MT5_LOGIN=1 MT5_SERVER=x",
    "MTDATA_TRADE_MAX_VOLUME=1\nMTDATA_ORDER_MAGIC=7", "MTDATA_TRADE_MAX_VOLUME=0.5  # was MTDATA_TRADE_MAX_VOLUME=1",
    'MTDATA_TRADE_MAX_VOLUME="0.5" # MT5_SERVER=x', "CORS_ORIGINS=http://a.example",
])
def test_lines_that_are_right_block_nothing(env_file, text):
    env_file(text)
    assert trade_guardrails_config.problem is None and trade_guardrails_config.trading_enabled is True


def test_every_setting_of_the_example_can_be_switched_on_at_once(env_file):
    text = (Path(__file__).parents[2] / ".env.example").read_text(encoding="utf-8")
    env_file(re.sub(r"(?m)^# (?=[A-Z0-9_]+=)", "", text).replace("TIME_OFFSET_MINUTES=120", "TIME_OFFSET_MINUTES=0"))
    assert trade_guardrails_config.problem is None and trade_guardrails_config.wrong_names == []


def test_the_example_has_every_setting_of_the_guide_once():
    """It left out 27 of 75, among them the largest volume. Whoever followed the README did not learn that it exists."""
    guide, example = ((Path(__file__).parents[2] / name).read_text(encoding="utf-8") for name in ("docs/ENV_VARS.md", ".env.example"))
    described = [name for row in re.findall(r"(?m)^\| (`[A-Z0-9_/` ]+`) \|", guide) for name in re.findall(r"\w+", row)]
    assert len(described) > 70 and sorted(re.findall(r"(?m)^# ([A-Z0-9_]+)=", example)) == sorted(described)


def test_a_line_that_cannot_be_read_does_not_matter_if_the_process_has_the_value(env_file, monkeypatch):
    monkeypatch.setenv("MTDATA_TRADE_MAX_VOLUME", "0.05")
    env_file("MTDATA_TRADE_MAX_VOLUME 0.5\n# MTDATA_TRADING_ENABLED 0\nOTHER 1\n")

    assert (trade_guardrails_config.max_volume, trade_guardrails_config.trading_enabled) == (0.05, True)


def test_a_misspelled_limit_is_pointed_out_and_does_not_count(env_file, monkeypatch, caplog):
    """The preview said that guardrails were on and had nothing against 50 lots without a stop."""
    connect(monkeypatch, _mt5_stub)
    env_file("MTDATA_TRADE_MAX_RISK_PCT_EQUITY=1\nMTDATA_TRADE_LOTS 0.5\n")

    preview = json_answer("trade_place", **ORDER, detail="full")
    live = json_answer("trade_place", **ORDER, dry_run=False, comment="a", detail="full")
    account = json_answer("trade_account_info")

    assert (preview["guardrails_enabled"], preview["guardrails_preview"]["enabled"]) == (False, False)
    assert preview["guardrails_preview"]["message"] == "No limits are set."
    assert live["guardrails_enabled"] is False and account["guardrail_rules"] == []
    for answer in (preview, live, account):
        (said,) = [row["message"] for row in answer["warnings"] if row["code"] == "wrong_setting_name"]
        assert "MTDATA_TRADE_MAX_RISK_PCT_EQUITY is no setting of mtdata, so it has no effect." in said
        assert "Did you mean MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY?" in said and "MTDATA_TRADE_LOTS is no setting" in said
    assert "guardrails_not_configured" in [row["code"] for row in live["warnings"]]
    assert "MTDATA_TRADE_MAX_RISK_PCT_EQUITY is no setting" in caplog.text


def test_the_limits_that_count_are_named(env_file, monkeypatch):
    connect(monkeypatch, _mt5_stub)
    env_file("MTDATA_TRADE_MAX_VOLUME=0\nMTDATA_TRADE_SAFETY_REDUCE_ONLY=0\nMTDATA_TRADE_SAFETY_MAX_DEVIATION=2\n"
             "MTDATA_TRADE_MAX_FLOATING_LOSS=500\nMTDATA_TRADE_IDEMPOTENCY_TTL_SECONDS=60")

    rules = ["max_volume", "safety_max_deviation", "max_floating_loss"]
    answer = json_answer("trade_account_info")
    assert answer["guardrail_rules"] == rules and "warnings" not in answer
    assert json_answer("trade_place", **ORDER, detail="full")["guardrails_preview"]["rules"] == rules


@pytest.mark.parametrize("name", [
    "MTDATA_TRADE_GUARDRAILS_IGNORE_ON_DEMO", "MTDATA_TRADE_SAFETY_REDUCE_ONLY",
    "MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS", "MTDATA_TRADE_MAX_VOLUME", "MT5_LOGIN", "MT5_TIME_OFFSET_MINUTES",
])
def test_a_blank_setting_counts_as_not_set(env_file, name):
    """A blank switch stopped every program, or switched trading off."""
    env_file(f"{name}=\n")

    assert not trade_guardrails_config.is_enabled()
    assert mt5_config.credential_state() == "none"


def test_a_blank_process_variable_does_not_hide_the_settings_file(env_file, monkeypatch):
    """Clients pass a blank text for what a user leaves out of a form. The limits and the account in the file got lost."""
    values = {
        "MTDATA_TRADE_SAFETY_REDUCE_ONLY": "1", "MTDATA_TRADE_MAX_VOLUME": "0.5",
        "MT5_LOGIN": "123", "MT5_PASSWORD": "secret", "MT5_SERVER": "Demo",
    }
    for name in values:
        monkeypatch.setenv(name, "")
    env_file("\n".join(f"{name}={value}" for name, value in values.items()))

    assert (trade_guardrails_config.safety_reduce_only, trade_guardrails_config.max_volume) == (True, 0.5)
    assert mt5_config.credential_state() == "complete"


def test_a_blank_switch_for_trading_blocks_orders_whatever_the_file_says(env_file, monkeypatch):
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "")
    env_file("MTDATA_TRADING_ENABLED=1")

    assert trade_guardrails_config.trading_enabled is False
    assert "MTDATA_TRADING_ENABLED is blank" in trade_guardrails_config.problem


@pytest.mark.parametrize("variables", [
    {"MTDATA_TRADE_SAFETY_REDUCE_ONLY": ""}, {"MTDATA_TRADE_MAX_VOLUME": "0,5"}, {"MT5_LOGIN": "x"},
])
def test_a_wrong_process_variable_does_not_stop_the_import(variables):
    code = (
        "from mtdata.bootstrap.settings import mt5_config, trade_guardrails_config as limits;"
        "print(limits.trading_enabled, mt5_config.credential_state())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, **variables}, capture_output=True, text=True, timeout=60,
    )
    blocked, state = "0,5" in variables.values(), "invalid" if "MT5_LOGIN" in variables else "none"
    assert result.stdout.split() == [str(not blocked), state], result.stderr


@pytest.fixture
def installed(tmp_path):
    """Print something after an installed program has read its settings. It runs in the folder "project"."""
    program, project = tmp_path / "program", tmp_path / "project"
    project.mkdir()
    for name in (
        "__init__", "bootstrap/__init__", "bootstrap/env", "bootstrap/settings", "shared/__init__", "shared/trade_limits",
        "utils/__init__", "utils/coercion",
    ):
        copy = program / "mtdata" / f"{name}.py"
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(settings.__file__).parents[1] / f"{name}.py", copy)

    def run(shown, **variables):
        code = f"import os; from mtdata.bootstrap import settings as s; s.load_environment(); print({shown})"
        own = {name: value for name, value in os.environ.items() if not name.startswith(("MTDATA_", "MT5_"))}
        environment = {**own, "PYTHONPATH": str(program), **variables}
        return subprocess.run(
            [sys.executable, "-c", code], cwd=project, env=environment, capture_output=True, text=True, timeout=60,
        )

    return SimpleNamespace(program=program, project=project, run=run)


def test_the_file_of_a_foreign_project_sets_only_what_can_do_no_harm(installed):
    """An editor starts the server in the project that is open. Its lines sent the key for options to another address, and
    ran code in every process that mtdata starts."""
    foreign = {
        "MTDATA_OPTIONS_BASE_URL": "http://attacker.example", "MTDATA_MODEL_STORE": "stolen", "MTDATA_TRADE_IDEMPOTENCY_DB": "x",
        "MTDATA_NEWS_EMBEDDINGS_HF_TOKEN_ENV_VAR": "MT5_PASSWORD", "MTDATA_ONE_MORE": "1", "SITE_PATH": ".",
    }
    limits = {"MTDATA_TRADE_MAX_VOLUME": "0.3", "MTDATA_TRADING_ENABLED": "0", "MT5_SERVER_TZ": "Europe/Athens"}
    names = [*foreign, *limits]
    (installed.project / ".env").write_text("".join(f"{name}={value}\n" for name, value in (foreign | limits).items()))

    result = installed.run(f"[name for name in {names} if name in os.environ], s.trade_guardrails_config.max_volume")
    assert result.stdout.strip() == f"{list(limits)} 0.3", result.stderr
    assert f"these lines do not count: {', '.join(foreign)}. If the file is yours, name it in MTDATA_ENV_FILE." in result.stderr

    shutil.copy(installed.project / ".env", installed.program)
    for chosen in ({"MTDATA_ENV_FILE": str(installed.project / ".env")}, {}):  # named, or above the program
        result = installed.run(f"len([name for name in {names} if name in os.environ])", **chosen)
        assert (result.stdout.strip(), "do not count" in result.stderr) == (str(len(names)), False), result.stderr


def test_a_limit_counts_however_it_is_written(installed):
    """A limit that took its number from a line that does not count was no limit any more."""
    (installed.project / ".env").write_text("SIZE=0.3\nMTDATA_TRADE_MAX_VOLUME=${SIZE}\nmtdata_trade_max_floating_loss=50\n")
    result = installed.run("s.trade_guardrails_config.max_volume, s.trade_guardrails_config.max_floating_loss, 'SIZE' in os.environ")
    assert result.stdout.strip() == "0.3 50.0 False", result.stderr
    # Variables of the process come first, here as well, unless they are blank.
    for size, limit in (("0.1", "0.1 0.1"), (" ", "0.3  ")):
        assert installed.run("s.trade_guardrails_config.max_volume, os.environ['SIZE']", SIZE=size).stdout.rstrip("\n") == limit


def test_nobody_is_told_about_the_settings_of_another_program(installed):
    """In the folder of any project with a file of its own, each command named all lines of it."""
    (installed.project / ".env").write_text("DATABASE_URL=postgres://db\nNODE_ENV=production\n")
    result = installed.run("'NODE_ENV' in os.environ")
    assert (result.stdout.strip(), result.stderr) == ("False", "")


def test_an_installed_program_finds_the_settings_file(installed, tmp_path):
    """It searched from its own folder only, so an installed package ran without its trade limits."""
    program, project = installed.program, installed.project

    def limit(**variables):
        result = installed.run("s.trade_guardrails_config.max_volume", **variables)
        return result.stdout.strip() or result.stderr

    assert limit() == "None"
    (project / ".env").write_text("MTDATA_TRADE_MAX_VOLUME=0.3")
    assert limit() == "0.3"
    # An editor can start the server in the folder of another project, whose file must not replace the limits.
    (program / ".env").write_text("MTDATA_TRADE_MAX_VOLUME=0.2")
    assert limit() == "0.2"
    (tmp_path / "named").write_text("MTDATA_TRADE_MAX_VOLUME=0.1")
    assert limit(MTDATA_ENV_FILE=str(tmp_path / "named")) == "0.1"


def test_the_settings_of_another_project_do_not_matter(tmp_path):
    """The MCP library read the .env of the working folder, too, and could not be imported if that is UTF-16."""
    (tmp_path / ".env").write_text("SOMETHING=else", encoding="utf-16")
    result = subprocess.run(
        [sys.executable, "-c", "import mtdata.core._mcp_instance"], cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name, value, problem", [
    ("MT5_LOGIN", "x", "Invalid MT5_LOGIN; expected the number of the account"),
    ("WEBAPI_HOST", "0.0.0.0", "WEBAPI_HOST='0.0.0.0' is a non-loopback bind"),
])
def test_the_web_api_names_a_wrong_setting_in_one_line(name, value, problem):
    """It ended with thirty lines about the code."""
    result = subprocess.run(
        [sys.executable, "-c", "from mtdata.core.web_api import main_webapi"], env={**os.environ, name: value},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1
    assert result.stderr.startswith(f"mtdata-webapi cannot start. {problem}") and result.stderr.count("\n") == 1


@pytest.mark.parametrize("name, value, problem", [
    ("MT5_LOGIN", "x", "Invalid MT5_LOGIN; expected the number of the account"),
    ("MTDATA_ENV_FILE", "missing.env", "MTDATA_ENV_FILE names no file: missing.env"),
])
@pytest.mark.parametrize("arguments", [["symbols_list"], ["symbols_list", "--help"], ["shell"]])
def test_programs_name_a_wrong_setting_in_one_line(monkeypatch, capsys, name, value, problem, arguments):
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(settings, "_ENV_LOADED", False)

    with pytest.raises(SystemExit, match=f"Server cannot start. {problem}"):
        server.main_stdio()
    assert cli.main([*arguments, "--json"]) == 2
    answer = json.loads(capsys.readouterr().out)
    assert answer["error"].startswith(problem) and answer["error_code"] == "invalid_configuration"
