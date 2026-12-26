"""UPGRADING.md: what the page calls valid exists, and what it calls gone is gone.

The columns "Gone" and "Before" hold old names, all other text has only names of today. New rows are tested as they are.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any, Iterator

import jsonschema
import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.schema_attach import get_public_tool_schemas
from mtdata.core.web_api import app
from tests.docs.test_prompts import answer_to, default_arguments, fields_of, words_of

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PAGE = (DOCS / "UPGRADING.md").read_text(encoding="utf-8")
TABLE = re.compile(r"(?:^\|.*\n)+", re.MULTILINE)
OLD = ("Gone", "Before")

ORDER = {"symbol": "EURUSD", "volume": 0.05, "order_type": "BUY", "stop_loss": 1.08, "take_profit": 1.09}
SEARCH = {"symbol": "EURUSD", "methods": ["ses"], "steps": 10, "horizon": 4}
# Requests whose short answers show the fields of a tool. For all other tools, their default arguments do.
CALLS: dict[str, list[dict[str, Any]]] = {
    "trade_place": [ORDER, {**ORDER, "dry_run": False}, {**ORDER, "order_type": "BUY_LIMIT", "price": 1.083, "dry_run": False}],
    "trade_modify": [
        {"ticket": 1001, "stop_loss": 1.081, "dry_run": False},
        {"ticket": 1003, "price": 1.0835, "take_profit": 1.091, "dry_run": False},
    ],
    "trade_close": [
        {"ticket": 1001, "volume": 0.05, "dry_run": False}, {"symbol": "EURUSD"},
        {"target": "all_exposure", "close_all": True, "confirm_close_all": True, "dry_run": False},
    ],
    "trade_idea_compose": [{"symbol": "EURUSD", "direction": "long", "risk_pct": 2}, {"symbol": "GBPUSD"}],
    "trade_session_context": [{"symbol": "EURUSD"}, {"symbol": "GBPUSD"}],
    "wait_event": [{"symbol": "EURUSD", "timeframe": "M1"}, {
        "symbol": "EURUSD", "max_wait_seconds": 5, "accept_preexisting": True,
        "watch_for": [{"type": "price_touch_level", "level": 1.085}],
    }],
    "market_scan": [{"symbols": "EURUSD,GBPUSD"}],
    "market_radar": [{"symbols": "EURUSD,GBPUSD"}],
    "data_fetch_candles": [{"symbol": "EURUSD", "start": "2026-12-01", "limit": 5, "include_spread": True}],
    "forecast_backtest_run": [{"symbol": "EURUSD", "methods": ["ses"], "horizon": 4}],
    "forecast_barrier_prob": [{"symbol": "EURUSD", "barrier": {"unit": "pct", "take_profit": 0.5, "stop_loss": 0.5}}],
    "forecast_conformal_intervals": [{"symbol": "EURUSD", "method": "theta", "steps": 20, "horizon": 4}],
    "forecast_tune_optuna": [{**SEARCH, "n_trials": 2}],
    "strategy_validate": [{"symbol": "EURUSD", "strategy": "ema_cross"}],
    "forecast_tune_genetic": [{**SEARCH, "population": 2, "generations": 1}],
    "strategy_validate": [{"symbol": "EURUSD", "strategy": "sma_cross"}],
}
# What a request needs before a value of this parameter can be right.
NEEDED_FOR = {"dimred": {"method": "arima", "features": {"include": "ohlcv"}}, "metric": {**SEARCH, "n_trials": 2}}
# They ask the web, so their fields are only looked up in the code.
WITHOUT_ANSWER = {"calendar", "news", "options_barrier_price", "options_chain"}
# These come after a failure, or on another market. The first test looks for them in the code.
NOT_SHOWN = {
    "calm", "day_change_pct", "error_code", "false", "not_closed", "partly_closed", "risk_too_small_for_min_lot",
    "spread_points", "success", "unfilled_volume", "volatile",
}


def rows() -> Iterator[dict[str, str]]:
    """The rows of all tables, with the heading of each cell."""
    for table in TABLE.findall(PAGE):
        head, _, *body = ([cell.strip() for cell in line.strip().strip("|").split("|")] for line in table.splitlines())
        yield from (dict(zip(head, cells, strict=True)) for cells in body)


def codes(text: str) -> list[str]:
    return re.findall(r"`([^`]+)`", text)


def rows_with(*columns: str) -> list[Any]:
    """The rows of tables that have just these columns."""
    found = [row for row in rows() if tuple(row) == columns]
    assert len(found) > 2, columns
    return [pytest.param(row, id=row[columns[0]].replace("`", "")[:70]) for row in found]


@cache
def words_in_code() -> set[str]:
    return set(re.findall(r"\w+", " ".join(path.read_text(encoding="utf-8") for path in (ROOT / "src/mtdata").rglob("*.py"))))


@cache
def schemas() -> dict[str, Any]:
    bootstrap_tools()
    return get_public_tool_schemas()


@cache
def answers(tool: str) -> list[dict[str, Any]]:
    """What a client gets by default."""
    found = [answer_to(tool, arguments) for arguments in CALLS.get(tool) or [default_arguments(tool)]]
    assert [answer.get("error") for answer in found if not answer.get("success")] == []
    return found


def test_every_name_outside_of_the_old_columns_exists():
    cells = [text for row in rows() for column, text in row.items() if column not in OLD]
    names = [code for code in codes("\n".join([TABLE.sub("", PAGE), *cells])) if re.fullmatch(r"[A-Za-z_][\w.=]+", code)]
    guides = " ".join((DOCS / name).read_text(encoding="utf-8") for name in ("ENV_VARS.md", "TRADING_SAFETY.md"))
    assert len(names) > 200
    # The code puts some names together, such as previous_stop_loss.
    known = words_in_code() | set(re.findall(r"\w+", guides))
    assert {word for name in names for word in re.split(r"[.=]", name)} - known == set()


@pytest.mark.parametrize("row", rows_with("Gone", "Tools", "Instead") + rows_with("Gone", "Tools"))
def test_a_parameter_that_is_gone_is_in_no_schema(row):
    for tool in codes(row["Tools"]):
        parameters = set(schemas()[tool]["properties"])
        assert parameters.isdisjoint(codes(row["Gone"])), tool
        assert parameters.issuperset(codes(row.get("Instead", ""))), tool


@pytest.mark.parametrize("row", rows_with("Gone", "Parameter", "Tools", "Instead"))
def test_a_value_that_is_gone_is_refused_and_another_one_works(row):
    [parameter] = codes(row["Parameter"])
    for tool in codes(row["Tools"]):
        others = {name: value for name, value in NEEDED_FOR.get(parameter, {}).items() if name in schemas()[tool]["properties"]}
        for value in codes(row["Gone"]) + codes(row["Instead"]):
            answer = answer_to(tool, {**default_arguments(tool), **others, parameter: value})
            is_refused = answer.get("error_code") in ("invalid_input", "invalid_method")
            assert is_refused is (value in codes(row["Gone"])), (tool, value, answer.get("error"))


@pytest.mark.parametrize("row", rows_with("Tool", "Before", "Now", "For the old way"))
def test_the_old_way_is_open_and_no_default(row):
    for tool in set(codes(row["Tool"])) & set(schemas()):
        schema = schemas()[tool]
        for name, _, text in (code.partition("=") for code in codes(row["For the old way"])):
            parameter = schema["properties"][name]
            if text:
                value = json.loads(text) if re.fullmatch(r"[\d.]+|true|false", text) else text
                jsonschema.validate(value, {**parameter, "$defs": schema.get("$defs", {})})
                assert parameter.get("default") != value, (tool, name)


@pytest.mark.parametrize("row", rows_with("Tool", "Before", "Now"))
def test_answers_have_the_fields_of_today_and_not_the_old_ones(row):
    tools = set(codes(row["Tool"])) & set(schemas())
    assert tools
    called = {tool: answers(tool) for tool in tools - WITHOUT_ANSWER}
    for tool, found in called.items():
        for old in codes(row["Before"]):
            name, _, value = old.partition("=")
            assert (value or name) not in {*fields_of(found), *words_of(found)}, tool
    known = {*schemas(), *fields_of(list(called.values())), *words_of(list(called.values()))}
    known |= {name for tool in tools for name in schemas()[tool]["properties"]} | {"full", "null", "standard"}
    if tools & WITHOUT_ANSWER:
        known |= words_in_code()
    names = {part for name in codes(row["Now"]) for part in ([name] if name in known else re.split(r"[.=]", name))}
    assert names - known - NOT_SHOWN == set()


def test_settings_that_are_gone_are_unknown_and_all_others_have_a_description():
    described = (DOCS / "ENV_VARS.md").read_text(encoding="utf-8")
    gone = {name for row in rows() if tuple(row) == ("Gone", "Instead") for name in codes(row["Gone"])}
    present = {name for row in rows() for name in codes(row.get("Setting", "")) if name.isupper()}
    assert len(gone) > 6 and gone.isdisjoint(words_in_code()) and not any(f"`{name}`" in described for name in gone)
    assert len(present) > 9 and all(f"`{name}`" in described for name in present)


def test_every_link_and_route_exists():
    for page, heading in re.findall(r"\]\((?!http)([\w./-]*)(?:#([\w-]+))?\)", PAGE):
        target = DOCS / page if page else DOCS / "UPGRADING.md"
        assert target.exists(), page
        if heading:
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
            assert heading in {re.sub(r"[^\w -]", "", text.strip().lower()).replace(" ", "-") for text in headings}, page
    routes = re.findall(r"`GET (/[\w/-]+)`", PAGE)
    assert routes and set(routes) <= set(app.openapi()["paths"])
