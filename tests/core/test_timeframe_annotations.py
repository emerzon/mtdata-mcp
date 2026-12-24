"""Timeframes are spelled alike in all tools: h1, 1h and 1H mean H1."""

from __future__ import annotations

import argparse
import inspect

import pytest
from pydantic import TypeAdapter, ValidationError

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from mtdata.core._mcp_tools import request_model_of
from mtdata.core.cli.parsing.discovery import _case_insensitive_choice_parser
from mtdata.shared.constants import TIMEFRAME_MAP
from mtdata.shared.schema import TimeframeLiteral


def _timeframe_parameters():
    """Every parameter for a timeframe, with the type that checks it."""
    bootstrap_tools()
    for tool in mcp._tool_manager.list_tools():
        model = request_model_of(inspect.unwrap(tool.fn)) or tool.fn_metadata.arg_model
        for name, field in model.model_fields.items():
            if "timeframe" in name:
                yield f"{tool.name}.{name}", name, TypeAdapter(field.rebuild_annotation())


def test_every_tool_reads_the_spellings_of_other_programs() -> None:
    parameters = list(_timeframe_parameters())
    assert len(parameters) > 30
    for place, name, adapter in parameters:
        for spelling in ("H1", "h1", "1h", " 1H "):
            value, meant = ([spelling], ["H1"]) if name == "timeframes" else (spelling, "H1")
            assert adapter.validate_python(value) == meant, place


def test_the_order_of_the_published_choices_is_chronological() -> None:
    assert TypeAdapter(TimeframeLiteral).json_schema()["enum"] == list(TIMEFRAME_MAP)


@pytest.mark.parametrize("given, meant", [("15m", "M15"), ("m15", "M15"), ("1d", "D1"), ("1mn", "MN1"), ("1m", "M1")])
def test_api_and_cli_read_a_timeframe_alike(given, meant) -> None:
    assert TypeAdapter(TimeframeLiteral).validate_python(given) == meant
    assert _case_insensitive_choice_parser(tuple(TIMEFRAME_MAP))(given) == meant


def test_1M_is_refused_because_it_can_mean_a_minute_or_a_month() -> None:
    with pytest.raises(ValidationError, match="Write M1 or MN1"):
        TypeAdapter(TimeframeLiteral).validate_python("1M")
    with pytest.raises(argparse.ArgumentTypeError, match="Write M1 or MN1"):
        _case_insensitive_choice_parser(tuple(TIMEFRAME_MAP))("1M")
