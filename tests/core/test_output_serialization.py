"""One conversion turns the answers of all tools into plain JSON values."""

from __future__ import annotations

import datetime as dt
import json
from collections import namedtuple
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.core.output_serialization import dumps_json, sanitize_json
from mtdata.utils.minimal_output import format_result_minimal

TICKET = 2**60 + 1


@pytest.mark.parametrize("value, plain", [
    (np.int64(5), 5),
    (np.float32(1.5), 1.5),
    (np.bool_(True), True),
    (np.array([1.0, np.nan]), [1.0, None]),
    (float("inf"), None),
    (pd.NaT, None),
    (np.datetime64("2026-12-16T14:30", "ns"), "2026-12-16T14:30:00"),
    (Decimal("1.10"), "1.10"),
    ((1, "Success"), [1, "Success"]),
    (range(2), [0, 1]),
    (namedtuple("Point", "x y")(1, 2), {"x": 1, "y": 2}),
    (dt.datetime(2026, 12, 16, 14, 30, tzinfo=dt.UTC), "2026-12-16T14:30:00Z"),
    (dt.date(2026, 12, 16), "2026-12-16"),
    ("dip \ud83d", "dip \ufffd"),
    (np.add, "<ufunc 'add'>"),
])
def test_every_value_becomes_plain_and_keeps_its_name(value, plain):
    answer = shape_public_tool_output({"value": value, "rows": [{"value": value}]}, tool_name="any_tool")

    assert answer["value"] == plain
    assert answer["rows"][0]["value"] == plain
    assert json.loads(json.dumps(answer, allow_nan=False)) == answer
    if plain is not None:
        assert "value" in format_result_minimal(answer).split(":")[0]


@pytest.mark.parametrize("name", ["ticket", "position_identifier", "deal_magic", "ticket_requested"])
def test_numbers_too_large_for_javascript_come_with_their_digits(name):
    raw = {"success": True, "items": [{name: TICKET, "volume": 0.1}], "stale_tickets": [TICKET, 7]}

    answer = shape_public_tool_output(raw, tool_name="trade_get_open")

    assert answer["items"][0][name] == TICKET
    assert answer["items"][0][f"{name}_exact"] == str(TICKET)
    assert answer["items"][0]["identifier_encoding"] == "decimal_string_in_exact_fields"
    assert answer["stale_tickets_exact"] == [str(TICKET), "7"]
    selected = shape_public_tool_output(raw, tool_name="trade_get_open", output_fields=f"items.{name}")
    assert selected["items"][0][f"{name}_exact"] == str(TICKET)


def test_a_field_can_be_selected_next_to_a_copy_that_the_tool_made_itself():
    raw = {"success": True, "filters": {"magic": 7, "magic_exact": "7"}}

    selected = shape_public_tool_output(raw, tool_name="any_tool", output_fields="filters.magic")

    assert selected["filters"] == raw["filters"]


def test_a_field_with_a_number_as_its_name_can_be_selected():
    raw = {"success": True, "regime_info": {0: {"label": "calm"}, 1: {"label": "volatile"}}}

    selected = shape_public_tool_output(raw, tool_name="regime_detect", output_fields="regime_info.0")

    assert selected["regime_info"] == {"0": {"label": "calm"}}


def test_ordinary_numbers_get_no_second_field():
    assert sanitize_json({"ticket": 2**53 - 1, "ok": True}) == {"ticket": 2**53 - 1, "ok": True}


@pytest.mark.parametrize("value", [
    5e-324, -1.602176634e-19, 1.23456789e-10, 8e-05, 1.2345678901234568, 6.02214076e23, 1.7976931348623157e308,
])
def test_json_keeps_every_finite_number_unchanged(value):
    assert json.loads(dumps_json({"value": value}))["value"] == value


def test_json_does_not_rewrite_numbers_inside_texts():
    notes = ["ratio: 1e5", "x: 2E+3", ", 1e-7", "[ 1e2"]

    assert json.loads(dumps_json({"notes": notes}, indent=None))["notes"] == notes
