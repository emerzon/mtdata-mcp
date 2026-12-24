"""The text form of an answer: nothing is lost, and nothing can be taken for something else."""

from __future__ import annotations

import csv
import io
import json
import random

import pytest

from mtdata.utils.minimal_output import format_result_minimal as text_of
from tests.core._text_reader import fields_of_json, fields_of_text, shows

AWKWARD = [
    "0700", "null", "", " ", "a, b", "x: y", "k=v; z=1", "a|b", "{x}", "[]", "- item", 'say "no"', "C:\\dir", "tab\t",
    "one\ntwo", "\u00e4\u20ac", None, True, False, 0, -7, 1.06998, 0.0, 2.5e-9, -91_100.25, 6.02e23,
]
NAMES = ["bid", "p_value", "a b", "x:y", "0", "items", "note", "data"]


def test_fields_become_lines_and_records_become_a_table():
    text = text_of({
        "success": True,
        "quote": {"bid": 1.06998, "ask": 1.07006},
        "source": {"provider": "mt5"},
        "data": [{"time": "2026-12-16T14:00Z", "close": 1.07}, {"time": "2026-12-16T15:00Z", "close": None}],
        "blockers": ["missing_stop_loss", "missing_take_profit"],
    })

    assert text.splitlines() == [
        "success: true",
        "quote:",
        "  bid: 1.06998",
        "  ask: 1.07006",
        "source.provider: mt5",
        "data[2]{time,close}:",
        '  "2026-12-16T14:00Z",1.07',
        '  "2026-12-16T15:00Z",null',
        "blockers[2]: missing_stop_loss,missing_take_profit",
    ]


def test_only_fields_without_content_are_left_out():
    assert text_of({"items": [], "note": None, "hint": " ", "meta": {}, "zero": 0, "no": False}).splitlines() == [
        "items[0]:", "zero: 0", "no: false",
    ]
    assert text_of({}) == "{}"
    assert text_of(None) == ""


@pytest.mark.parametrize("name", ["price", "marginal_volatility", "equity", "low", "rsi_14", "anything"])
def test_numbers_do_not_depend_on_names_or_on_other_rows(name):
    rows = [{name: value} for value in (91_100.25, 1.06998, 0.00057123, 0.0000004)]

    in_table = text_of({"rows": rows}).splitlines()[1:]
    nested = text_of({"rows": [{"zone": row, "side": "long"} for row in rows]}).splitlines()[1:]

    assert [line.strip() for line in in_table] == ["91100.25", "1.06998", "0.00057123", "4e-07"]
    assert [line.strip() for line in nested] == [f"{name}={cell.strip()},long" for cell in in_table]


def test_full_precision_writes_every_digit_everywhere():
    value = 1.234567891234

    text = text_of({"a": value, "b": [value], "c": [{"d": value, "e": {"f": value}}]}, precision="full")

    assert text.count("1.234567891234") == 4


def test_a_p_value_that_was_rounded_to_zero_is_not_called_zero():
    text = text_of({"p_value": 0.0, "tests": [{"adjusted_p_value": 0.0, "top_value": 0.0, "raw": {"p_value": 0.0}}]})

    assert "p_value: <1e-6" in text
    assert "<1e-6,0,p_value=<1e-6" in text


@pytest.mark.parametrize("value", [
    "line one\nline two", 'say "no"', "a,b", "a:b", " padded ", "tab\there", "C:\\new", "",
    "0700", "1e5", "-3.5", "true", "null",
])
def test_texts_stay_on_one_line_and_can_be_told_from_values(value):
    text = text_of({"rows": [{"text": value, "side": "long"}], "again": [value, "long"]}).splitlines()

    assert len(text) == 3
    assert json.loads(text[1].strip().removesuffix(",long")) == value
    assert json.loads(text[2].removeprefix("again[2]: ").removesuffix(",long")) == value


@pytest.mark.parametrize("value", ["BTCUSD", "Forex\\Majors", "2026-12-16", "3 hours", "1/2"])
def test_ordinary_texts_need_no_quotes(value):
    assert text_of({"text": value}) == f"text: {value}"


def test_nested_values_in_a_table_show_where_they_end():
    rows = [{
        "match": {"window": {"kind": "minutes", "value": 5}, "baseline": {"kind": "minutes", "value": 60}},
        "legs": [{"side": "buy", "lots": 0.1}, {"side": "sell"}],
        "ci": [None, 0.31],
    }]

    header, row = text_of({"rows": rows}).splitlines()

    assert header == "rows[1]{match,legs,ci}:"
    assert next(csv.reader(io.StringIO(row.strip()))) == [
        "window={kind=minutes; value=5}; baseline={kind=minutes; value=60}",
        "{side=buy; lots=0.1}|{side=sell}",
        "null|0.31",
    ]


def test_empty_values_in_a_table_can_be_told_from_missing_ones():
    rows = [
        {"tags": [], "params": {}, "note": None},
        {"tags": ["a"], "params": {"n": 1, "also": []}, "note": "[]"},
    ]

    assert text_of({"rows": rows}).splitlines()[1:] == ["  [],{},null", '  a,n=1; also=[],"[]"']


@pytest.mark.parametrize("value", ["0700", "null", "a; b=c", "x|y", "{open", "[1]", 'say "no"', " padded "])
def test_texts_within_a_cell_can_be_told_from_values_and_from_the_next_field(value):
    row = text_of({"rows": [{"leg": {"id": value, "lots": 1}, "side": "long"}]}).splitlines()[1]

    assert json.loads(row.strip().removesuffix(",long")) == f"id={json.dumps(value)}; lots=1"


def test_columns_do_not_depend_on_the_order_of_the_rows():
    first = {"side": "call", "bid": 1, "reason": "stale"}
    second = {"side": "put", "bid": 2}

    assert text_of({"rows": [first, second]}).splitlines()[0] == "rows[2]{side,bid,reason}:"
    assert text_of({"rows": [second, first]}).splitlines()[0] == "rows[2]{side,bid,reason}:"


def _anything(draw: random.Random, depth: int):
    kind = draw.random()
    if depth == 0 or kind < 0.5:
        return draw.choice(AWKWARD)
    if kind < 0.75:
        return {name: _anything(draw, depth - 1) for name in draw.sample(NAMES, draw.randint(0, 4))}
    return [_anything(draw, depth - 1) for _ in range(draw.randint(0, 3))]


def test_every_answer_can_be_read_back():
    draw = random.Random(1)
    for _ in range(1_000):
        answer = {"success": True, "answer": _anything(draw, 4)}

        shown = fields_of_text(text_of(answer))

        assert [place for place, value in fields_of_json(answer) if not shows(shown[place], value)] == [], answer


def test_mixed_lists_are_written_item_by_item():
    text = text_of({"steps": ["wait", {"side": "buy", "lots": 0.1}, [1, None]]})

    assert text.splitlines() == ["steps[3]:", "  - wait", "  - side: buy", "    lots: 0.1", "  - items[2]: 1,null"]
