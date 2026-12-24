"""Tests for src/mtdata/core/unified_params.py"""

import argparse

import pytest

from mtdata.core.unified_params import add_global_args_to_parser


def _parse(*words: str, **options) -> dict:
    parser = argparse.ArgumentParser()
    add_global_args_to_parser(parser, **options)
    return vars(parser.parse_args(words))


def test_the_options_say_how_to_write_the_answer():
    assert _parse() == {"json": False, "output_fields": None, "precision": "auto"}
    assert _parse("--json", "--output-fields", "bid,meta.source", "--precision", "FULL") == {
        "json": True, "output_fields": "bid,meta.source", "precision": "full",
    }


def test_a_command_can_leave_out_an_option_that_it_has_itself():
    assert "json" not in _parse(exclude_params=["json"])


def test_absent_options_leave_what_was_said_before_the_command():
    assert _parse(suppress_defaults=True) == {}


@pytest.mark.parametrize("paths", ["bid,,ask", "meta..source", "."])
def test_blank_field_names_are_refused(paths):
    with pytest.raises(SystemExit):
        _parse("--output-fields", paths)
