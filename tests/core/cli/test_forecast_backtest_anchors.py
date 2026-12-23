from __future__ import annotations

import argparse
from typing import List, Optional

import pytest

from mtdata.core.cli import main
from mtdata.core.cli.parsing.discovery import add_dynamic_arguments
from mtdata.core.cli.runtime.commands import normalize_cli_list_value

ANCHOR_ONE = "2026-08-01T00:00:00Z"
ANCHOR_TWO = "2026-08-01T12:00:00Z"


def _anchors_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_dynamic_arguments(
        parser,
        {
            "params": [
                {
                    "name": "horizon",
                    "type": int,
                    "required": False,
                    "default": 12,
                },
                {
                    "name": "steps",
                    "type": int,
                    "required": False,
                    "default": 5,
                },
                {
                    "name": "spacing",
                    "type": int,
                    "required": False,
                    "default": 20,
                },
                {
                    "name": "anchors",
                    "type": Optional[List[str]],
                    "required": False,
                    "default": None,
                }
            ]
        },
        cmd_name="forecast_backtest_run",
    )
    return parser


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["--anchors", ANCHOR_ONE, ANCHOR_TWO], [ANCHOR_ONE, ANCHOR_TWO]),
        (
            ["--anchors", f'["{ANCHOR_ONE}","{ANCHOR_TWO}"]'],
            [ANCHOR_ONE, ANCHOR_TWO],
        ),
    ],
)
def test_explicit_anchors_accept_cli_multi_token_and_json_array_forms(
    tokens: list[str], expected: list[str]
) -> None:
    parsed = _anchors_parser().parse_args(tokens)

    assert normalize_cli_list_value(parsed.anchors) == expected


def test_the_help_explains_how_to_choose_test_points(capsys) -> None:
    assert main(["forecast_backtest_run", "--help"]) in (None, 0)
    help_text = " ".join(capsys.readouterr().out.split())

    assert "in place of steps, spacing and start, oldest first" in help_text
    assert "2026-03-02T10:00:00Z" in help_text
    assert "Omit it for 50, or 10 if a method is slow" in help_text
    assert "Bars from one test point to the next, at least horizon" in help_text
