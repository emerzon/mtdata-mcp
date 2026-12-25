"""The section of docs/ADVANCED_ANALYTICS.md shows commands that work, and the fields of a real answer."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mtdata.core._mcp_tools import shape_public_tool_output

from ._desk import BUY, SELL, SL, TP, report

GUIDE = (Path(__file__).resolve().parents[3] / "docs/ADVANCED_ANALYTICS.md").read_text(encoding="utf-8")
SECTION = GUIDE.split("## Execution quality\n")[1].split("\n## ")[0]
EXAMPLE = SECTION.split("\n```\n")[2]


@pytest.fixture
def answers(desk):
    """Short and full answers about every kind of fill, some without a quote."""
    desk.quote_every(1, 600)
    for seconds in range(10, 30):
        desk.fill_at(seconds, 1.1002, BUY, sent=0.2, commission=-0.7)
    desk.fill_at(40, 1.0999, SELL, entry=1, reason=SL, asked=1.1)
    desk.fill_at(41, 1.1, SELL, entry=1, reason=TP, asked=1.1)
    desk.fill_at(42, 1.1001, BUY, kind=2, asked=1.1001, sent=20)
    desk.fill_at(43, 1.1, SELL, entry=3, kind=8)
    desk.fill_at(3_000, 1.1001, BUY)
    return report(), report(detail="full")


def test_the_example_has_the_fields_of_a_real_answer(answers):
    answer = shape_public_tool_output(answers[0], tool_name="trade_execution_quality", detail="compact")
    shown = set(re.findall(r"^([a-z_]+)[:\[]", EXAMPLE, re.MULTILINE))

    assert shown == answer.keys() - {
        "success", "period_start", "period_end", "note", "skipped", "fills_without_quote", "warnings", "source",
    }
    for table, columns in re.findall(r"^([a-z]+)\[\d+\]\{(.+)\}:", EXAMPLE, re.MULTILINE):
        assert set(columns.split(",")) <= {name for row in answer[table] for name in row}


def test_every_name_in_the_section_exists(answers):
    full = answers[1]
    known = {*full, *full["breakdowns"], *full["skipped"], "unknown", "forced", "trade_execution_quality", "trade_history"}
    known |= {name for table in ("costs", "slippage", "markouts") for row in full[table] for name in row}
    known |= {row["kind"] for row in full["slippage"]} | {row["part"] for row in full["costs"]} | {"total"}

    named = set(re.findall(r"`([a-z_0-9]+)`", re.sub(r"```.*?```", "", SECTION, flags=re.DOTALL)))

    assert named <= known


@pytest.mark.parametrize("options", [
    {"symbol": "EURUSD", "minutes_back": 30 * 1_440, "detail": "standard"}, {"markout_seconds": [1, 60, 900]},
    {"magic": 3001}, {"benchmark": "order_price"}, {"quote_window_seconds": 300}, {"limit": 1_000},
], ids=str)
def test_the_options_work(answers, options):
    assert report(**options)["success"] is True
