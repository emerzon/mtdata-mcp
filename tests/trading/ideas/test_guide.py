"""docs/TRADE_IDEAS.md shows commands that work, and the fields and codes that exist."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from mtdata.core.trading.requests import TradePlaceRequest

from ._market import as_client, compose

ROOT = Path(__file__).resolve().parents[3]
GUIDE = (ROOT / "docs/TRADE_IDEAS.md").read_text(encoding="utf-8")
PAGES = "\n".join(path.read_text(encoding="utf-8") for path in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")])


def _requests(command: str, text: str) -> list[dict[str, str]]:
    found = re.findall(rf"^mtdata-cli {command} EURUSD(.*)$", text, re.MULTILINE)
    assert found
    requests = []
    for options in found:
        words = shlex.split(options)
        names = [word.removeprefix("--").replace("-", "_") for word in words[::2]]
        requests.append(dict(zip(names, words[1::2], strict=True)))
    return requests


@pytest.mark.parametrize("request_", _requests("trade_idea_compose", PAGES), ids=str)
def test_documented_plans_work(market, request_):
    answer = compose(**request_)

    assert "blockers" not in answer
    assert answer["order_ready"] is ("direction" in request_)


def test_the_order_becomes_a_preview_of_trade_place_as_documented(market):
    documented, = _requests("trade_place", GUIDE)

    assert {"symbol", *documented} == compose(direction="long")["order"].keys()
    assert TradePlaceRequest(symbol="EURUSD", **documented).dry_run is True


def test_the_example_shows_the_fields_of_a_real_answer(market):
    example = GUIDE.split("```\ndecision:")[1].split("```")[0]
    shown = {"decision", *re.findall(r"^([a-z_]+):", example, re.MULTILINE)}
    answer = as_client(compose(direction="long", commission_bps_per_side=0.3))

    beside = {"success", "symbol", "timeframe", "horizon", "direction", "note", "source", "as_of"}
    assert shown == answer.keys() - beside
    assert set(re.findall(r"^  ([a-z_]+):", example, re.MULTILINE)) == {*answer["order"], *answer["forecast"]}


def test_every_name_in_the_guide_occurs_in_the_code():
    source = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "src/mtdata").rglob("*.py"))
    known = set(re.findall(r"[A-Za-z_]\w*", source))
    codes = "".join(re.sub(r"```.*?```", "", GUIDE, flags=re.DOTALL)).split("`")[1::2]
    names = {
        name.replace("-", "_") if code.startswith("--") else name
        for code in codes if (match := re.fullmatch(r"(?:--)?([a-z][a-z0-9_-]*)(?: .*)?", code)) for name in match.groups()
    }

    assert len(names) > 30
    # The code of a closed market is put together: market_closed_weekend, market_closed_holiday.
    assert {name for name in names if name not in known} == {"market_closed_weekend"}
