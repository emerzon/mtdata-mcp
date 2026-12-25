"""The guides show commands that work and explain fields that the answers have."""

import json
import re
import shlex
from pathlib import Path

import pytest

from mtdata.core.temporal import temporal_analyze
from tests.core.cli._program import run

from ._market import around_the_close

DOCS = Path(__file__).resolve().parents[3] / "docs"
TEMPORAL = (DOCS / "TEMPORAL.md").read_text(encoding="utf-8")
STRENGTH = (DOCS / "ADVANCED_ANALYTICS.md").read_text(encoding="utf-8").split("## Relative strength", 1)[1].split("\n## ", 1)[0]


def _commands(*guides: str) -> list[str]:
    return [line for guide in guides for line in guide.splitlines() if line.startswith("mtdata-cli ")]


@pytest.fixture
def pairs(market, monkeypatch):
    monkeypatch.setenv("MT5_SERVER_TZ", "America/New_York+7")  # The program reads its settings again.
    market = market()
    for symbol in ("EURUSD", "US500"):
        market.trade(symbol, "H1", days=100, spread=around_the_close)
        market.trade(symbol, "D1", days=4_300, spread=around_the_close)
    for number, symbol in enumerate(("GBPUSD", "AUDUSD", "USDJPY", "USDCHF", "USDCAD")):
        market.trade(symbol, "H1", days=30, like="EURUSD", seed=number)
    market.trade("TSLA.NAS", "H1", days=60)
    return market


@pytest.mark.parametrize("line", _commands(TEMPORAL, STRENGTH))
def test_every_command_works(pairs, line):
    ended = run(*shlex.split(line)[1:])
    assert ended.status == 0, ended.err
    assert ended.answer["success"], ended.answer


def _explained(section: str) -> list[str]:
    cells = re.findall(r"^\| (`[^|]+`) \|", section, re.MULTILINE)
    return [name for cell in cells for name in re.findall(r"`(\w+)`", cell)]


def test_every_explained_field_of_a_ranking_exists(pairs):
    from mtdata.core.analytics import market_relative_strength

    answer = market_relative_strength(symbols="EURUSD,GBPUSD,US500", json=True)
    row = answer["leaders"][0]
    assert set(_explained(STRENGTH)) <= answer.keys() | row.keys()
    assert json.loads(re.search(r"```json\n(.*?)```", STRENGTH, re.DOTALL).group(1)).keys() <= row.keys()


def test_every_explained_field_of_the_time_table_exists(pairs):
    answer = temporal_analyze(symbol="EURUSD", json=True)
    found = set().union(*answer["groups"])
    assert set(_explained(TEMPORAL.split("## Fields", 1)[1].split("## What a return", 1)[0])) == found
    sample = json.loads(re.search(r"```json\n(.*?)```", TEMPORAL, re.DOTALL).group(1))
    assert set().union(*sample.pop("groups")) == found
    assert sample.keys() <= answer.keys()
