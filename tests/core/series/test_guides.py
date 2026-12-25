"""The guides show commands that work and explain fields that the answers have."""

import json
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from mtdata.core.diagnostics import _stationarity_verdict
from mtdata.core.temporal import temporal_analyze
from tests.core.cli._program import run

from ._market import around_the_close

DOCS = Path(__file__).resolve().parents[3] / "docs"


def _guide(name: str, section: str = "") -> str:
    text = (DOCS / name).read_text(encoding="utf-8")
    return text.split(f"\n## {section}", 1)[1].split("\n## ", 1)[0] if section else text


TEMPORAL = _guide("TEMPORAL.md")
STRENGTH = _guide("ADVANCED_ANALYTICS.md", "Relative strength")
LABELS = _guide("forecast/UNCERTAINTY.md", "What came after each past bar")
CYCLES = _guide("TIME_SERIES_DIAGNOSTICS.md", "Does anything repeat?")
OUTLIERS = _guide("TIME_SERIES_DIAGNOSTICS.md", "Which bars stand out?")
STATIONARY = _guide("TIME_SERIES_DIAGNOSTICS.md", "Does the price return to a mean?")
LIVELIER = _guide("TIME_SERIES_DIAGNOSTICS.md", "Is the market livelier than usual?")


def _commands(*guides: str) -> list[str]:
    return [line for guide in guides for line in guide.splitlines() if line.startswith("mtdata-cli ")]


@pytest.fixture
def pairs(market, monkeypatch):
    monkeypatch.setenv("MT5_SERVER_TZ", "America/New_York+7")  # The program reads its settings again.
    market = market()
    for symbol in ("EURUSD", "US500"):
        market.trade(symbol, "H1", days=100, spread=around_the_close)
        market.trade(symbol, "D1", days=4_300, spread=around_the_close)
        volumes = market.bars[symbol, 16385]["tick_volume"]
        volumes[:] = np.random.default_rng(1).lognormal(7, 0.5, len(volumes))
    for number, symbol in enumerate(("GBPUSD", "AUDUSD", "USDJPY", "USDCHF", "USDCAD")):
        market.trade(symbol, "H1", days=30, like="EURUSD", seed=number)
    market.trade("TSLA.NAS", "H1", days=60)
    return market


@pytest.mark.parametrize("line", _commands(
    TEMPORAL, STRENGTH, LABELS, _guide("SAMPLE-TRADE-ADVANCED.md", "6) Labeling"), CYCLES, LIVELIER, OUTLIERS, STATIONARY,
))
def test_every_command_works(pairs, line):
    ended = run(*shlex.split(line)[1:])
    assert ended.status == 0, ended.err
    assert ended.answer["success"] if "--json" in line else ended.out.startswith("success: true"), ended.out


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


def test_every_named_field_of_the_labels_exists(pairs):
    from mtdata.core.labels import labels_triple_barrier

    answer = labels_triple_barrier(symbol="EURUSD", json=True, barrier={"unit": "pips", "take_profit": 1, "stop_loss": 1})
    names = answer.keys() | answer["summary"].keys() | answer["summary"]["counts"].keys() | set().union(*answer["data"])
    sample = re.search(r"```\n(verdict.*?)```", LABELS, re.DOTALL).group(1)
    shown = re.findall(r"^ *(\w+)[:\[]", sample, re.MULTILINE) + re.search(r"\{(.+),\.\.\.\}", sample).group(1).split(",")
    assert set(shown) <= names
    assert {name for name in re.findall(r"`([a-z]+_[a-z_]+)`", LABELS) if name != "labels_triple_barrier"} <= names


def test_every_explained_field_of_a_cycle_exists(pairs):
    from mtdata.core.diagnostics import seasonality_detect

    def lively(local):
        return np.where(local.hour.isin((3, 4, 8, 9, 10, 11)), 5e-4, 2e-4)

    pairs.trade("EURUSD", "H1", days=180, size=lively)
    answer = seasonality_detect(symbol="EURUSD", target="range", json=True)
    assert set(_explained(CYCLES)) == answer["items"][0].keys()
    assert re.search(r"typical: \*(.+?)\*", CYCLES, re.DOTALL).group(1) == seasonality_detect(symbol="EURUSD", json=True)["verdict"]


def test_the_row_of_the_volatility_guide_has_the_fields_of_an_answer(pairs):
    from mtdata.core.diagnostics import volatility_term_structure

    answer = volatility_term_structure(symbol="EURUSD", json=True)
    sample = json.loads(re.search(r"```json\n(.*?)```", LIVELIER, re.DOTALL).group(1))
    assert sample.keys() == answer["items"][0].keys()
    assert sample["cone"].keys() == answer["items"][0]["cone"].keys()
    assert {"time_of_day_adjusted", "annualization_basis", "data_as_of", "data_as_of_basis", "last_bar_open"} <= answer.keys()


def test_the_rows_of_the_outlier_guide_have_the_fields_of_an_answer(pairs):
    from mtdata.core.diagnostics import outliers_detect

    answer = outliers_detect(symbol="EURUSD", threshold=0.1, limit=500, json=True)
    rows = json.loads(re.search(r"```json\n(.*?)```", OUTLIERS, re.DOTALL).group(1))
    assert {name for row in rows for name in row} == set(answer["items"][0]) - {"session_gap"}
    assert any("session_gap" in row for row in answer["items"])
    assert {"outliers_total", "outliers_pct", "time_of_day_adjusted"} <= answer.keys()


def test_the_quoted_verdict_on_a_price_is_that_of_the_tool():
    quoted = " ".join(re.search(r"the usual one: \*(.+?)\*", STATIONARY, re.DOTALL).group(1).split())
    assert quoted == _stationarity_verdict("log_price", "non_stationary")
