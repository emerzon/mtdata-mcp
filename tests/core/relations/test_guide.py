"""docs/CAUSAL_DISCOVERY.md shows fields, options and numbers that the tools really have."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from mtdata.analytics.comovement import detectable_correlation
from mtdata.core.causal import requests

from ._market import CODES, cointegration, correlations, lead, links, returning

GUIDE = (Path(__file__).resolve().parents[3] / "docs/CAUSAL_DISCOVERY.md").read_text(encoding="utf-8")
NAMES = r"`-*([a-z_0-9-]+)`"


def _table(title):
    """The rows of the table in a section, without its head."""
    section = GUIDE.split(f"\n## {title}\n")[1].split("\n## ")[0]
    return [re.split(r"\s*\|\s*", line.strip("| ")) for line in section.splitlines() if line.startswith("|")][2:]


def _names(value):
    """All names of fields in an answer."""
    if isinstance(value, dict):
        return set(value).union(*map(_names, value.values()))
    return set().union(*map(_names, value)) if isinstance(value, list) else set()


@pytest.fixture
def answers(market):
    """Unrelated ones, a stock that jumps in the morning, one that never moves, and two prices that belong together."""
    market, (index, stock, wander) = market(), np.random.default_rng(1).normal(size=(3, 511))
    market.draw({"INDEX": index, "FLAT": np.zeros(511)}, like="TSLA.NAS")
    nights = np.flatnonzero(np.diff(market.bars["INDEX", CODES["H1"]]["time"][:-1]) > 3_600)
    distance = returning(stock, 0.8)
    stock[nights] *= 9
    market.draw({"STOCK": stock}, like="TSLA.NAS")
    logs = {"A": np.cumsum(wander), "B": np.cumsum(wander) + distance}
    market.draw({name: np.exp(1e-3 * values) for name, values in logs.items()}, like="TSLA.NAS", prices=True)
    return [
        correlations("INDEX", "STOCK", "FLAT"), lead("INDEX", "STOCK"), links("INDEX", "STOCK", detail="full"),
        cointegration("A", "B"), cointegration("A", "B", transform="level"), cointegration("A", "B", method="johansen"),
    ]


def test_the_example_has_the_fields_of_a_real_answer(answers):
    example = json.loads(GUIDE.split("```json\n")[1].split("```")[0])
    answer = correlations("INDEX", "A")
    assert [set(row) for row in example["items"]] == [set(answer["items"][0])] * 3
    assert set(example["context"]) == set(answer["context"])


def test_every_field_of_the_table_exists(answers):
    known = set().union(*map(_names, answers))
    named = {name for row in _table("Fields") for name in re.findall(NAMES, " ".join(row))}
    assert named - known == {"johansen"}  # That is a value.


def test_every_option_of_the_table_exists_with_its_default():
    models = {
        "correlation_matrix": requests.CorrelationMatrixRequest,
        "cross_correlation": requests.CrossCorrelationRequest,
        "causal_discover_signals": requests.CausalDiscoverRequest,
        "cointegration_test": requests.CointegrationTestRequest,
    }
    shown = {}
    for names, defaults, _meaning in _table("Options"):
        first, *others = [name.replace("-", "_") for name in re.findall(NAMES, names)]
        # "`30`, for `cross_correlation` `50`" has the common default first, and a tool before its own one.
        said = re.findall(r"`([^`]+)`", defaults)
        shown |= {first: said, **dict.fromkeys(others, [])}
    assert shown.keys() == set().union(*(model.model_fields for model in models.values()))
    del shown["limit"]  # It depends on the length of the answer, too.
    for tool, model in models.items():
        for name, said in shown.items():
            if said and name in model.model_fields:
                default = said[said.index(tool) + 1] if tool in said else said[0]
                assert default.lower() == str(model.model_fields[name].default).lower(), (tool, name)


def test_the_weakest_leads_that_stand_out_are_as_long_as_the_guide_says():
    rows = [line.split("|")[2:-1] for line in GUIDE.splitlines() if re.match(r"\| (Bars|Weakest)", line)]
    expected = [detectable_correlation(int(count.replace(",", "")), 41) for count in rows[0]]
    assert list(map(float, rows[1])) == [round(value, 2) for value in expected]
