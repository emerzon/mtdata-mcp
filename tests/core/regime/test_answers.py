"""How much each detail level says, and that the guide shows real answers."""

import json
import re
from pathlib import Path

import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.core.regime.settings import METHODS
from mtdata.utils.minimal_output import format_result_minimal

from ._market import Market, steps

GUIDE = Path(__file__).parents[3] / "docs/forecast/REGIMES.md"


@pytest.fixture(scope="module")
def market():
    return Market(steps(*[(70, 1e-3), (50, 3e-3)] * 5), seed=2)


def text(answer, detail):
    return format_result_minimal(shape_public_tool_output(answer, tool_name="regime_detect", detail=detail))


@pytest.mark.parametrize("method", [*METHODS, "all"])
def test_each_level_says_more_than_the_one_before(market, method):
    """The compact answer of garch had 94 lines."""
    compact, full = (market.ask(method, detail=detail) for detail in ("compact", "full"))
    assert len(text(compact, "compact")) < len(text(full, "full"))
    assert len(text(compact, "compact").splitlines()) <= 24
    assert market.ask(method, detail="standard") == market.ask(method, detail="summary") == compact
    not_the_same = {"bars_analyzed", "data_as_of", "previous_regimes", "source"}  # The full one has them below meta, or all.
    assert {key: compact[key] for key in compact.keys() - not_the_same}.items() <= full.items()
    json.dumps(full, allow_nan=False)


@pytest.mark.parametrize("method", METHODS)
def test_the_present_comes_first_and_has_a_name(market, method):
    """The summary of the state methods had a number for the present state, and nothing said what it meant."""
    for detail in ("compact", "full"):
        answer = market.ask(method, detail=detail)
        keys = list(answer)
        assert keys[:5] == ["success", "symbol", "timeframe", "method", "current_regime"]
        assert list(answer["current_regime"])[0] == "label"
        assert (answer["meta"]["time"] if detail == "full" else answer)["data_as_of"] == "2025-12-22T11:00:00Z"


def test_the_full_answer_names_its_settings(market):
    assert market.ask("hmm", detail="full")["params_used"] == {
        "min_regime_bars": 4, "n_states": 2, "inference": "filtered", "maxiter": 80,
    }
    assert market.ask("garch", detail="full")["params_used"] == {"p_order": 1, "q_order": 1}
    assert market.ask(detail="full")["params_used"] == {"window_bars": 160}


def test_a_closed_market_does_not_replace_the_note(market):
    closed = {"note": "Market is closed.", "data_stale": False, "assumed_closure_start": "2025-12-20T00:00Z", "market_status": "closed"}
    for detail in ("compact", "full"):
        answer = market.ask("hmm", detail=detail, freshness=closed)
        assert "Set end to a past time" in answer["note"]
        assert ("assumed_closure_start" in answer) is (detail == "full")


def test_the_guide_shows_the_fields_of_real_answers(market):
    guide = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```(\w*)\n(.*?)^```$", guide, re.DOTALL | re.MULTILINE)
    examples = [text for language, text in blocks if not language and "current_regime:" in text]
    assert len(examples) == 3
    names = set(re.findall(r"^ *(\w+)(?:\.\w+)*(?:\[\d+\]\{([\w,]+)\})?:", "\n".join(examples), re.MULTILINE))
    shown = {name for first, columns in names for name in [first, *filter(None, columns.split(","))]}
    known = set()

    def collect(value):
        if isinstance(value, dict):
            known.update(value)
            for part in value.values():
                collect(part)
        elif isinstance(value, list):
            for part in value:
                collect(part)

    for method in METHODS:
        collect(market.ask(method))
    assert shown <= known
