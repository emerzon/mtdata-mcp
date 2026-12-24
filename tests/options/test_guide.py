"""The guides show options commands that work, and name fields and settings that exist."""

import re
import shlex
from inspect import signature, unwrap
from pathlib import Path

import pytest

from mtdata.core import options

from ._formulas import black_price
from ._providers import contract

pytest.importorskip("QuantLib")

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs/OPTIONS_QUANTLIB.md").read_text(encoding="utf-8")
ALL_GUIDES = "\n".join(page.read_text(encoding="utf-8") for page in sorted((ROOT / "docs").rglob("*.md")))


def _commands():
    found = re.findall(r"^\s*mtdata-cli (options_.+)$", ALL_GUIDES, re.MULTILINE)
    found += re.findall(r"\| `mtdata-cli (options_[^`]+)` \|", ALL_GUIDES)
    return [pytest.param(shlex.split(command), id=command[:80]) for command in found]


def _value(text):
    for read in (int, float):
        try:
            return read(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text, text)


@pytest.mark.parametrize("words", _commands())
def test_documented_commands_work(market, words):
    market.chains = {
        day: [
            contract(side, float(strike), bid=price - 0.05, ask=price + 0.05)
            for strike in range(170, 300, 5) for side in ("call", "put")
            for price in [black_price(230.5, strike, days / 365, 0.3, side=side) + 0.06]
        ]
        for day, days in (("2026-12-18", 17), ("2027-01-01", 31))
    }
    name, *words = words
    tool = unwrap(getattr(options, name))
    settings, first = {}, next(iter(signature(tool).parameters))
    while words:
        word = words.pop(0)
        if not word.startswith("--"):
            settings[first] = _value(word)
        elif word == "--precision":  # How the CLI writes numbers. The tool does not get it.
            words.pop(0)
        elif word != "--json":
            settings[word.removeprefix("--").replace("-", "_")] = _value(words.pop(0))

    result = tool(**settings)

    assert result["success"] is True, result
    assert result.get("price", 1.0) > 0
    assert result.get("options", True)


def test_every_name_in_the_guide_occurs_in_the_code():
    source = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "src/mtdata").rglob("*.py"))
    known = set(re.findall(r"[A-Za-z_]\w*", source))
    prose = re.sub(r"```.*?```", "", GUIDE, flags=re.DOTALL)
    names, no_name = set(), {"mtdata-cli"}
    for code in re.findall(r"`([^`\n]+)`", prose):
        name = re.match(r"(--)?([a-z][a-z0-9_-]*[a-z0-9])(?:$|[ =:])", code)
        if name:
            names.add(name[2].replace("-", "_") if name[1] else name[2])

    assert len(names) > 80
    assert sorted(names - known - no_name) == []


def test_the_prices_in_the_guide_are_those_of_the_tool():
    example = {"spot": 150, "strike": 155, "barrier": 140, "maturity_days": 30}
    price = unwrap(options.options_barrier_price)

    found = re.search(r"costs ([\d.]+) at 10%, ([\d.]+) at 20% and ([\d.]+) at 50%", GUIDE)

    for text, volatility in zip(found.groups(), (0.1, 0.2, 0.5), strict=True):
        assert price(**example, volatility=volatility)["price"] == pytest.approx(float(text), abs=0.005)
