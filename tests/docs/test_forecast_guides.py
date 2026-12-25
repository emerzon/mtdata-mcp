"""Every forecast_generate command of the guides works on made-up bars, and so do those that the program shows."""

import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from mtdata.core.forecast import forecast_list_library_models
from mtdata.forecast import use_cases
from mtdata.forecast.methods import pretrained
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run

_mt5_stub = Terminal()
ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "docs/forecast").glob("*.md"))]


def _commands() -> list[str]:
    text = "\n".join(page.read_text(encoding="utf-8").replace("\\\n", " ") for page in PAGES)
    shown = re.findall(r"(?:^|`)mtdata-cli (forecast_generate [^`|#\n]+)", text, re.MULTILINE)
    # Leave out forms of a command, with something to fill in.
    return sorted({" ".join(command.split()) for command in shown if not re.search(r"<\w|\.\.\.|--help", command)})


@pytest.fixture(autouse=True)
def _made_up_market_and_weights(monkeypatch):
    connect(monkeypatch, _mt5_stub)
    monkeypatch.setattr(pretrained, "_device", lambda _: "cpu")
    monkeypatch.setattr(pretrained.PretrainedMethod, "_load", lambda *_: "a model that repeats the last value")
    for method in vars(pretrained).values():
        if isinstance(method, type) and issubclass(method, pretrained.PretrainedMethod):
            monkeypatch.setattr(method, "predict", lambda self, model, history, horizon, features: (
                pretrained._DECILES, history[-1] * np.tile(np.linspace(0.9, 1.1, 9), (horizon, 1)),
            ))


def _works(command: str) -> None:
    words = shlex.split(command.replace("n_estimators=2000", "n_estimators=20"))  # The guide wants to show a slow one.
    words[1] = "BTCUSD"
    answer = run(*words, *([] if "--json" in words else ["--json"])).answer
    if "Install with: pip" in answer.get("error", ""):
        pytest.skip(answer["error"])
    assert "error" not in answer, answer


@pytest.mark.parametrize("command", _commands())
def test_a_command_of_the_guides_works(command):
    _works(command)


@pytest.mark.parametrize("library", ["native", "statsforecast", "sktime", "mlforecast", "pretrained"])
def test_the_commands_that_the_list_of_models_shows_work(monkeypatch, library):
    # Looking for all forecasters of sktime takes ten seconds.
    theta = ("ThetaForecaster", "sktime.forecasting.theta.ThetaForecaster")
    monkeypatch.setattr(use_cases, "_discover_sktime_forecasters", lambda: {"thetaforecaster": theta})
    for command in forecast_list_library_models(library=library, limit=1, json=True)["usage"]:
        _works(command.removeprefix("mtdata-cli "))
