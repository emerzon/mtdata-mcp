"""The barrier guide names fields and settings that exist, and shows requests that work."""

import json
import re
import shlex
from pathlib import Path

import pytest

from mtdata.forecast.barrier_constants import barrier_simulation_param_keys
from mtdata.forecast.barrier_settings import (
    ENSEMBLE_SETTINGS,
    SETTING_NAMES,
    search_settings,
)
from mtdata.forecast.requests import (
    ForecastBarrierBacktestRequest,
    ForecastBarrierOptimizeRequest,
    ForecastBarrierProbRequest,
)
from mtdata.utils.utils import parse_kv_or_json

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs/BARRIER_FUNCTIONS.md").read_text(encoding="utf-8")
REQUESTS = {
    "forecast_barrier_prob": ForecastBarrierProbRequest,
    "forecast_barrier_optimize": ForecastBarrierOptimizeRequest,
    "forecast_barrier_backtest": ForecastBarrierBacktestRequest,
}
PAGES = ["BARRIER_FUNCTIONS", "SAMPLE-TRADE", "SAMPLE-TRADE-ADVANCED", "EXAMPLE", "FORECAST", "CLI", "forecast/REGIMES", "forecast/VOLATILITY"]


def _names_in_code():
    source = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "src/mtdata").rglob("*.py"))
    return set(re.findall(r"[A-Za-z_]\w*", source))


def _names_in_guide():
    """Every part of the names in backticks: ``trend.past_t_value``, ``n_jobs=1`` or ``--top-k 5``."""
    prose = re.sub(r"```.*?```", "", GUIDE, flags=re.DOTALL)
    for code in re.findall(r"`([^`\n]+)`", prose):
        name = re.match(r"(?:--)?([a-z][a-z0-9_.-]*[a-z0-9])(?:$|[ =])", code)
        if name:
            option = code.startswith("--")
            for part in re.split(r"[.]", name.group(1)):
                yield part.replace("-", "_") if option else part


def test_every_name_in_the_guide_occurs_in_the_code():
    """It once explained time_to_tp_seconds and model_summary of answers that had neither."""
    names = set(_names_in_guide())
    assert len(names) > 100
    assert sorted(names - _names_in_code()) == []


def _commands():
    for page in PAGES:
        text = (ROOT / f"docs/{page}.md").read_text(encoding="utf-8")
        for language, block in re.findall(r"^```(\w*)\n(.*?)^```", text, re.DOTALL | re.MULTILINE):
            if language != "bash":
                continue
            for line in map(str.strip, block.replace("\\\n", " ").splitlines()):
                if line.startswith("mtdata-cli forecast_barrier_"):
                    yield pytest.param(shlex.split(line)[1:], id=f"{page}: {line[11:90]}")


@pytest.mark.parametrize("tokens", list(_commands()))
def test_documented_commands_work(tokens):
    command, _, *options = tokens
    values = {}
    while options:
        name = options.pop(0).removeprefix("--").replace("-", "_")
        if name != "json":
            values[name] = options.pop(0)
    for name in ("barrier", "entry", "params"):
        if name in values:
            values[name] = parse_kv_or_json(values[name])
    request = REQUESTS[command](symbol="EURUSD", **values)
    params = request.params or {}
    if command == "forecast_barrier_optimize":
        method = request.method
        accepted = SETTING_NAMES | barrier_simulation_param_keys(method)
        assert params.keys() <= (accepted if method == "ensemble" else accepted - ENSEMBLE_SETTINGS)
        search_settings(params)
    elif command == "forecast_barrier_prob":
        method = request.method or ("closed_form" if request.barrier.kind == "single_price" else "mc_gbm_bb")
        assert params.keys() <= barrier_simulation_param_keys(method)


def test_the_sample_answers_are_possible_and_one_is_not_viable():
    """The sample once showed a win rate of 58% with a profit factor that no such trade can have."""
    pair, search = (json.loads(block) for block in re.findall(r"```json\n(.*?)```", GUIDE, re.DOTALL))
    names = _names_in_code()
    assert not (pair.keys() | search.keys() | search["best"].keys() | search["trend"].keys()) - names
    assert (search["status"], search["best"]["viable"], search["recommendation"]) == ("non_viable", False, "avoid")
    for odds in (pair, search["best"]):
        assert sum(odds[f"prob_{name}"] for name in ("tp_first", "sl_first", "no_hit")) == pytest.approx(1)
    assert pair["tp_price"] == pytest.approx(pair["reference_price"] * 1.003, abs=1e-5)
    assert pair["sl_price"] == pytest.approx(pair["reference_price"] * 0.998, abs=1e-5)
    # Without a trend, what remains are the costs. The trend that would pay them has the other sign of its effect.
    assert search["best"]["ev_without_trend"] == -search["trading_costs"]["cost_per_trade"]
    for ev, level, trend in (
        (pair["ev_pct"], pair["ev_without_trend_pct"], pair["trend"]),
        (search["best"]["ev"], search["best"]["ev_without_trend"], search["trend"]),
    ):
        assert (ev - level) / -level == pytest.approx(trend["used_pct_per_bar"] / trend["needed_pct_per_bar"], rel=0.05)


def test_links_within_the_guide_lead_somewhere():
    headings = re.findall(r"^#+ (.+)$", GUIDE, re.MULTILINE)
    anchors = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
    links = set(re.findall(r"\]\(#([^)]+)\)", GUIDE))
    for page in (ROOT / "docs").rglob("*.md"):
        links |= set(re.findall(r"BARRIER_FUNCTIONS\.md#([^)]+)\)", page.read_text(encoding="utf-8")))
    assert links and links <= anchors
