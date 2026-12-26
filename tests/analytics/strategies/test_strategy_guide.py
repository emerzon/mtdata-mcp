"""The strategy testing guide shows commands that work and fields that exist."""

import json
import re
import shlex
from pathlib import Path

import pytest

from mtdata.analytics.requests import StrategyValidateRequest
from mtdata.analytics.strategy_backtest import strategy_backtest
from mtdata.analytics.strategy_signals import StrategyRules
from mtdata.analytics.strategy_validate import validate_strategies
from mtdata.analytics.trade_performance import MIN_OPPOSITE_TRADES, MIN_TRADES
from mtdata.forecast.requests import StrategyBacktestRequest
from mtdata.utils.barriers import observed_exit

from ._broker import Broker, bars_from, random_walk

GUIDE = (Path(__file__).resolve().parents[3] / "docs" / "STRATEGY_TESTING.md").read_text(encoding="utf-8")
REQUESTS = {"strategy_backtest": StrategyBacktestRequest, "strategy_validate": StrategyValidateRequest}


def _commands():
    return [line for line in GUIDE.splitlines() if line.startswith("mtdata-cli ")]


@pytest.mark.parametrize("line", _commands())
def test_every_command_is_a_valid_request(line):
    _, tool, symbol, *options = shlex.split(line)
    values = {name[2:].replace("-", "_"): value for name, value in zip(options[::2], options[1::2], strict=True)}
    for name in ("barrier", "candidates"):
        if name in values:
            values[name] = json.loads(values[name])
    REQUESTS[tool](symbol=symbol, **values)


def test_every_option_exists():
    fields = {name for request in REQUESTS.values() for name in request.model_fields}
    assert {name.replace("-", "_") for name in re.findall(r"`--([a-z-]+)", GUIDE)} <= fields


def test_the_defaults_are_the_documented_ones():
    backtest = StrategyBacktestRequest(symbol="TEST")
    validation = StrategyValidateRequest(symbol="TEST", strategy="ema_cross")
    assert f"last {backtest.lookback:,} complete H1" in GUIDE and backtest.timeframe == "H1"
    assert f"on {validation.lookback:,} bars, split into five consecutive periods" in GUIDE
    assert (validation.n_splits, validation.min_positive_fold_share) == (5, 0.8)
    assert f"| {backtest.slippage_bps} bps per fill |" in GUIDE
    assert f"passes in about {100 * validation.significance_alpha:g}% of tests" in GUIDE
    assert f"needs at least {MIN_TRADES} trades" in GUIDE and MIN_OPPOSITE_TRADES == 5
    rules = StrategyRules("sma_cross")
    assert f"average of the last {rules.fast_period} closes is above that of the last {rules.slow_period}" in GUIDE


@pytest.mark.parametrize("opens, reason, price, text", [
    (98.0, "sl", 98.0, "opens beyond the stop, the trade\n  ends at that opening price"),
    (102.0, "tp", 100.5, "opens beyond the target, the trade ends at\n  the target"),
])
def test_a_gap_costs_what_the_guide_says(opens, reason, price, text):
    outcome = observed_exit([(opens, opens + 1, opens - 1, opens)], anchor=100.0, tp=100.5, sl=99.5, policy="sl_first")
    assert outcome[:2] == (reason, price)
    assert text in GUIDE


@pytest.fixture(scope="module")
def answers():
    broker = Broker(bars_from(random_walk(900)), spread_bps=1.0)
    costs = {"symbol": "TEST", "commission_bps_per_side": 0.0}
    rules = [
        {"id": rule, "type": "builtin_strategy", "strategy": rule, "params": {"fast_period": 5, "slow_period": 20}}
        for rule in ("sma_cross", "ema_cross_event")
    ]
    return (
        strategy_backtest(StrategyBacktestRequest(lookback=600, fast_period=5, slow_period=20, **costs), broker),
        validate_strategies(StrategyValidateRequest(lookback=600, n_splits=2, candidates=rules, **costs), broker),
    )


def test_every_explained_field_is_in_the_answer(answers):
    backtest, validation = answers
    explained = re.findall(r"^\| `(\w+(?:\.\w+)?)` \| ", GUIDE.split("## Read the answer", 1)[1].split("## What", 1)[0], re.M)
    assert len(explained) == 6
    for path in explained:
        value = backtest
        for name in path.split("."):
            value = value[name]
    row = max(validation["rankings"], key=len)  # One that lost more than chance explains has no p-value.
    assert {"p_value", "evaluation_status", "evidence"} <= set(row)
    assert set(row["evidence"]) == {"classification", "explanation"} and "verdict" in validation
    assert "cost_model" in backtest and "cost_model" in validation
    assert backtest["cost_quality"] == "observed"
    assert validation["cost_quality"] == "mixed"  # Nobody knows the spread at an exit inside a bar.
