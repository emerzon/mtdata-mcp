"""What the advanced report and the snapshot of a market show of its regime."""

from unittest.mock import patch

import pytest

from mtdata.core import market_snapshot
from mtdata.core.report_templates import advanced

from ._market import Market, steps


@pytest.fixture(scope="module")
def market():
    return Market(steps(*[(70, 1e-3), (50, 3e-3)] * 5), seed=2)


def report(market, denoise=None, **params):
    only_regimes = {"timeframe": market.timeframe, "_report_execution_sections": ["regime"], **params}
    with market.on_air(), patch.object(advanced, "template_basic", lambda *_args: {"sections": {}}):
        return advanced.template_advanced("BTCUSD", 12, denoise, only_regimes)["sections"]["regime"]


def test_the_report_names_the_present_state(market):
    """It listed shares of the states 0, 1 and 2, and nothing said which one was present or what they meant."""
    shown = report(market)
    assert shown["hmm"] == {key: market.ask("hmm")[key] for key in ("current_regime", "states_last")}
    assert shown["hmm"]["current_regime"]["label"] == "volatile"
    assert shown["bocpd"] == {"current_regime": market.ask("bocpd")["current_regime"]}


def test_the_report_does_not_describe_smoothed_prices(market):
    assert report(market, denoise={"method": "ema"}) == report(market)


def test_the_report_passes_its_settings_on(market):
    assert report(market, hmm_states=3, regime_lookback=200)["hmm"]["current_regime"] == (
        market.ask("hmm", params={"n_states": 3}, lookback=200)["current_regime"]
    )
    assert "needs at least 61 bars" in report(market, regime_lookback=30)["bocpd"]["error"]
    assert "Invalid timeframe: h1" in report(market, timeframe="h1")["hmm"]["error"]


def test_the_snapshot_says_what_regime_detect_says(monkeypatch):
    """It asked for the phases of hmm, which need some bars to change. A market that had just begun to crash was calm."""
    crash = Market(steps(*[(70, 1e-3), (50, 3e-3)] * 5, (70, 1e-3), (3, 2e-2)), seed=2)
    assert crash.ask("hmm")["current_regime"]["label"] == "calm"
    monkeypatch.setattr(market_snapshot, "_preflight_snapshot_symbol", lambda symbol: (symbol, None))
    with crash.on_air():
        answer = market_snapshot.market_snapshot(symbol="BTCUSD", sections="regime", json=True)
    alone = crash.ask()
    assert answer["snapshot"]["regime"] == {key: alone[key] for key in ("current_regime", "trend")}
    assert answer["snapshot"]["regime"]["current_regime"]["label"] == "volatile"
