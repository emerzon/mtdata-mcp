"""Requests that regime_detect refuses, and which bars it reads."""

import asyncio

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from mtdata.core.regime import api
from mtdata.core.regime.settings import read_request
from mtdata.services.data_service import NoHistory
from mtdata.shared.constants import TIMEFRAME_MAP
from tests.core.cli._program import run

from ._market import PHASED, STATISTICAL, Market, steps, warnings

PHASES = steps(*[(70, 1e-3), (50, 3e-3)] * 10)


@pytest.fixture
def refused(monkeypatch):
    """Ask the tool, which must not reach the terminal."""
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: pytest.fail("asked the terminal"))

    def ask(method, **request):
        answer = api.regime_detect(symbol="BTCUSD", method=method, json=True, **request)
        assert answer["success"] is False
        return answer

    return ask


@pytest.mark.parametrize(("method", "params", "problem"), [
    ("clustering", {"algorithm": "dbscan"}, "algorithm: Input should be 'kmeans' or 'spectral'"),
    ("clustering", {"affinity": "none"}, "affinity: Input should be 'nearest_neighbors' or 'rbf'"),
    ("hmm", {"inference": "both"}, "inference: Input should be 'filtered' or 'smoothed'"),
    ("hmm", {"n_states": 1}, "n_states: Input should be greater than or equal to 2"),
    ("hmm", {"n_states": 2.7}, "n_states: Expected an integer"),
    ("garch", {"q_order": True}, "q_order: Expected an integer"),
    ("garch", {"p_order": 0}, "p_order: Input should be greater than or equal to 1"),
    ("ms_ar", {"order": float("inf")}, "order: Expected an integer"),
    ("bocpd", {"hazard_lambda": 1}, "hazard_lambda: Input should be greater than 1"),
    ("pelt", {"penalty": "auto"}, "penalty: Expected a number"),
    ("pelt", {"penalty": True}, "penalty: Expected a number"),
    ("rule_based", {"window_bars": 19}, "window_bars: Input should be greater than or equal to 20"),
    ("rule_based", {"window_bars": 5_000_000}, "window_bars: Input should be less than or equal to 100000"),
    ("hmm", {"lookback": 5_000_000}, "lookback: Input should be less than or equal to 100000"),
    ("all", {"min_regime_bars": 0}, "min_regime_bars: Input should be greater than or equal to 1"),
])
def test_a_wrong_setting_is_named_and_never_replaced(refused, method, params, problem):
    """k-means ran for every unknown name of an algorithm, and the answer said that the unknown one had been used."""
    answer = refused(method, params=params)
    assert answer["error_code"] == "invalid_input"
    assert answer["error"].startswith(f"Wrong settings for {method}. {problem}")


@pytest.mark.parametrize(("method", "name"), [
    ("hmm", "n_statez"), ("gmm", "inference"), ("garch", "n_states"), ("garch", "vol_threshold"), ("bocpd", "cp_threshold"),
    ("bocpd", "hazard_mode"), ("pelt", "model"), ("rule_based", "efficiency_threshold"), ("all", "voting"),
])
def test_a_setting_that_the_method_does_not_have_is_refused(refused, method, name):
    answer = refused(method, params={name: 1})
    assert (answer["error_code"], answer["unknown_keys"]) == ("unknown_parameter", [name])


@pytest.mark.parametrize("name", ["maxiter", "n_states", "inference"])
def test_a_setting_without_a_value_counts_as_left_out(name):
    """params.maxiter=null ended in "int() argument must be a string"."""
    assert read_request("hmm", "H1", {name: None}, has_start=False) == read_request("hmm", "H1", None, has_start=False)


def test_each_method_gets_its_own_settings():
    params = {"n_states": "3", "use_pca": "false", "penalty": 12, "min_regime_bars": 7}
    request = read_request("all", "H1", params, has_start=False)
    assert request.min_regime_bars == 7
    assert request.methods["hmm"] == {"n_states": 3, "inference": "filtered", "maxiter": 80}
    assert request.methods["clustering"]["use_pca"] is False
    assert request.methods["pelt"] == {"penalty": 12}


def test_every_timeframe_has_defaults():
    """Eight of them had none, so M4 covered 20 hours and M5 a week."""
    requests = [read_request("hmm", timeframe, None, has_start=False) for timeframe in TIMEFRAME_MAP]
    below_h1 = requests[:list(TIMEFRAME_MAP).index("H1")]
    assert [request.bars for request in below_h1] == sorted((request.bars for request in below_h1), reverse=True)
    waits = [request.min_regime_bars for request in requests]
    assert waits == sorted(waits, reverse=True)
    assert {name: read_request("hmm", name, None, has_start=False).bars for name in ("H1", "H4", "D1", "W1")} == {
        "H1": 500, "H4": 500, "D1": 1_000, "W1": 500,
    }


def test_a_period_in_the_future_is_refused(refused):
    assert refused("hmm", start="2099-01-01")["error_code"] == "future_date_range"


@pytest.mark.parametrize("method", ["ensemble", "wavelet"])
def test_the_methods_that_are_gone_lead_to_the_others(method):
    """Their labels were close to random."""
    bootstrap_tools()
    ended = run("regime_detect", "BTCUSD", "--method", method, "--json")
    over_mcp = asyncio.run(mcp.call_tool("regime_detect", {"symbol": "BTCUSD", "method": method})).content[0].text
    assert ended.status == 2
    for text in (ended.answer["error"], over_mcp):
        assert "hmm" in text and "garch" in text


@pytest.mark.parametrize(("option", "advice"), [
    ("--fetch-limit", "use --lookback"), ("--limit", "Use --lookback"), ("--threshold", "--threshold is gone"),
    ("--target", "--target is gone"),
])
def test_former_options_are_explained(option, advice):
    ended = run("regime_detect", "BTCUSD", option, "100", "--json")
    assert (ended.status, ended.answer["error_code"]) == (2, "cli_invalid_arguments")
    assert advice in ended.answer["remediation"]


# --- which bars are read

@pytest.mark.parametrize("method", ["rule_based", *STATISTICAL, "all"])
def test_an_end_gives_the_answer_of_that_time(method):
    """With an end alone, 20 bars more were fitted. Every tenth label of hmm and every third of clustering was another."""
    market = Market(PHASES)
    then, replayed = market.until(-101).ask(method, detail="full"), market.ask(method, end=market.opened(-100), detail="full")
    assert then["success"], then
    assert replayed == then


@pytest.mark.parametrize("method", ["hmm", "pelt"])
def test_a_start_is_analysed_until_now(method):
    market = Market(PHASES)
    answer = market.ask(method, start=market.opened(-701), detail="full")
    assert answer["analysis_window"] == {"start": market.opened(-700), "end": market.opened(-1), "bars": 700}
    assert market.ask(method, start=market.opened(-701), lookback=300)["bars_analyzed"] == 300


def test_an_answer_about_the_past_is_not_called_old():
    market = Market(PHASES)
    late = {"data_stale": True, "stale_warning": "The last complete bar is older than it should be."}
    assert late["stale_warning"] in warnings(market.ask("hmm", freshness=late))
    assert late["stale_warning"] not in warnings(market.ask("hmm", freshness=late, end=market.opened(-100)))


def test_the_trend_covers_the_requested_period():
    """The default method looked at the last 160 bars, whatever the start was."""
    market = Market(PHASES)
    assert market.ask()["trend"]["bars"] == 160
    assert market.ask(start=market.opened(-901))["trend"]["bars"] == 900
    assert market.ask(start=market.opened(-901), lookback=200)["trend"]["bars"] == 200
    assert market.ask(lookback=300)["trend"]["bars"] == 300
    assert market.ask(params={"window_bars": 50})["trend"]["bars"] == 50


def test_the_present_volatility_does_not_depend_on_the_period():
    market = Market(PHASES)
    usual = market.ask()["current_regime"]
    assert market.ask(start=market.opened(-60))["current_regime"] == usual
    assert market.ask(lookback=30)["current_regime"] == usual
    assert max(market.loaded) <= 581


def test_below_h1_more_bars_show_the_hours_but_are_not_analysed():
    market = Market(steps((4_000, 1e-3)), timeframe="M15")
    assert market.ask("bocpd", lookback=300)["bars_analyzed"] == 300
    assert market.loaded.pop() == 28 * 96 + 1
    assert market.ask("hmm", lookback=300)["bars_analyzed"] == 300
    assert market.loaded.pop() == 301


def test_a_long_look_back_stays_within_the_limit_of_a_request(monkeypatch):
    market = Market(PHASES)
    asked = []
    monkeypatch.setattr(market, "fetch", lambda *given, **more: asked.append(given[2]) or Market.fetch(market, *given, **more))
    for method in ("hmm", "bocpd"):
        market.ask(method, lookback=100_000)
    assert asked == [100_000, 100_000]


@pytest.mark.parametrize(("method", "bars", "problem"), [
    ("hmm", 15, "There are only 15 bars to analyse. At least 21 are needed."),
    ("rule_based", 40, "rule_based needs at least 61 bars; there are 40."),
    ("garch", 90, "garch needs at least 101 bars; there are 90."),
    ("pelt", 50, "pelt needs at least 61 bars; there are 50."),
])
def test_too_few_bars_are_no_basis_for_an_answer(method, bars, problem):
    answer = Market(steps((bars - 1, 1e-3))).ask(method)
    assert (answer["error_code"], answer["error"]) == ("insufficient_data", problem)
    assert "an earlier start" in answer["remediation"]


def test_states_need_some_bars_each():
    answer = Market(steps((60, 1e-3))).ask("gmm", params={"n_states": 7})
    assert answer["error"] == "gmm needs at least 71 bars; there are 61."


def test_spectral_clustering_has_a_limit_of_its_own():
    """It compares every bar with every other one."""
    market = Market(steps((5_400, 1e-3)))
    answer = market.ask("clustering", params={"algorithm": "spectral"}, lookback=5_300)
    assert (answer["error_code"], answer["error"]) == (
        "invalid_input", "algorithm=spectral takes at most 5,000 bars; there are 5,300.",
    )
    assert market.ask("clustering", lookback=5_300)["success"]


@pytest.mark.parametrize("method", ["rule_based", "hmm", "garch", "all"])
def test_a_price_that_does_not_move_has_no_regime(method):
    answer = Market(steps((600, 0.0))).ask(method)
    assert "The price of BTCUSD did not move in these" in answer["error"]


def test_an_impossible_newest_bar_leaves_the_present_unknown():
    market = Market(PHASES)
    market.attributes["invalid_candle_epochs"] = (float(market.times[-300]),)
    assert market.ask("hmm")["success"]
    market.attributes["invalid_candle_epochs"] = (float(market.times[-1]) + 3_600,)
    assert market.ask("hmm")["error_code"] == "regime_invalid_history"


def test_problems_of_the_loader_are_passed_on():
    market = Market(PHASES)
    market.attributes["warnings"] = ["Removed 1 candle row(s) with inconsistent OHLC ranges."]
    assert "Removed 1 candle" in warnings(market.ask("garch"))

    def fail(*_args, **_options):
        raise RuntimeError("The period has more than 100,000 bars. mtdata loads at most that many for one request.")

    market.fetch = fail
    assert market.ask("garch")["error_code"] == "history_request_too_large"

    def find_nothing(*_args, **_options):
        raise NoHistory("No data is available for BTCUSD H1 in the requested range.")

    market.fetch = find_nothing
    assert market.ask("garch")["error_code"] == "no_data"


def test_a_fit_that_fails_is_no_failure_of_the_program(monkeypatch):
    from mtdata.analytics import volatility_phases

    def fail(*_args):
        raise ValueError("SVD did not converge")

    monkeypatch.setattr(volatility_phases, "switching_autoregression", fail)
    answer = Market(PHASES).ask("ms_ar")
    assert answer["error_code"] == "regime_invalid_fit"
    assert answer["error"] == "ms_ar cannot be fitted to these bars: SVD did not converge"


def test_options_without_an_effect_are_mentioned():
    market = Market(PHASES)
    assert "min_regime_bars has no effect with method=garch" in warnings(market.ask("garch", min_regime_bars=5))
    assert "include_series has no effect without detail=full" in warnings(market.ask("hmm", include_series=True))
    assert "include_series has no effect with method=pelt" in warnings(market.ask("pelt", detail="full", include_series=True))
    for method in PHASED:
        assert "no effect" not in warnings(market.ask(method, min_regime_bars=5, lookback=200))
