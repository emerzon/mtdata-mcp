from inspect import unwrap
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa import stattools
from statsmodels.tsa.vector_ar import vecm

from mtdata.core.causal import cointegration, common, discover


def test_revised_bars_cannot_leak_forming_prices_into_a_historical_fit(monkeypatch):
    base = 1_704_067_200
    rows = [
        {"time": str(base + 7200), "close": 500},
        {"time": str(base), "close": 1},
        {"time": base + 3600, "close": 2},
        {"time": base + 7200, "close": 600},
        {"time": base + 3600, "close": 3},
        {"time": float("-inf"), "close": -1},
    ]
    monkeypatch.setattr("mtdata.utils.mt5._ensure_symbol_ready", lambda _, **kw: None)
    monkeypatch.setattr(common, "_mt5_copy_rates_from", lambda *_: rows)
    series, error = common._fetch_series(
        "TEST", 1, 2, end="2024-01-01T02:30:00Z", timeframe_key="H1",
    )
    assert error is None
    assert series.tolist() == [1, 3]
    assert series.index[-1] == pd.Timestamp("2024-01-01T01:00")
    assert series.attrs["forming_candle_skipped"] is True


@pytest.fixture
def coint_tool(monkeypatch):
    index = pd.date_range("2024-01-01", periods=100, freq="h")
    prices = pd.Series(np.linspace(100, 105, 100), index=index)
    monkeypatch.setattr(cointegration, "_causal_connection_error", lambda: None)
    monkeypatch.setattr(cointegration, "_fetch_series_for_window", lambda *_a, **_k: (prices, None))
    monkeypatch.setattr(stattools, "adfuller", lambda x, **_: (-3, 1 if len(x) == 100 else 0))
    monkeypatch.setattr(stattools, "coint", lambda *_a, **_k: (-4, 0.01, None))
    return unwrap(cointegration.cointegration_test)


@pytest.mark.parametrize("invalid", [-0.01, 1.01, True, "missing", np.inf])
@pytest.mark.parametrize("stage", ["level", "difference", "pair"])
def test_invalid_probabilities_cannot_supply_cointegration_evidence(coint_tool, monkeypatch, invalid, stage):
    if stage == "pair":
        monkeypatch.setattr(stattools, "coint", lambda *_a, **_k: (-4, invalid, None))
    else:
        def adf(x, **_):
            level = len(x) == 100
            return -3, invalid if level == (stage == "level") else int(level)

        monkeypatch.setattr(stattools, "adfuller", adf)
    result = coint_tool("AAA,BBB", transform="level")
    assert result["error_code"] == "test_failed"
    assert result["meta"]["stats"]["pairs_tested"] == 0
    assert result["meta"]["stats"]["pairs_failed"] == 1


def test_unclassified_pairs_cannot_outrank_holm_adjusted_results(coint_tool, monkeypatch):
    def series(symbol, *_a, **_k):
        start = 1 if symbol == "AAA" else 10
        return pd.Series(np.arange(100) + start, index=pd.date_range("2024", periods=100, freq="h")), None

    monkeypatch.setattr(cointegration, "_fetch_series_for_window", series)
    monkeypatch.setattr(stattools, "adfuller", lambda x, **_: (-3, 0 if x[0] == 1 else 1))
    monkeypatch.setattr(stattools, "coint", lambda y, *_a, **_k: (-4, 0 if y.name == "AAA" else 0.01, None))
    result = coint_tool("AAA,BBB,CCC,DDD", transform="level", limit=1)
    assert result["items"][0]["prerequisite_ok"] is True
    assert result["items"][0]["p_value"] == pytest.approx(0.03)
    full = coint_tool("AAA,BBB,CCC,DDD", transform="level", detail="full")
    assert len(full["items"]) == 6
    assert [row["pair"] for row in full["summary"]["highlights"]["best_pairs"]] == [
        "BBB-CCC", "BBB-DDD", "CCC-DDD",
    ]


def test_cointegration_failure_count_is_not_capped_by_diagnostic_examples(coint_tool, monkeypatch):
    monkeypatch.setattr(stattools, "coint", lambda *_a, **_k: (-4, np.nan, None))
    result = coint_tool("A,B,C,D,E,F")
    stats = result["meta"]["stats"]
    assert stats["pairs_failed"] == stats["pairs_attempted"] == 15
    assert len(stats["pair_failures"]) == 10
    assert any("15 pairwise" in message for message in result["warnings"])


def test_hedge_cannot_be_identified_separately_from_the_linear_trend(coint_tool):
    result = coint_tool("A,B", transform="level", trend="ct")
    assert result["error_code"] == "test_failed"
    assert result["meta"]["stats"]["pair_failures"][0]["error_type"] == "HedgeFitError"


def test_hedge_solver_failure_is_local_to_the_pair(coint_tool, monkeypatch):
    solve = np.linalg.lstsq

    def fail_first(*args, **kwargs):
        monkeypatch.setattr(np.linalg, "lstsq", solve)
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "lstsq", fail_first)
    result = coint_tool("A,B,C", transform="level", detail="full")
    assert result["success"] is True
    assert result["meta"]["stats"]["pairs_failed"] == 1
    assert len(result["items"]) == 2


@pytest.mark.parametrize("trend", ["ct", "ctt"])
@pytest.mark.parametrize("transform", ["level", "log_level"])
def test_trended_cointegration_spread_can_be_reconstructed(coint_tool, monkeypatch, trend, transform):
    t = np.arange(1, 101)
    x = np.sin(t / 7) + 3
    y = 0.6 * x + 0.3 + 0.01 * t + 0.0001 * t**2 + np.cos(t) / 10
    index = pd.date_range("2024", periods=len(t), freq="h")

    def fetch(symbol, *_args, **_kwargs):
        values = y if symbol == "A" else x
        return pd.Series(np.exp(values) if transform == "log_level" else values, index=index), None

    monkeypatch.setattr(cointegration, "_fetch_series_for_window", fetch)
    row, = coint_tool("A,B", trend=trend, transform=transform, window_bars=80)["items"]
    beta = row["hedge_ratio" if transform == "level" else "log_price_beta"]
    n = row["samples"]
    assert n == 80
    assert row["trend_index"].startswith("t = 1")
    assert ("quadratic_trend" in row) == (trend == "ctt")
    fit = row["intercept"] + beta * x[-1] + row["linear_trend"] * n + row.get("quadratic_trend", 0) * n**2
    assert y[-1] - fit == pytest.approx(row["spread_last"], abs=1e-12)


@pytest.fixture
def johansen(monkeypatch):
    result = SimpleNamespace(
        trace_stat=np.array([20, 1]), max_eig_stat=np.array([19, 1]),
        trace_stat_crit_vals=np.full((2, 3), 10.0),
        max_eig_stat_crit_vals=np.full((2, 3), 10.0), evec=np.eye(2),
    )
    monkeypatch.setattr(vecm, "coint_johansen", lambda *_: result)
    return result


@pytest.mark.parametrize("field, value", [
    ("trace_stat", [np.inf, 1]), ("max_eig_stat", [19, np.nan]),
    ("trace_stat_crit_vals", np.zeros((2, 3))), ("max_eig_stat_crit_vals", np.ones((1, 3))),
    ("evec", [[0, 1], [0, 1]]), ("evec", [[np.inf, 1], [0, 1]]), ("evec", [[1]]), ("evec", [[1, 0], [1j, 1]]),
])
def test_invalid_johansen_evidence_cannot_publish_rank(coint_tool, johansen, field, value):
    setattr(johansen, field, np.asarray(value))
    result = coint_tool("A,B", method="johansen")
    assert result["error_code"] == "test_failed"
    assert "cointegration_rank" not in result


def test_johansen_vectors_may_come_as_complex_numbers_without_imaginary_part(coint_tool, johansen):
    real = coint_tool("A,B", method="johansen")["cointegrating_vectors"]
    johansen.evec = johansen.evec.astype(complex)
    assert real and coint_tool("A,B", method="johansen")["cointegrating_vectors"] == real


def test_johansen_rejects_unsupported_critical_table_size(coint_tool):
    result = coint_tool(",".join(f"T{i}" for i in range(13)), method="johansen")
    assert result["error_code"] == "invalid_input"
    assert "12 symbols" in result["error"]


@pytest.mark.parametrize("trend, required", [("n", 11), ("c", 12), ("ct", 12)])
def test_johansen_needs_room_for_both_residual_blocks(coint_tool, johansen, trend, required):
    kwargs = dict(method="johansen", trend=trend, k_ar_diff=2, min_overlap=2)
    too_short = coint_tool("A,B", window_bars=required - 1, **kwargs)
    assert too_short["error_code"] == "insufficient_overlap"
    assert str(required) in too_short["error"]
    assert coint_tool("A,B", window_bars=required, **kwargs)["success"] is True


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_johansen_only_intermediate_rank_supports_cointegration(coint_tool, johansen, rank):
    johansen.trace_stat = johansen.max_eig_stat = np.array([20] * rank + [1] * (2 - rank))
    result = coint_tool("A,B", method="johansen")
    assert result["cointegration_rank"] == rank
    assert result["summary"]["independent_stochastic_trends"] == 2 - rank
    assert result["cointegrated"] is (rank == 1)
    assert bool(result["cointegrating_vectors"]) is (rank == 1)
    if rank == 2:
        assert result["relationship"] == "full_rank_stationary"


@pytest.mark.parametrize("method", ["johansen", "engle_granger"])
def test_unusable_log_symbol_requires_partial_opt_in(coint_tool, johansen, monkeypatch, method):
    def series(symbol, *_a, **_k):
        prices = np.linspace(10, 11, 100) * (-1 if symbol == "BBB" else 1)
        return pd.Series(prices, index=pd.date_range("2024", periods=100, freq="h")), None

    monkeypatch.setattr(cointegration, "_fetch_series_for_window", series)
    rejected = coint_tool("AAA,BBB,CCC", method=method)
    assert rejected["error_code"] == "symbol_set_incomplete"
    partial = coint_tool("AAA,BBB,CCC", method=method, allow_partial=True)
    assert partial["success"] is True
    assert partial["data_quality"]["omitted_symbols"] == ["BBB"]
    assert partial["data_quality"]["resolved_symbols"] == ["AAA", "CCC"]
    assert partial["data_quality"]["analysis_family"]["tests_available"] == 1


@pytest.fixture
def granger_tool(monkeypatch):
    index = pd.date_range("2024-01-01", periods=100, freq="h")
    prices = pd.Series(np.linspace(100, 105, 100), index=index)
    monkeypatch.setattr(discover, "_causal_connection_error", lambda: None)
    monkeypatch.setattr(discover, "_fetch_series_for_window", lambda *_a, **_k: (prices, None))
    return unwrap(discover.causal_discover_signals)


@pytest.mark.parametrize("bad_lag", [None, (1, -1), (1, 1.1), (np.inf, 0), (0, np.nan), (-1, 0)])
def test_invalid_granger_lag_cannot_reduce_the_correction_factor(granger_tool, monkeypatch, bad_lag):
    tests = {1: ({"ssr_ftest": (1, 0.02)}, None)}
    if bad_lag:
        tests[2] = ({"ssr_ftest": bad_lag}, None)
    monkeypatch.setattr(stattools, "grangercausalitytests", lambda *_a, **_k: tests)
    result = granger_tool("A,B", max_lag=2)
    assert result["error_code"] == "no_tests_completed"
    assert result["meta"]["stats"]["pairs_tested"] == 0
    assert result["meta"]["stats"]["pairs_failed"] == 2


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_level_granger_fits_are_not_described_as_near_misses(granger_tool, monkeypatch, detail):
    tests = {1: ({"ssr_ftest": (10, 0.001)}, None)}
    monkeypatch.setattr(stattools, "grangercausalitytests", lambda *_a, **_k: tests)
    result = granger_tool("A,B", max_lag=1, transform="level", detail=detail)
    assert result["result"] == "diagnostics_only"
    assert "near_misses" not in result
    assert len(result["items"]) == 2
    assert all(row["inference_valid"] is False for row in result["items"])


def test_a_market_that_follows_another_by_a_bar_is_found_without_printing(granger_tool, monkeypatch, capsys):
    """With statsmodels itself, whose versions differ in their arguments and in what they print."""
    moves, noise = np.random.default_rng(3).normal(0, 0.001, (2, 301))
    index = pd.date_range("2024-01-01", periods=300, freq="h")
    prices = {
        "LEAD": pd.Series(100 * np.exp(np.cumsum(moves[1:])), index=index),
        "LATE": pd.Series(50 * np.exp(np.cumsum(moves[:-1] + noise[1:])), index=index),
    }
    monkeypatch.setattr(discover, "_fetch_series_for_window", lambda symbol, *_a, **_k: (prices[symbol], None))
    result = granger_tool("LEAD,LATE", max_lag=2, detail="full")
    assert result["meta"]["stats"]["pairs_tested"] == 2
    found = [(row["cause"], row["effect"], row["lag"]) for row in result["items"] if row["significant"]]
    assert found == [("LEAD", "LATE", 1)]
    assert capsys.readouterr().out == ""
