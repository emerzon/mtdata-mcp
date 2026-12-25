import json
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics
from mtdata.utils.stationarity import kpss_is_stationary


@pytest.mark.parametrize("bound, p, alpha", [("smaller", 0.01, 0.005), ("greater", 0.1, 0.2)])
def test_censored_kpss_p_value_cannot_vote_beyond_the_table(bound, p, alpha):
    def kpss(*args, **kwargs):
        warnings.warn(f"The actual p-value is {bound} than the look-up table limit.", stacklevel=2)
        return (0.9, p, 2, {"1%": 0.74, "10%": 0.35})

    frame = pd.DataFrame({"time": 1704067200 + np.arange(100) * 3600, "close": np.arange(100) + 1.0})
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ), patch("statsmodels.tsa.stattools.kpss", kpss):
        result = diagnostics.stationarity_test.__wrapped__("TEST", tests="kpss", significance=alpha)
    assert result["items"][0]["stationary"] is None
    assert result["items"][0]["status"] == "inconclusive_p_value_bound"
    assert result["conclusion"] == "inconclusive"


def test_an_answer_leaves_out_what_the_library_plans_for_later_versions():
    def kpss(*args, **kwargs):
        warnings.warn("kpss currently returns a plain tuple. Release 0.16 will change that.", FutureWarning, stacklevel=2)
        return (0.2, 0.08, 2, {"5%": 0.463})

    frame = pd.DataFrame({"time": 1704067200 + np.arange(100) * 3600, "close": np.arange(100) + 1.0})
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ), patch("statsmodels.tsa.stattools.kpss", kpss):
        result = diagnostics.stationarity_test.__wrapped__("TEST", tests="kpss")
    assert result["conclusion"] == "stationary"
    assert "warnings" not in result


def test_kpss_rejects_at_exact_critical_value():
    assert kpss_is_stationary(
        p_value=0.05, statistic=0.463, critical_values={"5%": 0.463}, alpha=0.05,
    ) is False


def test_invalid_estimates_do_not_vote_or_escape_as_nonfinite_numbers():
    frame = pd.DataFrame({"time": 1704067200 + np.arange(100) * 3600, "close": np.arange(100) + 1.0})
    pp = SimpleNamespace(stat=-3, pvalue=1.2, nobs=98, lags=2, critical_values={})
    with (
        patch.object(diagnostics, "create_mt5_gateway"),
        patch.object(diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None)),
        patch("statsmodels.tsa.stattools.adfuller", return_value=(-np.inf, 0, 2, 96, {})),
        patch("statsmodels.tsa.stattools.kpss", return_value=(0.1, np.nan, 2, {"5%": 0.46})),
        patch.dict(sys.modules, {"arch.unitroot": SimpleNamespace(PhillipsPerron=lambda *a, **kw: pp)}),
    ):
        result = diagnostics.stationarity_test.__wrapped__("TEST", detail="full")
    assert result["conclusion"] == "inconclusive"
    assert len(result["items"]) == 3
    assert all(row["status"] == "invalid_result" and row["stationary"] is None for row in result["items"])
    json.dumps(result, allow_nan=False)


def test_bad_kpss_table_entry_falls_back_to_valid_p_value():
    assert kpss_is_stationary(
        p_value=0.08, statistic=0.2, critical_values={"5%": np.nan}, alpha=0.05,
    ) is True


@pytest.mark.parametrize("adf", [
    (True, 0.01, 2, 96), (-3, False, 2, 96), (-3, 0.01, 2.1, 96),
    (-3, 0.01, 2, 96.5), (-3, 0.01, 2, 98), (-3, 0.01, 2, np.inf),
])
def test_invalid_adf_counts_and_flags_do_not_overrule_valid_kpss(adf):
    frame = pd.DataFrame({"time": 1704067200 + np.arange(100) * 3600, "close": np.arange(100) + 1.0})
    with (
        patch.object(diagnostics, "create_mt5_gateway"),
        patch.object(diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None)),
        patch("statsmodels.tsa.stattools.adfuller", return_value=(*adf, {"5%": False})),
        patch("statsmodels.tsa.stattools.kpss", return_value=(0.9, 0.01, 2, {"5%": True})),
    ):
        result = diagnostics.stationarity_test.__wrapped__("TEST", tests="adf,kpss", detail="full")
    assert result["conclusion"] == "non_stationary"
    assert result["items"][0]["status"] == "invalid_result"
    assert result["items"][1]["stationary"] is False
    assert all(not row["critical_values"] for row in result["items"])
    json.dumps(result, allow_nan=False)
