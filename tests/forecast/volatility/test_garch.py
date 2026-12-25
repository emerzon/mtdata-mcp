"""GARCH models: when their forecasts can be trusted, and what happens otherwise."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import volatility as vol

from ._helpers import GARCH_METHODS, PriceHistory, waves


def _arch(variances):
    """An ARCH library whose fit always forecasts these variances of scaled returns."""
    fitted = MagicMock(
        convergence_flag=0, optimization_result=SimpleNamespace(success=True, status=0, message="ok", nit=5, fun=1.0),
        params=pd.Series({"omega": 0.1, "alpha[1]": 0.05, "beta[1]": 0.9}),
    )
    fitted.forecast.return_value.variance.values = np.array([variances], dtype=float)
    library = MagicMock()
    library.return_value.fit.return_value = fitted
    return library


@pytest.fixture
def mocked(monkeypatch):
    def install(variances):
        library = _arch(variances)
        monkeypatch.setattr(vol, "_ARCH_AVAILABLE", True)
        monkeypatch.setattr(vol, "_arch_model", library, raising=False)
        return library

    return install


@pytest.mark.parametrize("method", GARCH_METHODS)
def test_forecasts_follow_the_present_volatility(method):
    pytest.importorskip("arch")
    history = PriceHistory(100, size=waves)
    ratios = []
    for day in ("2024-03-20", "2024-03-25", "2024-03-30", "2024-04-04"):
        result = history.forecast(horizon=6, method=method, as_of=f"{day}T00:00Z")
        assert result["success"] is True, result
        coming = pd.Timestamp(day, tz="UTC").timestamp() + np.arange(72) * 300
        ratios.append(result["volatility_horizon"] / math.sqrt(np.sum(waves(coming) ** 2)))
    assert np.mean(ratios) == pytest.approx(1, abs=0.2)
    assert max(ratios) / min(ratios) < 1.8  # the volatility itself changes five-fold


def test_a_year_of_daily_bars_is_enough():
    # The default used to need 2,000 bars, which D1 history of young symbols doesn't have.
    pytest.importorskip("arch")
    result = PriceHistory(300, seconds=3_600, size=lambda times: 5 * waves(times)).forecast("D1", 5, "garch")
    assert result["success"] is True, result
    assert result["params_used"]["fit_bars"] == 299


def test_a_hundred_returns_are_the_minimum():
    result = PriceHistory(60).forecast("D1", 5, "garch")
    assert result["error_code"] in ("insufficient_history", "missing_dependency")
    if result["error_code"] == "insufficient_history":
        assert result["details"]["required_minimum_returns"] == 100


def test_egarch_answers_are_repeatable_and_use_past_shocks():
    pytest.importorskip("arch")
    first, second = (PriceHistory(60, size=waves).forecast(horizon=12, method="egarch") for _ in range(2))
    assert first["volatility_horizon"] == second["volatility_horizon"]
    assert first["params_used"]["forecast_method"] == "bootstrap"
    assert "forecast_method" not in PriceHistory(60, size=waves).forecast(method="egarch")["params_used"]


@pytest.mark.parametrize(("method", "expected"), [
    ("garch", {"vol": "GARCH", "dist": "normal"}), ("garch_t", {"vol": "GARCH", "dist": "studentst"}),
    ("egarch", {"vol": "EGARCH", "o": 1}), ("egarch_t", {"vol": "EGARCH", "o": 1, "dist": "studentst"}),
    ("gjr_garch", {"vol": "GARCH", "o": 1}), ("figarch", {"vol": "FIGARCH", "dist": "normal"}),
])
def test_every_variant_is_fitted_as_described(mocked, method, expected):
    library = mocked([50.0])
    assert PriceHistory(30).forecast(method=method, params={"mean": "constant"})["success"] is True
    settings = library.call_args.kwargs
    assert expected.items() <= settings.items()
    assert (settings["mean"], settings["rescale"], settings["p"], settings["q"]) == ("Constant", False, 1, 1)
    assert ("o" in settings) is ("o" in expected)


@pytest.mark.parametrize("method", ["garch_t", "egarch_t", "gjr_garch_t"])
def test_the_t_variants_have_no_other_distribution(mocked, method):
    """They accepted any name, and used the t distribution all the same."""
    library = mocked([50.0])
    result = PriceHistory(30).forecast(method=method, params={"dist": "normal"})
    assert (result["error_code"], result["unknown_keys"]) == ("unknown_parameter", ["dist"])
    library.assert_not_called()
    assert PriceHistory(30).forecast(method=method)["params_used"]["dist"] == "studentst"


def test_the_fit_sees_returns_of_a_reliable_size(mocked):
    library = mocked([100.0])
    result = PriceHistory(30).forecast(method="garch")
    scaled = library.call_args.args[0]
    assert np.sqrt(np.mean(scaled**2)) == pytest.approx(10)
    # A forecast of 100 is the average variance of the scaled returns.
    assert result["volatility_annualized"] == pytest.approx(1e-3 * math.sqrt(12 * 8_760), rel=0.05)


@pytest.mark.parametrize("variances", [[1e4, 1e4, 1e4], [1.0, 1.0, 1e9]])
def test_forecasts_above_everything_seen_so_far_are_refused(mocked, variances):
    # A fit that did not work out once promised an annual volatility of 900,000 percent.
    mocked(variances)
    result = PriceHistory(30).forecast(horizon=3, method="garch")
    assert result["error_code"] == "garch_forecast_implausible"
    assert "cannot be trusted" in result["error"]
    assert "adaptive" in result["remediation"]
    assert result["fit_diagnostics"]["fit_ready"] is False
    assert "volatility_horizon" not in result


def test_failed_fits_point_to_another_method(mocked):
    library = mocked([50.0])
    library.return_value.fit.side_effect = RuntimeError("singular matrix")
    result = PriceHistory(30).forecast(method="garch")
    assert result["error_code"] == "garch_fit_error"
    assert "singular matrix" in result["error"]
    assert "adaptive" in result["remediation"]


def test_fits_use_the_requested_number_of_returns(mocked):
    library = mocked([50.0])
    history = PriceHistory(100)
    for params, count in (({}, 1_999), ({"fit_bars": 500}, 500), ({"lookback": 301}, 300)):
        result = history.forecast(method="garch", params=params)
        assert len(library.call_args.args[0]) == result["params_used"]["fit_bars"] == pytest.approx(count, abs=1)
    with patch.object(vol, "fetch_history_frame") as fetch:
        assert "fit_bars" in vol.forecast_volatility("X", method="garch", params={"fit_bars": 99})["error"]
        fetch.assert_not_called()


def test_long_egarch_horizons_need_more_returns(mocked):
    mocked(np.full(60, 50.0))
    result = PriceHistory(30).forecast(horizon=60, method="egarch", params={"lookback": 250})
    assert result["error_code"] == "insufficient_history"
    assert result["details"]["required_minimum_returns"] == 302
    assert "shorten the horizon" in result["remediation"]
