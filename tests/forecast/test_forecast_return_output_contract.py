"""Return forecasts keep log-return semantics and precision at public boundaries."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
@pytest.mark.parametrize("digits", [0, 2, 5])
def test_return_forecast_explains_per_bar_and_cumulative_log_returns(detail, digits):
    returns = [0.1, -0.04]
    prices = 100.0 * np.exp(np.cumsum(returns))
    # A 0.1 log return is 10.517%, and the second bar's -0.04 is not the
    # complete horizon return: the two-bar path is up approximately 6.184%.
    assert prices[0] / 100.0 - 1.0 == pytest.approx(0.1051709180756477)
    assert prices[-1] / 100.0 - 1.0 == pytest.approx(0.0618365465453596)
    lower = [0.0987326, -0.0431928]
    upper = [0.1049876, -0.0343877]
    payload = {
        "success": True,
        "method": "arima",
        "quantity": "return",
        "horizon": 2,
        "digits": digits,
        "last_price": 100.0,
        "forecast_time": ["2026-01-01T01:00Z", "2026-01-01T02:00Z"],
        "forecast_return": returns,
        "forecast_price": prices.tolist(),
        "lower_return": lower,
        "upper_return": upper,
        "lower": lower,
        "upper": upper,
        "ci_status": "available",
        "ci_alpha": 0.05,
    }
    result = _apply_forecast_generate_detail(
        payload,
        ForecastGenerateRequest(
            symbol="TEST", method="arima", quantity="return", horizon=2, detail=detail
        ),
    )

    assert result["return_unit"] == "log_return"
    assert "Per-bar log returns" in result["quantity_note"]
    assert "simple_return = expm1(return)" in result["quantity_note"]
    assert "cumulative_simple_return = expm1(sum(returns))" in result["quantity_note"]
    if detail == "summary":
        endpoints = result["forecast_endpoints"]
        assert endpoints["start_return"] == returns[0]
        assert endpoints["end_return"] == returns[-1]
        assert endpoints["end_price"] == round(100.0 * math.exp(0.06), digits)
    else:
        rows = result["forecast"]
        assert [row["return"] for row in rows] == returns
        assert [row["price"] for row in rows] == [round(value, digits) for value in prices]
        assert [row["lower_return"] for row in rows] == lower
        assert [row["upper_return"] for row in rows] == upper
    if detail == "full":
        assert result["lower"] == result["lower_return"] == lower
        assert result["upper"] == result["upper_return"] == upper
    assert payload["lower"] == lower
    assert payload["forecast_price"] == prices.tolist()


@pytest.mark.parametrize("digits", [0, 2, 5])
def test_price_interval_aliases_still_use_price_precision(digits):
    lower = [99.1234567]
    upper = [100.2345678]
    result = _apply_forecast_generate_detail(
        {
            "quantity": "price",
            "digits": digits,
            "lower_price": lower,
            "upper_price": upper,
            "lower": lower,
            "upper": upper,
            "ci_status": "available",
        },
        ForecastGenerateRequest(symbol="TEST", quantity="price", detail="full"),
    )
    assert result["lower"] == result["lower_price"] == [round(lower[0], digits)]
    assert result["upper"] == result["upper_price"] == [round(upper[0], digits)]
    assert "return_unit" not in result
