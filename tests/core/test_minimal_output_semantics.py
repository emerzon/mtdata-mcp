"""Semantic context must survive the public shaper and default text renderer."""

import csv
from copy import deepcopy

import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.shared.output_contract import resolve_output_contract
from mtdata.utils.minimal_output import format_result_minimal


def _public_text(payload, *, tool_name, detail):
    contract = resolve_output_contract({}, detail=detail)
    public = shape_public_tool_output(
        payload,
        tool_name=tool_name,
        contract_state=contract,
    )
    return format_result_minimal(
        public,
        verbose=contract.verbose,
        tool_name=tool_name,
    )


@pytest.mark.parametrize("detail", ["summary", "compact", "full"])
@pytest.mark.parametrize("unit", ["pct", "ticks"])
def test_barrier_optimizer_text_keeps_unit_costs_and_reason(detail, unit):
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "horizon": 12,
        "status": "non_viable",
        "status_reason": "Loses 0.01% per trade on average.",
        "best": {"viable": False, "tp": 50, "sl": 25, "prob_tp_first": 0.2512, "ev": -0.0234567890123456},
        "distance_unit": unit,
        "trend": {"used_pct_per_bar": 0.0012, "past_t_value": 1.234},
        "trading_costs": {"cost_per_trade": 0.0123456789012345, "missing_assumptions": ["commission"]},
        "method": "bootstrap",
    }
    original = deepcopy(payload)

    text = _public_text(payload, tool_name="forecast_barrier_optimize", detail=detail)

    for fragment in (
        "horizon: 12",
        "status: non_viable",
        payload["status_reason"],
        "viable: false",
        "prob_tp_first: 0.2512",
        "ev: -0.0234567890123456",
        f"distance_unit: {unit}",
        "past_t_value: 1.234",
        "cost_per_trade: 0.0123456789012345",
        "commission",
        "method: bootstrap",
    ):
        assert fragment in text
    assert payload == original


@pytest.mark.parametrize("detail", ["summary", "compact", "full"])
def test_barrier_optimizer_text_preserves_error_envelope(detail):
    payload = {
        "success": False,
        "error": "Trading cost assumptions are invalid.",
        "error_code": "invalid_costs",
        "request_id": "test-request-id",
        "operation": "forecast_barrier_optimize",
        "remediation": "Supply nonnegative costs in the requested barrier unit.",
    }

    text = _public_text(payload, tool_name="forecast_barrier_optimize", detail=detail)

    for fragment in (
        "success: false",
        "error_code: invalid_costs",
        "request_id: test-request-id",
        payload["error"],
        payload["remediation"],
    ):
        assert fragment in text


@pytest.mark.parametrize("detail", ["summary", "compact", "full"])
@pytest.mark.parametrize("with_price", [False, True])
def test_return_forecast_text_fallback_identifies_log_returns(detail, with_price):
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "quantity": "return",
        "forecast_time": ["2026-10-01T13:00:00Z", "2026-10-01T14:00:00Z"],
        "forecast_return": [4.321e-8, -3.456e-8],
    }
    if with_price:
        payload["forecast_price"] = [1.1, 1.1]
    original = deepcopy(payload)

    text = _public_text(payload, tool_name="forecast_generate", detail=detail)

    assert "return_unit: log_return" in text
    assert "per-bar log returns" in text
    assert "simple_return=expm1(return)" in text
    assert "cumulative horizon return=expm1(sum(returns))" in text
    rows = list(csv.reader(
        line.strip() for line in text.splitlines()
        if line.strip().startswith('"2026-10-01T')
    ))
    assert [float(row[1]) for row in rows] == payload["forecast_return"]
    if with_price:
        assert "price is the reconstructed price path" in text
    assert payload == original
