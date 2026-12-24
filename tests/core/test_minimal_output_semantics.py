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
