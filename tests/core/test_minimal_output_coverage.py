"""Tests for utils/minimal_output.py — TOON formatting helpers."""
import pytest

from mtdata.utils.minimal_output import format_result_minimal
from mtdata.utils.minimal_output_toon import (
    _encode_expanded_array,
    _encode_inline_array,
    _encode_tabular,
    _format_to_toon,
    _is_empty_value,
    _is_scalar_value,
    _stringify_cell,
    _stringify_scalar,
)


class TestIsScalarValue:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("hello", True),
            (42, True),
            (3.14, True),
            (True, True),
            (None, True),
            ([1, 2], False),
            ({"a": 1}, False),
        ],
    )
    def test_scalar_classification(self, value, expected):
        assert _is_scalar_value(value) is expected


class TestIsEmptyValue:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, True),
            ("", True),
            ("  ", True),
            ("hello", False),
            ([], True),
            ([None, None], True),
            ([1], False),
            ({}, True),
            ({"a": None}, True),
            ({"a": 1}, False),
            (0, False),
            (0.0, False),
        ],
    )
    def test_empty_classification(self, value, expected):
        assert _is_empty_value(value) is expected


class TestStringifyScalar:
    @pytest.mark.parametrize(
        ("value", "expected_fragment"),
        [
            (None, "null"),
            (42, "42"),
            (3.14, "3.14"),
            ("hello", "hello"),
        ],
    )
    def test_stringifies_common_scalars(self, value, expected_fragment):
        assert expected_fragment in _stringify_scalar(value)


class TestStringifyCell:
    def test_scalar(self):
        assert _stringify_cell("hello") == "hello"

    def test_list_of_scalars(self):
        result = _stringify_cell([1, 2, 3])
        assert "|" in result or "," in result

    def test_dict(self):
        result = _stringify_cell({"a": 1, "b": 2})
        assert "a=" in result
        assert "b=" in result

    def test_empty_list(self):
        assert _stringify_cell([None]) == ""

    def test_nested_list(self):
        result = _stringify_cell([[1, 2], [3, 4]])
        assert len(result) > 0


class TestEncodeTabular:
    def test_basic(self):
        result = _encode_tabular(
            "data",
            ["name", "value"],
            [{"name": "a", "value": 1}, {"name": "b", "value": 2}],
        )
        assert "data[2]" in result
        assert "name" in result

    def test_empty_rows(self):
        result = _encode_tabular("data", ["x"], [])
        assert "data[0]" in result


class TestEncodeInlineArray:
    def test_basic(self):
        result = _encode_inline_array("prices", [1.0, 2.0, 3.0])
        assert "prices" in result
        assert "3" in result  # length indicator


class TestEncodeExpandedArray:
    def test_basic(self):
        result = _encode_expanded_array("items", [{"a": 1}, {"a": 2}])
        assert "items" in result
        assert "2" in result  # length indicator


class TestFormatToToon:
    def test_scalar(self):
        result = _format_to_toon(42, key="count")
        assert "42" in result

    def test_string(self):
        result = _format_to_toon("hello", key="msg")
        assert "hello" in result

    def test_dict(self):
        result = _format_to_toon({"a": 1, "b": 2}, key="data")
        assert "a" in result

    def test_tick_mid_stats_preserve_quote_precision(self):
        result = _format_to_toon(
            {
                "stats": {
                    "mid": {
                        "first": 1.172295,
                        "mean": 1.1722825,
                        "median": 1.17229,
                        "q25": 1.17227,
                        "q75": 1.1723,
                    },
                    "bid": {
                        "q25": 1.17224,
                        "q75": 1.17225,
                    },
                }
            }
        )

        assert "first: 1.172295" in result
        assert "mean: 1.1722825" in result
        assert "median: 1.17229" in result
        assert "q25: 1.17227" in result
        assert "q75: 1.1723" in result
        assert "q25: 1.17224" in result
        assert "q75: 1.17225" in result

    def test_list(self):
        result = _format_to_toon([1, 2, 3], key="items")
        assert len(result) > 0

    def test_none(self):
        result = _format_to_toon(None, key="empty")
        assert result == "" or "null" in result.lower() or result is None or not result

    def test_single_nested_value_collapses_to_dotted_key(self):
        result = _format_to_toon({"tz": "US/Central"}, key="client")
        assert result == "client.tz: US/Central"

    def test_root_dict_keys_remain_top_level(self):
        result = _format_to_toon({
            "meta": {
                "tool": "forecast_generate",
                "domain": {"method": "analog"},
                "runtime": {
                    "timezone": {
                        "utc": {"tz": "UTC", "now": "2026-03-08T16:10:00+00:00"},
                        "server": {
                            "source": "MT5_SERVER_TZ",
                            "tz": "Europe/Nicosia",
                            "now": "2026-03-08T18:10:00+02:00",
                        },
                        "client": {"tz": "US/Central", "now": "2026-03-08T10:10:00-06:00"},
                    },
                },
            },
            "forecast": [{"time": "t1", "forecast": 1.0}],
        })
        lines = result.splitlines()
        assert lines[0] == "meta:"
        assert lines[1] == "  tool: forecast_generate"
        assert "  domain.method: analog" in lines
        assert "  runtime.timezone:" in lines
        assert "    utc:" in lines
        assert "      tz: UTC" in lines
        assert "      now: \"2026-03-08T16:10:00+00:00\"" in lines
        assert "    server:" in lines
        assert "      source: MT5_SERVER_TZ" in lines
        assert "      tz: Europe/Nicosia" in lines
        assert "      now: \"2026-03-08T18:10:00+02:00\"" in lines
        assert "    client:" in lines
        assert "      tz: US/Central" in lines
        assert "      now: \"2026-03-08T10:10:00-06:00\"" in lines
        assert "forecast[1]{time,forecast}:" in lines

    def test_price_like_fields_preserve_precision_in_compact_text(self):
        result = _format_to_toon(
            {
                "current_price": 1.17221,
                "best": {"tp_price": 1.19045, "sl_price": 1.16987},
                "active_levels": {
                    "bullish": {
                        "level_price": 1.17005,
                        "reference_price": 1.17221,
                    },
                },
                "levels": {"PP": 1.16893, "R1": 1.17456, "S1": 1.16321},
                "nearest": {"support": {"value": 1.16893}},
                "interval_summary": {"first_low": 1.16987, "first_high": 1.17453},
                "lower_price": 1.17,
                "upper_price": 1.18,
            },
            price_precision=5,
        )

        assert "current_price: 1.17221" in result
        assert "tp_price: 1.19045" in result
        assert "sl_price: 1.16987" in result
        assert "level_price: 1.17005" in result
        assert "reference_price: 1.17221" in result
        assert "PP: 1.16893" in result
        assert "R1: 1.17456" in result
        assert "S1: 1.16321" in result
        assert "value: 1.16893" in result
        assert "first_low: 1.16987" in result
        assert "lower_price: 1.17000" in result
        assert "upper_price: 1.18000" in result


@pytest.mark.parametrize(
    "tool_name",
    [
        "support_resistance_levels",
        "forecast_list_methods",
        "forecast_list_library_models",
    ],
)
def test_compact_tool_errors_preserve_standard_envelope(tool_name):
    result = format_result_minimal(
        {
            "success": False,
            "error": "request failed",
            "error_code": "invalid_input",
            "request_id": "request-123",
            "operation": tool_name,
            "remediation": "Correct the request.",
        },
        tool_name=tool_name,
    )

    assert "success: false" in result
    assert "error: request failed" in result
    assert "error_code: invalid_input" in result
    assert "request_id: request-123" in result
    assert f"operation: {tool_name}" in result


def test_trading_numbers_no_simplify_when_mixed_scales():
    rows = [
        {
            "Symbol": "BTCUSD",
            "Open Price": 91100.0,
            "SL": 90500.0,
            "TP": 92100.0,
            "Current Price": 92454.0,
            "Volume": 0.02,
        },
        {
            "Symbol": "USDCAD",
            "Open Price": 1.37473,
            "SL": 1.37001,
            "TP": 1.38001,
            "Current Price": 1.37362,
            "Volume": 0.15,
        },
    ]

    simplified = format_result_minimal(rows, precision="compact")
    assert "1.37473" not in simplified

    fixed = format_result_minimal(rows, precision="full")
    assert "1.37473" in fixed
    assert "0.15" in fixed
