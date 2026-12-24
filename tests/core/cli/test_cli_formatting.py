"""Output formatting tests for mtdata.core.cli module.

Tests result formatting, CLI text output, and JSON serialization.
"""

import argparse
import copy
import json
import logging
import sys
import types
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from unittest.mock import MagicMock, call, patch

import pytest

from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.core.output_serialization import sanitize_json
from mtdata.core.trading.requests import (
    TradeGetOpenRequest,
    TradeHistoryRequest,
    TradeRiskAnalyzeRequest,
)
from mtdata.forecast.requests import ForecastGenerateRequest

pytestmark = pytest.mark.usefixtures("_isolate_env")

# We import lazily inside tests where heavy server machinery is needed,
# but the pure-logic helpers can be imported directly.
from mtdata.core.cli.api import (
    _first_line,
    _format_cli_literal,
    _format_result_for_cli,
    _quote_cli_value,
    _render_cli_result,
    _resolve_cli_formatter,
)
from mtdata.core.cli.io_safety import write_cli_text
from mtdata.utils.minimal_output import format_result_minimal

# ========================================================================
# _json_default
# ========================================================================


class TestJsonDefault:
    def test_bytes(self):
        assert sanitize_json(b"hello") == "hello"

    def test_bytearray(self):
        assert sanitize_json(bytearray(b"hello")) == "hello"

    def test_datetime(self):
        dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
        result = sanitize_json(dt)
        assert "2025" in result

    def test_namedtuple(self):
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])
        p = Point(1, 2)
        result = sanitize_json(p)
        assert result == {"x": 1, "y": 2}

    def test_fallback_to_str(self):
        class Custom:
            def __str__(self):
                return "custom_obj"

        result = sanitize_json(Custom())
        assert result == "custom_obj"

    def test_isoformat_exception(self):
        class BadDate:
            def isoformat(self):
                raise RuntimeError("fail")

        result = sanitize_json(BadDate())
        assert isinstance(result, str)

    def test_namedtuple_exception(self):
        class BadNT:
            def _asdict(self):
                raise RuntimeError("fail")

        result = sanitize_json(BadNT())
        assert isinstance(result, str)


def test_format_result_for_cli_does_not_mutate_candle_payload() -> None:
    payload = {
        "success": True,
        "count": 1,
        "data": [{"time": "2025-01-01 00:00", "close": 1.1}],
        "meta": {"runtime": {"timezone": {"used": {"tz": "UTC"}}}},
    }
    original = copy.deepcopy(payload)

    rendered = _format_result_for_cli(
        payload,
        fmt="json",
        cmd_name="data_fetch_candles",
    )

    rendered_payload = json.loads(rendered)
    assert rendered_payload["data"] == [{"time": "2025-01-01 00:00", "close": 1.1}]
    assert "bars" not in rendered_payload
    assert payload == original


def test_render_cli_result_does_not_mutate_input(capsys) -> None:
    args = argparse.Namespace(json=True, verbose=False, precision=None)
    result = {
        "success": True,
        "symbol": {
            "name": "EURUSD",
            "time": "2025-01-01 00:00",
            "time_epoch": 1735689600,
        },
        "meta": {"tool": "symbols_describe"},
    }
    original = copy.deepcopy(result)

    _render_cli_result(result, args=args, cmd_name="symbols_describe")

    assert json.loads(capsys.readouterr().out)["symbol"]["name"] == "EURUSD"
    assert result == original


# ========================================================================
# format_result_minimal
# ========================================================================


class TestFormatResultMinimal:
    def test_string_passthrough(self):
        result = format_result_minimal("hello")
        assert isinstance(result, str)

    def test_none_returns_empty(self):
        result = format_result_minimal(None)
        assert result == ""


# ========================================================================
# _format_result_for_cli
# ========================================================================


class TestFormatResultForCli:

    def test_json_format(self):
        result = _format_result_for_cli(
            {"a": 1}, fmt="json", cmd_name="test"
        )
        parsed = json.loads(result)
        assert parsed["a"] == 1

    def test_json_format_with_datetime(self):
        dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
        result = _format_result_for_cli(
            {"dt": dt}, fmt="json", cmd_name="test"
        )
        parsed = json.loads(result)
        assert "2025" in parsed["dt"]

    def test_toon_quote_fields_use_consistent_fixed_precision(self):
        describe = _format_result_for_cli(
            {
                "success": True,
                "details": {
                    "digits": 5,
                    "bid": 1.15279,
                    "ask": 1.1528,
                    "mid": 1.152795,
                    "spread": 0.00001,
                },
            },
            fmt="toon",
            cmd_name="symbols_describe",
        )
        snapshot = _format_result_for_cli(
            {
                "success": True,
                "snapshot": {
                    "price_precision": 5,
                    "bid": 1.15279,
                    "ask": 1.1528,
                    "mid": 1.152795,
                    "spread": 0.00001,
                },
            },
            fmt="toon",
            cmd_name="market_snapshot",
        )

        for rendered in (describe, snapshot):
            assert "bid: 1.15279" in rendered
            assert "ask: 1.15280" in rendered
            assert "mid: 1.152795" in rendered
            assert "spread: 0.00001" in rendered
            assert "1e-05" not in rendered

    def test_json_format_replaces_non_finite_with_null(self):
        result = _format_result_for_cli(
            {"nan": float("nan"), "pos_inf": float("inf"), "neg_inf": float("-inf")},
            fmt="json",
            cmd_name="test",
        )
        parsed = json.loads(result)
        assert parsed["nan"] is None
        assert parsed["pos_inf"] is None
        assert parsed["neg_inf"] is None

    def test_env_output_format_defaults_to_json(self, monkeypatch):
        monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "json")

        assert _resolve_cli_formatter(argparse.Namespace(json=False)) == "json"

    @pytest.mark.parametrize(
        ("configured", "expected"),
        [
            (None, "toon"),
            ("", "toon"),
            ("  ", "toon"),
            (" JSON ", "json"),
            ("ToOn", "toon"),
        ],
    )
    def test_env_output_format_normalizes_supported_values(
        self, monkeypatch, configured, expected
    ):
        if configured is None:
            monkeypatch.delenv("MTDATA_OUTPUT_FORMAT", raising=False)
        else:
            monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", configured)

        assert _resolve_cli_formatter(argparse.Namespace(json=False)) == expected

    def test_env_output_format_rejects_unsupported_value(self, monkeypatch):
        monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "jsoon")

        with pytest.raises(ValueError, match="MTDATA_OUTPUT_FORMAT"):
            _resolve_cli_formatter(argparse.Namespace(json=False))

    def test_json_flag_overrides_env_output_format(self, monkeypatch):
        monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "toon")

        assert _resolve_cli_formatter(argparse.Namespace(json=True)) == "json"

    def test_market_ticker_toon_preserves_error_envelope(self):
        result = _format_result_for_cli(
            {
                "success": False,
                "error_code": "market_ticker_symbol_unavailable",
                "operation": "market_ticker",
                "request_id": "req123",
                "error": "Symbol 'NOTASYM' was not found or is not available in MT5.",
                "remediation": "Verify the broker symbol name with symbols_list(search_term='NOTASYM').",
                "details": {"did_you_mean": ["EURUSD"]},
            },
            fmt="toon",
            cmd_name="market_ticker",
        )

        assert "success: false" in result
        assert "error_code: market_ticker_symbol_unavailable" in result
        assert "operation: market_ticker" in result
        assert "request_id: req123" in result
        assert "error:" in result
        assert "remediation:" in result
        assert "did_you_mean" in result
        assert "mtdata-cli symbols_list --search-term 'NOTASYM'" in result
        assert "symbols_list(search_term" not in result

    @pytest.mark.parametrize("quote", ["'", '"'])
    def test_json_shows_the_symbol_search_as_a_command(self, quote):
        text = _format_result_for_cli(
            {"data": [{"note": f"Verify with symbols_list(search_term={quote}EURUSD{quote})."}]},
            fmt="json",
            cmd_name="data_fetch_candles",
        )

        note = json.loads(text)["data"][0]["note"]
        assert note.endswith(f"mtdata-cli symbols_list --search-term {quote}EURUSD{quote}.")

    def test_symbol_search_remediation_uses_module_invocation_name(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [r"C:\code\mtdata\__main__.py", "market_ticker"])
        payload = json.loads(
            _format_result_for_cli(
                {
                    "success": False,
                    "error": "Symbol 'NOTASYM' was not found in MT5.",
                    "remediation": (
                        "Verify the broker symbol name with "
                        "symbols_list(search_term='NOTASYM')."
                    ),
                },
                fmt="json",
                cmd_name="market_ticker",
            )
        )

        assert payload["remediation"].endswith(
            "python -m mtdata symbols_list --search-term 'NOTASYM'."
        )

    @pytest.mark.parametrize("precision", ["compact", "full"])
    def test_confluence_toon_preserves_nested_symbol_price_precision(
        self,
        precision,
    ):
        result = _format_result_for_cli(
            {
                "success": True,
                "symbol": "EURUSD",
                "price_precision": 5,
                "levels": [
                    {
                        "price": 1.14462,
                        "range": {
                            "low": 1.14328,
                            "high": 1.14594,
                            "width": 0.00266,
                        },
                        "score": 39.02,
                        "confidence": {"low": 0.123456, "high": 0.654321},
                    }
                ],
            },
            fmt="toon",
            cmd_name="confluence_levels",
            precision=precision,
        )

        assert "1.14462,low=1.14328; high=1.14594; width=0.00266" in result
        assert "low=1.143; high=1.146" not in result
        if precision == "compact":
            assert "confidence" in result
            assert "low=0.1235; high=0.654" in result
            assert "low=0.12346; high=0.65432" not in result


# ========================================================================
# write_cli_text
# ========================================================================


class TestWriteCliText:
    def test_falls_back_for_unencodable_console_text(self):
        class _FakeStream:
            encoding = "cp1252"

            def __init__(self) -> None:
                self.parts: List[str] = []

            def write(self, text: str) -> int:
                if "→" in text:
                    raise UnicodeEncodeError(
                        "charmap", text, 0, len(text), "cannot encode"
                    )
                self.parts.append(text)
                return len(text)

            def flush(self) -> None:
                return None

        stream = _FakeStream()
        write_cli_text("Price $267 → $268", stream=stream)
        assert "".join(stream.parts) == "Price $267 -> $268\n"

    def test_non_tty_stream_writes_utf8_bytes(self):
        class _FakeBuffer:
            def __init__(self) -> None:
                self.parts: List[bytes] = []

            def write(self, data: bytes) -> int:
                self.parts.append(data)
                return len(data)

        class _FakeStream:
            encoding = "cp1252"

            def __init__(self) -> None:
                self.buffer = _FakeBuffer()
                self.parts: List[str] = []

            def isatty(self) -> bool:
                return False

            def write(self, text: str) -> int:
                self.parts.append(text)
                return len(text)

            def flush(self) -> None:
                return None

        stream = _FakeStream()
        write_cli_text("Lundi de Pâques 清明节", stream=stream)
        assert stream.parts == []
        assert (
            b"".join(stream.buffer.parts).decode("utf-8") == "Lundi de Pâques 清明节\n"
        )

    def test_broken_pipe_on_stdout_write_raises_broken_pipe(self):
        class _ClosedStdout:
            def write(self, text: str) -> int:
                raise BrokenPipeError()

            def flush(self) -> None:
                return None

        with pytest.raises(BrokenPipeError):
            write_cli_text("hello", stream=_ClosedStdout())


# ========================================================================
# _render_cli_result
# ========================================================================


class TestRenderCliResult:
    def test_toon_keeps_canonical_fields_present_in_json(self, capsys):
        result = {
            "success": True,
            "symbol": "EURUSD",
            "bid": 1.1,
            "ask": 1.1002,
            "spread": 0.0002,
            "spread_points": 20.0,
            "spread_pct": 0.01818,
            "send_path_tick_fresh": False,
            "usable_for_live_trading": False,
        }
        common_args = {
            "detail": "compact",
            "verbose": False,
            "precision": None,
            "output_fields": None,
        }

        _render_cli_result(
            result,
            args=argparse.Namespace(json=False, **common_args),
            cmd_name="market_ticker",
        )
        toon = capsys.readouterr().out
        _render_cli_result(
            result,
            args=argparse.Namespace(json=True, **common_args),
            cmd_name="market_ticker",
        )
        json_payload = json.loads(capsys.readouterr().out)

        for field in ("spread_points", "spread_pct", "send_path_tick_fresh"):
            assert field in json_payload
            assert f"{field}:" in toon

    def test_detail_full_uses_verbose_output_contract(self, capsys):
        args = argparse.Namespace(detail="full", json=False, verbose=False)

        _render_cli_result({"value": 1}, args=args, cmd_name="sample_tool")

        out = capsys.readouterr().out
        assert "meta:" in out
        assert "tool: sample_tool" in out

    def test_symbols_describe_full_detail_includes_runtime_meta(self, capsys):
        args = argparse.Namespace(detail="full", json=True, verbose=False)

        _render_cli_result(
            {
                "success": True,
                "symbol": "EURUSD",
                "details": {"time_epoch": 1700000000.0},
            },
            args=args,
            cmd_name="symbols_describe",
        )

        payload = json.loads(capsys.readouterr().out)
        assert payload["meta"]["tool"] == "symbols_describe"
        assert payload["symbol"] == "EURUSD"
        assert payload["details"]["time_epoch"] == 1700000000.0

    def test_symbols_describe_compact_detail_strips_meta_and_time_epoch(self, capsys):
        args = argparse.Namespace(detail="compact", json=True, verbose=False)

        _render_cli_result(
            {
                "success": True,
                "symbol": "EURUSD",
                "details": {"time_epoch": 1700000000.0},
            },
            args=args,
            cmd_name="symbols_describe",
        )

        payload = json.loads(capsys.readouterr().out)
        assert "meta" not in payload
        assert payload["symbol"] == "EURUSD"
        assert "time_epoch" not in payload["details"]


# ========================================================================
# _first_line
# ========================================================================


class TestFirstLine:
    def test_none(self):
        assert _first_line(None) == ""

    def test_empty(self):
        assert _first_line("") == ""

    def test_single_line(self):
        assert _first_line("hello") == "hello"

    def test_multi_line(self):
        assert _first_line("first\nsecond") == "first"

    def test_leading_blank_lines(self):
        assert _first_line("\n\nthird") == "third"

    def test_all_blank(self):
        assert _first_line("\n\n  \n") == ""


# ========================================================================
# _format_cli_literal
# ========================================================================


class TestFormatCliLiteral:
    def test_none(self):
        assert _format_cli_literal(None) is None

    def test_bool_true(self):
        assert _format_cli_literal(True) == "true"

    def test_bool_false(self):
        assert _format_cli_literal(False) == "false"

    def test_int(self):
        assert _format_cli_literal(42) == "42"

    def test_float(self):
        assert _format_cli_literal(3.14) == "3.14"

    def test_string(self):
        assert _format_cli_literal("hello") == "hello"

    def test_dict(self):
        result = _format_cli_literal({"a": 1})
        assert json.loads(result) == {"a": 1}

    def test_list(self):
        result = _format_cli_literal([1, 2])
        assert json.loads(result) == [1, 2]


# ========================================================================
# _quote_cli_value
# ========================================================================


class TestQuoteCliValue:
    def test_empty(self):
        assert _quote_cli_value("") == '""'

    def test_no_spaces(self):
        assert _quote_cli_value("abc") == "abc"

    def test_with_spaces(self):
        assert _quote_cli_value("a b") == '"a b"'

    def test_already_quoted(self):
        assert _quote_cli_value('"a b"') == '"a b"'
