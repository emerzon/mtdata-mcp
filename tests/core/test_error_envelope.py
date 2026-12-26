import pytest

from mtdata.core.web_api_errors import http_status_for_error
from mtdata.shared.error_envelope import (
    build_error_payload,
    canonical_documentation_url,
    normalize_error_payload,
)
from mtdata.shared.request_context import (
    current_request_id,
    ensure_request_id_scope,
    request_id_scope,
)


def test_build_error_payload_adds_common_remediation():
    out = build_error_payload(
        "MT5 connection failed",
        code="mt5_connection_error",
        operation="data_fetch_candles",
        request_id="req123",
    )

    assert out["request_id"] == "req123"
    assert "MetaTrader 5 is running" in out["remediation"]
    assert out["related_tools"] == ["symbols_list"]


def test_build_error_payload_uses_bound_request_id():
    with request_id_scope("bound-request-7"):
        out = build_error_payload("broken", code="test_error")

    assert out["request_id"] == "bound-request-7"


def test_ensure_request_id_scope_generates_and_cleans_up_identifier():
    assert current_request_id() is None

    with ensure_request_id_scope() as request_id:
        assert len(request_id) == 12
        assert current_request_id() == request_id

    assert current_request_id() is None


def test_ensure_request_id_scope_preserves_transport_identifier():
    with request_id_scope("transport-request-9"):
        with ensure_request_id_scope() as request_id:
            assert request_id == "transport-request-9"
            assert current_request_id() == request_id


def test_build_error_payload_keeps_explicit_guidance():
    out = build_error_payload(
        "No such method",
        code="forecast_generate_error",
        operation="forecast_generate",
        request_id="req123",
        remediation="Choose theta.",
        related_tools=["forecast_list_methods"],
        valid_values={"method": ["theta"]},
        example="mtdata-cli forecast_generate EURUSD --method theta",
    )

    assert out["remediation"] == "Choose theta."
    assert out["valid_values"] == {"method": ["theta"]}
    assert out["example"].endswith("--method theta")


def test_forecast_train_errors_point_to_trainable_method_discovery():
    out = build_error_payload(
        "Method 'ets' does not support separate training.",
        code="tool_error",
        operation="forecast_train",
    )

    assert out["remediation"] == (
        "Choose a trainable method with forecast_list_methods "
        "--supports-training true, then retry forecast_train."
    )
    assert out["related_tools"] == ["forecast_list_methods"]


def test_links_lead_to_the_guides_of_this_repository():
    """They once named a release that has no tag, in a repository of another name."""
    assert canonical_documentation_url("docs/CLI.md#exit-codes") == (
        "https://github.com/emerzon/mt-data-mcp/blob/main/docs/CLI.md#exit-codes"
    )
    assert canonical_documentation_url("https://example.com/guide") == "https://example.com/guide"


def test_build_error_payload_rewrites_documentation_to_https():
    out = build_error_payload(
        "Unknown command",
        code="cli_unknown_command",
        operation="cli",
        documentation="docs/CLI.md",
    )

    assert out["documentation"] == canonical_documentation_url("docs/CLI.md")


def test_missing_forecast_task_id_points_to_task_discovery():
    out = build_error_payload(
        "Missing required argument: task_id",
        code="invalid_input",
        operation="forecast_task_cancel",
    )

    assert "Use forecast_task_list to find a task_id" in out["remediation"]
    assert out["related_tools"] == ["forecast_task_list"]


def test_missing_forecast_model_id_points_to_model_store_discovery():
    out = build_error_payload(
        "Missing required argument: model_id",
        code="invalid_input",
        operation="forecast_models_delete",
    )

    assert "forecast_models_list" in out["remediation"]
    assert out["related_tools"] == ["forecast_models_list"]


def test_barrier_usage_errors_point_to_the_barrier_tool():
    out = build_error_payload(
        "Invalid method: closed_form",
        code="invalid_input",
        operation="forecast_barrier_optimize",
    )

    assert out["remediation"] == "Choose values that forecast_barrier_optimize documents."
    assert out["related_tools"] == ["forecast_barrier_prob"]


def test_generic_method_errors_point_to_the_failing_operation():
    out = build_error_payload(
        "Invalid method. Valid options: pearson, spearman",
        code="invalid_method",
        operation="correlation_matrix",
    )

    assert out["remediation"] == "Choose one of the method values that this operation documents."
    assert "related_tools" not in out


def test_advice_for_wrong_input_fits_every_transport():
    """An assistant cannot use the advice to read the --help of a command."""
    out = build_error_payload(
        "Provide at least one symbol or MT5 group for correlation analysis.",
        code="invalid_input",
        operation="correlation_matrix",
    )

    assert out["remediation"] == "Correct the arguments that the error names, and call again."
    assert "documentation" not in out


def test_generic_tool_error_includes_retry_guidance():
    out = build_error_payload(
        "Failed to compute ranking.",
        code="tool_error",
        operation="market_scan",
    )

    assert "Retry the request" in out["remediation"]


def test_unsupported_detector_error_has_canonical_pattern_guidance():
    out = build_error_payload(
        "No candlestick detectors match whitelist 'bogus'.",
        code="unsupported_detector",
        operation="patterns_detect",
        valid_values={"whitelist": ["doji", "engulfing"]},
    )

    assert out["error_code"] == "unsupported_detector"
    assert "valid_values.whitelist" in out["remediation"]
    assert out["valid_values"] == {"whitelist": ["doji", "engulfing"]}
    assert out["documentation"].endswith(
        "/docs/forecast/PATTERN_SEARCH.md#candlestick-patterns"
    )


def test_options_tool_error_points_to_provider_status():
    out = build_error_payload(
        "Failed to fetch options chain: Yahoo options provider failed.",
        code="tool_error",
        operation="options_chain",
    )

    assert "options_provider_status" in out["remediation"]
    assert out["related_tools"] == ["options_provider_status"]


def test_normalize_error_payload_fills_invalid_input_guidance():
    out = normalize_error_payload(
        {
            "success": False,
            "error": "Provide at least one symbol or MT5 group for correlation analysis.",
            "error_code": "invalid_input",
        },
        operation="correlation_matrix",
        request_id="req-invalid",
    )

    assert out["error_code"] == "invalid_input"
    assert out["request_id"] == "req-invalid"
    assert out["remediation"].startswith("Correct the arguments")


@pytest.mark.parametrize("code", [
    "denoise_invalid_limit", "forecast_models_list_invalid_offset", "temporal_invalid_input", "invalid_parameter",
])
def test_a_wrong_argument_has_the_same_code_and_status_in_every_tool(code):
    raw = {"error": "limit must be at least 1.", "error_code": code, "remediation": "Pass limit=1 or more."}

    out = normalize_error_payload(raw, operation="denoise_list_methods")

    assert out["error_code"] == "invalid_input"
    assert out["remediation"] == "Pass limit=1 or more."
    assert http_status_for_error(raw) == http_status_for_error(out) == 422  # The Web API asks before it is normalized.


def test_normalize_error_payload_promotes_domain_code_field():
    out = normalize_error_payload(
        {
            "error": "Choose exactly one volume-profile bucket control.",
            "code": "volume_profile_conflicting_bucket_controls",
            "conflicting_parameters": ["bucket_size", "bucket_points"],
        },
        operation="volume_profile_levels",
    )

    assert out["error_code"] == "volume_profile_conflicting_bucket_controls"
    assert out["conflicting_parameters"] == ["bucket_size", "bucket_points"]


def test_normalize_error_payload_adds_symbol_lookup_guidance():
    out = normalize_error_payload(
        {
            "error": "Symbol not found",
            "error_code": "symbol_not_found",
            "request_id": "req123",
        },
        operation="symbols_describe",
    )

    assert out["remediation"].startswith("Use symbols_list")
    assert out["related_tools"] == ["symbols_list"]


def test_finviz_symbol_errors_use_provider_specific_discovery_guidance():
    out = normalize_error_payload(
        {
            "error": "Symbol not found",
            "error_code": "finviz_symbol_not_found",
        },
        operation="news",
    )

    assert "standard US equity ticker" in out["remediation"]
    assert "MT5 broker suffix" in out["remediation"]
    assert out["related_tools"] == ["screener"]


def test_normalize_error_payload_preserves_specific_code_from_warnings():
    out = normalize_error_payload(
        {
            "error": "Not enough valid symbol data fetched.",
            "error_code": "insufficient_symbols",
            "warnings": [
                "Symbol NOTAREALSYM was not found in MT5.",
                "Symbol NOTAREALSYM was not found in MT5.",
            ],
            "remediation": "Increase the lookback.",
        },
        operation="correlation_matrix",
    )

    assert out["error_code"] == "insufficient_symbols"
    assert out["warnings"] == ["Symbol NOTAREALSYM was not found in MT5."]
    assert out["remediation"] == "Increase the lookback."
    assert "related_tools" not in out


def test_normalize_error_payload_classifies_generic_code_from_warnings():
    out = normalize_error_payload(
        {
            "error": "Not enough valid symbol data fetched.",
            "error_code": "tool_error",
            "warnings": ["Symbol NOTAREALSYM was not found in MT5."],
        },
        operation="correlation_matrix",
    )

    assert out["error_code"] == "symbol_not_found"
    assert out["remediation"].startswith("Use symbols_list")
    assert out["related_tools"] == ["symbols_list"]


def test_normalize_error_payload_classifies_forecast_symbol_failure():
    out = normalize_error_payload(
        {
            "error": "Symbol 'NOTAREALSYM' not found in MT5 terminal.",
            "error_code": "forecast_generate_error",
        },
        operation="forecast_generate",
    )

    assert out["error_code"] == "symbol_not_found"
    assert out["remediation"].startswith("Use symbols_list")
    assert out["related_tools"] == ["symbols_list"]


def test_normalize_error_payload_classifies_any_forecast_operation_catch_all():
    out = normalize_error_payload(
        {
            "error": "Symbol 'NOTAREALSYM' was not found in MT5.",
            "error_code": "forecast_conformal_intervals_error",
        },
        operation="forecast_conformal_intervals",
    )

    assert out["error_code"] == "symbol_not_found"
    assert out["remediation"].startswith("Use symbols_list")
    assert out["related_tools"] == ["symbols_list"]


def test_forecast_operation_catch_all_canonicalizes_reversed_date_range():
    out = normalize_error_payload(
        {
            "error": "start must be before or equal to end.",
            "error_code": "forecast_conformal_intervals_error",
        },
        operation="forecast_conformal_intervals",
    )

    assert out["error_code"] == "invalid_date_range"
    assert out["remediation"] == "Choose a start that lies before the end."


@pytest.mark.parametrize(("error", "code"), [
    ("start and end must be supplied together.", "invalid_input"),
    ("Use either start or minutes_back, not both.", "invalid_input"),
    ("params.penalty must be a positive number.", "invalid_input"),
    ("as_of must be a valid date or ISO 8601 timestamp.", "invalid_datetime"),
    ("At least 20 non-constant finite observations are required.", "tool_error"),
    ("Error detecting regimes: x must be 1-dimensional", "tool_error"),
])
def test_an_error_without_a_code_gets_one_if_it_blames_an_argument(error, code):
    out = normalize_error_payload({"error": error}, default_code="tool_error", operation="any_tool")

    assert out["error_code"] == code
    assert out["remediation"].startswith("Retry") is (code == "tool_error")


def test_the_code_of_a_tool_counts_more_than_its_text():
    out = normalize_error_payload({"error": "volume must be >= 0.01", "error_code": "volume_limit_exceeded"})

    assert out["error_code"] == "volume_limit_exceeded"


def test_normalize_error_payload_does_not_override_dependency_code():
    out = normalize_error_payload(
        build_error_payload(
            "finviz: symbol XYZ not found in screener",
            code="dependency_missing",
            operation="news_fetch",
            details={"provider": "finviz"},
        )
    )

    assert out["error_code"] == "dependency_missing"
    assert "optional dependency group" in out["remediation"]


def test_a_reversed_period_gets_its_own_advice_and_names_each_detail_once():
    error = "Error detecting regimes: start must be before or equal to end."
    out = normalize_error_payload(
        {"error": error, "error_code": "tool_error", "details": [error, error], "remediation": "Run forecast_list_methods."},
        operation="regime_detect",
    )

    assert (out["error"], out["error_code"], out["details"]) == (error, "invalid_date_range", [error])
    assert out["remediation"] == "Choose a start that lies before the end."


def test_normalize_error_payload_preserves_malformed_datetime_diagnosis():
    out = normalize_error_payload(
        {
            "error": "Could not parse historical datetime bound(s): start='bad'.",
            "error_code": "invalid_datetime",
            "details": {
                "invalid_fields": [{"field": "start", "value": "bad"}]
            },
        },
        operation="correlation_matrix",
    )

    assert out["error_code"] == "invalid_datetime"
    assert "start='bad'" in out["error"]
    assert out["details"]["invalid_fields"][0]["field"] == "start"
    assert "ISO 8601" in out["remediation"]


def test_normalize_error_payload_preserves_guidance_for_canonical_invalid_date():
    out = normalize_error_payload(
        {
            "error": "Could not parse date 'bad'.",
            "error_code": "data_fetch_candles_invalid_date",
            "remediation": "Use an ISO 8601 date such as 2026-08-03.",
            "documentation": "docs/CLI.md",
        },
        operation="data_fetch_candles",
    )

    assert out["error_code"] == "invalid_datetime"
    assert out["remediation"] == "Use an ISO 8601 date such as 2026-08-03."
    assert out["documentation"] == "docs/CLI.md"


@pytest.mark.parametrize(("error", "code", "expected"), [
    ("Symbol 'NOPE' was not found in MT5. Use symbols_list.", "history_unavailable", "symbol_not_found"),
    ("Failed to connect to MetaTrader5. Ensure MT5 terminal is running.", None, "mt5_connection_error"),
    ("Failed to connect to MetaTrader5. Ensure MT5 terminal is running.", "tool_execution_error", "mt5_connection_error"),
    ("The order was sent. Failed to connect to MetaTrader5.", "protection_not_verified", "protection_not_verified"),
    ("The terminal still loads bars.", "history_unavailable", "history_unavailable"),
    ("No data is available for EURUSD H1 in the requested range.", "history_unavailable", "no_data"),
    ("Barrier backtest failed: No data is available for EURUSD H1.", "forecast_barrier_backtest_error", "no_data"),
    ("start datetime 2099-01-01T00:00:00Z is in the future; no historical data is available.", "invalid_input", "future_date_range"),
    ("as_of must not be in the future", "tool_error", "future_date_range"),
    ("start must be before or equal to end.", "invalid_input", "invalid_date_range"),
    ("No data is available yet for EURUSD H1 in the requested range.", "history_unavailable", "stale_data"),
])
def test_the_text_names_the_cause_that_the_code_leaves_open(error, code, expected):
    assert normalize_error_payload({"error": error, "error_code": code})["error_code"] == expected


CLOCK = "it cannot be right that MT5 keeps UTC"
LOOK = "Look at trade_get_open before you send it again."


@pytest.mark.parametrize("failed", [
    build_error_payload(f"The order may be out ({CLOCK}).", code="order_send_ambiguous", remediation=LOOK),
    {"error": f"The stop is not checked: {CLOCK}.", "error_code": "stop_unclear", "order_sent": True, "remediation": LOOK},
])
def test_an_order_that_may_be_out_keeps_its_code_and_its_advice(failed):
    """The advice to correct a clock took the place of the one to look before the order is sent again."""
    assert failed["error_code"] in ("order_send_ambiguous", "stop_unclear")
    answer = normalize_error_payload(failed, operation="trade_place")
    assert (answer["error_code"], answer["remediation"]) == (failed["error_code"], LOOK)


@pytest.mark.parametrize("build", [
    lambda error, **advice: normalize_error_payload(build_error_payload("?", **advice) | {"error": error}),
    build_error_payload,
])
def test_the_advice_belongs_to_the_code(build):
    """A period without bars was told to increase the lookback, or to use forecast_list_methods."""
    advice = {"code": "insufficient_data", "operation": "labels_triple_barrier", "remediation": "Increase the lookback."}
    answer = build("No data is available for EURUSD H1 in the requested range.", **advice)
    assert answer["error_code"] == "no_data" and answer["remediation"].startswith("Choose a period")
