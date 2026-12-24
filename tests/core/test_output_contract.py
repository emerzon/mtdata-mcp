from unittest.mock import patch

import pytest

from mtdata.shared.output_contract import (
    _coerce_json_flag,
    _coerce_optional_verbose_flag,
    apply_output_verbosity,
    ensure_common_meta,
    normalize_output_detail,
    normalize_output_verbosity_detail,
    resolve_output_contract,
)


def test_normalize_output_detail_preserves_summary_and_standard() -> None:
    assert normalize_output_detail(" Summary ") == "summary"
    assert normalize_output_detail(" Standard ") == "standard"


def test_normalize_output_detail_rejects_removed_summary_only_alias() -> None:
    with pytest.raises(ValueError, match="Invalid detail"):
        normalize_output_detail(" Summary_Only ")


def test_normalize_output_detail_normalizes_custom_alias_mapping_keys_and_values() -> None:
    assert (
        normalize_output_detail(
            " brief ",
            aliases={" Brief ": " Summary "},
        )
        == "summary"
    )


def test_normalize_output_verbosity_detail_is_strict_compact_or_full() -> None:
    assert normalize_output_verbosity_detail(" summary ") == "compact"
    assert normalize_output_verbosity_detail(" standard ") == "compact"
    assert normalize_output_verbosity_detail(" FULL ") == "full"


def test_resolve_output_contract_tracks_full_detail_only() -> None:
    assert resolve_output_contract({"detail": " summary "}).verbose is False
    assert resolve_output_contract({"detail": " full "}).verbose is True


def test_resolve_output_contract_maps_full_detail_to_full_state() -> None:
    state = resolve_output_contract({"detail": "full"})

    assert state.detail == "full"
    assert state.shape_detail == "full"
    assert state.verbose is True


def test_resolve_output_contract_preserves_summary_detail() -> None:
    state = resolve_output_contract(
        {"detail": " summary "},
    )

    assert state.detail == "summary"
    assert state.shape_detail == "compact"
    assert state.verbose is False


def test_optional_verbose_flag_accepts_numpy_bool() -> None:
    np = pytest.importorskip("numpy")

    assert _coerce_optional_verbose_flag(np.bool_(True)) is True


def test_verbose_and_json_flags_reject_unrecognized_strings() -> None:
    assert _coerce_optional_verbose_flag("hello") is None
    assert _coerce_optional_verbose_flag("auto") is None
    assert _coerce_optional_verbose_flag("2") is None
    assert _coerce_json_flag("foo") is False
    assert _coerce_json_flag("auto") is False
    assert _coerce_json_flag("true") is True
    assert _coerce_json_flag("false") is False
    assert _coerce_optional_verbose_flag("false") is False
    assert _coerce_optional_verbose_flag("true") is True


def test_resolve_output_contract_prefers_explicit_verbose_when_detail_is_none() -> None:
    state = resolve_output_contract(
        {"detail": "summary"},
        detail=None,
        verbose=True,
    )

    assert state.detail == "full"
    assert state.shape_detail == "full"
    assert state.verbose is True


def test_ensure_common_meta_adds_tool_and_runtime_timezone() -> None:
    timezone_meta = {"used": {"tz": "UTC"}}
    with patch(
        "mtdata.shared.output_contract.build_runtime_timezone_meta",
        return_value=timezone_meta,
    ):
        out = ensure_common_meta({"success": True}, tool_name="market_ticker")

    assert out["meta"]["tool"] == "market_ticker"
    assert out["meta"]["runtime"]["timezone"] == timezone_meta


def test_ensure_common_meta_preserves_existing_tool_and_timezone() -> None:
    existing_timezone = {"client": {"tz": "US/Central"}}
    with patch("mtdata.shared.output_contract.build_runtime_timezone_meta") as build_meta:
        out = ensure_common_meta(
            {
                "meta": {
                    "tool": "existing_tool",
                    "runtime": {"timezone": existing_timezone},
                }
            },
            tool_name="market_ticker",
        )

    build_meta.assert_not_called()
    assert out["meta"]["tool"] == "existing_tool"
    assert out["meta"]["runtime"]["timezone"] == existing_timezone


def test_compact_output_reuses_unchanged_collection_branches() -> None:
    rows = [{"time": 1, "close": 1.25}]
    payload = {
        "success": True,
        "data": rows,
        "meta": {"diagnostics": {"latency_ms": 1.0}},
    }

    out = apply_output_verbosity(payload, detail="compact")

    assert out is not payload
    assert out["data"] is rows
    assert "meta" not in out
    assert "meta" in payload


def test_compact_output_copies_only_nested_branches_that_change() -> None:
    unchanged_row = {"time": 1, "close": 1.25}
    changed_row = {"time": 2, "close": 1.26, "debug": {"source": "test"}}
    rows = [unchanged_row, changed_row]

    out = apply_output_verbosity({"data": rows}, detail="compact")

    assert out["data"] is not rows
    assert out["data"][0] is unchanged_row
    assert out["data"][1] is not changed_row
    assert "debug" not in out["data"][1]
    assert "debug" in changed_row
