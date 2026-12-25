from __future__ import annotations

import pandas as pd
import pytest

from mtdata.core import denoise as denoise_core
from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.core.data import data_fetch_candles
from mtdata.utils.denoise import denoise_series


def _raw_list_methods():
    raw = denoise_core.denoise_list_methods
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__
    return raw


def test_the_list_shows_more_with_more_detail():
    answers = {detail: _raw_list_methods()(detail=detail) for detail in ("compact", "standard", "full")}
    rows = {detail: {row["method"]: row for row in answer["methods"]} for detail, answer in answers.items()}
    for answer in answers.values():
        assert answer["row_key"] == "methods" and answer["count"] == len(answer["methods"]) == answer["pagination"]["total"]
        assert all(list(row) == answer["columns"] for row in answer["methods"])
    assert rows["compact"]["ema"] == {"method": "ema", "available": True, "causality": ["causal", "zero_phase"]}
    assert rows["standard"]["ema"]["params"] == [{"name": "span", "default": 10}, {"name": "alpha", "default": None}]
    assert rows["standard"]["tv"]["requires"] == "scikit-image"
    assert rows["full"]["ema"]["params"][0]["description"].startswith("Length in bars.")


def test_an_answer_about_one_filter_says_everything_once():
    """The way it treats later bars was there five times, and no setting had a meaning."""
    ema = denoise_core.denoise_describe(method="ema", json=True)["method"]
    assert list(ema) == ["method", "description", "causality", "causality_note", "params"]
    assert ema["causality"] == ["causal", "zero_phase"] and "causal uses only earlier bars" in ema["causality_note"]
    wavelet = denoise_core.denoise_describe(method="wavelet", json=True)["method"]
    assert wavelet["causality"] == ["zero_phase"] and "Not for live signals" in wavelet["causality_note"]
    assert wavelet["requires"] == "PyWavelets"


def test_denoise_list_methods_compact_reports_hidden_catalog_hint(monkeypatch):
    rows = [{"method": f"m{idx}", "available": True} for idx in range(35)]
    monkeypatch.setattr(denoise_core, "_denoise_methods", lambda available_only=False: rows)

    result = _raw_list_methods()()

    assert result["count"] == 30
    assert not {"total", "limit", "has_more", "methods_hidden"} & result.keys()
    assert result["pagination"] == {
        "total": 35,
        "returned": 30,
        "offset": 0,
        "limit": 30,
        "has_more": True,
        "more_available": 5,
    }
    assert result["list_all_hint"] == "Pass offset=30 to continue listing methods."


def test_denoise_list_methods_consumes_reported_next_offset(monkeypatch):
    rows = [{"method": f"m{idx}", "available": True} for idx in range(35)]
    monkeypatch.setattr(denoise_core, "_denoise_methods", lambda available_only=False: rows)

    first_page = shape_public_tool_output(
        _raw_list_methods()(limit=30),
        tool_name="denoise_list_methods",
        detail="compact",
    )
    second_page = _raw_list_methods()(
        limit=30,
        offset=first_page["pagination"]["next_offset"],
    )

    assert first_page["pagination"]["next_offset"] == 30
    assert second_page["pagination"] == {
        "total": 35,
        "returned": 5,
        "offset": 30,
        "limit": 30,
        "has_more": False,
        "more_available": 0,
    }
    assert [row["method"] for row in second_page["methods"]] == [
        "m30",
        "m31",
        "m32",
        "m33",
        "m34",
    ]


def test_denoise_list_methods_filters_for_causal_available_core_only(monkeypatch):
    rows = [
        {
            "method": "ema",
            "available": True,
            "requires": "",
            "causality": ["causal", "zero_phase"],
        },
        {
            "method": "wavelet",
            "available": True,
            "requires": "PyWavelets",
            "causality": ["zero_phase"],
        },
        {
            "method": "emd",
            "available": False,
            "requires": "EMD-signal",
            "causality": ["zero_phase"],
        },
    ]
    monkeypatch.setattr(
        denoise_core,
        "_denoise_methods",
        lambda available_only=False: [row for row in rows if row["available"]]
        if available_only
        else rows,
    )

    result = _raw_list_methods()(available_only=True, causality="causal", core_only=True)

    assert result["count"] == 1
    assert result["pagination"]["total"] == 1
    assert result["available_only"] is True
    assert result["causality"] == "causal"
    assert result["core_only"] is True
    assert result["methods"][0]["method"] == "ema"


@pytest.mark.parametrize(("name", "instead"), [
    ("eemd", "emd"), ("ceemdan", "emd"), ("vmd", "butterworth or hp"), ("lms", "kalman"), ("rls", "kalman"),
    ("preaverage", "ema or the indicator wma"),
])
def test_a_removed_filter_names_its_replacement(name, instead):
    said = f"The filter {name} was removed; use {instead}."
    assert denoise_core.denoise_describe(method=name.upper(), json=True)["error"] == said
    for denoise in (name, {"method": name, "causality": "zero_phase"}):
        assert said in data_fetch_candles(symbol="EURUSD", denoise=denoise, json=True)["error"]
    with pytest.raises(ValueError, match=said):
        denoise_series(pd.Series([1.0, 2.0, 4.0]), name)
