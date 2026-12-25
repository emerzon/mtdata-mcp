"""Tests for src/mtdata/forecast/forecast_validation.py"""

import numpy as np
import pandas as pd
import pytest

import mtdata.forecast.forecast_validation as fv


class TestCanonicalizeForecastMethods:
    def test_case_insensitive_canonical_names_and_duplicate_rejection(self):
        canonical, error = fv.canonicalize_forecast_methods(
            ["NAIVE", "Drift"],
            valid_methods=["naive", "drift", "theta"],
        )
        assert error is None
        assert canonical == ["naive", "drift"]

        _canonical, duplicate = fv.canonicalize_forecast_methods(
            ["naive", "NAIVE"],
            valid_methods=["naive", "drift"],
        )
        assert duplicate is not None
        assert duplicate["error_code"] == "duplicate_method"
        assert "naive" in duplicate["error"]

    def test_unknown_methods_can_be_lowercased_without_registry(self):
        canonical, error = fv.canonicalize_forecast_methods(
            ["EWMA", "Parkinson"],
            require_known=False,
        )
        assert error is None
        assert canonical == ["ewma", "parkinson"]


class TestSuggestForecastMethods:
    def test_no_spurious_cross_family_suggestion(self):
        valid = ['theta', 'drift', 'seasonal_naive', 'analog', 'sf_constantmodel', 'sf_autoarima']
        assert fv.suggest_forecast_methods('nonexistent_method', valid) == []

    def test_unrelated_invalid_method_does_not_suggest_nan_model(self):
        valid = ["theta", "seasonal_naive", "sf_nanmodel"]

        assert fv.suggest_forecast_methods("not_a_model", valid) == []

    def test_close_typo_is_suggested(self):
        valid = ['theta', 'drift', 'seasonal_naive', 'analog']
        assert 'drift' in fv.suggest_forecast_methods('drft', valid)
        assert 'analog' in fv.suggest_forecast_methods('analg', valid)


@pytest.mark.parametrize("values", [
    np.array([1.5, 2.0]), np.array([1, 2]), pd.Series([1.5, 2.0]), pd.Series([1, 2], dtype="Int64"), [1.5, 2], np.array([1, 2.5], dtype=object),
])
def test_numbers_are_read_from_any_kind_of_column(values):
    read = fv.finite_forecast_array(values, (2,))
    assert read.dtype == float
    assert read.tolist() == [float(value) for value in values]


@pytest.mark.parametrize("values", [
    np.array([1.0, np.nan]), np.array([1.0, np.inf]), pd.Series([1, None], dtype="Int64"), np.ma.array([1.0, 2.0], mask=[False, True]),
    np.array([True, False]), pd.Series([True, False]), [1.0, True], np.array([1.0, True], dtype=object), pd.Series(["a", "b"]),
    np.ones(3), np.ones((2, 1)), pd.to_datetime(pd.Series([1, 2])), None,
])
def test_flags_gaps_and_wrong_shapes_are_no_numbers(values):
    assert fv.finite_forecast_array(values, (2,)) is None
