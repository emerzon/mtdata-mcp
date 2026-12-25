import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise.api import (
    apply_denoise,
    denoise_series,
    get_denoise_methods_data,
    normalize_denoise_spec,
)
from mtdata.utils.denoise.base import DenoiseExecutionError, DenoiseParameterError
from mtdata.utils.denoise.filters import decomposition


def test_short_emd_output_cannot_broadcast_into_a_full_residual(monkeypatch):
    class ShortEMD:
        def emd(self, values, max_imf):
            return np.ones((2, 1))

    monkeypatch.setattr(decomposition, "_EMD", ShortEMD)
    series = pd.Series(np.arange(8.))
    with pytest.raises(DenoiseExecutionError, match="dimensions"):
        decomposition._denoise_emd_series(series, series.to_numpy(), {}, "zero_phase")


@pytest.mark.parametrize("params", [
    {"keep_imfs": [0, 0]}, {"drop_imfs": [False]}, {"keep_imfs": [1, "bad"]},
    {"keep_imfs": "1, 2.1"}, {"drop_imfs": []}, {"keep_imfs": 0, "drop_imfs": 1},
])
def test_mode_selection_rejects_ambiguous_or_lossy_parameters(params):
    with pytest.raises(DenoiseParameterError):
        normalize_denoise_spec({"method": "emd", "params": params, "causality": "zero_phase"})


def test_emd_relative_indices_resolve_against_actual_output_count(monkeypatch):
    class TwoModes:
        def emd(self, values, max_imf):
            return np.array([values * 0.25, values * 0.75])

    monkeypatch.setattr(decomposition, "_EMD", TwoModes)
    series = pd.Series(np.arange(8.))
    spec = normalize_denoise_spec({"method": "emd", "keep_imfs": "-1", "causality": "zero_phase"})
    assert normalize_denoise_spec(spec) == spec
    actual = decomposition._denoise_emd_series(series, series.to_numpy(), spec["params"], "zero_phase")
    np.testing.assert_allclose(actual, series * 0.75)
    for selection in ([1, -1], [2], [-3]):
        with pytest.raises(DenoiseExecutionError, match="distinct modes"):
            decomposition._denoise_emd_series(series, series.to_numpy(), {"keep_imfs": selection}, "zero_phase")


@pytest.mark.parametrize("components", [2, 0.8])
@pytest.mark.parametrize("exponent", [-900, 900])
def test_ssa_energy_and_rank_are_invariant_to_observation_scale(components, exponent):
    values = np.random.default_rng(32).normal(size=80)
    reference = decomposition._ssa_denoise(values, 12, components)
    assert not np.allclose(reference, values)
    with np.errstate(over="raise", invalid="raise"):
        actual = decomposition._ssa_denoise(np.ldexp(values, exponent), 12, components)
    np.testing.assert_allclose(np.ldexp(actual, -exponent), reference)


def test_series_and_frame_use_the_advertised_ssa_defaults():
    frame = pd.DataFrame({"close": np.random.default_rng(19).normal(size=90)})
    methods = {row["method"]: row for row in get_denoise_methods_data()["methods"]}
    params = {p["name"]: p["default"] for p in methods["ssa"]["params"]}
    expected = denoise_series(frame.close, "ssa", params, "zero_phase")
    actual = denoise_series(frame.close, "ssa", causality="zero_phase")
    apply_denoise(frame, {"method": "ssa", "causality": "zero_phase"})
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(frame.close_dn, expected)
    period = next(p for p in methods["stl"]["params"] if p["name"] == "period")
    assert period["required"] and period["minimum"] == 2


@pytest.mark.parametrize("method", ["wavelet", "wavelet_packet"])
@pytest.mark.parametrize("mode", ["soft", "garrote"])
@pytest.mark.parametrize("threshold", [0, "auto"])
def test_zero_wavelet_shrinkage_is_identity_for_sparse_coefficients(method, mode, threshold):
    pytest.importorskip("pywt")
    values = pd.Series([0.] * 63 + [4., 4.])
    params = {"wavelet": "haar", "mode": mode, "threshold": threshold}
    with np.errstate(invalid="raise"):
        filtered = denoise_series(values, method, params, "zero_phase")
    np.testing.assert_array_equal(filtered, values)


def test_packet_auto_threshold_is_relative_even_for_tiny_prices():
    pytest.importorskip("pywt")
    values = pd.Series(np.random.default_rng(7).normal(size=128).cumsum())
    result = denoise_series(values, "wavelet_packet", causality="zero_phase")
    small = denoise_series(values * 1e-50, "wavelet_packet", causality="zero_phase")
    np.testing.assert_allclose(small / 1e-50, result, atol=1e-12)


@pytest.mark.parametrize("method", ["wavelet", "wavelet_packet"])
@pytest.mark.parametrize("length", [63, 65])
def test_wavelet_reconstruction_cannot_pad_or_truncate_unexpected_results(monkeypatch, method, length):
    pywt = pytest.importorskip("pywt")
    values = pd.Series(np.random.default_rng(1).normal(size=65))
    assert len(denoise_series(values, method, causality="zero_phase")) == 65
    target, name = (pywt, "waverec") if method == "wavelet" else (pywt.WaveletPacket, "reconstruct")
    monkeypatch.setattr(target, name, lambda *args, **kwargs: np.ones(length))
    with pytest.raises(DenoiseExecutionError, match="input length"):
        denoise_series(values.iloc[:64], method, causality="zero_phase")


@pytest.mark.parametrize("method", ["wavelet", "wavelet_packet"])
def test_explicit_wavelet_level_must_have_interior_coefficients(method, monkeypatch):
    pywt = pytest.importorskip("pywt")
    # db4 has length 8, so level 3 needs at least (8 - 1) * 2**3 samples.
    values = pd.Series(np.arange(56.))
    assert len(denoise_series(values, method, {"level": 3}, "zero_phase")) == 56
    name = "WaveletPacket" if method == "wavelet_packet" else "wavedec"
    monkeypatch.setattr(pywt, name, lambda *a, **kw: pytest.fail("unsupported decomposition"))
    with pytest.raises(DenoiseParameterError, match="level <= 2"):
        denoise_series(values.iloc[:-1], method, {"level": 3}, "zero_phase")


def test_packet_tree_budget_is_exposed_and_enforced_before_execution():
    methods = {m["method"]: m for m in get_denoise_methods_data()["methods"]}
    level = next(p for p in methods["wavelet_packet"]["params"] if p["name"] == "level")
    with pytest.raises(DenoiseParameterError, match="level"):
        normalize_denoise_spec({
            "method": "wavelet_packet", "causality": "zero_phase",
            "params": {"level": level["maximum"] + 1},
        })


def test_ssa_workspace_is_checked_before_anything_is_allocated(monkeypatch):
    monkeypatch.setattr(decomposition, "_truncated_svd", lambda *a, **kw: pytest.fail("unexpected allocation"))
    monkeypatch.setattr(np.linalg, "svd", lambda *a, **kw: pytest.fail("unexpected dense fallback"))
    frame = pd.DataFrame({"close": np.arange(8000, dtype=float)})
    spec = {"method": "ssa", "params": {"window": 4000}, "causality": "zero_phase"}
    with pytest.raises(DenoiseParameterError, match="workspace"):
        apply_denoise(frame, spec)
    assert list(frame.columns) == ["close"]
    with pytest.raises(DenoiseParameterError, match="workspace"):
        denoise_series(frame.close, "ssa", spec["params"], "zero_phase")
