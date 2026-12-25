"""Reductions of many features to a few."""

import numpy as np
import pandas as pd
import pytest

from mtdata.shared.schema import DimensionalityReductionSpec
from mtdata.utils.dimred import dimred_settings, fit_reducer, list_dimred_methods

METHODS = list(list_dimred_methods())


@pytest.fixture
def features():
    rng = np.random.default_rng(5)
    slow, fast = rng.normal(size=(2, 300))
    return pd.DataFrame({
        "ticks": 3000 + 900 * slow, "rsi_14": 50 + 10 * (slow + 0.3 * rng.normal(size=300)), "roc_3": fast,
        "macd": 1e-4 * (fast + 0.3 * rng.normal(size=300)), "noise": 1e6 * rng.normal(size=300),
    })


@pytest.fixture
def target(features):
    return 1.1 + 1e-3 * features["roc_3"] ** 2 + 1e-7 * features["ticks"]


@pytest.mark.parametrize("method", METHODS)
def test_units_do_not_matter_and_equal_input_gives_equal_output(features, target, method):
    """With raw units, the first component was the number of ticks, the second one was rsi, and macd never counted."""
    reducer, settings = fit_reducer(method, None, features, target)
    result = reducer.transform(features)
    other_units = features * [1e-3, 1, 1e4, 1e6, 1e-9] + [5, 0, 0, 0, 0]
    again = fit_reducer(method, settings, other_units, target)[0].transform(other_units)
    np.testing.assert_allclose(np.abs(again), np.abs(result), atol=1e-6)
    # New rows count like the same ones of the past.
    np.testing.assert_allclose(reducer.transform(features.iloc[[7, 9]]), result.iloc[[7, 9]], atol=1e-6)


def test_pca_keeps_a_share_of_the_movement(features, target):
    """Five features are two movements and noise here."""
    sizes = {n: fit_reducer("pca", {"n_components": n}, features, target)[0].transform(features).shape[1] for n in (1, 3, 0.5, 0.95, 0.999)}
    assert sizes == {1: 1, 3: 3, 0.5: 2, 0.95: 3, 0.999: 5}
    assert dimred_settings("PCA") == ("pca", {"n_components": 0.95})


def test_selectkbest_keeps_what_says_something_about_the_target(features, target):
    """It kept the features with the largest numbers. The target depends on roc_3 squared, and macd follows roc_3."""
    kept = fit_reducer("selectkbest", {"k": 2}, features, target)[0].transform(features)
    assert list(kept) == ["roc_3", "macd"]


@pytest.mark.parametrize(("method", "params", "problem"), [
    ("tsne", {}, "does not exist. Use pca, svd, spca, kpca, isomap, selectkbest"), ("umap", {}, "does not exist"),
    ("pca", {"whiten": True}, "pca has no setting 'whiten'. It takes n_components"),
    ("kpca", {"n_component": 3}, "kpca has no setting 'n_component'. It takes n_components, kernel"),
])
def test_unknown_methods_and_settings_are_refused(method, params, problem):
    """whiten and n_component were accepted and did nothing."""
    with pytest.raises(ValueError, match=problem):
        dimred_settings(method, params)
    with pytest.raises(ValueError, match=problem):
        DimensionalityReductionSpec(method=method, params=params)


@pytest.mark.parametrize(("method", "params"), [
    ("pca", {"n_components": 9}), ("pca", {"n_components": -1}), ("pca", {"n_components": "many"}),
    ("selectkbest", {"k": 0}), ("selectkbest", {"k": "bad"}), ("kpca", {"kernel": "magic"}),
])
def test_impossible_values_are_refused(features, target, method, params):
    with pytest.raises(ValueError, match=f"The dimred method {method}"):
        fit_reducer(method, params, features, target)


def test_every_setting_is_explained():
    for method in list_dimred_methods().values():
        assert method["available"] and method["description"].endswith(".")
        assert method["params"] and all(setting["description"].endswith(".") for setting in method["params"])
