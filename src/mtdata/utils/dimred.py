"""Turn many inputs of a forecast into a few, with scikit-learn."""

from functools import partial
from importlib import import_module
from typing import Any, Dict, NamedTuple, Optional, Tuple

import pandas as pd

_COUNT = "Number of new features."


class _Method(NamedTuple):
    description: str
    estimator: str  # module and class in scikit-learn
    settings: Dict[str, Tuple[Any, str]]  # name: (default, meaning)


# Reductions made forecasts neither better nor worse than all 12 features did: errors of 0.32 to 0.37 against 0.35 for
# volume on 7 markets, each give or take 0.03.
_METHODS = {
    "pca": _Method("New features that hold as much of the movement as possible (principal components).", "decomposition.PCA", {
        "n_components": (0.95, "Number of new features, or the share of the movement that they hold together, such as 0.95."),
    }),
    "svd": _Method("Like pca, for a fixed number of new features (truncated SVD).", "decomposition.TruncatedSVD", {
        "n_components": (2, _COUNT),
    }),
    "spca": _Method("Like pca, but each new feature uses only some of the old ones (sparse PCA).", "decomposition.SparsePCA", {
        "n_components": (2, _COUNT), "alpha": (1.0, "Higher values use fewer of the old features."),
    }),
    "kpca": _Method("Like pca, for curved relations between the features (kernel PCA).", "decomposition.KernelPCA", {
        "n_components": (2, _COUNT), "kernel": ("rbf", "rbf, poly, sigmoid, cosine or linear."),
        "gamma": (None, "Reach of rbf, poly and sigmoid: higher is shorter. Default: 1 / number of features."),
        "degree": (3, "Power of poly."), "coef0": (1.0, "Constant of poly and sigmoid."),
    }),
    "isomap": _Method("Distances along a curved surface through neighbouring rows (Isomap).", "manifold.Isomap", {
        "n_components": (2, _COUNT), "n_neighbors": (5, "Rows that count as neighbours."),
    }),
    "selectkbest": _Method(
        "Keeps the features that say most about the target (mutual information).", "feature_selection.SelectKBest",
        {"k": (5, "Number of features to keep.")},
    ),
}


def dimred_settings(method: Any, params: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """The name of a method and all its settings. Raises ValueError if it does not exist or does not know one."""
    name = str(method).strip().lower()
    if name not in _METHODS:
        raise ValueError(f"The dimred method {method!r} does not exist. Use {', '.join(_METHODS)}.")
    known = _METHODS[name].settings
    if unknown := [key for key in params or {} if key not in known]:
        raise ValueError(f"The dimred method {name} has no setting {unknown[0]!r}. It takes {', '.join(known)}.")
    return name, {**{key: default for key, (default, _meaning) in known.items()}, **(params or {})}


def fit_reducer(
    method: Any, params: Optional[Dict[str, Any]], features: pd.DataFrame, target: pd.Series,
) -> Tuple[Any, Dict[str, Any]]:
    """Learn a reduction from complete rows. Returns what transforms such rows, and the settings.

    All features count in units of their usual deviation. In their own units, one that counts ticks in thousands was
    the whole first component, and the next largest the second.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    name, settings = dimred_settings(method, params)
    module, estimator = _METHODS[name].estimator.split(".")
    options = dict(settings)
    if name == "selectkbest":
        from sklearn.feature_selection import mutual_info_regression

        options["score_func"] = partial(mutual_info_regression, random_state=0)
    elif name in ("svd", "spca"):
        options["random_state"] = 0
    model = getattr(import_module(f"sklearn.{module}"), estimator)(**options)
    reducer = make_pipeline(StandardScaler(), model).set_output(transform="pandas")
    try:
        reducer.fit(features, target)
    except ValueError as exc:
        raise ValueError(f"The dimred method {name} cannot use these settings or features: {exc}") from exc
    if not len(reducer.get_feature_names_out()):
        raise ValueError(f"The dimred method {name} keeps no feature with {settings}.")
    return reducer, settings


def list_dimred_methods() -> Dict[str, Dict[str, Any]]:
    """The methods with their settings, for the Web API."""
    return {
        name: {
            "available": True, "description": method.description,
            "params": [
                {"name": key, "default": default, "description": meaning}
                for key, (default, meaning) in method.settings.items()
            ],
        }
        for name, method in _METHODS.items()
    }
