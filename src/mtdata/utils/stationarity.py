"""Validation and inference shared by stationarity test backends."""

from typing import Any

from .coercion import coerce_finite_float


def kpss_is_stationary(
    *,
    p_value: float,
    statistic: float,
    critical_values: Any,
    alpha: float,
    bound_warning: str | None = None,
) -> bool | None:
    """KPSS rejects stationarity at p <= alpha; a censored p may be inconclusive."""
    p = coerce_finite_float(p_value)
    stat = coerce_finite_float(statistic)
    if p is None or not 0 <= p <= 1 or stat is None:
        return None
    labels = {0.01: "1%", 0.025: "2.5%", 0.05: "5%", 0.1: "10%"}
    if isinstance(critical_values, dict) and alpha in labels:
        critical = coerce_finite_float(critical_values.get(labels[alpha]))
        if critical is not None:
            return stat < critical
    warning_low = str(bound_warning or "").lower()
    if "smaller than the reported" in warning_low:
        return False if p <= alpha else None
    if "greater than the reported" in warning_low:
        return True if p >= alpha else None
    return p > alpha


def stationarity_result(
    test: str, statistic: Any, p_value: Any, samples: int, alpha: float,
    *, critical_values: Any = None, bound_warning: str | None = None,
) -> dict[str, Any]:
    """Keep invalid estimates out of both the vote and numeric output."""
    stat = coerce_finite_float(statistic)
    p = coerce_finite_float(p_value)
    if p is not None and not 0 <= p <= 1:
        p = None
    vote = None
    if stat is None or p is None:
        status = "invalid_result"
    elif samples < 20:
        status = "insufficient_sample"
    elif test == "kpss":
        vote = kpss_is_stationary(
            p_value=p, statistic=stat, critical_values=critical_values,
            alpha=alpha, bound_warning=bound_warning,
        )
        status = "ok" if vote is not None else "inconclusive_p_value_bound"
    else:
        vote = p < alpha
        status = "ok"
    return {
        "test": test,
        "statistic": round(stat, 6) if stat is not None else None,
        "p_value": p,
        "samples": samples,
        "stationary": vote,
        "status": status,
        "null_hypothesis": "stationary" if test == "kpss" else "unit_root",
    }
