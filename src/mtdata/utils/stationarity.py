"""Validation and inference shared by stationarity test backends."""

from typing import Any

from .coercion import exact_integer, finite_real, round_significant

# The p-values of KPSS come from a table. At its ends, they are only bounds.
_KPSS_BOUNDS = {0.01: "<0.01", 0.1: ">0.1"}


def kpss_is_stationary(
    *,
    p_value: float,
    statistic: float,
    critical_values: Any,
    alpha: float,
) -> bool | None:
    """KPSS rejects stationarity at p <= alpha; a censored p may be inconclusive."""
    p = finite_real(p_value)
    stat = finite_real(statistic)
    if p is None or not 0 <= p <= 1 or stat is None or stat < 0:
        return None
    labels = {0.01: "1%", 0.025: "2.5%", 0.05: "5%", 0.1: "10%"}
    if isinstance(critical_values, dict) and alpha in labels:
        critical = finite_real(critical_values.get(labels[alpha]))
        if critical is not None and critical > 0:
            return stat < critical
    if p == 0.01:
        return False if p <= alpha else None
    if p == 0.1:
        return True if p >= alpha else None
    return p > alpha


def _verified_counts(test: str, samples: Any, lags: Any, observations: int) -> tuple[int | None, int | None]:
    try:
        n, lag = exact_integer(samples), exact_integer(lags)
    except ValueError:
        return None, None
    # ADF loses the first difference and lagged rows. PP's bandwidth and
    # KPSS's long-run variance lags do not remove observations from the fit.
    expected = {"adf": observations - lag - 1, "pp": observations - 1, "kpss": observations}
    if n != expected.get(test) or n <= 0 or not 0 <= lag < n:
        return None, None
    return n, lag


def _p_value_bound(test: str, p: float | None) -> str | None:
    """What is known if the table behind the p-value ends before the statistic. No p-value is exactly 0."""
    if test == "kpss":
        return _KPSS_BOUNDS.get(p)
    return "<0.0001" if p == 0 else None


def stationarity_result(
    test: str, statistic: Any, p_value: Any, samples: int, alpha: float,
    *, lags: int, observations: int, critical_values: Any = None,
) -> dict[str, Any]:
    """Keep invalid estimates out of both the vote and numeric output."""
    stat = finite_real(statistic)
    if test == "kpss" and stat is not None and stat < 0:
        stat = None
    p = finite_real(p_value)
    samples, lags = _verified_counts(test, samples, lags, observations)
    if p is not None and not 0 <= p <= 1:
        p = None
    vote = None
    if stat is None or p is None or samples is None:
        status = "invalid_result"
    elif samples < 20:
        status = "insufficient_sample"
    elif test == "kpss":
        vote = kpss_is_stationary(p_value=p, statistic=stat, critical_values=critical_values, alpha=alpha)
        status = "ok" if vote is not None else "inconclusive_p_value_bound"
    else:
        vote = p < alpha
        status = "ok"
    return {
        "test": test,
        "statistic": round(stat, 6) if stat is not None else None,
        "p_value": round_significant(p, 3) if p is not None else None,
        **({"p_value_bound": bound} if (bound := _p_value_bound(test, p)) else {}),
        "samples": samples,
        "lags": lags,
        "stationary": vote,
        "status": status,
        "null_hypothesis": "stationary" if test == "kpss" else "unit_root",
    }
