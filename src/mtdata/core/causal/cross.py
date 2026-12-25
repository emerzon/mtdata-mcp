"""cross_correlation: whether one of two markets moves before the other."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mtdata.analytics.comovement import (
    CONFIDENCE,
    LEVELS,
    LaggedCorrelation,
    beside_own_past,
    correlations_by_lag,
    detectable_correlation,
    on_grid,
    ranked,
)
from mtdata.core._mcp_instance import mcp
from mtdata.core.causal.common import (
    Basket,
    Refusal,
    needed_bars,
    require_results,
    rounded,
    run_relation,
    shared_pairs,
    surroundings,
)
from mtdata.core.causal.requests import CrossCorrelationRequest


def _shown(row: LaggedCorrelation, *, tested: bool) -> Dict[str, Any]:
    return {
        "lag": row.lag,
        "correlation": rounded(row.found.value),
        **({
            "ci_familywise_low": rounded(row.found.low), "ci_familywise_high": rounded(row.found.high),
        } if tested else {}),
        "samples": row.samples,
    }


def _bars(lag: int) -> str:
    return f"{abs(lag)} bar{'s' if abs(lag) > 1 else ''}"


def _untested(lags: List[int], max_lag: int) -> Optional[str]:
    missing = [lag for lag in range(max_lag + 1) if lag not in lags]
    if not missing:
        return None
    return (
        f"{len(missing)} of the lags up to {max_lag} have too few samples and are left out, the first of them "
        f"{missing[0]}. The markets are not open so many bars apart, or window_bars is too small."
    )


def _find_lead(request: CrossCorrelationRequest, basket: Basket) -> Dict[str, Any]:
    pairs, skipped = shared_pairs(request, basket, least=request.min_overlap)
    require_results(basket, pairs, skipped)
    (names, pair), = pairs.items()
    grid = ranked(on_grid(pair)) if request.method == "spearman" else on_grid(pair)
    rows = correlations_by_lag(grid, request.max_lag, least=request.min_overlap)
    if not rows:
        raise Refusal(
            f"Without moves over nights and weekends, {names[0]} and {names[1]} have too few samples in common for "
            f"min_overlap={request.min_overlap}.", code="insufficient_overlap", remediation="Raise window_bars.",
        )
    tested = request.transform not in LEVELS
    same_bar = next((row for row in rows if row.lag == 0), None)
    others = [row for row in rows if row.lag]
    best = min(others, key=lambda row: (row.found.p_value, -abs(row.found.value)), default=None)
    warnings, leader, follower = [], None, None
    significant = best is not None and tested and (best.found.low > 0 or best.found.high < 0)
    if significant:
        cause = 0 if best.lag > 0 else 1
        if beside_own_past(grid, cause, abs(best.lag), only_this=True)[0] * len(rows) < 1 - CONFIDENCE:
            leader, follower = names[cause], names[1 - cause]
        else:
            follower = names[1 - cause]
    if not tested:
        verdict = (
            "Nothing was tested, because prices of unrelated markets often look related. transform=log_return compares "
            "the moves instead."
        )
    elif leader:
        verdict = (
            f"{leader} moved before {follower}, by {_bars(best.lag)}. Chance hardly explains that. But few such leads "
            "last, so look for it in later bars, too."
        )
        if abs(best.lag) == max(row.lag for row in rows):
            warnings.append(
                "The lead is as long as the longest lag that was tested. Raise max_lag to see whether it is longer."
            )
    elif significant:
        verdict = f"No lead: the correlation at lag {best.lag} only repeats the last moves of {follower} itself."
    elif best is not None:
        smallest = detectable_correlation(best.samples, len(rows))
        verdict = (
            f"No lead found. In {best.samples:,} samples, only a lagged correlation of about {smallest:.2g} or more "
            "would stand out from chance."
        )
    else:
        verdict = "No other lag than 0 was tested."
    if untested := _untested([row.lag for row in rows], request.max_lag):
        warnings.append(untested)
    # Of these two, so that the interval of best_lag is always in the answer.
    strongest = max(filter(None, (same_bar, best)), key=lambda row: abs(row.found.value))
    context = {
        "method": request.method,
        "transform": request.transform,
        "lags_tested": len(rows),
    }
    if tested:
        context["interval"] = f"{CONFIDENCE:.0%} confidence that the intervals of all lags hold the true correlation"
    return {
        "success": True,
        "symbols": list(names),
        "verdict": verdict,
        "leader": leader,
        "follower": follower if leader else None,
        "best_lag": strongest.lag,
        "zero_lag": same_bar and _shown(same_bar, tested=tested),
        "best_nonzero": best and {**_shown(best, tested=tested), **({"significant": significant} if tested else {})},
        "lag_convention": f"With a positive lag, {names[0]} moves first.",
        **({"items": [_shown(row, tested=tested) for row in rows]} if request.is_full else {}),
        **surroundings(request, basket, pair.times[[0, -1]], context, warnings=warnings),
    }


@mcp.tool()
def cross_correlation(request: CrossCorrelationRequest) -> Dict[str, Any]:
    """Look for a market that moves before another. verdict says whether there is a lead that chance hardly explains.

    zero_lag has the correlation in the same bar, and best_nonzero the clearest one at another lag. With a positive lag,
    the first symbol moves first. A lead also has to tell more than the follower's own last moves do.

    Only bars that are really so many bars apart are compared, not the last one of a day with the first one of the next.
    detail=full lists all lags.
    """
    return run_relation("cross_correlation", request, _find_lead, needed=needed_bars(request))
