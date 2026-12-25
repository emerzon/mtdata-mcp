"""causal_discover_signals: whose past moves help to predict another market."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from mtdata.analytics.comovement import (
    detectable_correlation,
    on_grid,
    predictive_link,
)
from mtdata.core._mcp_instance import mcp
from mtdata.core.causal.common import (
    Basket,
    named,
    needed_bars,
    pair_rows,
    require_results,
    rounded_p,
    run_relation,
    shared_pairs,
    surroundings,
)
from mtdata.core.causal.requests import CausalDiscoverRequest
from mtdata.utils.statistics import holm_adjusted


def _find_links(request: CausalDiscoverRequest, basket: Basket) -> Dict[str, Any]:
    pairs, skipped = shared_pairs(request, basket, least=3)
    rows, fewer_lags, tests = [], [], 0
    for names, pair in pairs.items():
        grid = on_grid(pair)
        links = [predictive_link(grid, cause, request.max_lag) for cause in (0, 1)]
        if None in links:
            skipped[names] = "They have too few samples of moves in a row."
            continue
        if links[0].lags_tested < request.max_lag:
            fewer_lags.append(f"{'-'.join(names)} (up to {links[0].lags_tested})")
        for cause, link in enumerate(links):
            tests += link.lags_tested
            rows.append({
                "cause": names[cause],
                "effect": names[1 - cause],
                "lag": link.lag,
                "p_value": link.p_value,
                "samples": link.samples,
                "times": pair.times[[0, -1]],
            })
    require_results(basket, [(row["cause"], row["effect"]) for row in rows], skipped)
    rows.sort(key=lambda row: (row["p_value"], row["cause"], row["effect"]))
    corrected = holm_adjusted([row["p_value"] for row in rows])
    links = [row for row, p_value in zip(rows, corrected) if p_value < request.significance]
    for place, (row, p_value) in enumerate(zip(rows, corrected)):
        if request.is_full:
            row.update(p_value_lag_adjusted=rounded_p(row["p_value"]), significant=place < len(links))
        row["p_value"] = rounded_p(p_value)
    samples = int(np.median([row["samples"] for row in rows]))
    return {
        "success": True,
        "symbols": list(basket.closes),
        "result": "links_found" if links else "no_links_found",
        "message": (
            "In this window, past moves of these causes helped to predict the effects. That proves no cause, and it "
            "may not last, so look for the same links in later bars." if links else
            f"No link found. In {samples:,} samples and {tests:,} tests, only a lagged correlation of about "
            f"{detectable_correlation(samples, tests, request.significance):.2g} or more would stand out from chance."
        ),
        **pair_rows(request, rows if request.is_full else links, limit=request.limit),
        **surroundings(
            request, basket, [time for row in rows for time in row["times"]],
            {
                "transform": request.transform,
                "max_lag": request.max_lag,
                "significance": request.significance,
                "directed_tests": len(rows),
                "p_value": "corrected for all lags and pairs that were tested",
            },
            skipped=skipped,
            warnings=[
                "Not all lags could be tested, because the markets are not open so many bars in a row, or share too few "
                f"bars: {named(fewer_lags)}."
            ] if fewer_lags else [],
        ),
    }


@mcp.tool()
def causal_discover_signals(request: CausalDiscoverRequest) -> Dict[str, Any]:
    """Find symbols whose past moves help to predict another one, beyond that one's own past (Granger's test).

    One symbol alone stands for its whole MT5 group. The short answer lists only links that chance hardly explains,
    given all tested pairs and lags. They are no proof of a cause.

    lag says how many past moves of the cause were tested together. detail=full lists every tested direction.
    """
    return run_relation("causal_discover_signals", request, _find_links, needed=needed_bars(request))
