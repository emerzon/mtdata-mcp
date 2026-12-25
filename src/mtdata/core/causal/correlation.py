"""correlation_matrix: how closely markets move together."""

from __future__ import annotations

from typing import Any, Dict, List

from mtdata.analytics.comovement import CONFIDENCE, LEVELS, correlate
from mtdata.core._mcp_instance import mcp
from mtdata.core.causal.common import (
    Basket,
    needed_bars,
    pair_rows,
    require_results,
    rounded,
    run_relation,
    shared_pairs,
    surroundings,
)
from mtdata.core.causal.requests import CorrelationMatrixRequest


def _matrix(symbols: List[str], rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    matrix = {symbol: {other: 1.0 if other == symbol else None for other in symbols} for symbol in symbols}
    for row in rows:
        first, second = row["symbol1"], row["symbol2"]
        matrix[first][second] = matrix[second][first] = row["correlation"]
    return matrix


def _correlate(request: CorrelationMatrixRequest, basket: Basket) -> Dict[str, Any]:
    pairs, skipped = shared_pairs(request, basket, least=request.min_overlap)
    require_results(basket, pairs, skipped)
    tested = request.transform not in LEVELS
    rows = []
    for (first, second), pair in pairs.items():
        found = correlate(pair, ranks=request.method == "spearman", confidence=1 - (1 - CONFIDENCE) / len(pairs))
        rows.append((abs(found["correlation"]), {
            "symbol1": first,
            "symbol2": second,
            "correlation": rounded(found["correlation"]),
            **({
                "ci_familywise_low": rounded(found["low"]), "ci_familywise_high": rounded(found["high"]),
            } if tested else {}),
            "samples": found["samples"],
            **({
                "gap_moves": found["gap_moves"],
                "gap_variance_pct": round(100 * found["gap_variance_share"]),
                "correlation_without_gaps": rounded(found["correlation_without_gaps"]),
            } if "gap_moves" in found else {}),
            "times": pair.times[[0, -1]],
        }))
    rows = [row for _strength, row in sorted(rows, key=lambda row: -row[0])]
    context, warnings = {"method": request.method, "transform": request.transform}, []
    if tested:
        intervals = f"all {len(pairs)} intervals hold" if len(pairs) > 1 else "the interval holds"
        context["interval"] = f"{CONFIDENCE:.0%} confidence that {intervals} the true correlation"
    else:
        warnings.append(
            "Prices of unrelated markets often look correlated, because both wander. So these correlations have no "
            "interval. transform=log_return compares the moves instead."
        )
    if any("gap_moves" in row for row in rows):
        warnings.append(
            "Moves over nights, weekends or missing bars hold much of the variance of some pairs. "
            "correlation_without_gaps leaves them out, and tells more about positions that are closed before the night."
        )
    return {
        "success": True,
        **pair_rows(request, rows, limit=request.limit),
        **({"matrix": _matrix(list(basket.closes), rows)} if request.is_full else {}),
        **surroundings(
            request, basket, [time for row in rows for time in row["times"]], context,
            skipped=skipped, warnings=warnings,
        ),
    }


@mcp.tool()
def correlation_matrix(request: CorrelationMatrixRequest) -> Dict[str, Any]:
    """Show how closely every two symbols move together in the same bar, the strongest pairs first.

    One symbol alone stands for its whole MT5 group. Each correlation comes with an interval for the true one, which
    allows for changing volatility and for the number of pairs. Correlations change over time, and do not tell who moves
    first.

    Whoever buys two strongly correlated symbols has made nearly the same bet twice, and opposite trades in them hedge
    each other. With a negative correlation, it is the other way round.

    By default, the moves of the last 500 hourly bars are compared that all pairs share. Moves over nights and weekends
    count, because whoever holds a position through them bears their risk. detail=full adds the period of each pair and
    a matrix.
    """
    return run_relation("correlation_matrix", request, _correlate, needed=needed_bars(request))
