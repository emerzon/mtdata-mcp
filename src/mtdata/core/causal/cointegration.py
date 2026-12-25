"""cointegration_test: whether prices keep returning to each other."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

from mtdata.analytics.cointegration import (
    UNIT_ROOT_LEVEL,
    CannotBeTested,
    engle_granger,
    johansen,
    unit_root,
)
from mtdata.core._mcp_instance import mcp
from mtdata.core.causal.common import (
    MORE_BARS,
    Basket,
    Refusal,
    named,
    needed_bars,
    pair_rows,
    require_results,
    rounded,
    rounded_p,
    run_relation,
    shared_pairs,
    surroundings,
    without_logarithm,
)
from mtdata.core.causal.requests import CointegrationTestRequest
from mtdata.utils.coercion import round_significant
from mtdata.utils.statistics import holm_adjusted

_SHORT_PAGE = 10
_MOST_TOGETHER = 12  # The library has critical values for so many symbols.
_TREND_TERMS = {
    "n": "", "c": "intercept + ", "ct": "intercept + linear_trend*t + ",
    "ctt": "intercept + linear_trend*t + quadratic_trend*t^2 + ",
}


def _beta(request: CointegrationTestRequest) -> str:
    return "log_price_beta" if request.transform == "log_level" else "hedge_ratio"


def _transformed(request: CointegrationTestRequest, prices: Any) -> Any:
    return np.log(prices.where(prices > 0)) if request.transform == "log_level" else prices


def _unit_roots(request: CointegrationTestRequest, basket: Basket, symbols: Iterable[str]) -> List[Dict[str, Any]]:
    """Whether each price wanders. Only such prices can be cointegrated."""
    rows = []
    for symbol in symbols:
        found = unit_root(_transformed(request, basket.closes[symbol]).dropna().to_numpy(), request.trend)
        rows.append({
            "symbol": symbol,
            "returns_by_itself": found["p_value"] < UNIT_ROOT_LEVEL,
            "adf_stat": rounded(found["adf_stat"], 3),
            "p_value": rounded_p(found["p_value"]),
        })
    return rows


def _returning(roots: List[Dict[str, Any]]) -> List[str]:
    return [row["symbol"] for row in roots if row["returns_by_itself"]]


def _by_itself(symbols: List[str], request: CointegrationTestRequest) -> str:
    """Why prices that do not wander are not tested."""
    return (
        f"In this window, {named(symbols)} returned to a {'trend' if request.trend in ('ct', 'ctt') else 'mean'} by "
        f"{'itself' if len(symbols) == 1 else 'themselves'}, so a relation to other prices cannot be tested."
    )


def _context(request: CointegrationTestRequest) -> Dict[str, Any]:
    return {
        "transform": request.transform, "trend": request.trend, "significance": request.significance,
        "unit_root_level": UNIT_ROOT_LEVEL,
    }


def _test_pairs(request: CointegrationTestRequest, basket: Basket) -> Dict[str, Any]:
    pairs, skipped = shared_pairs(request, basket, least=request.min_overlap)
    roots = _unit_roots(request, basket, [symbol for symbol in basket.closes if any(symbol in pair for pair in pairs)])
    returning, rows, judged = _returning(roots), [], []
    for names, pair in pairs.items():
        if own := [symbol for symbol in names if symbol in returning]:
            skipped[names] = _by_itself(own[:1], request)
            judged.append(names)
            continue
        prices = pd.DataFrame(pair.values, columns=names).dropna()
        try:
            found = engle_granger(prices, request.trend)
        except CannotBeTested as exc:
            skipped[names] = str(exc)
            continue
        rows.append({**found, "samples": len(prices), "times": pair.times[[0, -1]]})
        judged.append(names)
    require_results(basket, judged, skipped)
    tested = sorted(
        (row for row in rows if row["p_value"] is not None),
        key=lambda row: (row["p_value"], row["dependent"], row["hedge"]),
    )
    corrected = holm_adjusted([row["p_value"] for row in tested])
    rows = [_shown(request, row, p_value) for row, p_value in zip(tested, corrected)] + [
        _shown(request, row, None) for row in rows if row["p_value"] is None
    ]
    found = sum(p_value < request.significance for p_value in corrected)
    if found:
        message = (
            f"Cointegrated: {found} of {len(tested)} pairs. In this window, their spread kept returning to its mean. In "
            "tests on forex pairs, such spreads did not return faster afterwards than others, so check later bars, too."
        )
    elif tested:
        message = "No pair is cointegrated at this significance."
    elif returning:
        message = _by_itself(returning, request)
    else:
        message = "These prices are the same, up to a factor, so there is no spread to test."
    log = request.transform == "log_level"
    y, x = ("log(dependent)", "log(hedge)") if log else ("dependent", "hedge")
    context = {
        **_context(request),
        "spread_formula": f"{y} = {_TREND_TERMS[request.trend]}{_beta(request)}*{x} + spread",
        "p_value": "for the better of both directions, corrected for this choice" + (
            f" and for {len(tested)} pairs" if len(tested) > 1 else ""
        ),
    }
    return {
        "success": True,
        "method": request.method,
        "message": message,
        **pair_rows(request, rows, limit=request.limit or (None if request.is_full else _SHORT_PAGE)),
        **({"unit_roots": roots, "legend": _legend(request)} if request.is_full else {}),
        **surroundings(
            request, basket, [time for row in rows for time in row["times"]] or _times(basket), context,
            skipped=skipped,
        ),
    }


def _shown(request: CointegrationTestRequest, row: Dict[str, Any], adjusted: float | None) -> Dict[str, Any]:
    """The row of a pair, with as many digits as the estimates are worth, and enough to calculate the spread."""
    if adjusted is None:
        relationship = "identical_series"
    else:
        relationship = "cointegrated" if adjusted < request.significance else "no_cointegration"
    shown = {
        "dependent": row["dependent"],
        "hedge": row["hedge"],
        "relationship": relationship,
        "p_value": None if adjusted is None else rounded_p(adjusted),
        _beta(request): round_significant(row["beta"]),
        "spread_zscore": rounded(row.get("spread_zscore"), 2),
        "samples": row["samples"],
        "times": row["times"],
    }
    if request.is_full and adjusted is not None:
        shown.update(
            p_value_raw=rounded_p(row["p_value"]),
            test_stat=rounded(row["test_stat"], 3),
            critical_values={level: rounded(value, 3) for level, value in row["critical_values"].items()},
            **{
                name: round_significant(row[name])
                for name in ("intercept", "linear_trend", "quadratic_trend", "spread_last") if name in row
            },
        )
    return shown


def _legend(request: CointegrationTestRequest) -> Dict[str, str]:
    return {
        "relationship": (
            "cointegrated: in this window, the spread returned to its mean more often than chance explains. "
            "identical_series: both prices are the same, up to a factor. Pairs with a price that returns to a mean by "
            "itself are not tested."
        ),
        _beta(request): (
            "By how many percent the dependent price changed on average when the hedge price changed by 1%. No lot "
            "ratio." if request.transform == "log_level" else
            "Units of the hedge that move as much in price as one unit of the dependent symbol. No lot ratio: convert "
            "it with contract sizes and currencies first."
        ),
        "p_value_raw": "Before the correction for the number of pairs, but doubled for the choice of the direction.",
        "critical_values": "Limits for test_stat in a single test of this direction. p_value decides, and is stricter.",
        "spread_zscore": "Distance of the last spread from its mean, in standard deviations of this window.",
        **({"t": "Number of the sample, from 1 on."} if request.trend in ("ct", "ctt") else {}),
    }


def _times(basket: Basket) -> List[float]:
    return [time for series in basket.closes.values() if len(series) for time in series.index[[0, -1]]]


def _test_together(request: CointegrationTestRequest, basket: Basket) -> Dict[str, Any]:
    symbols, lags = list(basket.closes), request.k_ar_diff
    if len(symbols) > _MOST_TOGETHER:
        raise Refusal(
            f"johansen takes at most {_MOST_TOGETHER} symbols, not {len(symbols)}. Name fewer, or use engle_granger."
        )
    shared = pd.concat(basket.closes, axis=1, join="inner")
    prices = _transformed(request, shared).dropna()
    # Differences and lags take the first rows. The rest must hold more rows than the test has unknowns.
    least = max(request.min_overlap, 1 + lags + (lags + 2) * len(symbols) + (request.trend != "n"))
    if len(prices) < least <= len(shared):
        raise Refusal(without_logarithm(request.transform), code="test_failed")
    if len(prices) < least:
        raise Refusal(
            f"All {len(symbols)} symbols together share {len(prices)} bars, and {least} are needed.",
            code="insufficient_overlap", remediation=MORE_BARS,
        )
    if still := [symbol for symbol in symbols if prices[symbol].nunique() == 1]:
        raise Refusal(f"The price of {named(still)} did not change.", code="test_failed")
    roots = _unit_roots(request, basket, symbols)
    if returning := _returning(roots):
        found = {"tests": [], "vectors": []}
        them = "it" if len(returning) == 1 else "them"
        head = {
            "relationship": "prerequisite_failed",
            "message": f"{_by_itself(returning, request)} Leave {them} out to test the others.",
        }
    else:
        try:
            found = johansen(prices, request.trend, lags, request.significance)
        except CannotBeTested as exc:
            raise Refusal(str(exc), code="test_failed") from None
        head = {
            "relationship": "cointegrated" if found["vectors"] else "no_cointegration",
            "message": (
                "In this window, the weighted sums below kept returning to a mean. Check later bars, too, before you "
                "rely on it." if found["vectors"] else "These prices are not cointegrated at this significance."
            ),
            "cointegration_rank": len(found["vectors"]),
        }
    return {
        "success": True,
        "method": request.method,
        "symbols": symbols,
        **head,
        "cointegrating_vectors": [
            {symbol: round_significant(weight) for symbol, weight in vector.items()} for vector in found["vectors"]
        ],
        **({
            "items": [
                {name: value if name == "rank_null" else rounded(value, 3) for name, value in row.items()}
                for row in found["tests"]
            ],
            "unit_roots": roots,
        } if request.is_full else {}),
        **surroundings(
            request, basket, prices.index[[0, -1]], {**_context(request), "k_ar_diff": lags, "samples": len(prices)},
        ),
    }


def _analyse(request: CointegrationTestRequest, basket: Basket) -> Dict[str, Any]:
    return (_test_together if request.method == "johansen" else _test_pairs)(request, basket)


@mcp.tool()
def cointegration_test(request: CointegrationTestRequest) -> Dict[str, Any]:
    """Find pairs whose prices kept returning to each other (Engle-Granger), or such relations in a basket (Johansen).

    One symbol alone stands for its whole MT5 group. The result describes the tested window, and is no forecast.
    spread_zscore says how far the last spread is from its mean.

    A price that returns to a mean by itself is left out. For a pair, both directions are tested, and the p-value is
    corrected for that and for the number of pairs. detail=full adds what is needed to calculate the spread.
    """
    return run_relation("cointegration_test", request, _analyse, needed=needed_bars(request))
