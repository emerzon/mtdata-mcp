"""The text answers show the prices that the JSON answers hold. Four significant digits used to be left:
the zone 1.06910 to 1.07048 was printed as 1.07 to 1.07.
"""

import re

import pytest

from mtdata.core.pivot import confluence_levels, pivot_compute_points

from ._terminal import Terminal, legs


@pytest.fixture(params=[(1.07, 0.0001, 5), (48_000.0, 4.0, 2)], ids=["five digits", "large price"])
def digits(request, mt5_module, monkeypatch):
    """Serves a market with prices of this size and returns their number of digits."""
    base, scale, digits = request.param
    turns = [0, 60, 40, 100, 45, 65] * 8 + [53]
    point = 10.0 ** -digits
    Terminal(
        base + scale * legs(turns, bars=40), step=900, spread=2 * point, digits=digits, point=point,
        trade_tick_size=point,
    ).plug_in(mt5_module, monkeypatch)
    return digits


def _shown(price, digits):
    return f"{price:.{digits}f}".rstrip("0").rstrip(".")


def test_zone_edges_and_sources(digits):
    settings = {"tolerance_pct": 0.5 if digits == 2 else 0.05, "detail": "standard"}
    text = confluence_levels("BTCUSD", **settings)
    zones = confluence_levels("BTCUSD", json=True, **settings)["levels"]
    assert zones
    for zone in zones:
        low, high = _shown(zone["range"]["low"], digits), _shown(zone["range"]["high"], digits)
        assert f"low={low}; high={high}" in text
        for source in zone["sources"]:
            assert f"label={source['label']}; price={_shown(source['price'], digits)}" in text


def test_every_pivot_method(digits):
    text = pivot_compute_points("BTCUSD", detail="standard")
    answer = pivot_compute_points("BTCUSD", detail="standard", json=True)
    header = re.search(r"levels\[\d+\]\{(.*?)\}", text).group(1).split(",")
    assert {"classic", "camarilla", "woodie", "demark", "fibonacci"} < set(header)
    for row in answer["levels"]:
        cells = ["null" if row.get(name) is None else _shown(row[name], digits) for name in header[1:]]
        assert ",".join([row["level"], *cells]) in text


def test_nearest_pivots(digits):
    text = pivot_compute_points("BTCUSD")
    for row in pivot_compute_points("BTCUSD", json=True)["levels"]:
        assert f"{row['level']},{_shown(row['price'], digits)}," in text
