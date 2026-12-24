import json
from inspect import unwrap

import pytest

from mtdata.core.options import options_barrier_price

pytest.importorskip("QuantLib")


def test_the_short_answer_leads_with_the_price_and_repeats_nothing():
    short, full = (
        unwrap(options_barrier_price)(150, 155, 140, 30, volatility=0.2, valuation_date="2026-12-01", detail=detail)
        for detail in ("compact", "full")
    )

    assert list(short)[:5] == ["success", "price", "delta", "gamma", "vega_per_vol_point"]
    assert len(json.dumps(short)) < 600
    assert {name: full[name] for name in short if name != "detail"} == {
        name: value for name, value in short.items() if name != "detail"
    }
    assert set(full["units"]) == {"price", "delta", "gamma", "vega_per_vol_point"}
    assert full["pricing_assumptions"]["day_count"] == "Actual365Fixed"
