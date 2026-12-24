"""A price without a trend must not look like an opportunity, and no direction may be preferred."""

import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

from ._helpers import FREE, bars, walk

# Usual volatility of a currency pair.
MARKETS = [("H1", 3600, 0.0011), ("H4", 14_400, 0.0022), ("D1", 86_400, 0.0055)]
HISTORIES = 100


def _search(market, frame, direction, timeframe="H1", **params):
    last = float(frame.close.iloc[-1])
    market(frame, bid=last, ask=last, tick=0.00001)
    return forecast_barrier_optimize("EURUSD", timeframe, direction=direction, params={**FREE, "spread_bps": 0.8, **params})


@pytest.mark.parametrize(("timeframe", "seconds", "sigma"), MARKETS)
def test_random_walks_rarely_have_a_viable_pair(market, timeframe, seconds, sigma):
    """More than half of them had one. Now it takes a trend that chance explains in one of twenty."""
    viable = 0
    for seed in range(HISTORIES):
        frame = walk(2000, seed=seed, sigma=sigma, last=1.1, seconds=seconds)
        results = [_search(market, frame, direction, timeframe) for direction in ("long", "short")]
        assert not any(result["recommendation"] == "trade" for result in results)
        viable += any(result["status"] == "ok" for result in results)
    assert 0.01 <= viable / HISTORIES <= 0.10


@pytest.mark.parametrize(("ratio", "seed"), [(0.5, 1), (2.0, 1), (0.5, 3), (2.0, 3)])
def test_a_mirrored_market_gives_the_mirrored_verdict(market, ratio, seed):
    """Targets nearer than the stop were refused for reasons that only follow from the distances."""
    frame = walk(2000, seed=seed, sigma=0.0011, growth=8e-5, last=1.0)
    mirrored = bars(1 / frame.close)
    levels = {"tp_min": 0.4, "tp_max": 0.4, "sl_min": 0.4 / ratio, "sl_max": 0.4 / ratio}
    long, short = (_search(market, prices, side, **levels) for prices, side in ((frame, "long"), (mirrored, "short")))
    assert (long["status"], long["recommendation"]) == (short["status"], short["recommendation"])
    assert long["best"]["rr"] == pytest.approx(ratio, abs=0.01)
    assert long["best"]["ev"] == pytest.approx(short["best"]["ev"], abs=0.002)
    assert long["trend"]["past_t_value"] == pytest.approx(-short["trend"]["past_t_value"], abs=0.1)


def test_a_farther_target_is_not_refused_for_its_distance(market):
    """The check for open trades refused nearly every target beyond the stop, although its result is the same."""
    frame = walk(2000, seed=1, sigma=0.0011, growth=1.2e-4, last=1.1)
    for tp, sl in ((0.3, 0.6), (0.6, 0.3)):
        result = _search(market, frame, "long", tp_min=tp, tp_max=tp, sl_min=sl, sl_max=sl)
        assert result["status"] == "ok" and result["recommendation"] == "review"
