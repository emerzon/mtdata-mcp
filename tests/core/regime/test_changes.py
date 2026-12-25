"""When the volatility changed: bocpd and pelt."""

import numpy as np
import pytest

from ._market import Market, steps, warnings

CHANGES = pytest.mark.parametrize("method", ["bocpd", "pelt"])


@CHANGES
@pytest.mark.parametrize(("size", "label"), [(6e-3, "volatile"), (3e-4, "calm")])
def test_the_present_stretch_begins_with_the_last_change(method, size, label):
    market = Market(steps((300, 1e-3), (100, 2e-3), (100, size)), tails=5, seed=3)
    answer = market.ask(method)
    now = answer["current_regime"]
    assert now["label"] == label
    assert now["bars"] == pytest.approx(100, abs=15)
    assert now["since"] == market.opened(-now["bars"])
    assert now["volatility_pct"] == pytest.approx(100 * np.sqrt(np.mean(market.returns[-now["bars"]:] ** 2)), rel=5e-3)
    before = answer["previous_regimes"]
    assert sum(row["bars"] for row in before) + now["bars"] == answer["bars_analyzed"] == 500
    assert before[0]["start"] == market.opened(-500)
    assert answer["total_regimes"] == len(before) + 1


@CHANGES
def test_a_steady_market_has_no_change(method):
    """A single stretch was always called "neutral_low_vol", or a "flat_segment" with a reliability."""
    market = Market(steps((500, 1e-3)), tails=4, seed=2)
    answer = market.ask(method)
    assert answer["current_regime"] == {
        "label": "no_change_found", "volatility_pct": pytest.approx(100 * np.sqrt(np.mean(market.returns**2)), rel=5e-3),
    }
    assert "previous_regimes" not in answer
    assert "bars after it happened" in answer["note"]


@CHANGES
def test_nothing_is_said_about_a_direction(method):
    """Segments were "bullish" or "bearish", although they had been chosen from the same returns."""
    text = str(Market(steps((300, 1e-3), (200, 3e-3)), drift=0.3).ask(method, detail="full"))
    for word in ("bullish", "bearish", "positive", "negative", "trend", "reliability", "confidence"):
        assert word not in text


def _sessions(days, *, change=0):
    """M15 bars that are four times as volatile from 8 to 16 o'clock."""
    market = Market(steps((days * 96, 1e-3)), timeframe="M15")
    busy = (market.times[1:] % 86_400 >= 8 * 3_600) & (market.times[1:] % 86_400 < 16 * 3_600)
    sizes = 1e-3 * np.where(busy, 4, 1)
    if change:
        sizes[-change:] *= 3
    return Market(sizes, timeframe="M15")


@CHANGES
def test_the_sessions_of_a_day_are_no_change(method):
    """On M15, 92% of the forex windows had a change, mostly when a session began or ended."""
    assert _sessions(30).ask(method)["current_regime"]["label"] == "no_change_found"
    market = _sessions(30, change=200)
    changed = market.ask(method)["current_regime"]
    assert changed["label"] == "volatile"
    assert changed["bars"] == pytest.approx(200, abs=20)
    # The hours count for the label only. The volatility is that of the prices.
    assert changed["volatility_pct"] == pytest.approx(100 * np.sqrt(np.mean(market.returns[-changed["bars"]:] ** 2)), rel=5e-3)


@CHANGES
def test_the_answer_says_if_the_hours_are_unknown(method):
    answer = _sessions(5).ask(method)
    assert "With less than a week of bars" in warnings(answer)
    assert "With less than a week" not in warnings(_sessions(30).ask(method))


def test_settings_make_the_searches_more_or_less_eager():
    market = Market(steps((250, 1e-3), (250, 1.5e-3)), seed=4)
    assert market.ask("pelt", params={"penalty": 2})["total_regimes"] > 2
    assert market.ask("pelt", params={"penalty": 500})["current_regime"]["label"] == "no_change_found"
    eager, slow = (market.ask("bocpd", params={"hazard_lambda": bars}) for bars in (5, 1e12))
    assert eager.get("total_regimes", 1) > slow.get("total_regimes", 1)
