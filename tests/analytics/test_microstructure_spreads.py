"""Usual spreads, and times in which they were wide, on made-up ticks."""

import numpy as np
import pytest

from mtdata.analytics.microstructure import _spread_regime
from mtdata.core.analytics import market_microstructure_analyze
from mtdata.core.tool_calling import call_tool_sync_structured
from tests.services.wait_event._broker import Broker


@pytest.fixture
def analyze(monkeypatch):
    """Quote EURUSD with these spreads in points, by default every second until now, and analyze that."""

    def run(points, *, seconds=None, **request):
        broker = Broker().install(monkeypatch)
        at = np.arange(1 - len(points), 1.0) if seconds is None else seconds
        broker.tape("EURUSD", at, 1.1, spread=np.asarray(points) * 1e-5)
        return call_tool_sync_structured(
            market_microstructure_analyze, symbol="EURUSD", **{"minutes_back": 60, "detail": "standard", **request},
        )

    return run


def test_a_spread_of_zero_counts(analyze):
    """Without them, the mean of these was 1.25 points instead of 0.5."""
    points = np.tile([0, 1, 0, 0, 2, 0, 1, 0, 1, 0], 360)

    answer = analyze(points)
    spread = answer["summary"]["spread_points"]

    assert [round(spread[name], 6) for name in ("mean", "median", "p95")] == [0.5, 0.0, 2.0]
    assert answer["data_quality"]["quote_coverage"] == 1.0
    assert answer["data_quality"]["locked_quote_ticks"] == 2_160

    short = analyze(points, detail="compact")["summary"]["spread"]
    assert (short["unit"], short["window_mean"], short["window_median"], short["window_p95"]) == ("fx_pips", 0.05, 0.0, 0.2)
    assert (short["latest"], short["regime"]) == (0.0, "near_window_median")


def test_quiet_minutes_with_wide_spreads_count_as_long_as_they_last(analyze):
    """Spreads are wide when little happens. Counted by quotes, those times disappear."""
    quiet, busy = np.arange(-3_600.0, -600.0, 10.0), np.arange(-600.0, 0.1, 0.1)
    points = np.r_[np.full(len(quiet), 6), np.full(len(busy), 1)]

    spread = analyze(points, seconds=np.r_[quiet, busy])["summary"]["spread_points"]

    assert spread["mean"] == pytest.approx((300 * 6 + 6_001) / 6_301)
    assert spread["mean_by_time"] == pytest.approx((3_000 * 6 + 600) / 3_600)


def test_a_break_counts_as_a_minute(analyze):
    points = np.r_[np.full(60, 1), 9, np.full(60, 1)]
    seconds = np.r_[np.arange(-7_260.0, -7_200.0), -7_200.0, np.arange(-59.0, 1.0)]

    spread = analyze(points, seconds=seconds, minutes_back=180)["summary"]["spread_points"]

    assert spread["mean_by_time"] == pytest.approx((60 * 1 + 60 * 9 + 59 * 1) / 179)


@pytest.mark.parametrize("points", [
    np.ones(3_600), np.zeros(3_600), 3 + np.arange(3_600) % 5, np.where(np.arange(3_600) % 10 < 6, 0, 1),
], ids=["constant", "zero", "noise", "mostly zero"])
def test_ordinary_spreads_are_no_event(analyze, points):
    """The widest pieces of the window were always listed, even if all were alike."""
    assert analyze(points)["liquidity_events"] == []


@pytest.mark.parametrize("usual", [0, 1, 5])
def test_a_piece_with_a_wide_spread_is_an_event(analyze, usual):
    points = np.full(3_600, usual)
    points[1_800:1_860] = 2 * usual + 1
    points[2_400:2_410] = 50  # too few quotes to say anything about the whole minute

    [event] = analyze(points)["liquidity_events"]

    assert (event["start"], event["quotes"]) == ("2026-03-18T11:30:01Z", 60)
    assert event["spread_median"] == pytest.approx((2 * usual + 1) * 1e-5)


def test_a_few_wide_quotes_are_no_event(analyze):
    """After a break, the first quotes are often wide. Fewer than 20 say little about their minute."""
    seconds = np.r_[np.arange(-3_600.0, -1_800.0), np.arange(-1_200.0, -1_140.0, 10.0), np.arange(-600.0, 1.0)]
    points = np.where((seconds > -1_800) & (seconds < -600), 50, 1)
    assert analyze(points, seconds=seconds)["liquidity_events"] == []


@pytest.mark.parametrize("spread, usual, regime", [
    (2.0, 1.0, "wider_than_window"), (1.9, 1.0, "near_window_median"), (1.0, 0.0, "wider_than_window"),
    (0.5, 0.0, "near_window_median"), (0.0, 0.0, "near_window_median"), (5.0, 10.0, "tighter_than_window"),
    (6.0, 10.0, "near_window_median"), (0.0, 1.0, "tighter_than_window"), (0.0, 0.5, "near_window_median"),
])
def test_a_spread_stands_out_if_it_differs_by_a_factor_and_by_a_point(spread, usual, regime):
    assert _spread_regime(spread, usual, 1.0) == regime
    assert _spread_regime(spread * 1e-5 * (1 + 1e-9), usual * 1e-5, 1e-5) == regime
