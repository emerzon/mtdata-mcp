"""A start without an end means "from there until now" for every tool that analyses bars."""

import pytest

from mtdata.core.forecast import forecast_barrier_optimize, forecast_barrier_prob
from mtdata.core.labels import labels_triple_barrier
from mtdata.core.regime.api import regime_detect
from mtdata.services.data_service import candles, fetch_history_frame
from mtdata.utils.time import format_epoch_utc

from ._market import CODES

START = "2026-10-01"
LEVELS = {"unit": "pct", "take_profit": 0.5, "stop_loss": 0.5}


@pytest.fixture
def bars(market):
    """Hourly bars since the summer. The start lies about 1,400 bars before the newest closed one, of 14:00 UTC."""
    market = market()
    market.load("EURUSD", "H1", 150)
    return market


def test_the_loader_returns_all_bars_since_the_start(bars):
    frame = fetch_history_frame("EURUSD", "H1", 5, start=START)
    assert format_epoch_utc(frame["time"].iloc[0]) == "2026-10-01T00:00:00Z"
    assert format_epoch_utc(frame["time"].iloc[-1]) == "2026-12-22T14:00:00Z"

    newest = fetch_history_frame("EURUSD", "H1", 5, start=START, range_selection="last_n")
    assert newest["time"].tolist() == frame["time"].tolist()[-5:]


def test_a_period_that_has_fewer_bars_than_wanted_is_read_alone(bars):
    """Counted from the end, the terminal would have to load years of a market with short trading hours."""
    period = {"start": "2026-12-14", "end": "2026-12-18T12:00Z", "range_selection": "last_n"}
    wanted = fetch_history_frame("EURUSD", "H1", 2_000, **period)
    assert (format_epoch_utc(wanted["time"].iloc[0]), len(wanted)) == ("2026-12-14T00:00:00Z", 4 * 24 + 12)
    bars.reads.clear()
    fetch_history_frame("EURUSD", "H1", 2_000, **period)
    assert max(rows for _kind, rows in bars.reads) <= 4 * 24 + 13
    # A shorter page of a period still ends with its newest bars, and nothing older is read.
    bars.reads.clear()
    page = fetch_history_frame("EURUSD", "H1", 10, **period)
    assert page["time"].tolist() == wanted["time"].tolist()[-10:]
    assert max(rows for _kind, rows in bars.reads) <= 12


def test_the_loader_can_stop_after_the_first_bars(bars):
    """A look at some old bars must not load everything since then."""
    bars.reads.clear()
    oldest = fetch_history_frame("EURUSD", "H1", 5, start=START, range_selection="first_n")
    assert [format_epoch_utc(at)[11:16] for at in oldest["time"]] == ["00:00", "01:00", "02:00", "03:00", "04:00"]
    assert max(rows for _kind, rows in bars.reads) < 20


def test_a_regime_is_the_present_one(bars):
    answer = regime_detect(symbol="EURUSD", timeframe="H1", start=START, json=True, detail="full")
    assert answer["success"], answer
    assert answer["trend"]["bars"] == answer["analysis_window"]["bars"] == len(fetch_history_frame("EURUSD", "H1", 5, start=START)) - 1
    # The first return is that of the second bar.
    assert (answer["analysis_window"]["start"], answer["analysis_window"]["end"]) == ("2026-10-01T01:00Z", "2026-12-22T14:00Z")


def test_labels_reach_the_newest_bars(bars):
    answer = labels_triple_barrier(
        symbol="EURUSD", timeframe="H1", horizon=12, start=START, barrier=LEVELS, json=True,
    )
    assert answer["first_entry"] == "2026-10-01T00:00Z"
    assert answer["last_entry"] == "2026-12-22T02:00Z"  # The newest bar with twelve closed ones after it.


@pytest.mark.parametrize("ask", [
    lambda: forecast_barrier_prob(symbol="EURUSD", timeframe="H1", start=START, barrier=LEVELS, json=True),
    lambda: forecast_barrier_optimize(symbol="EURUSD", timeframe="H1", start=START, json=True),
], ids=["prob", "optimize"])
def test_barrier_odds_start_at_the_live_price(bars, ask):
    last_close = float(bars.bars["EURUSD", CODES["H1"]]["close"][-1])
    bars.symbols["EURUSD"].price = 1.2345
    answer = ask()
    assert answer["success"], answer
    assert answer["reference_price"] == pytest.approx(1.2345, abs=2e-4) != last_close
    assert answer["reference_price_source"] == "live_tick_ask"
    assert "model_history_outside_policy" not in answer.get("execution_blockers", [])


def test_more_bars_than_one_request_may_load_are_refused(bars, monkeypatch):
    monkeypatch.setattr(candles, "MAX_HISTORY_BARS", 100)
    with pytest.raises(RuntimeError, match="The period has more than 100 bars. mtdata loads at most"):
        fetch_history_frame("EURUSD", "H1", 5, start=START)
    assert max(rows for _kind, rows in bars.reads) <= 102
    # These five days have 123 hours, but only 75 bars, because a weekend lies between them.
    assert len(fetch_history_frame("EURUSD", "H1", 5, start="2026-12-17T12:00Z")) == 75
