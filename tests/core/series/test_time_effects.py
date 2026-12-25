"""temporal_analyze on markets whose effects are known: it finds those that exist and invents none."""

import numpy as np
import pytest

from mtdata.core.temporal import temporal_analyze
from tests.services.candles._market import texts

from ._market import around_the_close, groups

NEW_YORK = {"timezone": "America/New_York", "json": True}


@pytest.mark.parametrize("timeframe", ["M5", "M15", "H1"])
def test_a_spread_that_widens_at_the_close_is_no_best_hour(market, timeframe):
    """The bid falls at 17:00 and returns at 18:00, while nobody can earn anything: the middle never moves."""
    market = market()
    market.trade("EURUSD", timeframe, days=90, size=0, spread=around_the_close)

    answer = temporal_analyze(symbol="EURUSD", timeframe=timeframe, **NEW_YORK)

    assert answer["best"] is None, answer["verdict"]
    assert [group for group, wide in groups(answer, "wide_spread").items() if wide] == ["16:00", "17:00", "18:00"]
    assert groups(answer, "avg_return_pct")["18:00"] > 0.05
    assert "nothing that anyone could earn or lose" in texts(answer)


def test_a_bar_that_opens_with_a_wide_spread_counts_from_the_close_before(market):
    """The lowest spread of four hours is the usual one. Counted from its own open, the bar of 17:00 always rises."""
    market = market()
    market.trade("EURUSD", "H4", days=700, spread=around_the_close)
    answer = temporal_analyze(symbol="EURUSD", timeframe="H4", lookback=2_500, **NEW_YORK)
    assert answer["best"] is None, answer["verdict"]
    assert abs(groups(answer, "avg_return_pct")["17:00"]) < 0.02


@pytest.mark.parametrize("group_by", ["session", "dow", "month"])
def test_a_spread_that_widens_at_the_close_makes_nothing_else_the_best(market, group_by):
    market = market()
    market.trade("EURUSD", "H1", days=900, size=0, spread=around_the_close)

    answer = temporal_analyze(symbol="EURUSD", group_by=group_by, lookback=15_000, **NEW_YORK)

    assert answer["best"] is None, answer["verdict"]
    assert [group for group, wide in groups(answer, "wide_spread").items() if wide] == (
        ["off session"] if group_by == "session" else []
    )


@pytest.mark.parametrize("group_by", ["dow", "month"])
def test_the_evenings_of_all_days_do_not_bring_the_spread_back(market, group_by):
    """Over a whole day, the bid falls and returns. In hours that begin after its fall, it only returns: eight of nine real
    pairs had a best weekday from 18:00 to 23:00."""
    market = market()
    market.trade("EURUSD", "H1", days=900, size=1e-5, spread=around_the_close)

    answer = temporal_analyze(
        symbol="EURUSD", group_by=group_by, time_range="18:00-23:00", lookback=15_000, detail="full", **NEW_YORK,
    )

    assert answer["best"] is None, answer["verdict"]
    assert max(map(abs, groups(answer, "avg_return_pct").values())) < 0.005
    assert abs(answer["overall"]["avg_return_pct"]) < 0.005
    assert "the move on one trading day within time_range, without what happened over nights" in answer["return_definition"]


@pytest.mark.parametrize("group_by", ["hour", "dow"])
def test_hours_with_a_wide_spread_say_nothing_about_returns(market, group_by):
    market = market()
    market.trade("EURUSD", "H1", days=100, spread=around_the_close)
    answer = temporal_analyze(symbol="EURUSD", group_by=group_by, time_range="16:00-19:00", **NEW_YORK)
    assert answer["verdict"] == (
        "Nothing can be said about returns: at these times, they only show how the spread widens and narrows."
    )
    assert set(groups(answer, "wide_spread").values()) == {True}


def test_a_best_hour_of_bars_without_spreads_comes_with_a_warning(market):
    """Some brokers keep no spreads. Then nothing tells the return of the bid at 18:00 from a rise of the price."""
    market = market()
    market.trade("EURUSD", "H1", days=90, size=1e-5, spread=around_the_close)
    market.bars["EURUSD", 16385]["spread"] = 0
    answer = temporal_analyze(symbol="EURUSD", **NEW_YORK)
    assert answer["best"] == "18:00"
    assert "18:00 may have risen only because the spread narrowed, which these bars do not hold" in texts(answer)


def test_an_hour_that_really_rises_is_found(market):
    market = market()
    market.trade("EURUSD", "H1", "M5", days=100, drift=lambda local: 3e-5 * (local.hour == 10))
    for timeframe in ("H1", "M5"):
        answer = temporal_analyze(symbol="EURUSD", timeframe=timeframe, **NEW_YORK)
        assert answer["best"] == "10:00"
        assert "warnings" not in answer
        # Twelve steps of 0.003% each, whatever the bars.
        assert groups(answer, "avg_return_pct")["10:00"] == pytest.approx(0.036, abs=0.02)
        assert answer["verdict"].startswith("10:00 rose by 0.0")
        assert "allowing for 24 hours" in answer["verdict"]


def test_random_prices_have_no_best_group(market):
    """With one value per bar and no correction for the number of groups, up to 75% of such markets had one."""
    named = 0
    for seed in range(12):
        opened = market()
        opened.trade("EURUSD", "H1", days=100, seed=seed)
        opened.trade("BTCUSD", "D1", days=900, seed=seed)
        named += temporal_analyze(symbol="EURUSD", **NEW_YORK)["best"] is not None
        named += temporal_analyze(symbol="EURUSD", group_by="session", **NEW_YORK)["best"] is not None
        named += temporal_analyze(symbol="BTCUSD", timeframe="D1", **NEW_YORK)["best"] is not None
        named += temporal_analyze(symbol="BTCUSD", timeframe="D1", group_by="month", **NEW_YORK)["best"] is not None
    assert named <= 6  # At 5%, more than six of 48 come up in 1% of all cases.


def test_one_lively_morning_is_no_evidence(market):
    market = market()
    market.trade("EURUSD", "M5", days=1, drift=lambda local: 1e-4 * (local.hour == 9), size=1e-5)
    answer = temporal_analyze(symbol="EURUSD", timeframe="M5", lookback=100, **NEW_YORK)
    assert groups(answer, "days")["09:00"] == 1
    assert answer["best"] is None
    assert "at least 20 trading days per hour" in answer["verdict"]


@pytest.mark.parametrize("symbol", ["EURUSD", "US500", "TSLA.NAS"])
def test_every_weekday_of_daily_bars_has_returns(market, symbol):
    """Friday to Monday are 72 hours. That was taken for a gap, so Monday never had a return."""
    market = market()
    market.trade(symbol, "D1", days=400)
    answer = temporal_analyze(symbol=symbol, timeframe="D1", json=True)
    assert answer["group_by"] == "dow"
    assert list(groups(answer)) == ["Mon", "Tue", "Wed", "Thu", "Fri"]
    assert min(groups(answer, "days").values()) > 45


@pytest.mark.parametrize(("symbol", "timeframe"), [("EURUSD", "D1"), ("EURUSD", "H1"), ("TSLA.NAS", "H1"), ("BTCUSD", "H1")])
@pytest.mark.parametrize("group_by", ["dow", "month"])
def test_the_returns_of_all_days_add_up_to_the_change_of_the_price(market, symbol, timeframe, group_by):
    market = market()
    market.trade(symbol, timeframe, days=300, spread=around_the_close)
    answer = temporal_analyze(
        symbol=symbol, timeframe=timeframe, group_by=group_by, lookback=900 if timeframe == "H1" else 150, return_mode="log",
        min_bars=0, detail="full", json=True,
    )
    rows = market._known_bars(symbol, {"H1": 16385, "D1": 16408}[timeframe])[:-1]  # The newest bar is still running.
    change = 100 * np.log(rows["close"][-1] / rows["close"][-1 - answer["bars"]])
    total = sum(row["days"] * row["avg_return_pct"] for row in answer["groups"])
    assert total == pytest.approx(change, abs=0.02 * max(1, abs(change)))


def test_a_rise_over_every_weekend_belongs_to_monday(market):
    market = market()
    market.trade("EURUSD", "D1", "H1", days=300, size=5e-5)
    for timeframe, code in (("D1", 16408), ("H1", 16385)):
        rows = market.bars["EURUSD", code]
        weeks = np.cumsum(np.diff(rows["time"], prepend=rows["time"][0]) > 86_400 + 3_600)
        for field in ("open", "high", "low", "close"):
            rows[field] *= 1.004 ** weeks
        answer = temporal_analyze(symbol="EURUSD", timeframe=timeframe, group_by="dow", json=True)
        assert answer["best"] == "Mon"
        assert groups(answer, "avg_return_pct")["Mon"] == pytest.approx(0.4, abs=0.1)
        assert "over the night or weekend before it" in answer["return_definition"]
    hours = temporal_analyze(symbol="EURUSD", group_by="hour", timezone="America/New_York", json=True)
    assert hours["best"] is None
    assert abs(groups(hours, "avg_return_pct")["17:00"]) < 0.02


def test_the_night_of_a_stock_belongs_to_no_hour_or_session(market):
    """The first bar of the day used to contain the night, which doubled the volatility of the opening hour."""
    market = market()
    market.trade("TSLA.NAS", "M15", "H1", days=120, size=2e-4)
    for code in (15, 16385):
        rows = market.bars["TSLA.NAS", code]
        nights = np.cumsum(np.diff(rows["time"], prepend=rows["time"][0]) > 6 * 3_600)
        for field in ("open", "high", "low", "close"):
            rows[field] *= 1.01 ** (nights % 2)  # Up 1% in one night and down in the next.
    for timeframe in ("M15", "H1"):
        hours = groups(temporal_analyze(symbol="TSLA.NAS", timeframe=timeframe, **NEW_YORK), "volatility_pct")
        assert hours["09:00"] < 1.5 * hours["12:00"]
        days = temporal_analyze(symbol="TSLA.NAS", timeframe=timeframe, group_by="dow", **NEW_YORK)
        assert min(groups(days, "volatility_pct").values()) > 0.8


def test_the_opening_bar_of_a_stock_belongs_to_the_session_in_which_it_trades(market):
    """The hourly bar of 09:00 in New York opens with the exchange at 09:30. London has been open for hours then."""
    market = market()
    market.trade("TSLA.NAS", "H1", days=120)
    answer = temporal_analyze(symbol="TSLA.NAS", group_by="session", json=True)
    assert list(groups(answer)) == ["london ny overlap", "ny"]


def test_most_active_and_quietest_go_by_the_range(market):
    market = market()
    market.trade("BTCUSD", "H1", days=60, size=lambda local: np.select([local.hour == 9, local.hour == 3], [8e-4, 5e-5], 2e-4))
    answer = temporal_analyze(symbol="BTCUSD", **NEW_YORK)
    assert (answer["most_active"], answer["quietest"], answer["best"]) == ("09:00", "03:00", None)
    assert groups(answer, "avg_range_pct")["09:00"] > 3 * groups(answer, "avg_range_pct")["12:00"]


def test_an_impossible_volume_does_not_change_the_usual_one(market):
    """In 2017, the broker of the stored bars gave an index a tick volume of 3.5e16 on 138 days."""
    market = market()
    market.trade("US500", "D1", days=300)
    market.bars["US500", 16408]["tick_volume"][-9] = 35_040_000_000_001_744
    answer = temporal_analyze(symbol="US500", timeframe="D1", json=True)
    assert set(groups(answer, "median_volume").values()) == {27_600}


def test_unchanged_days_are_no_losses(market):
    market = market()
    market.trade("EURUSD", "D1", days=300, size=0, drift=lambda local: 1e-6 * (local.dayofyear % 2))
    answer = temporal_analyze(symbol="EURUSD", timeframe="D1", json=True)
    assert set(groups(answer, "up_days_pct").values()) == {100.0}
