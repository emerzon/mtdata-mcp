"""A live forecast learns from closed bars, and starts at the present price of the bar that still runs."""

import numpy as np
import pytest

from mtdata.core.forecast import forecast_backtest_run, forecast_generate
from mtdata.forecast import forecast_engine
from mtdata.forecast.methods.classical import NaiveMethod
from mtdata.forecast.price_range import expected_moves, rest_of_range
from tests._terminal import utc
from tests.services.candles._market import CENTS, CODES, NOW, Market


@pytest.fixture
def market(monkeypatch):
    """Bars of a forex pair, and what forecast_generate says at some moment. The running bar has moved by a log change."""

    def open_market(moved=0.0, *, now=NOW, missing=0):
        market = Market(now).install(monkeypatch, server_tz="America/New_York+7")
        rows = market.load("EURUSD", "H1", 80)
        running = np.flatnonzero(rows["time"] <= market.raw(market.now))[-1]
        last = rows["close"][running - 1 - missing]
        price = np.round(last * np.exp(moved), 5)
        rows["open"][running], rows["close"][running] = last, price
        rows["low"][running], rows["high"][running] = min(price, last), max(price, last)
        market.bars["EURUSD", CODES["H1"]] = np.delete(rows, np.arange(running - missing, running))
        market.last_close, market.present_price = last, price
        return market

    return open_market


def _ask(**settings):
    return forecast_generate(**{"symbol": "EURUSD", "timeframe": "H1", "horizon": 4, "json": True, **settings})


def _column(answer, name):
    return np.array([row[name] for row in answer["forecast"]])


def _widths(answer):
    return np.log(_column(answer, "upper_price") / _column(answer, "lower_price"))


def test_the_present_price_stands_beside_the_last_close(market):
    prices = market(0.0004)
    answer = _ask(detail="full")
    assert (answer["last_price"], answer["current_price"]) == (prices.last_close, prices.present_price)
    assert list(answer).index("current_price") == list(answer).index("last_price") + 1
    assert answer["last_observation_time"] == "2026-12-22T15:00Z"


@pytest.mark.parametrize("detail", ["compact", "summary"])
def test_the_short_answer_shows_only_the_price_that_its_change_starts_from(market, detail):
    """horizon_delta_pct counted from current_price, but last_price stood beside it, sometimes on the other side."""
    prices = market(0.0004)
    answer = _ask(detail=detail)
    assert answer["current_price"] == prices.present_price and "last_price" not in answer
    last = answer["forecast"][-1]["value"] if detail == "compact" else answer["forecast_endpoints"]["end_value"]
    change = (last / answer["current_price"] - 1) * 100
    assert answer["forecast_vs_last_price"]["horizon_delta_pct"] == pytest.approx(change, abs=1e-3)
    assert _ask(detail=detail, as_of="2026-12-22T15:10Z")["last_price"] == prices.last_close


@pytest.mark.parametrize("now, settings", [
    (NOW, {"as_of": "2026-12-22T15:10Z"}), (NOW, {"end": "2026-12-22T15:10Z"}), ("2026-12-19 12:00", {}),
])
def test_forecasts_of_the_past_and_in_closed_markets_start_at_the_last_close(market, now, settings):
    prices = market(0.02, now=now)
    answer = _ask(method="naive", detail="full", **settings)
    assert "current_price" not in answer
    assert answer["forecast_from"]["anchor"] == "last_completed_bar_close"
    # On Saturday, the bar that moved was the last one of the week.
    assert set(_column(answer, "value")) == {prices.last_close if settings else prices.present_price}


def test_a_custom_target_ignores_the_unfinished_bar(market):
    market(0.02)
    answer = _ask(method="naive", target_spec={"column": "close"}, detail="full")
    assert not {"current_price", "last_price"} & set(answer)
    assert answer["forecast"][0]["value"] == answer["last_target"]
    assert answer["forecast_from"]["anchor"] == "last_completed_bar_close"


@pytest.mark.parametrize("target", [{}, {"target_spec": {"column": "tick_volume"}}])
def test_after_a_pause_the_first_row_is_the_bar_that_runs(monkeypatch, target):
    Market("2026-12-22 23:20").install(monkeypatch, server_tz="America/New_York+7").load("US500", "H1", 60)
    answer = _ask(symbol="US500", method="naive", **target)
    # The index rests from 22 to 23 o'clock. Forecasts of its volume had a row for that hour.
    assert answer["last_observation_time"] == "2026-12-22T22:00Z"
    assert [(row["time"], row["bar_state"]) for row in answer["forecast"][:2]] == [
        ("2026-12-22T23:00Z", "forming"), ("2026-12-23T00:00Z", "future"),
    ]


@pytest.mark.parametrize("target", [{}, {"target_spec": {"column": "tick_volume"}}, {"lookback": 60}])
@pytest.mark.parametrize(("timeframe", "horizon"), [("H1", 4), ("M5", 30)])
def test_the_rows_leave_out_the_daily_pause(monkeypatch, timeframe, horizon, target):
    """All rows after the pause of an index were labelled an hour early. On M5, the last 1,000 bars are only four days."""
    Market("2026-12-22 20:20").install(monkeypatch, server_tz="America/New_York+7").load("US500", timeframe, 60)
    answer = _ask(symbol="US500", timeframe=timeframe, horizon=horizon, method="naive", detail="full", **target)
    hours = [row["time"][11:13] for row in answer["forecast"]]
    assert list(dict.fromkeys(hours)) == (["20", "21", "23", "00"] if timeframe == "H1" else ["20", "21", "23"])
    assert answer["calendar_treatment"] == "standard_weekend_skipped_session_hours_of_last_weeks"
    assert "horizon_note" not in answer  # That happens every day.


def test_a_coin_that_no_list_knows_has_no_placeholders_on_a_weekend(monkeypatch):
    """The bars of M5 that a method learns from were from Tuesday to Friday, so its rows seemed to lie in a closure."""
    market = Market("2026-12-18 21:52").install(monkeypatch, server_tz="America/New_York+7")
    market.load("BTCUSD", "M5", 40)
    market.add("PEPEUSD", path="Crypto", price=45_000.0, **CENTS)
    market.bars["PEPEUSD", CODES["M5"]] = market.bars["BTCUSD", CODES["M5"]]
    answer = _ask(symbol="PEPEUSD", timeframe="M5", method="naive")
    assert [row["time"][11:16] for row in answer["forecast"]] == ["21:50", "21:55", "22:00", "22:05"]
    assert "warnings" not in answer and not any("market_status" in row for row in answer["forecast"])


def test_a_forecast_of_a_coin_crosses_the_night_in_which_clocks_change(monkeypatch):
    """The rows went back by an hour, so there was an error instead of a forecast."""
    Market("2026-03-08 05:30").install(monkeypatch, server_tz="America/New_York+7").load("BTCUSD", "H1", 60)
    answer = _ask(symbol="BTCUSD", method="naive")
    assert [row["time"][11:13] for row in answer["forecast"]] == ["05", "06", "07", "08"]


def test_with_a_broker_that_keeps_utc_the_week_begins_before_forex_opens(monkeypatch):
    """The first H4 bar of a week opens at 20:00 on Sunday. It had no row, and is no placeholder for a closed market."""
    market = Market("2026-12-18 20:20")
    market.offset = lambda _epoch: 0.0
    market.install(monkeypatch, server_tz="UTC").load("EURUSD", "H4", 60)
    answer = _ask(timeframe="H4", horizon=3, method="naive")
    assert [row["time"] for row in answer["forecast"]] == ["2026-12-18T20:00Z", "2026-12-20T20:00Z", "2026-12-21T00:00Z"]
    assert not any("market_status" in row for row in answer["forecast"]) and "closure" not in str(answer.get("warnings"))


def test_on_a_holiday_the_rows_begin_when_the_market_opens(monkeypatch):
    """After the early close on Christmas Eve, the first three rows were hours that had passed without a bar."""
    market = Market("2026-12-25 14:00").install(monkeypatch, server_tz="America/New_York+7")
    rows = market.load("US500", "H1", 60)
    market.bars["US500", CODES["H1"]] = rows[rows["time"] <= market.raw(utc("2026-12-24 18:00"))]
    market.symbols["US500"].last_quote = utc("2026-12-24 18:14")
    answer = _ask(symbol="US500", method="naive")
    assert [(row["time"], row["bar_state"]) for row in answer["forecast"][:2]] == [
        ("2026-12-27T23:00Z", "future"), ("2026-12-28T00:00Z", "future"),
    ]
    assert "(holiday)" in answer["horizon_note"]


def test_a_slow_forecast_says_when_its_price_was_read(market, monkeypatch):
    prices, repeat = market(0.0004), NaiveMethod.forecast

    def forecast(*args, **kwargs):
        prices.wait(40 * 60)
        return repeat(*args, **kwargs)

    monkeypatch.setattr(NaiveMethod, "forecast", forecast)
    answer = _ask(method="naive", detail="full")
    assert answer["forecast_from"] == {"time": "2026-12-22T15:30Z", "anchor": "current_price"}
    assert answer["forecast"][0]["bar_state"] == "closed"


@pytest.mark.parametrize("quantity", ["price", "return"])
@pytest.mark.parametrize("method, params", [
    ("naive", {}), ("ensemble", {}), ("analog", {}), ("mc_gbm", {"sigma": 0.001}), ("theta", {"denoise": "ema"}),
])
def test_every_forecast_starts_at_the_present_price(market, method, params, quantity):
    prices = market(0.02)
    settings = {"method": method, "quantity": quantity, "detail": "standard"}
    settings.update(params if "denoise" in params else {"params": params})
    answer = _ask(**settings)
    path = _column(answer, "price" if quantity == "return" else "value")
    # Before, all of them began at the last close, 2% away.
    assert path[0] == pytest.approx(prices.present_price, rel=2e-3)
    assert (_column(answer, "lower_price") < path).all() and (path < _column(answer, "upper_price")).all()
    # A jump that has happened is no forecast of a direction.
    assert abs(answer["forecast_vs_last_price"]["horizon_delta_pct"]) < 0.5
    assert answer["forecast_vs_last_price"]["direction_actionable"] is False
    if quantity == "return":
        # The return of the running bar contains its move so far.
        returns = _column(answer, "return")
        assert returns[0] == pytest.approx(0.02, abs=2e-3)
        np.testing.assert_allclose(prices.last_close * np.exp(np.cumsum(returns)), path, rtol=1e-4)
    if method == "ensemble":
        first = np.mean([values[0] for values in answer["ensemble"]["components"].values()])
        assert first == pytest.approx(answer["forecast"][0]["return" if quantity == "return" else "value"], rel=1e-4)


@pytest.mark.parametrize("method, params", [("naive", {}), ("mc_gbm", {"sigma": 0.001}), ("analog", {})])
def test_the_range_covers_only_the_time_that_is_left(market, method, params):
    widths = []
    for now in ("2026-12-22 15:00:36", "2026-12-22 15:45:00"):  # 99% and 25% of the hour are left.
        market(now=now)
        widths.append(_widths(_ask(method=method, params=params)))
    early, late = widths
    assert late[0] / early[0] == pytest.approx(np.sqrt(0.25 / 0.99), rel=0.1)
    # With three more hours to come, it matters much less.
    assert 0.75 < late[-1] / early[-1] < 1


@pytest.mark.parametrize("detail", ["compact", "summary", "standard", "full"])
def test_a_filter_that_looks_ahead_makes_no_forecast_unusable(market, detail):
    """It smooths only the bars before the forecast, so there is nothing to look at from the future."""
    market()
    answer = _ask(method="naive", denoise={"method": "savgol", "causality": "zero_phase"}, detail=detail)
    assert answer.get("trust_level", "adequate") == "adequate"
    assert not {"trust_blockers", "warnings"} & set(answer)
    assert "its newest values still change when more bars arrive" in answer["denoise_note"]
    assert "denoise_note" not in _ask(method="naive", denoise={"method": "savgol"}, detail=detail)


def test_a_large_move_of_the_running_bar_widens_the_range(market):
    market()
    calm = _widths(_ask(method="naive"))
    market(0.01)
    wild = _widths(_ask(method="naive"))
    assert (wild > 1.3 * calm).all()
    # The move is over. As a claim of the forecast, it would make the range wider than 3%.
    assert wild[0] < 0.02


def test_a_backtest_does_not_know_the_present_price(market):
    """Its bars come from the same loader. Seen from the present price, each past forecast would be 2% off."""
    market(0.02)
    tested = forecast_backtest_run(symbol="EURUSD", timeframe="H1", horizon=4, steps=5, methods=["naive"], json=True)
    assert tested["ranked_methods"][0]["verdict"] == "same_as_benchmark"


def test_the_first_row_is_the_running_bar_even_after_a_hole(market):
    market(missing=3)
    answer = _ask(method="naive", detail="standard")
    assert answer["last_observation_time"] == "2026-12-22T12:00Z"
    assert [row["time"][11:16] for row in answer["forecast"]] == ["15:00", "16:00", "17:00", "18:00"]
    assert [row["bar_state"] for row in answer["forecast"]] == ["forming", "future", "future", "future"]
    assert "forecast_calendar_gaps" not in answer


def test_features_are_those_of_the_bars_in_the_answer(market, monkeypatch):
    """After a pause, they were those of the hours in which no bar had opened."""
    pytest.importorskip("mlforecast")
    market(missing=3)
    known = []

    def look(**settings):
        known.append(settings["future_exog"])
        raise ValueError("enough")

    monkeypatch.setattr(forecast_engine, "_run_registered_forecast_method", look)
    _ask(method="mlf_rf", features={"future_covariates": ["hour"]})
    sine, cosine = known[0].T
    np.testing.assert_allclose(np.arctan2(sine, cosine) * 12 / np.pi % 24, [15, 16, 17, 18])


@pytest.mark.parametrize("method, params, reads", [("naive", {}, 2), ("mc_gbm", {"sigma": 0.001}, 1)])
def test_older_bars_are_loaded_only_for_a_range_that_needs_them(market, method, params, reads):
    terminal = market()
    assert "forecast" in _ask(method=method, params=params, lookback=200)
    assert len(terminal.reads) == reads


@pytest.mark.parametrize("left", [1.0, 0.75, 0.25, 0.0])
def test_a_running_bar_that_moves_as_usual_tells_nothing_new(left):
    """Its move counts by the time that it took, so a bar that has just opened need not have moved."""
    week, moves = 7 * 86_400, 0.001 * np.append(np.resize([1.0, -1.0], 300), np.sqrt(1 - left))
    closes = 100 * np.exp(np.append(0, moves).cumsum())
    until, _, _ = expected_moves(closes, np.arange(len(closes)) * float(week), 5, week, left=left)
    np.testing.assert_allclose(until, 0.001 * np.sqrt(left + np.arange(5)), rtol=1e-9)


def test_the_past_part_of_the_first_bar_is_taken_off_a_range():
    reach = 0.01 * np.sqrt(np.arange(1, 5))  # a random walk
    np.testing.assert_allclose(rest_of_range(reach, 0.25), 0.01 * np.sqrt(np.arange(4) + 0.25))
    np.testing.assert_allclose(rest_of_range(reach, 1.0), reach)
    # A range that hardly grows never gets narrower than the rest of the first bar.
    assert rest_of_range(np.array([0.01, 0.009]), 0.25).tolist() == [0.005, 0.005]
