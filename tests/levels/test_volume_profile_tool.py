"""volume_profile_levels: which ticks and bars it loads, and what the answer says."""

import inspect

import numpy as np
import pandas as pd
import pytest

from mtdata.core import volume_profile
from mtdata.core.pivot import confluence_levels, support_resistance_levels
from mtdata.core.volume_profile import volume_profile_levels
from mtdata.utils.time import format_epoch_utc

from ._terminal import HOUR, Terminal


@pytest.fixture
def market(mt5_module, monkeypatch):
    """Fifty hours of one-minute bars with 100 ticks each. Price stays around 1000."""

    def make(**settings):
        closes = 1_000 + 3 * np.sin(np.arange(3_000) / 40)
        return Terminal(closes, step=60, **settings).plug_in(mt5_module, monkeypatch)

    return make


def _profile(symbol="BTCUSD", **settings):
    return volume_profile_levels.__wrapped__(symbol, **settings)


def _bars(terminal):
    return [count for kind, _timeframe, count in terminal.requests if kind == "bars"]


def _ticks(terminal):
    """Minutes and number of the ticks that were loaded for the profile. For an old quote, 15 minutes more are read."""
    asked = [(int(window.split()[0]), count) for kind, window, count in terminal.requests if kind == "ticks"]
    return [(minutes, count) for minutes, count in asked if minutes > 15]


def _ago(terminal, seconds):
    return str(format_epoch_utc(terminal.path["time"].iloc[-4] - seconds))


class TestWhatIsLoaded:
    def test_quiet_symbol_loads_the_ticks_of_the_window_only(self, market):
        """It used to load whole days of ticks for four hours."""
        terminal = market()
        result = _profile(detail="standard")
        assert (result["profile_source"], result["volume_kind"]) == ("ticks", "tick_count")
        minutes, count = map(sum, zip(*_ticks(terminal)))
        assert 240 <= minutes <= 242 and count == pytest.approx(24_000, rel=0.02)
        assert max(_bars(terminal)) <= 243
        # The ticks are read in two pieces, which share a second.
        assert 0 <= count - result["ticks"] <= 1 and "note" not in result

    def test_busy_symbol_loads_no_ticks_at_all(self, market):
        terminal = market()
        terminal.path["tick_volume"] = 500
        result = _profile()
        assert result["profile_source"] == "m1_bars" and _ticks(terminal) == []
        assert "about 120,000 ticks, more than max_ticks=50,000" in result["note"]
        assert result["volume_kind"] == "tick_volume" and result["price_basis"] == "bid"

    @pytest.mark.parametrize("window", [
        {"start": 4 * HOUR}, {"start": 4 * HOUR, "end": 0}, {"timeframe": "H1", "lookback": 4},
    ])
    def test_window_loads_as_many_bars_as_it_has_minutes(self, market, window):
        """Every window used to load 20,000 bars."""
        terminal = market()
        given = {name: _ago(terminal, value) if name in ("start", "end") else value for name, value in window.items()}
        result = _profile(source="m1_bars", detail="standard", **given)
        assert 239 <= result["m1_bars"] <= 241
        assert max(_bars(terminal)) <= 245

    def test_long_window_uses_bars(self, market):
        terminal = market()
        result = _profile(start=_ago(terminal, 30 * HOUR), max_ticks=200_000)
        assert "longer than max_tick_window_days=1" in result["note"] and _ticks(terminal) == []
        longer = _profile(start=_ago(terminal, 30 * HOUR), max_ticks=200_000, max_tick_window_days=2)
        assert longer["profile_source"] == "ticks"

    def test_ticks_on_request_are_the_newest_ones(self, market):
        terminal = market()
        result = _profile(source="ticks", max_ticks=5_000)
        ((minutes, count),) = _ticks(terminal)
        assert minutes <= 51 and count <= 5_100
        (warning,) = result["warnings"]
        assert warning["code"] == "max_ticks_reached" and "newest 5,000" in warning["message"]

    def test_newest_bars_are_kept(self, market):
        terminal = market()
        result = _profile(start=_ago(terminal, 40 * HOUR), max_m1_bars=600, detail="standard")
        assert result["m1_bars"] == 600
        assert [item["code"] for item in result["warnings"]] == ["max_m1_bars_reached"]
        assert pd.Timestamp(result["window"]["end"]) >= pd.Timestamp.now("UTC") - pd.Timedelta(minutes=2)

    @pytest.mark.parametrize("ticks", [None, 0, 300])
    def test_missing_ticks_fall_back_to_bars(self, market, mt5_module, monkeypatch, ticks):
        monkeypatch.setattr("time.sleep", lambda _seconds: None)  # the pauses between further attempts
        terminal = market()
        serve = terminal.copy_ticks_range
        mt5_module.copy_ticks_range.side_effect = lambda *args: None if ticks is None else serve(*args)[:ticks]
        assert "lacks usable ticks" in _profile()["note"]
        wanted = _profile(source="ticks")
        if ticks is None:
            assert wanted["error_code"] == "history_unavailable"
        elif ticks == 0:
            assert wanted["details"]["parameter"] == "source" and "m1_bars" in wanted["remediation"]
        else:
            assert [item["code"] for item in wanted["warnings"]] == ["ticks_incomplete"]

    def test_a_slow_terminal_does_not_shorten_the_window_unnoticed(self, market, monkeypatch):
        """The search for ticks ends after some seconds. The profile then covered the newest hour without a word."""
        monkeypatch.setattr("mtdata.services.data_service.ticks._LONGEST_SEARCH_SECONDS", -1.0)
        window = {"start": _ago(market(), 1.5 * HOUR)}
        assert "lacks usable ticks" in _profile(**window)["note"]
        (warning,) = _profile(source="ticks", **window)["warnings"]
        assert warning["code"] == "ticks_incomplete" and "too slow" in warning["message"]

    def test_ticks_without_the_wanted_price_name_one_that_works(self, market):
        """Currencies have no last trade."""
        market()
        assert _profile(price_source="last")["profile_source"] == "m1_bars"
        wanted = _profile(source="ticks", price_source="last")
        assert wanted["details"]["parameter"] == "price_source"
        assert "price_source=bid" in wanted["remediation"]

    def test_quotes_without_a_spread_count(self, market):
        """Some brokers often quote bid and ask alike. Such ticks were left out, and the last close was the price."""
        terminal = market(spread=0.0)
        result = _profile()
        assert result["profile_source"] == "ticks" and "warnings" not in result
        assert (result["current_price"], result["current_price_source"]) == (terminal.bid, "live_tick_mid")
        levels = support_resistance_levels.__wrapped__("BTCUSD")
        assert (levels["current_price_source"], levels["spread"]) == ("live_tick_bid", 0)


class TestDefaultWindow:
    def test_covers_the_last_bars_whenever_they_were(self, market, monkeypatch):
        """Shares outside their session and weekends used to end in an error."""
        # While forex is closed, quotes are also looked up in its last 15 minutes. On Saturdays, those can be 20 hours ago.
        monkeypatch.setattr("mtdata.utils.quote.forex_closure_window", lambda _moment: None)
        market(ended=20 * HOUR)
        result = _profile()
        opened, closed = pd.Timestamp(result["window"]["start"]), pd.Timestamp(result["window"]["end"])
        assert abs(closed - opened - pd.Timedelta(hours=4)) <= pd.Timedelta(minutes=1)
        assert closed < pd.Timestamp.now("UTC") - pd.Timedelta(hours=19)
        assert result["current_price_source"] == "last_completed_bar_close"
        assert [item["code"] for item in result["warnings"]] == ["reference_price_fallback_last_close"]

    @pytest.mark.parametrize("past", [False, True])
    def test_hours_without_trading_are_no_part_of_the_window(self, market, past):
        """On weekends the four hours counted as more than a day, so the profile was only an estimate."""
        terminal = market(ended=44 * HOUR)
        result = _profile(end=_ago(terminal, -40 * HOUR) if past else None)
        assert result["profile_source"] == "ticks" and "note" not in result
        assert sum(minutes for minutes, _count in _ticks(terminal)) == 240

    def test_given_window_without_bars_names_the_last_one_before(self, market):
        terminal = market(ended=20 * HOUR)
        last = pd.Timestamp(terminal.path["time"].iloc[-1] + 60, unit="s", tz="UTC")
        result = _profile(start=_ago(terminal, -5 * HOUR))
        assert result["error_code"] == "no_data" and "leave it out" in result["remediation"]
        assert f"closed at {last:%Y-%m-%dT%H:%M}Z" in result["error"]


class TestAnswer:
    @pytest.mark.parametrize(("price", "place"), [(1_010.0, "above"), (990.0, "below"), (1_000.0, "inside")])
    def test_says_where_the_price_stands(self, market, price, place):
        terminal = market()
        terminal.bid, terminal.ask = price, price + 0.02
        result = _profile()
        assert result["position"] == f"{place} the value area"
        assert result["val"] < result["poc"] < result["vah"]
        # Ticks are counted at the middle of bid and ask, bars are bid prices.
        assert (result["current_price"], result["current_price_source"]) == (price + 0.01, "live_tick_mid")
        assert _profile(source="m1_bars")["current_price"] == price

    def test_past_window_stands_for_itself(self, market):
        terminal = market()
        terminal.bid, terminal.ask = 1_500.0, 1_500.02
        window = {"start": _ago(terminal, 9 * HOUR), "end": _ago(terminal, 5 * HOUR)}
        answer = volume_profile_levels("BTCUSD", json=True, **window)
        assert answer["current_price"] == pytest.approx(1_000, abs=4)
        assert "warnings" not in answer and "data_stale" not in answer

    def test_public_answer_is_short(self, market):
        market()
        text = volume_profile_levels("BTCUSD", source="m1_bars")
        assert len(text.splitlines()) <= 20
        assert text.lower().count("one-minute") == 1 and "synthetic" not in text.lower()
        answer = volume_profile_levels("BTCUSD", source="m1_bars", json=True)
        assert set(answer) - {"source", "timezone"} == {
            "success", "symbol", "current_price", "current_price_source", "current_price_as_of", "position", "poc",
            "vah", "val", "value_area_pct", "window", "price_basis", "profile_source", "volume_kind", "bucket_size", "note",
        }

    def test_standard_shows_the_buckets_around_the_poc(self, market):
        market()
        full, standard = _profile(detail="full"), _profile(detail="standard")
        assert len(full["buckets"]) > len(standard["buckets"]) == 50
        assert f"50 of {len(full['buckets'])}" in standard["bucket_note"]
        assert standard["buckets"][0]["price_low"] < standard["poc"] < standard["buckets"][-1]["price_high"]
        assert sum(row["volume"] for row in full["buckets"]) == pytest.approx(full["total_volume"])

    def test_symbol_and_timeframe_can_be_written_differently(self, market):
        terminal = market()
        terminal.info.name = "BTC/USD.x"
        result = _profile("btc/usd.x", timeframe="h1", lookback=2)
        assert (result["symbol"], result["symbol_input"]) == ("BTC/USD.x", "btc/usd.x")

    def test_unknown_symbol_is_named_as_such(self, market, mt5_module):
        market()
        mt5_module.symbol_select.return_value = False
        answer = volume_profile_levels("NOSUCH", json=True)
        assert answer["error_code"] == "symbol_not_found" and "symbols_list" in answer["remediation"]

    @pytest.mark.parametrize("name", ["bucket_size", "bucket_points"])
    def test_buckets_too_narrow_for_the_price_are_refused(self, market, name):
        market()
        result = _profile(**{name: 1e-300})
        assert (result["error_code"], result["details"]["parameter"]) == ("invalid_parameter", name)

    def test_volume_that_does_not_exist_is_named(self, market):
        market()
        result = _profile(source="m1_bars", volume_source="real_volume")
        assert result["details"]["parameter"] == "volume_source" and "real_volume" in result["error"]
        assert "source=ticks" in _profile(volume_source="tick_count", max_ticks=10)["remediation"]


@pytest.mark.parametrize(("settings", "parameter"), [
    ({"max_ticks": True}, "max_ticks"), ({"max_ticks": 10**9}, "max_ticks"), ({"max_m1_bars": 1.01}, "max_m1_bars"),
    ({"max_tick_window_days": 0}, "max_tick_window_days"), ({"max_buckets": None}, "max_buckets"),
    ({"lookback": "2.1", "timeframe": "H1"}, "lookback"), ({"lookback": 5}, "timeframe"),
    ({"start": "2026-08-01", "timeframe": "H1"}, "start"), ({"timeframe": "H9"}, "timeframe"),
    ({"value_area_pct": 101}, "value_area_pct"), ({"value_area_pct": None}, "value_area_pct"),
    ({"bucket_count": 1.5}, "bucket_count"), ({"bucket_points": False}, "bucket_points"),
    ({"bucket_size": float("nan")}, "bucket_size"), ({"bucket_size": 1, "bucket_count": 5}, "bucket_count"),
    ({"source": "bars"}, "source"), ({"price_source": "open"}, "price_source"),
    ({"volume_source": "x"}, "volume_source"),
    ({"source": "m1_bars", "volume_source": "tick_count"}, "volume_source"),
])
def test_wrong_settings_are_refused_before_anything_is_loaded(monkeypatch, settings, parameter):
    monkeypatch.setattr(volume_profile, "create_mt5_gateway", lambda **_kwargs: pytest.fail("asked the terminal"))
    result = _profile(**settings)
    assert (result["error_code"], result["details"]["parameter"]) == ("invalid_parameter", parameter)


def test_reversed_range_is_refused_before_anything_is_loaded(monkeypatch):
    monkeypatch.setattr(volume_profile, "create_mt5_gateway", lambda **_kwargs: pytest.fail("asked the terminal"))
    assert _profile(start="2026-08-20", end="2026-08-01")["error_code"] == "invalid_date_range"


def test_points_need_a_point_size(market):
    market().info.point = None
    assert _profile(bucket_points=2)["details"]["parameter"] == "bucket_points"


def test_reference_price_is_no_setting_any_more():
    assert "reference_price" not in inspect.signature(volume_profile_levels.__wrapped__).parameters


def test_confluence_takes_the_profile_of_its_window(market):
    market()
    zones = confluence_levels.__wrapped__("BTCUSD", sr_timeframe="H1", volume_profile_source="auto", detail="full")
    labels = [row["label"] for row in zones["candidates"] if row["family"] == "volume_profile"]
    assert sorted(labels) == ["Volume profile POC", "Volume profile VAH", "Volume profile VAL"]
    assert zones["volume_profile"]["profile_source"] == "m1_bars"
