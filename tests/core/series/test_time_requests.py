"""What temporal_analyze accepts, and what its answers contain at each level of detail."""

import json
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from mtdata.core import temporal
from mtdata.core.temporal import temporal_analyze
from mtdata.core.tool_texts import summary
from tests.services.candles._market import texts

from ._market import groups


def _ask(symbol="EURUSD", **request):
    return temporal_analyze(symbol=symbol, **{"json": True, **request})


@pytest.fixture
def pair(market):
    market = market()
    market.trade("EURUSD", "H1", days=100)
    market.trade("EURUSD", "D1", days=900)
    return market


@pytest.mark.parametrize(("request_", "words"), [
    ({"start": "2100-01-01", "end": "2100-01-02"}, "in the future"),
    ({"start": "nonsense", "end": "now"}, "start='nonsense'"),
    ({"limit": True}, "limit must be"), ({"offset": False}, "offset must be"), ({"limit": "2.00000000000000001"}, "limit must be"),
    ({"offset": 1.5}, "offset must be"), ({"offset": -1}, "offset must be"), ({"limit": 0}, "limit must be"),
    ({"lookback": 12.1}, "lookback must be"), ({"lookback": 0}, "lookback must be"), ({"min_bars": 2.5}, "min_bars must be"),
    ({"group_by": "quarter"}, "group_by must be"), ({"session_calendar": "mars"}, "session_calendar must be"),
    ({"return_mode": "points"}, "return_mode must be"), ({"detail": "everything"}, "detail"),
    ({"day_of_week": "7"}, "0 to 6 or a name such as Mon"), ({"day_of_week": "xyz"}, "day_of_week"), ({"day_of_week": "mo"}, "day_of_week"),
    ({"month": "0"}, "1 to 12 or a name such as Jan"), ({"month": "notamonth"}, "month"),
    ({"time_range": "0900"}, "08:00-16:00"), ({"time_range": "ab:cd-ef:gh"}, "08:00-16:00"), ({"time_range": "24:00-25:00"}, "08:00-16:00"),
    ({"time_range": "09:00-12:00-15:00"}, "08:00-16:00"), ({"time_range": "10:00-10:00"}, "different times"),
    ({"timezone": "London-ish"}, "IANA name"),
    ({"timeframe": "D1", "group_by": "hour"}, "M15 or H1"), ({"timeframe": "W1", "group_by": "session"}, "M15 or H1"),
    ({"timeframe": "W1", "group_by": "dow"}, "D1 or shorter bars"),
])
def test_a_wrong_argument_is_named_before_the_terminal_is_asked(request_, words):
    with patch.object(temporal, "create_mt5_gateway") as gateway:
        answer = temporal_analyze.__wrapped__("EURUSD", **request_)
    assert answer["success"] is False
    assert words in answer["error"]
    gateway.assert_not_called()


@pytest.mark.parametrize(("name", "value", "first", "expected"), [
    ("day_of_week", "0", 0, 0), ("day_of_week", "Mon", 0, 0), ("day_of_week", " fri ", 0, 4), ("day_of_week", "tues", 0, 1),
    ("day_of_week", "SUNDAY", 0, 6), ("month", "1", 1, 1), ("month", "sept", 1, 9), ("month", "May", 1, 5), ("month", "december", 1, 12),
])
def test_weekdays_and_months_have_numbers_and_names(name, value, first, expected):
    names = temporal.MONTHS if first else temporal.WEEKDAYS
    assert temporal._number_of(name, value, names, first) == expected


def test_answers_say_which_clock_the_hours_follow(pair, monkeypatch):
    from mtdata.bootstrap.settings import mt5_config

    def asked(**request):
        answer = _ask(detail="standard", **request)
        return answer["timezone"], answer["timezone_source"]

    assert asked(timezone="Europe/London") == ("Europe/London", "request")
    monkeypatch.setattr(mt5_config, "client_tz_name", "Asia/Tokyo")
    assert asked() == ("Asia/Tokyo", "client_config")
    monkeypatch.setattr(mt5_config, "client_tz_name", None)
    monkeypatch.setattr("mtdata.bootstrap.settings._detect_local_client_tz", lambda: ZoneInfo("America/Chicago"))
    assert asked() == ("America/Chicago", "local_computer")
    monkeypatch.setattr("mtdata.bootstrap.settings._detect_local_client_tz", lambda: None)
    assert asked() == ("UTC", "default_utc")
    assert _ask()["timezone"] == "UTC"  # The short answer needs it, too: its rows are hours.


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
def test_a_translated_name_is_shown_at_every_level(pair, detail):
    answer = _ask("EUR/USD", detail=detail)
    assert (answer["symbol"], answer["symbol_input"]) == ("EURUSD", "EUR/USD")


def test_each_level_adds_to_the_one_before(pair):
    compact, standard, full = (_ask(detail=detail) for detail in ("compact", "standard", "full"))
    assert set(compact["groups"][0]) == {
        "group", "days", "avg_return_pct", "up_days_pct", "volatility_pct", "avg_range_pct", "median_volume", "avg_spread_pct",
    }
    assert set(standard["groups"][0]) == set(compact["groups"][0]) | {"median_return_pct", "bars", "p_value"}
    assert standard["overall"]["days"] == 61  # By the trading day, whatever is compared.
    assert standard["volume_source"] == full["volume_source"] == "tick_volume"
    assert set(groups(compact, "median_volume").values()) == {1_200}
    assert list(compact)[:6] == ["success", "symbol", "timeframe", "group_by", "verdict", "best"]
    assert compact["return_definition"] == (
        "For each hour: the move on one trading day, without what happened over nights and weekends."
    )
    assert len(json.dumps(compact)) < 6_000


def test_a_summary_has_the_findings_without_the_table(pair):
    answer = _ask(detail="summary")
    assert "groups" not in answer
    assert {"verdict", "best", "most_active", "quietest", "overall"} <= set(answer)


def test_the_published_summary_warns_of_returns():
    """It ended after the first sentence, because the line after it announced something with a colon."""
    assert "best names a group only if it rose by more than chance explains" in summary(temporal_analyze.__doc__)


def test_sessions_are_explained_with_the_clock_of_the_answer(pair):
    answer = _ask(group_by="session", timezone="Europe/London")
    assert answer["session_definition"]["calendar"] == "fx"
    assert answer["session_definition"]["clock"] == "Europe/London"
    assert list(groups(answer)) == ["asia", "london", "london ny overlap", "ny", "off session"]


@pytest.mark.parametrize(("symbol", "calendar"), [("US500", "fx"), ("TSLA.NAS", "equity"), ("BTCUSD", "continuous_24_7")])
def test_the_calendar_follows_from_the_symbol(market, symbol, calendar):
    market = market()
    market.trade(symbol, "H1", days=60)
    answer = _ask(symbol, group_by="session", detail="full")
    assert answer["session_calendar"] == answer["session_definition"]["calendar"] == calendar
    assert ("off hours" in groups(answer)) == (symbol == "BTCUSD")
    assert _ask(symbol, session_calendar="fx", detail="full")["session_calendar"] == "fx"


def test_all_tables_at_once_have_one_finding_each(pair):
    answer = _ask(group_by="all", lookback=1_440)
    assert list(answer["findings"]) == ["dow", "hour", "session"]
    assert {row["dimension"] for row in answer["groups"]} == {"dow", "hour", "session"}
    assert "Months are left out" in texts(answer)
    assert all(finding["verdict"] for finding in answer["findings"].values())

    daily = _ask(timeframe="D1", group_by="all", lookback=780)
    assert list(daily["findings"]) == ["dow", "month"]
    assert len(daily["groups"]) == 5 + 12


def test_months_need_two_years(pair):
    one_year = _ask(timeframe="D1", group_by="month", lookback=250)
    assert one_year["best"] is None
    assert "at least 20 trading days from 2 years per month" in one_year["verdict"]
    assert set(groups(_ask(timeframe="D1", group_by="month", lookback=600), "years").values()) == {None}
    years = groups(_ask(timeframe="D1", group_by="month", lookback=600, detail="full"), "years")
    assert years["Jan"] == 2 and years["Dec"] == 3


def test_weekly_bars_are_no_trading_days(market):
    market = market()
    market.trade("BTCUSD", "W1", days=2_000)
    answer = _ask("BTCUSD", timeframe="W1", detail="full")
    assert groups(answer, "bars")["Jan"] >= 20 and "days" not in answer["groups"][0]
    assert answer["overall"]["bars"] == 260 and "days" not in answer["overall"]
    assert "the move of one W1 bar from close to close" in answer["return_definition"]
    few = _ask("BTCUSD", timeframe="W1", lookback=120)
    assert "bars" in few["groups"][0]
    assert "a judgement needs at least 20 bars from 2 years per month" in few["verdict"]


def test_daily_bars_follow_the_clock_of_the_broker_and_not_that_of_the_reader(market):
    market = market()
    market.trade("BTCUSD", "D1", days=400)
    here, there = (_ask("BTCUSD", timeframe="D1", timezone=zone) for zone in ("UTC", "Asia/Tokyo"))
    assert here["groups"] == there["groups"]
    assert here["return_definition"] == there["return_definition"] == (
        "For each weekday: the move of one D1 bar from close to close. So it contains the move over the night or weekend "
        "before it."
    )


def test_min_bars_leaves_groups_out_of_every_table(pair):
    bars = groups(_ask(group_by="hour", lookback=1_430, detail="full"), "bars")
    assert set(bars.values()) == {58, 59, 60}
    fewer = _ask(group_by="hour", lookback=1_430, min_bars=60)
    assert list(groups(fewer)) == [hour for hour, count in bars.items() if count == 60]
    left_out = ", ".join(hour for hour, count in bars.items() if count < 60)
    assert f"Left out, because they have too few bars: {left_out}." in texts(fewer)
    assert _ask(min_bars=100_000)["error_code"] == "insufficient_data"


@pytest.mark.parametrize("group_by", ["hour", "all"])
def test_pages_add_up_to_the_table(pair, group_by):
    whole = _ask(group_by=group_by)
    pages, offset = [], 0
    while True:
        page = _ask(group_by=group_by, limit=7, offset=offset)
        assert page["verdict"] == whole["verdict"] if group_by == "hour" else page["findings"] == whole["findings"]
        pages += page["groups"]
        if not page["pagination"]["has_more"]:
            break
        offset = page["pagination"]["next_offset"]
    assert pages == whole["groups"]
