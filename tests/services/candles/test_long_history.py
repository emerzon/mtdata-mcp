"""Where does the first candle of a period lie if MT5 has none for months or years after its start?"""

from random import Random

import numpy as np
import pytest

from ._market import CODES, codes, times

pytestmark = pytest.mark.usefixtures("before_history")
DAYS = {"M5": 90, "H1": 700, "D1": 4000}


@pytest.fixture
def with_holes(market):
    """A coin that was traded for a few bars, not at all for a while, and then with another interruption."""

    def load(timeframe):
        opened = market()
        bars = opened.load("BTCUSD", timeframe, DAYS[timeframe])
        part = len(bars) // 5
        opened.bars["BTCUSD", CODES[timeframe]] = np.concatenate([bars[:5], bars[part:2 * part], bars[3 * part:]])
        return opened

    return load


@pytest.mark.parametrize("timeframe", list(DAYS))
def test_a_period_begins_with_its_first_bar_wherever_that_is(with_holes, timeframe):
    market = with_holes(timeframe)
    request = {"symbol": "BTCUSD", "timeframe": timeframe, "indicators": "sma(3)"}
    every = market.ask(**request, limit=30_000)["data"]
    first, random = np.datetime64(every[0]["time"][:-1]), Random(timeframe)
    in_the_history = [str(first + random.randrange(DAYS[timeframe] * 1440)) for _ in range(25)]
    for start in ["1970-01-01T00:00", "1999-06-30T12:00", *in_the_history]:
        answer = market.ask(**request, start=f"{start}Z", limit=7)
        assert answer["data"] == [row for row in every if row["time"] >= f"{start}Z"][:7], start


@pytest.mark.parametrize("period", [{"start": "1990-01-01"}, {"start": "1990-01-01", "end": "2026-12-01"}])
def test_few_bars_are_loaded_to_find_the_first_one(market, period):
    """Each step began at the start and doubled its length, so 20 candles could load millions of minutes."""
    market = market()
    first = market.load("BTCUSD", "M5", 200)["time"][0]

    answer = market.ask("BTCUSD", "M5", limit=20, **period)

    assert times(answer)[0] == f"{np.datetime64(int(first - market.offset(first)), 's')}"[:16] + "Z"
    assert sum(bars for _, bars in market.reads) <= 10 * 288 + 20
    assert len(market.reads) <= 25  # The adapter repeats the eight that MT5 answers with an error.


@pytest.mark.parametrize("start", ["1970-01-01", "1970-01-02", "1970"])
@pytest.mark.parametrize("timeframe", ["M5", "H1", "D1", "W1"])
def test_everything_since_1970_is_a_valid_period(market, timeframe, start):
    """The broker's first of January 1970 begins two hours before the one in UTC, so daily bars were refused."""
    market = market()
    market.load("EURUSD", timeframe, 60)
    answer = market.ask(timeframe=timeframe, start=start, limit=2)
    assert times(answer) == times(market.ask(timeframe=timeframe, limit=20_000))[:2]
    assert "history_starts_later" in codes(answer)


def test_a_period_before_the_history_says_when_that_begins(market, before_history):
    """The answer was only empty, as if nobody had traded."""
    market = market()
    market.load("EURUSD", "H1", 51)
    answer = market.ask(start="2026-03-03", end="2026-03-05")
    if before_history == "error":
        assert "history begins after the requested period" in answer["remediation"]
    else:
        assert (answer["data"], answer["empty_reason"]) == ([], "history_starts_later")
        assert answer["note"] == "MT5 has no H1 bars of EURUSD before 2026-11-01T22:00Z."


def test_a_terminal_that_does_not_answer_is_not_taken_for_a_missing_history(market, monkeypatch):
    """A terminal that downloads old bars is silent for a while. Then the answer began years too late."""
    market = market()
    market.load("BTCUSD", "D1", 4000)
    read, market.is_silent = market.copy_rates_from, False

    def read_or_be_silent(name, timeframe, until, count):
        market.is_silent = until.year < 2020
        return None if market.is_silent else read(name, timeframe, until, count)

    monkeypatch.setattr(market, "copy_rates_from", read_or_be_silent)
    monkeypatch.setattr(market, "last_error", lambda: (-10005 if market.is_silent else -1, "Call failed"))

    answer = market.ask("BTCUSD", "D1", start="1990-01-01", limit=5)

    assert answer["error_code"] == "data_fetch_candles_provider_failure"
    assert answer["details"]["mt5_error_code"] == -10005


@pytest.mark.parametrize("timeframe", ["M1", "H1"])
def test_a_period_that_starts_on_a_weekend_begins_when_the_market_opens(market, timeframe):
    market = market()
    market.load("EURUSD", timeframe, 10)
    answer = market.ask(timeframe=timeframe, start="2026-12-19", limit=3)
    assert times(answer) == {
        "M1": ["2026-12-20T22:00Z", "2026-12-20T22:01Z", "2026-12-20T22:02Z"],
        "H1": ["2026-12-20T22:00Z", "2026-12-20T23:00Z", "2026-12-21T00:00Z"],
    }[timeframe]


def test_a_page_can_need_several_reads(market, monkeypatch):
    """The stock is traded for 6.5 of 24 hours, so 300 bars of five minutes take 4 days."""
    market = market()
    market.load("TSLA.NAS", "M5", 60)
    request = {"start": "2026-11-30", "indicators": "obv,mfi(14)"}
    at_once = market.ask("TSLA.NAS", "M5", **request)
    monkeypatch.setattr("mtdata.services.data_service.candles.MAX_HISTORY_BARS", 400)
    monkeypatch.setattr("mtdata.utils.mt5.MAX_BARS_PER_READ", 500)
    market.reads.clear()

    answer = market.ask("TSLA.NAS", "M5", **request)

    assert answer["data"] == at_once["data"]
    assert len(answer["data"]) == 300
    assert (times(answer)[0], times(answer)[-1]) == ("2026-11-30T14:30Z", "2026-12-03T19:55Z")
    assert max(bars for _, bars in market.reads) < 300
