"""When does an answer hold the whole period, and how do the pages add up to it?"""

import pytest

from mtdata.core.data import data_fetch_candles

from ._market import codes, texts, times

# From Monday's opening to Tuesday's close, the stock has 531 bars of five minutes in seven days.
STOCK = {"symbol": "TSLA.NAS", "timeframe": "M5", "start": "2026-12-14T14:30Z", "end": "2026-12-22T21:00Z"}


def _pages(market, **request):
    pages, cursor = [], None
    while True:
        answer = market.ask(**request, **({"cursor": cursor} if cursor else {}))
        assert answer["success"], answer
        pages.append(answer)
        page = answer.get("pagination", {})
        assert bool(page.get("has_more")) is ("next_cursor" in page)
        cursor = page.get("next_cursor")
        if not cursor:
            return pages


@pytest.mark.parametrize("selection", ["first_n", "last_n"])
@pytest.mark.parametrize("extra", [
    {}, {"indicators": "sma(20)"}, {"indicators": "rsi(14)", "denoise": {"method": "ema"}}, {"timestamp_format": "epoch"},
], ids=str)
def test_the_pages_add_up_to_the_period(market, selection, extra):
    market = market("2026-12-22 21:30")
    market.load("TSLA.NAS", "M5", 60)
    whole = market.ask(**STOCK, limit=5000, **extra)

    pages = _pages(market, **STOCK, limit=75, selection=selection, **extra)

    ordered = pages if selection == "first_n" else pages[::-1]
    rows = [row for page in ordered for row in page["data"]]
    assert [row.pop("time") for row in rows] == [row.pop("time") for row in whole["data"]]
    assert rows == [pytest.approx(row, abs=0.0101) for row in whole["data"]]
    assert [page["range_complete"] for page in pages] == [False] * (len(pages) - 1) + [True]
    assert len(pages) == 1 + (len(rows) - 1) // 75
    assert [page["pagination"]["offset"] for page in pages] == [75 * number for number in range(len(pages))]


def test_a_simplified_period_is_shown_from_its_first_to_its_last_bar(market):
    market = market()
    market.load("EURUSD", "H1", 400)

    answer = market.ask(start="2026-01-01", end="2026-12-01", simplify=True)

    assert (times(answer)[0], times(answer)[-1]) == ("2026-01-01T00:00Z", "2026-12-01T23:00Z")
    assert len(answer["data"]) == 200
    assert answer["range_complete"] is True
    assert "pagination" not in answer
    assert answer["simplify"]["original_rows"] > 5000


def test_a_simplified_page_continues_where_its_source_ended(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    period = {"start": "2026-12-01", "end": "2026-12-22T14:00Z"}
    whole = times(market.ask(**period, limit=5000))

    pages = _pages(market, **period, limit=100, simplify={"method": "lttb", "points": 10})

    assert [len(page["data"]) for page in pages[:-1]] == [10] * (len(pages) - 1)
    assert [times(page)[0] for page in pages] == whole[::100]
    assert pages[0]["range_complete"] is False
    assert "The answer covers only 2026-12-01T00:00Z to" in texts(pages[0])


def test_a_short_answer_is_not_simplified(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    assert len(market.ask(limit=50, simplify=True)["data"]) == 50


def test_more_bars_than_can_be_loaded_are_named(market, monkeypatch):
    monkeypatch.setattr("mtdata.core.data.use_cases.MAX_HISTORY_BARS", 1000)
    market = market()
    market.load("EURUSD", "H1", 200)

    answer = market.ask(start="2026-08-01", end="2026-12-01", simplify=True)

    assert answer["range_complete"] is False
    assert f"covers only {times(answer)[0]} to {times(answer)[-1]}" in texts(answer)
    assert answer["pagination"]["next_cursor"]


@pytest.mark.parametrize("request_", [{"end": "2026-12-22T14:00Z"}, {"end": "now"}, {"end": "2026-12-21"}])
def test_an_end_alone_asks_for_the_bars_before_it(market, request_):
    market = market()
    market.load("EURUSD", "H1", 10)

    answer = market.ask(limit=3, **request_)

    assert len(answer["data"]) == 3
    assert answer["range_complete"] is True
    assert "range_incomplete_reason" not in answer
    assert codes(answer) == []
    assert texts(answer) == ""
    earlier = market.ask(limit=3, **request_, cursor=answer["pagination"]["next_cursor"])
    assert times(market.ask(limit=6, **request_)) == times(earlier) + times(answer)


def test_an_answer_says_once_that_it_is_cut(market):
    market = market()
    market.load("EURUSD", "H1", 40)

    answer = market.ask(start="2026-12-01", end="2026-12-10", limit=24)

    assert texts(answer) == (
        "The answer covers only 2026-12-01T00:00Z to 2026-12-01T23:00Z. For later candles, pass pagination.next_cursor as "
        "cursor, or raise limit."
    )
    assert set(answer) == {
        "success", "symbol", "timeframe", "data", "volume_type", "price_currency", "price_basis", "timestamp_format",
        "time_normalization", "forming_candle_status", "query_applied", "range_complete", "range_incomplete_reason",
        "pagination", "warnings", "data_as_of", "data_as_of_basis", "source",
    }
    assert set(answer["pagination"]) == {
        "offset", "limit", "returned", "has_more", "total", "next_cursor", "continuation_direction",
    }
    assert answer["query_applied"] == {
        "resolved_start": "2026-12-01T00:00:00Z", "resolved_end": "2026-12-10T23:59:59.999999Z",
    }


@pytest.mark.parametrize("selection", ["first_n", "last_n"])
def test_old_pages_do_not_doubt_their_age(market, selection):
    market = market()
    market.load("EURUSD", "H1", 40)
    for page in _pages(market, start="2026-12-01", limit=60, selection=selection):
        assert "freshness_unverified" not in codes(page)
        assert "data_stale" not in codes(page)


def test_the_total_is_named_if_the_whole_period_was_read(market):
    market = market()
    market.load("EURUSD", "H1", 40)
    period = {"start": "2026-12-15", "end": "2026-12-15"}
    pages = _pages(market, **period, limit=20)
    assert [page["pagination"]["total"] for page in pages] == [24, 24]


def test_a_limit_nobody_asked_for_excludes_no_candles(market):
    market = market()
    market.load("EURUSD", "H1", 40)
    answer = market.ask(start="2026-12-15", end="2026-12-15", simplify=True, detail="full")
    assert answer["meta"]["quality"]["candle_counts"]["excluded"] == {"total": 0}


@pytest.mark.parametrize(("timeframe", "period", "candles"), [
    ("M5", {"start": "yesterday", "end": "yesterday"}, 288),
    ("H1", {"start": "last week", "end": "last week"}, 120),  # It runs from Monday to Sunday.
    ("H1", {"start": "2 days ago", "end": "now"}, 41),
    ("H1", {"start": "2026-12-18"}, 63),
])
def test_dates_without_a_limit_return_the_whole_period(market, timeframe, period, candles):
    market = market()
    market.load("EURUSD", timeframe, 40)

    answer = market.ask(timeframe=timeframe, **period)

    assert len(answer["data"]) == candles
    assert "pagination" not in answer
    assert "covers only" not in texts(answer)


@pytest.mark.parametrize("period", [{"start": "2026-11-01", "end": "2026-11-30"}, {"start": "2026-11-01"}])
def test_a_long_period_starts_with_its_first_300_candles(market, period):
    market = market()
    market.load("EURUSD", "H1", 60)

    pages = _pages(market, **period)

    assert [len(page["data"]) for page in pages[:-1]] == [300] * (len(pages) - 1)
    assert times(pages[0])[0] == "2026-11-01T22:00Z"
    assert times(pages[-1])[-1] == ("2026-11-30T23:00Z" if "end" in period else "2026-12-22T14:00Z")


def test_the_text_says_first_that_candles_are_missing(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    text = data_fetch_candles(symbol="EURUSD", start="2026-11-01", end="2026-11-30")
    assert "The answer covers only 2026-11-01T22:00Z to" in text[:text.index("\ndata[300]")]


def test_an_empty_period_names_the_limit_that_was_used(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    weekend = {"start": "2026-12-19", "end": "2026-12-19"}
    assert market.ask(**weekend)["pagination"]["limit"] == 300
    assert market.ask(**weekend, limit=7)["pagination"]["limit"] == 7


def test_no_dates_mean_the_latest_20_candles(market):
    market = market()
    market.load("EURUSD", "H1", 10)
    assert len(market.ask()["data"]) == len(market.ask(end="now")["data"]) == 20
