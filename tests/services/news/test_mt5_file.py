"""Reading headlines from the terminal's news.dat, on files built like the real ones."""

from datetime import datetime, timedelta, timezone

import pytest

from mtdata.services.news_service import MT5NewsParser, get_mt5_news
from tests.services.news._file import record, write

NOON = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def stamp(minutes_ago=0):
    return (NOON - timedelta(minutes=minutes_ago)).timestamp()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "news.dat"


def test_headlines_come_with_their_source_and_time_newest_first(path):
    write(path, [record(stamp(90), "Gold steady"), record(stamp(5), "Fed holds rates", "FXStreet")])
    result = get_mt5_news(str(path))
    assert [(row["subject"], row["source"], row["published_at"]) for row in result["news"]] == [
        ("Fed holds rates", "FXStreet", NOON - timedelta(minutes=5)),
        ("Gold steady", "Wire", NOON - timedelta(minutes=90)),
    ]
    assert result["parse_health"]["status"] == "ok"


def test_only_headlines_since_a_time_are_given_with_the_time_of_the_oldest(path):
    write(path, [record(stamp(minutes), f"Story of {minutes}") for minutes in (5, 60, 90)])
    result = get_mt5_news(str(path), since=NOON - timedelta(minutes=60))
    assert [row["subject"] for row in result["news"]] == ["Story of 5", "Story of 60"]
    assert result["oldest"] == NOON - timedelta(minutes=90)


@pytest.mark.parametrize("subject", ["Euro steady", "E" * 128])
def test_zero_bytes_before_a_headline_do_not_hide_it(path, subject):
    # A subject of 128 letters has 256 bytes, so the first byte of its length is a zero, too.
    write(path, [record(stamp(n), f"{n:02d}{subject[2:]}", zeros_before=n) for n in range(30)])
    parser = MT5NewsParser(str(path))
    assert [item.subject[:2] for item in parser.parse()] == [f"{n:02d}" for n in range(30)]
    assert parser.parse_health["status"] == "ok"


def test_a_headline_that_is_stored_twice_is_listed_once(path):
    write(path, [record(stamp(), "Fed holds rates")] * 3 + [record(stamp(), "Fed holds rates", "Other wire")])
    parser = MT5NewsParser(str(path))
    assert [item.source for item in parser.parse()] == ["Wire", "Other wire"]
    assert parser.parse_health["duplicates_skipped"] == 2


def test_unreadable_headlines_are_counted_and_do_not_hide_the_others(path):
    without_time = [record(100, f"Broken {n}") for n in range(2)]
    write(path, [record(stamp(1), "First"), *without_time, record(stamp(2), "Second")])
    result = get_mt5_news(str(path))
    assert [row["subject"] for row in result["news"]] == ["First", "Second"]
    assert result["parse_health"] == {
        "status": "degraded",
        "candidates_scanned": 4,
        "records_parsed": 2,
        "duplicates_skipped": 0,
        "validation_failures": 2,
    }


def test_a_file_that_is_cut_off_keeps_the_complete_headlines(path):
    last = record(stamp(1), "Cut off here")
    write(path, [record(stamp(2), "Complete"), last[:-40]])
    assert [item.subject for item in MT5NewsParser(str(path)).parse()] == ["Complete"]
