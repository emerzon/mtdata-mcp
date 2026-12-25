"""Reading headlines from the terminal's news.dat, on files built like the real ones."""

import os
import sys
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from mtdata.services import news_service as reader
from mtdata.services import unified_news as service
from mtdata.utils import mt5 as terminal
from tests.services.news._feed import ago, mt5_headline, titles
from tests.services.news._file import HEADER_SIZE, record, write

NOON = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def stamp(minutes_ago=0):
    return (NOON - timedelta(minutes=minutes_ago)).timestamp()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "news.dat"


def subjects(path):
    return [item.subject for item in reader.read_news_file(str(path))[0]]


def test_headlines_come_with_their_source_and_time_newest_first(path):
    write(path, [record(stamp(90), "Gold steady"), record(stamp(5), "Fed holds rates", "FXStreet")])
    headlines, about = reader.read_news_file(str(path))
    assert [(item.subject, item.source, item.timestamp) for item in headlines] == [
        ("Fed holds rates", "FXStreet", NOON - timedelta(minutes=5)),
        ("Gold steady", "Wire", NOON - timedelta(minutes=90)),
    ]
    assert about["database_path"] == str(path)
    assert about["parse_health"]["status"] == "ok"


@pytest.mark.parametrize("subject", ["Euro steady", "E" * 128])
def test_zero_bytes_before_a_headline_do_not_hide_it(path, subject):
    # A subject of 128 letters has 256 bytes, so the first byte of its length is a zero, too.
    write(path, [record(stamp(n), f"{n:02d}{subject[2:]}", zeros_before=n) for n in range(30)])
    assert [text[:2] for text in subjects(path)] == [f"{n:02d}" for n in range(30)]


def test_a_headline_that_is_stored_twice_is_listed_once(path):
    write(path, [record(stamp(), "Fed holds rates")] * 3 + [record(stamp(), "Fed holds rates", "Other wire")])
    headlines, about = reader.read_news_file(str(path))
    assert sorted(item.source for item in headlines) == ["Other wire", "Wire"]
    assert about["parse_health"]["duplicates_skipped"] == 2


def test_unreadable_headlines_are_counted_and_do_not_hide_the_others(path):
    without_time = [record(100, f"Broken {n}") for n in range(2)]
    write(path, [record(stamp(1), "First"), *without_time, record(stamp(2), "Second")])
    headlines, about = reader.read_news_file(str(path))
    assert [item.subject for item in headlines] == ["First", "Second"]
    assert about["parse_health"] == {
        "status": "degraded", "candidates_scanned": 4, "records_parsed": 2, "duplicates_skipped": 0,
        "validation_failures": 2,
    }  # fmt: skip


def test_a_file_that_is_cut_off_keeps_the_complete_headlines(path):
    last = record(stamp(1), "Cut off here")
    write(path, [record(stamp(2), "Complete"), last[:-40]])
    assert subjects(path) == ["Complete"]


@pytest.mark.parametrize("damage", [(-6, 7), (0x118 + 12, 27), (0x118 + 12 + 4, 9)])
def test_what_only_looks_like_a_headline_is_none(path, damage):
    # Another kind of the last field, an odd length of the subject, and another kind of the first field.
    place, value = damage
    odd = bytearray(record(stamp(1), "Broken headline"))
    odd[place] = value
    write(path, [bytes(odd), record(stamp(2), "Complete")])
    assert subjects(path) == ["Complete"]


def test_a_file_with_headlines_is_preferred_to_an_empty_one_that_changed_later(tmp_path):
    files = [tmp_path / name for name in ("used.dat", "new.dat")]
    write(files[0], [record(stamp(), "First")])
    write(files[1])
    os.utime(files[0], (1, 1))
    assert reader._rank_news_candidates(files) == str(files[0])


@pytest.mark.parametrize("content", [b"", b"\0" * 428, None])
def test_a_file_without_headlines_is_no_error(path, content):
    if content is None:
        write(path)
    else:
        path.write_bytes(content)
    headlines, about = reader.read_news_file(str(path))
    assert (headlines, about["parse_health"]["status"]) == ([], "empty")


def test_a_large_file_is_not_copied_into_memory(path, monkeypatch):
    seen = []
    monkeypatch.setattr(reader.MT5NewsParser, "_parse_records", lambda self, data: seen.append(type(data)) or [])
    reader.MT5NewsParser(write(path, [record(stamp(), "First")])).parse()
    assert seen == [reader.mmap.mmap]


def test_another_layout_is_refused(path):
    path.write_bytes((HEADER_SIZE + 4).to_bytes(4, "little") + b"\0" * 1000)
    with pytest.raises(ValueError, match="its header has 508 bytes instead of 504"):
        reader.read_news_file(str(path))
    write(path, [record(100, "No time")] * 3)
    with pytest.raises(ValueError, match="None of the 3 headlines"):
        reader.read_news_file(str(path))


def test_a_file_is_read_again_only_after_a_change(path, monkeypatch):
    write(path, [record(stamp(5), "First")])
    parsed = []
    parse = reader.MT5NewsParser.parse
    monkeypatch.setattr(reader.MT5NewsParser, "parse", lambda self: parsed.append(self) or parse(self))
    assert subjects(path) == subjects(path) == ["First"]
    assert len(parsed) == 1
    write(path, [record(stamp(5), "First"), record(stamp(1), "Second")])
    assert subjects(path) == ["Second", "First"]


def test_broker_time_is_read_as_such_also_in_the_hour_that_comes_twice(path, monkeypatch):
    """On 2 November 2025 the clock of most brokers went back from 09:00 to 08:00, from UTC+3 to UTC+2."""
    monkeypatch.setattr(reader, "get_mt5_timestamp_mode", lambda: "server_clock")
    monkeypatch.setattr(terminal.mt5_config, "server_tz_name", "America/New_York+7")
    broker_times = {"Before": "07:30", "Twice": "08:30", "After": "09:30"}
    write(path, [
        record(datetime.fromisoformat(f"2025-11-02T{at}+00:00").timestamp(), subject)
        for subject, at in broker_times.items()
    ])
    headlines, about = reader.read_news_file(str(path))
    assert {item.subject: f"{item.timestamp:%H:%M}" for item in headlines} == {
        "Before": "04:30", "Twice": "06:30", "After": "07:30",
    }
    assert (about["timestamp_mode"], about["parse_health"]["status"]) == ("server_clock", "ok")


@pytest.mark.parametrize("symbol", [None, "EURUSD"])
def test_the_clock_of_the_terminal_is_looked_up_before_its_news_are_read(feed, monkeypatch, symbol):
    seen, ahead = [], {"server_clock": 7200, "native_utc": 0}
    monkeypatch.setattr(service, "ensure_mt5_connection_or_raise", lambda: seen.append("connected"))
    monkeypatch.setattr(service, "broker_now", lambda: seen.append("clock"))
    monkeypatch.setattr(reader, "get_mt5_timestamp_mode", lambda: [*ahead][seen != ["connected", "clock"]])
    monkeypatch.setattr(reader, "_mt5_epoch_to_utc", lambda epoch, *, mode: epoch - ahead[mode])
    feed.mt5 = [mt5_headline("Euro jumps", -110)]  # broker time, two hours ahead of UTC
    answer = feed.news(symbol, detail="full")
    (row,) = answer["related_news" if symbol else "general_news"]
    assert row["published_at"] == "2026-12-02T14:50:00Z"
    about = answer["source_details"]["mt5"]
    assert (about["connected"], about["timestamp_mode"]) == (True, "server_clock")


def test_an_answer_with_headlines_of_the_terminal_says_if_its_clock_is_only_assumed(feed, monkeypatch):
    doubt = {"code": "mt5_clock_assumed", "message": "All times assume UTC."}
    others = [{"code": code, "message": "Prices are old."} for code in ("mt5_broker_connection_error", "pc_clock_wrong")]
    monkeypatch.setattr(service, "terminal_warnings", lambda: [others[0], doubt, others[1]])
    feed.mt5 = [mt5_headline("Euro jumps")]
    assert feed.news("EURUSD")["warnings"] == [doubt]
    assert "warnings" not in feed.news("EURUSD", source="finviz")


def test_a_look_at_the_quotes_shows_the_clock_of_the_terminal(monkeypatch):
    ahead = int(time.time()) + 7200
    quote = SimpleNamespace(name="EURUSD", visible=True, time=ahead, time_msc=ahead * 1000, bid=1.1, ask=1.1, last=0.0)
    module = SimpleNamespace(
        positions_get=lambda: (), symbols_get=lambda *_, **__: (quote,), symbol_info_tick=lambda _name: quote
    )
    monkeypatch.setitem(sys.modules, "MetaTrader5", module)
    monkeypatch.setattr(terminal.mt5_config, "time_offset_minutes", 120)
    terminal.clear_mt5_timestamp_mode_cache()
    try:
        assert terminal.get_mt5_timestamp_mode() == "native_utc"
        assert abs(terminal.broker_now().timestamp() - time.time()) < 5
        assert terminal.get_mt5_timestamp_mode() == "server_clock"
    finally:
        terminal.clear_mt5_timestamp_mode_cache()


@pytest.mark.parametrize("symbol", [None, "EURUSD"])
def test_the_connected_terminal_is_read_not_the_one_that_changed_last(feed, monkeypatch, symbol):
    connected, can_connect = [], [True]
    for name in ("A", "B"):
        folder = feed.folder / "AppData/Roaming/MetaQuotes/Terminal" / name / "bases/Broker/news"
        folder.mkdir(parents=True)
        write(folder / "news.dat", [record(ago(5).timestamp(), f"Euro story of terminal {name}")])
    root = feed.folder / "AppData/Roaming/MetaQuotes/Terminal/A"
    monkeypatch.setattr(service, "find_news_file", reader.find_news_file)
    monkeypatch.setattr(reader.Path, "home", lambda: feed.folder)
    monkeypatch.setattr(service, "ensure_mt5_connection_or_raise", lambda: connected.extend(can_connect))
    info = SimpleNamespace(data_path=str(root))
    monkeypatch.setattr(reader, "mt5", SimpleNamespace(terminal_info=lambda: info if connected else None))
    answer = feed.news(symbol, detail="full")
    assert titles(answer, "related_news" if symbol else "general_news") == ["Euro story of terminal A"]
    assert answer["source_details"]["mt5"]["database_path"].startswith(str(root))
    connected.clear(), can_connect.clear()
    assert titles(feed.news(source="mt5"), "general_news") == ["Euro story of terminal B"]


def test_without_a_terminal_the_other_sources_go_on(feed, monkeypatch):
    def no_terminal():
        raise RuntimeError("no terminal")

    monkeypatch.setattr(service, "ensure_mt5_connection_or_raise", no_terminal)
    feed.mt5 = [mt5_headline("Euro jumps")]
    answer = feed.news("EURUSD", detail="full")
    assert titles(answer, "related_news") == ["Euro jumps"]
    assert answer["source_details"]["mt5"]["connected"] is False


def test_another_pinned_source_does_not_need_the_terminal(feed, monkeypatch):
    monkeypatch.setattr(service, "ensure_mt5_connection_or_raise", lambda: pytest.fail("connected"))
    assert feed.news(source="finviz")["success"] is True


def test_the_answer_names_a_missing_file_and_finds_it_later(feed):
    feed.mt5 = None
    reason = "no news.dat was found in the data folders of MetaTrader 5"
    assert feed.news()["sources_skipped"] == {"mt5": reason}
    assert set(feed.news(detail="full")["sources_skipped"]) == {"mt5", "ycnbc"}
    pinned = feed.news(source="mt5")
    assert pinned["error"] == f"News source 'mt5' is unavailable because {reason}."
    assert pinned["valid_values"]["source"] == ["auto", "finviz"]
    feed.mt5 = [mt5_headline("Euro jumps")]
    answer = feed.news()
    assert titles(answer, "general_news") == ["Euro jumps"] and "sources_skipped" not in answer


def test_an_unreadable_file_is_a_failure_and_a_new_one_is_not(feed, monkeypatch):
    path = feed.folder / "news.dat"
    monkeypatch.setattr(service, "find_news_file", lambda: str(path))
    write(path, [record(100, "No time")] * 3)
    answer = feed.news()
    assert answer["partial"] is True
    assert answer["provider_failures"]["mt5"]["error"].startswith("None of the 3 headlines in the news file")
    path.write_bytes(b"\0" * 428)
    answer = feed.news(detail="full")
    assert answer["partial"] is False
    assert answer["source_details"]["mt5"]["parse_health"]["status"] == "empty"
