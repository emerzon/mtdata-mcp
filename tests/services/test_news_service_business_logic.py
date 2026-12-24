from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from mtdata.services import news_service as svc


def test_parser_memory_maps_database_instead_of_reading_it_whole(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "news.dat"
    header = bytearray(svc.MT5NewsParser.HEADER_SIZE)
    header[:4] = svc.struct.pack("<I", svc.MT5NewsParser.HEADER_SIZE)
    path.write_bytes(bytes(header) + b"record padding" * 20)
    parser = svc.MT5NewsParser(str(path))
    observed = {}

    def parse_records(data):
        observed["is_mmap"] = isinstance(data, svc.mmap.mmap)
        return []

    monkeypatch.setattr(parser, "_parse_records", parse_records)

    assert parser.parse() == []
    assert observed == {"is_mmap": True}


def _record(timestamp: datetime, subject: str = "Fed preview"):
    return SimpleNamespace(
        timestamp=timestamp,
        category="FXStreet",
        source="FXStreet",
        subject=subject,
        to_dict=lambda now=None: {
            "subject": subject,
            "category": "FXStreet",
            "source": "FXStreet",
            "published_at": timestamp.isoformat(),
        },
    )


def test_get_mt5_news_returns_typed_error_for_inverted_date_range(monkeypatch) -> None:
    class FakeParser:
        header_info = {"version": 1}
        parse_health = {"status": "ok", "candidates_scanned": 1, "records_parsed": 1,
                        "duplicates_skipped": 0, "validation_failures": 0}

        def __init__(self, path: str) -> None:
            assert path == "C:/tmp/news.dat"

        def parse(self):
            return [_record(datetime(2026, 3, 15, tzinfo=timezone.utc))]

    monkeypatch.setattr(svc, "MT5NewsParser", FakeParser)
    monkeypatch.setattr(svc, "_use_client_tz", lambda: False)

    result = svc.get_mt5_news(
        news_db_path="C:/tmp/news.dat",
        from_date="2026-03-20",
        to_date="2026-03-10",
    )

    assert result["success"] is False
    assert result["error_code"] == "invalid_date_range"
    assert result["retryable"] is False
    assert result["error"] == "from_date must be before or equal to to_date"
    assert result["count"] == 0
    assert result["news"] == []
    assert "from_date" in result["remediation"]


def test_mt5_news_record_preserves_absolute_published_time() -> None:
    published_at = datetime(2026, 3, 15, 12, 34, 56, tzinfo=timezone.utc)

    item = svc.MT5NewsRecord(
        timestamp=published_at,
        subject="Fed preview",
        category="FXStreet",
        source="FXStreet",
    ).to_dict(now=published_at + timedelta(minutes=10))

    assert item["published_at"] == "2026-03-15T12:34:56+00:00"
    assert item["relative_time"] == "10 minutes ago"


def test_get_mt5_news_reports_invalid_date_filter_as_input_error(monkeypatch) -> None:
    class FakeParser:
        header_info = {"version": 1}
        parse_health = {"status": "ok", "candidates_scanned": 1, "records_parsed": 1,
                        "duplicates_skipped": 0, "validation_failures": 0}

        def __init__(self, path: str) -> None:
            assert path == "C:/tmp/news.dat"

        def parse(self):
            return [_record(datetime(2026, 3, 15, tzinfo=timezone.utc))]

    monkeypatch.setattr(svc, "MT5NewsParser", FakeParser)
    monkeypatch.setattr(svc, "_use_client_tz", lambda: False)

    result = svc.get_mt5_news(
        news_db_path="C:/tmp/news.dat",
        from_date="not-a-date",
    )

    assert "Invalid news date filter" in result["error"]
    assert "ISO dates" in result["hint"]


def test_get_mt5_news_clamps_limit_at_service_layer(monkeypatch) -> None:
    class FakeParser:
        header_info = {"version": 1}
        parse_health = {"status": "ok", "candidates_scanned": 600, "records_parsed": 600,
                        "duplicates_skipped": 0, "validation_failures": 0}

        def __init__(self, path: str) -> None:
            assert path == "C:/tmp/news.dat"

        def parse(self):
            return [
                _record(datetime(2026, 3, 15, tzinfo=timezone.utc), subject=f"Item {idx}")
                for idx in range(600)
            ]

    monkeypatch.setattr(svc, "MT5NewsParser", FakeParser)
    monkeypatch.setattr(svc, "_use_client_tz", lambda: False)

    result = svc.get_mt5_news(news_db_path="C:/tmp/news.dat", limit=999)

    assert result["success"] is True
    assert result["limit"] == 500
    assert result["count"] == 500


def test_get_mt5_news_does_not_double_wrap_missing_file_error() -> None:
    result = svc.get_mt5_news(news_db_path="C:/definitely-missing/news.dat")

    assert result["error"].count("News database not found:") == 1


def test_parse_header_rejects_unknown_layout_size() -> None:
    parser = svc.MT5NewsParser("unused.dat")
    header = (508).to_bytes(4, "little") + b"\x00" * 500

    with pytest.raises(ValueError, match="Unsupported MT5 news.dat layout"):
        parser._parse_header(header)


def test_parse_header_rejects_truncated_file() -> None:
    parser = svc.MT5NewsParser("unused.dat")

    with pytest.raises(ValueError, match="truncated"):
        parser._parse_header(b"\x00" * 100)


# ---------- parse_health diagnostics ----------

def test_parse_health_ok_when_all_candidates_succeed() -> None:
    parser = object.__new__(svc.MT5NewsParser)
    parser.parse_stats = {
        "candidates_scanned": 10, "records_parsed": 10,
        "duplicates_skipped": 0, "validation_failures": 0,
    }
    health = parser.parse_health
    assert health["status"] == "ok"
    assert health["candidates_scanned"] == 10
    assert health["records_parsed"] == 10


def test_parse_health_degraded_when_some_failures() -> None:
    parser = object.__new__(svc.MT5NewsParser)
    parser.parse_stats = {
        "candidates_scanned": 10, "records_parsed": 7,
        "duplicates_skipped": 0, "validation_failures": 3,
    }
    assert parser.parse_health["status"] == "degraded"


def test_parse_health_failed_when_all_fail() -> None:
    parser = object.__new__(svc.MT5NewsParser)
    parser.parse_stats = {
        "candidates_scanned": 5, "records_parsed": 0,
        "duplicates_skipped": 0, "validation_failures": 5,
    }
    assert parser.parse_health["status"] == "failed"


def test_parse_health_empty_when_no_candidates() -> None:
    parser = object.__new__(svc.MT5NewsParser)
    parser.parse_stats = {
        "candidates_scanned": 0, "records_parsed": 0,
        "duplicates_skipped": 0, "validation_failures": 0,
    }
    assert parser.parse_health["status"] == "empty"


def test_get_mt5_news_includes_parse_health_in_response(monkeypatch) -> None:
    class FakeParser:
        header_info = {"version": 1}
        parse_health = {"status": "degraded", "candidates_scanned": 5,
                        "records_parsed": 3, "duplicates_skipped": 0,
                        "validation_failures": 2}

        def __init__(self, path: str) -> None:
            pass

        def parse(self):
            return [_record(datetime(2026, 3, 15, tzinfo=timezone.utc))]

    monkeypatch.setattr(svc, "MT5NewsParser", FakeParser)
    monkeypatch.setattr(svc, "_use_client_tz", lambda: False)

    result = svc.get_mt5_news(news_db_path="C:/tmp/news.dat")
    assert result["parse_health"]["status"] == "degraded"
    assert result["parse_health"]["validation_failures"] == 2


def test_terminal_root_from_mt5_api_uses_shared_adapter(tmp_path, monkeypatch) -> None:
    root = tmp_path / "terminal"
    root.mkdir()
    monkeypatch.setattr(
        svc.mt5,
        "terminal_info",
        lambda: SimpleNamespace(data_path=str(root)),
    )

    assert svc._terminal_root_from_mt5_api() == root


def test_terminal_root_from_mt5_api_returns_none_without_session(monkeypatch) -> None:
    monkeypatch.setattr(svc.mt5, "terminal_info", lambda: None)

    assert svc._terminal_root_from_mt5_api() is None
