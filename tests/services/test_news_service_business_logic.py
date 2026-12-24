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
