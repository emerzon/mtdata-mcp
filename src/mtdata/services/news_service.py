"""Headlines that the MetaTrader 5 terminal stores in its file news.dat."""

import mmap
import os
import re
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils.mt5 import _mt5_epoch_to_utc, get_mt5_timestamp_mode, mt5
from .news_text import normalize_news_text

# How a headline begins: 12 zero bytes, the length of its subject (below 2048) and the type of that field, 3. More zero
# bytes can stand in front.
_RECORD_START = re.compile(rb"\x00{12}(?=.[\x00-\x07]\x00\x00\x03\x00)", re.DOTALL)


@dataclass(frozen=True)
class MT5NewsRecord:
    """A headline of the terminal."""

    timestamp: datetime
    subject: str
    source: str
    flags: int = 0


class MT5NewsParser:
    """
    Parser for MT5 news.dat binary format.

    Reverse-engineered layout used by current MT5 news.dat files.

    Each headline lives in an inline record with a 12-byte null prefix, followed
    by a subject field (type 3), source field (type 4), and metadata blob
    (type 5). The paired compact index record sits 0x118 bytes earlier and
    stores the Unix timestamp at bytes 20:24.
    """

    HEADER_SIZE = 504
    INDEX_RECORD_DELTA = 0x118
    MIN_TIMESTAMP = 1577836800  # 2020-01-01
    MAX_TIMESTAMP = 2051222400  # 2035-01-01

    def __init__(self, filepath: str, timestamp_mode: Optional[str] = None):
        self.filepath = filepath
        self.timestamp_mode = timestamp_mode
        self.parse_stats = dict.fromkeys(
            ("candidates_scanned", "records_parsed", "duplicates_skipped", "validation_failures"), 0
        )

    def parse(self) -> List[MT5NewsRecord]:
        """Read all headlines of the file, without copying the whole of it into memory."""
        with open(self.filepath, "rb") as file_handle:
            header = file_handle.read(self.HEADER_SIZE)
            if len(header) < self.HEADER_SIZE:
                return []  # a new file, in which the terminal has not stored a headline yet
            header_size = struct.unpack_from("<I", header)[0]
            if header_size != self.HEADER_SIZE:
                raise ValueError(
                    f"Unsupported layout of news.dat: its header has {header_size} bytes instead of {self.HEADER_SIZE}."
                )
            with mmap.mmap(file_handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                return self._parse_records(data)

    @property
    def parse_health(self) -> Dict[str, Any]:
        """Structured diagnostics for the most recent parse run."""
        stats = self.parse_stats
        scanned = stats["candidates_scanned"]
        parsed = stats["records_parsed"]
        failures = stats["validation_failures"]
        if scanned == 0:
            status = "empty"
        elif failures > 0 and parsed == 0:
            status = "failed"
        elif failures > 0:
            status = "degraded"
        else:
            status = "ok"
        return {"status": status, **stats}
    
    def _parse_records(self, data: Any) -> List[MT5NewsRecord]:
        """Parse all news records from the binary data."""
        records: Dict[tuple[datetime, str, str], MT5NewsRecord] = {}
        found = failures = 0
        for match in _RECORD_START.finditer(data, self.HEADER_SIZE):
            found += 1
            record = self._parse_inline_record(data, match.start())
            if record is None:
                failures += 1
            else:
                records.setdefault((record.timestamp, record.subject, record.source), record)
        self.parse_stats = {
            "candidates_scanned": found,
            "records_parsed": len(records),
            "duplicates_skipped": found - failures - len(records),
            "validation_failures": failures,
        }
        return list(records.values())

    def _parse_inline_record(self, data: bytes, offset: int) -> Optional[MT5NewsRecord]:
        """Parse one inline headline record and its paired compact index record."""
        if data[offset:offset + 12] != b'\x00' * 12:
            return None

        try:
            subject_length = struct.unpack('<I', data[offset + 12:offset + 16])[0]
            subject_type = struct.unpack('<H', data[offset + 16:offset + 18])[0]
        except struct.error:
            return None

        if subject_type != 3 or subject_length < 2 or subject_length > 2000 or subject_length % 2 != 0:
            return None

        subject_start = offset + 18
        subject_end = subject_start + subject_length
        if subject_end + 12 > len(data):
            return None

        try:
            subject = data[subject_start:subject_end].decode('utf-16-le').rstrip('\x00')
        except UnicodeDecodeError:
            return None
        subject = normalize_news_text(subject)

        if not subject or not any(ch.isalpha() for ch in subject):
            return None

        try:
            source_length = struct.unpack('<I', data[subject_end:subject_end + 4])[0]
            source_type = struct.unpack('<H', data[subject_end + 4:subject_end + 6])[0]
        except struct.error:
            return None

        if source_type != 4 or source_length < 2 or source_length > 200 or source_length % 2 != 0:
            return None

        source_start = subject_end + 6
        source_end = source_start + source_length
        if source_end + 6 > len(data):
            return None

        try:
            source = data[source_start:source_end].decode('utf-16-le').rstrip('\x00')
        except UnicodeDecodeError:
            return None
        source = normalize_news_text(source)

        if not source:
            return None

        try:
            metadata_length = struct.unpack('<I', data[source_end:source_end + 4])[0]
            metadata_type = struct.unpack('<H', data[source_end + 4:source_end + 6])[0]
        except struct.error:
            return None

        if metadata_type != 5 or metadata_length > 4096:
            return None

        timestamp = self._parse_timestamp_for_record(data, offset)
        if not timestamp:
            return None

        flags = 0
        metadata_start = source_end + 6
        if metadata_length >= 4 and metadata_start + 4 <= len(data):
            flags = struct.unpack('<I', data[metadata_start:metadata_start + 4])[0]

        return MT5NewsRecord(timestamp=timestamp, subject=subject, source=source, flags=flags)

    def _parse_timestamp_for_record(self, data: bytes, inline_offset: int) -> Optional[datetime]:
        """Read the compact index record paired with an inline headline record."""
        index_offset = inline_offset - self.INDEX_RECORD_DELTA
        if index_offset < 0 or index_offset + 24 > len(data):
            return None

        try:
            delta = struct.unpack('<H', data[index_offset + 6:index_offset + 8])[0]
            timestamp_raw = struct.unpack('<I', data[index_offset + 20:index_offset + 24])[0]
        except struct.error:
            return None

        if delta != self.INDEX_RECORD_DELTA:
            return None

        if not (self.MIN_TIMESTAMP <= timestamp_raw <= self.MAX_TIMESTAMP):
            return None

        try:
            timestamp_utc = _mt5_epoch_to_utc(float(timestamp_raw), mode=self.timestamp_mode)
        except ValueError:
            return None  # broker time in the hour that comes twice in autumn
        return datetime.fromtimestamp(timestamp_utc, tz=timezone.utc)


def _rank_news_candidates(candidates: List[Path]) -> Optional[str]:
    if not candidates:
        return None

    ranked: List[tuple[bool, float, int, str]] = []
    for path in candidates:
        try:
            stat = path.stat()
        except OSError:
            continue
        ranked.append((stat.st_size > MT5NewsParser.HEADER_SIZE, stat.st_mtime, stat.st_size, str(path)))

    if not ranked:
        return None

    ranked.sort(reverse=True)
    return ranked[0][3]


def _news_candidates_from_terminal_root(terminal_root: Path) -> List[Path]:
    bases_path = terminal_root / "bases"
    if not bases_path.exists():
        return []

    candidates: List[Path] = []
    for broker_dir in bases_path.iterdir():
        if not broker_dir.is_dir():
            continue
        news_path = broker_dir / "news" / "news.dat"
        if news_path.exists():
            candidates.append(news_path)
    return candidates


def _terminal_root_from_mt5_api() -> Optional[Path]:
    """Ask the shared MT5 adapter for the active terminal data path when available."""
    try:
        terminal_info = mt5.terminal_info()
    except Exception:
        return None

    if terminal_info is None:
        return None
    data_path = getattr(terminal_info, "data_path", None)
    if not data_path:
        return None
    path = Path(str(data_path))
    return path if path.exists() else None


def _read_origin_path(origin_file: Path) -> Optional[str]:
    try:
        raw = origin_file.read_bytes()
    except OSError:
        return None

    for encoding in ("utf-16", "utf-8", "latin1"):
        try:
            text = raw.decode(encoding).strip().strip("\x00")
        except Exception:
            continue
        if text:
            return str(Path(text))
    return None


def _terminal_roots_from_origin(roaming_path: Path) -> List[Path]:
    roots: List[Path] = []
    for terminal_hash in roaming_path.iterdir():
        if not terminal_hash.is_dir():
            continue
        origin_file = terminal_hash / "origin.txt"
        if not origin_file.exists():
            continue
        if _read_origin_path(origin_file):
            roots.append(terminal_hash)
    return roots


@lru_cache(maxsize=2)
def _parse_news_file(
    path: str, timestamp_mode: str, _size: int, _changed: int
) -> tuple[List[MT5NewsRecord], Dict[str, Any]]:
    """Read a file once for each state of it."""
    parser = MT5NewsParser(path, timestamp_mode)
    records = sorted(parser.parse(), key=lambda record: record.timestamp, reverse=True)
    return records, parser.parse_health


def read_news_file(path: str) -> tuple[List[MT5NewsRecord], Dict[str, Any]]:
    """Return the headlines of a news.dat, newest first, and how they were read.

    Their times are taken for those of the clock that the terminal was last seen to keep, so look at that first.
    """
    timestamp_mode = get_mt5_timestamp_mode()
    state = os.stat(path)
    records, health = _parse_news_file(path, timestamp_mode, state.st_size, state.st_mtime_ns)
    if health["status"] == "failed":
        found = health["candidates_scanned"]
        raise ValueError(f"None of the {found} headlines in the news file of MetaTrader 5 could be read.")
    return records, {"database_path": path, "timestamp_mode": timestamp_mode, "parse_health": dict(health)}


def find_news_file() -> Optional[str]:
    """Find the news.dat of the connected terminal. Without a connection, take the one that changed last."""
    roaming_path = Path.home() / "AppData" / "Roaming" / "MetaQuotes" / "Terminal"
    
    if not roaming_path.exists():
        return None

    terminal_root = _terminal_root_from_mt5_api()
    if terminal_root is not None:
        matched = _rank_news_candidates(_news_candidates_from_terminal_root(terminal_root))
        if matched:
            return matched

    origin_roots = _terminal_roots_from_origin(roaming_path)
    matched = _rank_news_candidates(
        [candidate for root in origin_roots for candidate in _news_candidates_from_terminal_root(root)]
    )
    if matched:
        return matched

    generic_roots = [path for path in roaming_path.iterdir() if path.is_dir()]
    return _rank_news_candidates(
        [candidate for root in generic_roots for candidate in _news_candidates_from_terminal_root(root)]
    )
