"""MT5 local news database parser."""

import logging
import mmap
import re
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils.mt5 import _mt5_epoch_to_utc, mt5
from .news_text import normalize_news_text

logger = logging.getLogger(__name__)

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
    LAYOUT_ID = "news_dat_header_504_index_0x118"
    
    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.records: List[MT5NewsRecord] = []
        self.header_info: Dict[str, Any] = {}
        self.parse_stats: Dict[str, int] = {
            "candidates_scanned": 0,
            "records_parsed": 0,
            "duplicates_skipped": 0,
            "validation_failures": 0,
        }
        
    def parse(self) -> List[MT5NewsRecord]:
        """Parse the entire news.dat file."""
        if not self.filepath.exists():
            raise FileNotFoundError(f"News database not found: {self.filepath}")
            
        with open(self.filepath, 'rb') as file_handle:
            file_size = self.filepath.stat().st_size
            if file_size < self.HEADER_SIZE:
                self._parse_header(file_handle.read(self.HEADER_SIZE))
            with mmap.mmap(file_handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                # Parse header, index entries, and records without copying the
                # entire growing database into the Python heap.
                self._parse_header(data[:self.HEADER_SIZE])
                self.records = self._parse_records(data)
        
        return self.records
    
    def _parse_header(self, header: bytes) -> None:
        """Parse the 504-byte header section."""
        if len(header) < self.HEADER_SIZE:
            raise ValueError(
                f"Unsupported or truncated MT5 news.dat layout: expected a "
                f"{self.HEADER_SIZE}-byte header, found {len(header)} bytes."
            )
        # First 4 bytes: header size (should be 504)
        header_size = struct.unpack('<I', header[:4])[0]
        if header_size != self.HEADER_SIZE:
            raise ValueError(
                "Unsupported MT5 news.dat layout: "
                f"header declares {header_size} bytes, expected {self.HEADER_SIZE} "
                f"for parser layout {self.LAYOUT_ID}."
            )
        
        # Copyright string at offset 4 (UTF-16-LE, variable length, null-terminated)
        copyright_raw = header[4:132]
        try:
            copyright_str = copyright_raw.decode('utf-16-le').split('\x00')[0]
        except UnicodeDecodeError:
            copyright_str = "Unknown"
        
        # "News" identifier at offset 132
        news_id_raw = header[132:140]
        try:
            news_id = news_id_raw.decode('utf-16-le').split('\x00')[0]
        except UnicodeDecodeError:
            news_id = "Unknown"
        
        self.header_info = {
            "header_size": header_size,
            "copyright": copyright_str,
            "identifier": news_id,
            "parser_layout": self.LAYOUT_ID,
        }
        
        logger.debug(f"Parsed header: {self.header_info}")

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

        timestamp_utc = _mt5_epoch_to_utc(float(timestamp_raw))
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


def get_mt5_news(news_db_path: Optional[str] = None, *, since: Optional[datetime] = None) -> Dict[str, Any]:
    """Read the headlines that the terminal has stored, newest first, back to ``since`` if given.

    ``oldest`` in the answer is the time of the first headline in the whole file.
    """
    path = news_db_path or _auto_detect_news_path()
    if not path:
        return {"success": False, "error": "No news.dat was found in the data folders of MetaTrader 5."}
    try:
        parser = MT5NewsParser(path)
        records = sorted(parser.parse(), key=lambda record: record.timestamp, reverse=True)
    except Exception as exc:
        logger.warning("Reading %s failed", path, exc_info=not isinstance(exc, (OSError, ValueError)))
        return {"success": False, "error": f"The news of MT5 could not be read: {exc}"}
    return {
        "success": True,
        "database_path": str(path),
        "parse_health": parser.parse_health,
        "oldest": records[-1].timestamp if records else None,
        "news": [
            {"published_at": record.timestamp, "subject": record.subject, "source": record.source, "flags": record.flags}
            for record in records
            if since is None or record.timestamp >= since
        ],
    }


def _auto_detect_news_path() -> Optional[str]:
    """Attempt to auto-detect the MT5 news.dat file path."""
    # Common MT5 data directories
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
