"""Builds small news.dat files with the layout that MT5NewsParser reads."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable

HEADER_SIZE = 504


def record(stamp: float, subject: str, source: str = "Wire", *, zeros_before: int = 0) -> bytes:
    """One headline: the index entry with its time, then the texts. ``zeros_before`` are left over from other data."""
    index = bytearray(b"\x22" * 0x118)
    struct.pack_into("<H", index, 6, 0x118)
    struct.pack_into("<I", index, 20, int(stamp))
    index[0x118 - zeros_before :] = b"\0" * zeros_before
    fields = ((3, subject), (4, source))
    texts = (struct.pack("<IH", len(text) * 2, kind) + text.encode("utf-16-le") for kind, text in fields)
    return bytes(index) + b"\0" * 12 + b"".join(texts) + struct.pack("<IHI", 4, 5, 1)


def write(path: Path, records: Iterable[bytes] = ()) -> str:
    header = struct.pack("<I", HEADER_SIZE) + "Copyright 2000-2026".encode("utf-16-le")
    path.write_bytes(header.ljust(HEADER_SIZE, b"\0") + b"".join(records))
    return str(path)
