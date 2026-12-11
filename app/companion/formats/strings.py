"""Localized string tables (.STRINGS / .DLSTRINGS / .ILSTRINGS)."""
from __future__ import annotations

import struct


def parse_string_table(data: bytes, length_prefixed: bool) -> dict[int, str]:
    """`.STRINGS` are null-terminated; `.DLSTRINGS`/`.ILSTRINGS` have a u32 length prefix."""
    count, _size = struct.unpack_from("<II", data, 0)
    base = 8 + count * 8
    out: dict[int, str] = {}
    for i in range(count):
        sid, off = struct.unpack_from("<II", data, 8 + i * 8)
        p = base + off
        if length_prefixed:
            n = struct.unpack_from("<I", data, p)[0]
            raw = data[p + 4:p + 4 + n]
        else:
            raw = data[p:data.index(b"\x00", p)]
        out[sid] = raw.rstrip(b"\x00").decode("utf-8", errors="replace") if _is_utf8(raw) \
            else raw.rstrip(b"\x00").decode("cp1252", errors="replace")
    return out


def _is_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


class StringTables:
    """All string tables of one plugin merged (IDs are unique per plugin)."""

    def __init__(self) -> None:
        self.strings: dict[int, str] = {}

    def add(self, data: bytes, ext: str) -> None:
        self.strings.update(parse_string_table(data, ext.lower() in (".dlstrings", ".ilstrings")))

    def get(self, sid: int) -> str | None:
        return self.strings.get(sid)
