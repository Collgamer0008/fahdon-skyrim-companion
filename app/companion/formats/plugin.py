"""TES4 plugin reader (ESM/ESP/ESL) for Skyrim SE.

Reads only the top-level groups that are asked for, straight from a memory map.
"""
from __future__ import annotations

import mmap
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .binreader import FormatError

RECORD_COMPRESSED = 0x00040000
TES4_MASTER = 0x1
TES4_LOCALIZED = 0x80
TES4_LIGHT = 0x200

_HDR = struct.Struct("<4sIIIIHH")   # type, size, flags, formid, vc, version, unknown
_SUB = struct.Struct("<4sH")


@dataclass
class Record:
    type: str
    flags: int
    formid: int          # raw, plugin-relative (top byte = master index)
    data: bytes          # decompressed subrecord stream

    def subrecords(self) -> Iterator[tuple[str, bytes]]:
        d = self.data
        p = 0
        big = None
        n = len(d)
        while p + 6 <= n:
            sig, size = _SUB.unpack_from(d, p)
            p += 6
            if sig == b"XXXX":
                big = struct.unpack_from("<I", d, p)[0]
                p += size
                continue
            if big is not None:
                size, big = big, None
            yield sig.decode("ascii", errors="replace"), d[p:p + size]
            p += size

    def first(self, sig: str) -> bytes | None:
        for s, v in self.subrecords():
            if s == sig:
                return v
        return None


class Plugin:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.name = self.path.name
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        typ, size, flags, _fid, _vc, _ver, _unk = _HDR.unpack_from(self._mm, 0)
        if typ != b"TES4":
            raise FormatError(f"{self.name}: not a plugin")
        self.flags = flags
        header = Record("TES4", flags, 0, bytes(self._mm[24:24 + size]))
        self.masters = [v[:-1].decode("cp1252") for s, v in header.subrecords() if s == "MAST"]
        self._first_group = 24 + size

    @property
    def is_localized(self) -> bool:
        return bool(self.flags & TES4_LOCALIZED)

    @property
    def is_light(self) -> bool:
        return bool(self.flags & TES4_LIGHT) or self.path.suffix.lower() == ".esl"

    def close(self) -> None:
        self._mm.close()
        self._f.close()

    def formkey(self, formid: int) -> tuple[str, int]:
        """Plugin-relative FormID -> (origin plugin, local id)."""
        idx = formid >> 24
        origin = self.masters[idx] if idx < len(self.masters) else self.name
        return origin, formid & 0xFFFFFF

    def top_groups(self) -> Iterator[tuple[str, int, int]]:
        """Yield (label, start, end) of each top-level group."""
        mm = self._mm
        p = self._first_group
        n = len(mm)
        while p + 24 <= n:
            typ, size, label, _gt, _a, _b = struct.unpack_from("<4sI4sIII", mm, p)
            if typ != b"GRUP":
                raise FormatError(f"{self.name}: expected GRUP at {p}")
            yield label.decode("ascii", errors="replace"), p, p + size
            p += size

    def records(self, types: set[str]) -> Iterator[Record]:
        """Yield records of the given types (searches nested groups inside wanted top groups)."""
        for label, start, end in self.top_groups():
            if label in types or (label == "DIAL" and "INFO" in types):
                yield from self._walk(start + 24, end, types)

    def record_headers(self, types: set[bytes]) -> Iterator[tuple[bytes, int, int]]:
        """Yield (type, raw formid, offset) for every record of the given types, in all groups."""
        mm = self._mm
        stack = [(self._first_group, len(mm))]
        unpack = _HDR.unpack_from
        while stack:
            p, end = stack.pop()
            while p + 24 <= end:
                typ, size, _flags, formid, _vc, _ver, _unk = unpack(mm, p)
                if typ == b"GRUP":
                    stack.append((p + size, end))
                    end = p + size
                    p += 24
                    continue
                if typ in types:
                    yield typ, formid, p
                p += 24 + size

    def dialogue_topics(self) -> Iterator[tuple[Record, list[Record]]]:
        """Yield (DIAL topic, its INFO responses). INFOs live in a type-7 group labelled with the topic's FormID."""
        mm = self._mm
        for label, start, end in self.top_groups():
            if label != "DIAL":
                continue
            p = start + 24
            topic: Record | None = None
            while p + 24 <= end:
                typ, size, flags, formid, _vc, _ver, _unk = _HDR.unpack_from(mm, p)
                if typ == b"GRUP":
                    infos = list(self._walk(p + 24, p + size, {"INFO"}))
                    if topic is not None:
                        yield topic, infos
                        topic = None
                    p += size
                    continue
                if topic is not None:
                    yield topic, []
                topic = self.record_at(p)
                p += 24 + size
            if topic is not None:
                yield topic, []

    def record_at(self, offset: int) -> Record:
        typ, size, flags, formid, _vc, _ver, _unk = _HDR.unpack_from(self._mm, offset)
        raw = self._mm[offset + 24:offset + 24 + size]
        if flags & RECORD_COMPRESSED:
            raw = zlib.decompress(raw[4:])
        return Record(typ.decode("ascii"), flags, formid, bytes(raw))

    def _walk(self, p: int, end: int, types: set[str]) -> Iterator[Record]:
        mm = self._mm
        while p + 24 <= end:
            typ, size, flags, formid, _vc, _ver, _unk = _HDR.unpack_from(mm, p)
            if typ == b"GRUP":
                yield from self._walk(p + 24, p + size, types)
                p += size
                continue
            t = typ.decode("ascii", errors="replace")
            if t in types:
                raw = mm[p + 24:p + 24 + size]
                if flags & RECORD_COMPRESSED:
                    raw = zlib.decompress(raw[4:])
                yield Record(t, flags, formid, bytes(raw))
            p += 24 + size


def zstring(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("cp1252", errors="replace")
