"""Little-endian binary reader shared by all format parsers."""
from __future__ import annotations

import struct


class FormatError(Exception):
    """Raised when a file does not match the expected binary layout."""


class BinReader:
    __slots__ = ("buf", "pos", "end")

    def __init__(self, buf: bytes | memoryview, pos: int = 0, end: int | None = None):
        self.buf = buf
        self.pos = pos
        self.end = len(buf) if end is None else end

    def _need(self, n: int) -> None:
        if self.pos + n > self.end:
            raise FormatError(f"read of {n} bytes at {self.pos} past end {self.end}")

    def remaining(self) -> int:
        return self.end - self.pos

    def skip(self, n: int) -> None:
        self._need(n)
        self.pos += n

    def bytes(self, n: int) -> bytes:
        self._need(n)
        b = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return b

    def _unpack(self, fmt: str, size: int):
        self._need(size)
        v = struct.unpack_from(fmt, self.buf, self.pos)[0]
        self.pos += size
        return v

    def u8(self) -> int: return self._unpack("<B", 1)
    def u16(self) -> int: return self._unpack("<H", 2)
    def u32(self) -> int: return self._unpack("<I", 4)
    def i32(self) -> int: return self._unpack("<i", 4)
    def u64(self) -> int: return self._unpack("<Q", 8)
    def f32(self) -> float: return self._unpack("<f", 4)

    def wstring(self) -> str:
        """Bethesda save 'wstring': u16 length + 8-bit chars (not UTF-16)."""
        n = self.u16()
        return self.bytes(n).decode("cp1252", errors="replace")

    def refid(self) -> int:
        """3-byte big-endian RefID used inside save bodies."""
        self._need(3)
        b = self.buf
        p = self.pos
        v = (b[p] << 16) | (b[p + 1] << 8) | b[p + 2]
        self.pos += 3
        return v

    def vsval(self) -> int:
        """Variable-size value: low 2 bits of first byte give total size (1/2/4 bytes)."""
        first = self.buf[self.pos]
        kind = first & 0x3
        if kind == 0:
            v = self.u8()
        elif kind == 1:
            v = self.u16()
        else:
            self._need(3)
            b = self.buf
            p = self.pos
            v = b[p] | (b[p + 1] << 8) | (b[p + 2] << 16)
            self.pos += 3
        return v >> 2
