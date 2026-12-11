"""Bethesda archive (BSA v104/v105) reader. v105 = Skyrim SE/AE (LZ4 frame compression)."""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import lz4.frame

from .binreader import BinReader, FormatError

ARCHIVE_DIR_NAMES = 0x1
ARCHIVE_FILE_NAMES = 0x2
ARCHIVE_COMPRESSED = 0x4
ARCHIVE_EMBED_NAMES = 0x100

SIZE_TOGGLE_COMPRESSION = 0x40000000


@dataclass(frozen=True)
class BsaEntry:
    path: str          # lower-case, backslash separated
    offset: int
    size: int          # stored size (incl. embedded name / length prefix)
    compressed: bool


class BsaArchive:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = f.read(36)
            r = BinReader(head)
            if r.bytes(4) != b"BSA\x00":
                raise FormatError(f"{self.path.name}: not a BSA")
            self.version = r.u32()
            if self.version not in (104, 105):
                raise FormatError(f"{self.path.name}: unsupported BSA version {self.version}")
            r.u32()  # header size / folder records offset
            self.flags = r.u32()
            folder_count = r.u32()
            file_count = r.u32()
            total_folder_name_len = r.u32()
            total_file_name_len = r.u32()

            rec_size = 24 if self.version == 105 else 16
            folder_recs = f.read(folder_count * rec_size)
            fr = BinReader(folder_recs)
            counts = []
            for _ in range(folder_count):
                fr.u64()          # name hash
                counts.append(fr.u32())
                if self.version == 105:
                    fr.u32()      # padding
                    fr.u64()      # offset
                else:
                    fr.u32()

            # File record blocks: [bzstring folder name] + count * 16 bytes
            block_len = (total_folder_name_len + folder_count if self.flags & ARCHIVE_DIR_NAMES else 0) \
                + file_count * 16
            blocks = BinReader(f.read(block_len))
            raw: list[tuple[str, int, int]] = []
            for c in counts:
                folder = ""
                if self.flags & ARCHIVE_DIR_NAMES:
                    n = blocks.u8()
                    folder = blocks.bytes(n)[:-1].decode("cp1252")
                for _ in range(c):
                    blocks.u64()  # name hash
                    size = blocks.u32()
                    offset = blocks.u32()
                    raw.append((folder, size, offset))

            names: list[str] = []
            if self.flags & ARCHIVE_FILE_NAMES:
                names = f.read(total_file_name_len).split(b"\x00")[:file_count]
                names = [n.decode("cp1252") for n in names]

        default_compressed = bool(self.flags & ARCHIVE_COMPRESSED)
        self.entries: dict[str, BsaEntry] = {}
        for i, (folder, size, offset) in enumerate(raw):
            name = names[i] if i < len(names) else f"<file{i}>"
            full = f"{folder}\\{name}".lower() if folder else name.lower()
            compressed = default_compressed != bool(size & SIZE_TOGGLE_COMPRESSION)
            self.entries[full] = BsaEntry(full, offset, size & 0x3FFFFFFF, compressed)

    def find(self, prefix: str) -> list[str]:
        prefix = prefix.lower().replace("/", "\\")
        return [p for p in self.entries if p.startswith(prefix)]

    def read(self, path: str) -> bytes:
        e = self.entries[path.lower().replace("/", "\\")]
        with open(self.path, "rb") as f:
            f.seek(e.offset)
            data = f.read(e.size)
        pos = 0
        if self.flags & ARCHIVE_EMBED_NAMES:
            pos = 1 + data[0]
        if not e.compressed:
            return data[pos:]
        original_size = int.from_bytes(data[pos:pos + 4], "little")
        payload = data[pos + 4:]
        out = lz4.frame.decompress(payload) if self.version == 105 else zlib.decompress(payload)
        if len(out) != original_size:
            raise FormatError(f"{path}: size mismatch after decompression")
        return out
