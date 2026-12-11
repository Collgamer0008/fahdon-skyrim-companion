"""Game environment: virtual Data view (loose files over BSAs) + plugins + localized strings."""
from __future__ import annotations

import struct
from pathlib import Path

from .bsa import BsaArchive
from .plugin import Plugin, Record, zstring
from .strings import StringTables


class GameData:
    def __init__(self, data_dir: str | Path, language: str = "english"):
        self.data_dir = Path(data_dir)
        self.language = language
        self._archives: list[BsaArchive] | None = None
        self._plugins: dict[str, Plugin] = {}
        self._strings: dict[str, StringTables] = {}

    # ---- files -----------------------------------------------------------
    def archives(self) -> list[BsaArchive]:
        if self._archives is None:
            self._archives = [BsaArchive(p) for p in sorted(self.data_dir.glob("*.bsa"))]
        return self._archives

    def read_file(self, rel: str) -> bytes | None:
        loose = self.data_dir / rel
        if loose.is_file():
            return loose.read_bytes()
        key = rel.lower().replace("/", "\\")
        for a in reversed(self.archives()):
            if key in a.entries:
                return a.read(key)
        return None

    # ---- plugins ---------------------------------------------------------
    def plugin(self, name: str) -> Plugin | None:
        key = name.lower()
        if key not in self._plugins:
            p = self.data_dir / name
            if not p.is_file():
                return None
            self._plugins[key] = Plugin(p)
        return self._plugins[key]

    def strings_for(self, plugin_name: str) -> StringTables:
        key = plugin_name.lower()
        if key not in self._strings:
            st = StringTables()
            stem = Path(plugin_name).stem
            for ext in (".strings", ".dlstrings", ".ilstrings"):
                data = self.read_file(f"strings\\{stem}_{self.language}{ext}")
                if data:
                    st.add(data, ext)
            self._strings[key] = st
        return self._strings[key]

    def lstring(self, plugin: Plugin, raw: bytes | None) -> str | None:
        """Decode a localizable string field of a record from `plugin`."""
        if raw is None:
            return None
        if plugin.is_localized and len(raw) == 4:
            sid = struct.unpack("<I", raw)[0]
            if sid == 0:
                return ""
            return self.strings_for(plugin.name).get(sid)
        return zstring(raw)

    def edid(self, rec: Record) -> str | None:
        v = rec.first("EDID")
        return zstring(v) if v else None
