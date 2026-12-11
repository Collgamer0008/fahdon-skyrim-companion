"""Index of game records by FormKey, with display-name lookup (refs resolve through their base object).

Stored as sorted numpy arrays (key = origin index << 24 | local id) so it can be cached on disk
and loaded in milliseconds instead of re-walking ~1M records.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from ..formats.gamedata import GameData
from ..formats.plugin import Plugin, Record, zstring

FormKey = tuple[str, int]

# Records worth indexing: placed references, locations, globals, and named base objects.
INDEXED_TYPES = {t.encode() for t in (
    "REFR ACHR LCTN GLOB NPC_ FACT BOOK WEAP ARMO MISC ALCH INGR AMMO KEYM SLGM SCRL "
    "CONT ACTI DOOR FURN FLOR LIGH TREE CELL WRLD SPEL SHOU"
).split()}

NPC_FEMALE = 0x1


@dataclass
class FormInfo:
    formkey: FormKey
    type: str
    editor_id: str | None
    name: str | None
    female: bool | None = None
    short_name: str | None = None


@dataclass
class FormArrays:
    origins: list[str]          # origin plugin names (index used in keys)
    sources: list[str]          # plugin files that hold the winning record
    keys: np.ndarray            # uint64, sorted
    src: np.ndarray             # uint16 index into `sources`
    offsets: np.ndarray         # uint64 byte offset of the record in its source plugin
    globals_by_edid: dict[str, FormKey]


def build_form_arrays(gd: GameData, load_order: list[str]) -> FormArrays:
    origins: list[str] = []
    origin_idx: dict[str, int] = {}
    sources: list[str] = []
    where: dict[int, tuple[int, int]] = {}
    globals_by_edid: dict[str, FormKey] = {}
    for name in load_order:
        plugin = gd.plugin(name)
        if plugin is None:
            continue
        sources.append(plugin.name)
        s_idx = len(sources) - 1
        for typ, formid, off in plugin.record_headers(INDEXED_TYPES):
            origin, local = plugin.formkey(formid)
            o = origin_idx.get(origin.lower())
            if o is None:
                o = origin_idx[origin.lower()] = len(origins)
                origins.append(origin)
            where[(o << 24) | local] = (s_idx, off)          # later plugins override
            if typ == b"GLOB":
                edid = plugin.record_at(off).first("EDID")
                if edid:
                    globals_by_edid[zstring(edid).lower()] = (origin, local)
    keys = np.fromiter(where.keys(), dtype=np.uint64, count=len(where))
    order = np.argsort(keys)
    vals = list(where.values())
    src = np.array([vals[i][0] for i in order], dtype=np.uint16)
    offs = np.array([vals[i][1] for i in order], dtype=np.uint64)
    return FormArrays(origins, sources, keys[order], src, offs, globals_by_edid)


class FormIndex:
    def __init__(self, gd: GameData, load_order: list[str] | None = None, arrays: FormArrays | None = None):
        self.gd = gd
        self.arrays = arrays if arrays is not None else build_form_arrays(gd, load_order or [])
        self._origin_idx = {o.lower(): i for i, o in enumerate(self.arrays.origins)}
        self._cache: dict[FormKey, FormInfo | None] = {}
        self.globals_by_edid = self.arrays.globals_by_edid

    def __len__(self) -> int:
        return len(self.arrays.keys)

    def _locate(self, fk: FormKey) -> tuple[Plugin, int] | None:
        o = self._origin_idx.get(fk[0].lower())
        if o is None:
            return None
        key = np.uint64((o << 24) | fk[1])
        a = self.arrays
        i = int(np.searchsorted(a.keys, key))
        if i >= len(a.keys) or a.keys[i] != key:
            return None
        plugin = self.gd.plugin(a.sources[int(a.src[i])])
        return (plugin, int(a.offsets[i])) if plugin else None

    def record(self, fk: FormKey) -> tuple[Plugin, Record] | None:
        hit = self._locate(fk)
        if hit is None:
            return None
        plugin, off = hit
        return plugin, plugin.record_at(off)

    def info(self, fk: FormKey) -> FormInfo | None:
        if fk in self._cache:
            return self._cache[fk]
        out = self._info(fk)
        self._cache[fk] = out
        return out

    def _info(self, fk: FormKey) -> FormInfo | None:
        hit = self.record(fk)
        if hit is None:
            return None
        plugin, rec = hit
        edid = rec.first("EDID")
        info = FormInfo(fk, rec.type, zstring(edid) if edid else None, self.gd.lstring(plugin, rec.first("FULL")))
        if rec.type in ("REFR", "ACHR"):
            base_raw = rec.first("NAME")
            if base_raw:
                base = self.info(plugin.formkey(struct.unpack("<I", base_raw)[0]))
                if base:
                    info.name = info.name or base.name
                    info.female = base.female
                    info.short_name = base.short_name
        elif rec.type == "NPC_":
            acbs = rec.first("ACBS")
            if acbs:
                info.female = bool(struct.unpack_from("<I", acbs, 0)[0] & NPC_FEMALE)
            info.short_name = self.gd.lstring(plugin, rec.first("SHRT"))
        return info

    def global_default(self, fk: FormKey) -> float | None:
        hit = self.record(fk)
        if hit is None:
            return None
        v = hit[1].first("FLTV")
        return struct.unpack("<f", v)[0] if v else None
