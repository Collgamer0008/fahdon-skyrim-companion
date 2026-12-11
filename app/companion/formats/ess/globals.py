"""Decoders for global data blocks and RefID resolution."""
from __future__ import annotations

from dataclasses import dataclass

from ..binreader import BinReader
from .reader import SaveFile

GLOBAL_MISC_STATS = 0
GLOBAL_PLAYER_LOCATION = 1
GLOBAL_GLOBAL_VARIABLES = 3

MISC_STAT_CATEGORIES = {
    0: "General", 1: "Quest", 2: "Combat", 3: "Magic",
    4: "Crafting", 5: "Crime", 6: "DLC Stats",
}

# Change form types (low 6 bits of the type byte), Skyrim SE.
CHANGE_FORM_TYPES = {
    0: "REFR", 1: "ACHR", 2: "PMIS", 3: "PGRE", 4: "PBEA", 5: "PFLA", 6: "CELL",
    7: "INFO", 8: "QUST", 9: "NPC_", 10: "ACTI", 11: "TACT", 12: "ARMO", 13: "BOOK",
    14: "CONT", 15: "DOOR", 16: "INGR", 17: "LIGH", 18: "MISC", 19: "APPA", 20: "STAT",
    21: "MSTT", 22: "FURN", 23: "WEAP", 24: "AMMO", 25: "KEYM", 26: "ALCH", 27: "IDLM",
    28: "NOTE", 29: "ECZN", 30: "CLAS", 31: "FACT", 32: "PACK", 33: "NAVM", 34: "WOOP",
    35: "MGEF", 36: "SMQN", 37: "SCEN", 38: "LCTN", 39: "RELA", 40: "PHZD", 41: "PBAR",
    42: "PCON", 43: "FLST", 44: "LVLN", 45: "LVLI", 46: "LVSP", 47: "PARW", 48: "ENCH",
}


@dataclass
class MiscStat:
    name: str
    category: int
    value: int


def misc_stats(save: SaveFile) -> list[MiscStat]:
    g = save.global_by_type(GLOBAL_MISC_STATS)
    if g is None:
        return []
    r = BinReader(g.data)
    return [MiscStat(r.wstring(), r.u8(), r.i32()) for _ in range(r.u32())]


def global_variables(save: SaveFile) -> dict[int, float]:
    """RefID -> value."""
    g = save.global_by_type(GLOBAL_GLOBAL_VARIABLES)
    if g is None:
        return {}
    r = BinReader(g.data)
    out = {}
    for _ in range(r.vsval()):
        ref = r.refid()
        out[ref] = r.f32()
    return out


class RefResolver:
    """Turns save RefIDs into (plugin filename, local form id) FormKeys.

    RefID top 2 bits: 0 = index into the save's formIDArray (1-based),
    1 = default form in Skyrim.esm, 2 = created form (0xFF......), 3 = unknown.
    The resolved runtime FormID uses load-order indices from the save's plugin lists.
    """

    def __init__(self, save: SaveFile):
        self.form_ids = save.form_id_array
        self.plugins = save.plugins
        self.light_plugins = save.light_plugins

    def runtime_formid(self, refid: int) -> int | None:
        kind = refid >> 22
        value = refid & 0x3FFFFF
        if kind == 0:
            if value == 0:
                return 0
            idx = value - 1
            return self.form_ids[idx] if idx < len(self.form_ids) else None
        if kind == 1:
            return value
        if kind == 2:
            return 0xFF000000 | value
        return None

    def formkey(self, formid: int) -> tuple[str, int] | None:
        top = formid >> 24
        if top == 0xFF:
            return ("<created>", formid & 0xFFFFFF)
        if top == 0xFE:
            light_idx = (formid >> 12) & 0xFFF
            if light_idx < len(self.light_plugins):
                return (self.light_plugins[light_idx], formid & 0xFFF)
            return None
        if top < len(self.plugins):
            return (self.plugins[top], formid & 0xFFFFFF)
        return None

    def resolve(self, refid: int) -> tuple[str, int] | None:
        fid = self.runtime_formid(refid)
        return None if fid is None else self.formkey(fid)
