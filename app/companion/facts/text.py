"""Resolve Bethesda text placeholders (<Alias=...>, <Global=...>) in quest text."""
from __future__ import annotations

import re

from ..formats.ess.globals import RefResolver
from ..world.forms import FormIndex
from ..world.quests import QuestDef

_TOKEN = re.compile(r"<(Alias|Global)(?:\.(\w+))?=([^>]+)>", re.IGNORECASE)
PLAYER_FORMID = 0x14

PRONOUNS = {
    #            female    male      unknown
    "pronoun":    ("she",   "he",     "they"),
    "pronounobj": ("her",   "him",    "them"),
    "pronounpos": ("her",   "his",    "their"),
    "pronounposobj": ("hers", "his",  "theirs"),
    "pronounref": ("herself", "himself", "themselves"),
}


def _humanize(alias_name: str) -> str:
    """'BountyLocation' -> 'bounty location' (used when an alias isn't filled)."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", alias_name).strip().lower()
    return f"[{words}]"


class TextResolver:
    def __init__(self, forms: FormIndex, refs: RefResolver, save_globals: dict[int, float]):
        self.forms = forms
        self.refs = refs
        # global variables by EditorID: save value if present, else plugin default
        self._globals: dict[str, float] = {}
        by_formkey = {}
        for refid, value in save_globals.items():
            fk = refs.resolve(refid)
            if fk:
                by_formkey[fk] = value
        for edid, fk in forms.globals_by_edid.items():
            v = by_formkey.get(fk)
            if v is None:
                v = forms.global_default(fk)
            if v is not None:
                self._globals[edid] = v

    def global_value(self, edid: str) -> str | None:
        v = self._globals.get(edid.lower())
        if v is None:
            return None
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def resolve(self, text: str | None, quest: QuestDef, alias_fills: dict[int, int]) -> str | None:
        if not text:
            return text
        aliases_by_name = {a.name.lower(): a for a in quest.aliases}

        def sub(m: re.Match) -> str:
            kind, attr, name = m.group(1).lower(), (m.group(2) or "").lower(), m.group(3)
            if kind == "global":
                return self.global_value(name) or "?"
            alias = aliases_by_name.get(name.lower())
            refid = alias_fills.get(alias.id) if alias else None
            if refid is None:
                return _humanize(name)
            formid = self.refs.runtime_formid(refid)
            if formid == PLAYER_FORMID:
                return "you"
            fk = self.refs.formkey(formid) if formid is not None else None
            info = self.forms.info(fk) if fk else None
            if info is None or not info.name:
                return _humanize(name)
            if attr in PRONOUNS:
                forms = PRONOUNS[attr]
                return forms[2] if info.female is None else forms[0] if info.female else forms[1]
            if attr == "shortname" and info.short_name:
                return info.short_name
            return info.name

        return _TOKEN.sub(sub, text)
