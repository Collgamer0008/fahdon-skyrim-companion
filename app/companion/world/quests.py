"""Decode QUST records into quest definitions (names, stages, journal text, objectives, aliases)."""
from __future__ import annotations

import struct
from dataclasses import asdict, dataclass, field

from ..formats.gamedata import GameData
from ..formats.plugin import Plugin, Record, zstring

# DNAM quest type (Skyrim). Values 10/11 are DLC types.
QUEST_TYPES = {
    0: "None", 1: "Main Quest", 2: "Mages' Guild", 3: "Thieves' Guild", 4: "Dark Brotherhood",
    5: "Companions", 6: "Misc", 7: "Daedric", 8: "Side Quest", 9: "Civil War",
    10: "Dawnguard", 11: "Dragonborn",
}

LOG_COMPLETES_QUEST = 0x1
LOG_FAILS_QUEST = 0x2


@dataclass
class LogEntry:
    flags: int
    text: str | None


@dataclass
class Stage:
    index: int
    flags: int
    log: list[LogEntry] = field(default_factory=list)


@dataclass
class Objective:
    index: int
    flags: int
    text: str | None


@dataclass
class Alias:
    id: int
    name: str
    is_location: bool
    forced_ref: tuple[str, int] | None = None
    unique_actor: tuple[str, int] | None = None


@dataclass
class QuestDef:
    formkey: tuple[str, int]
    defined_in: str          # plugin that provided this (winning) record
    editor_id: str | None
    name: str | None
    flags: int
    priority: int
    type: int
    stages: list[Stage]
    objectives: list[Objective]
    aliases: list[Alias]

    @property
    def type_name(self) -> str:
        return QUEST_TYPES.get(self.type, f"Type {self.type}")


def decode_quest(gd: GameData, plugin: Plugin, rec: Record) -> QuestDef:
    q = QuestDef(plugin.formkey(rec.formid), plugin.name, None, None, 0, 0, 0, [], [], [])
    stage: Stage | None = None
    objective: Objective | None = None
    alias: Alias | None = None
    log_flags = 0
    in_aliases = False

    for sig, v in rec.subrecords():
        if sig == "EDID":
            q.editor_id = zstring(v)
        elif sig == "FULL" and stage is None and not in_aliases:
            q.name = gd.lstring(plugin, v)
        elif sig == "DNAM" and len(v) >= 12:
            q.flags, q.priority = struct.unpack_from("<HB", v, 0)
            q.type = struct.unpack_from("<I", v, 8)[0]
        elif sig == "INDX":
            idx, flags = struct.unpack_from("<HB", v, 0)
            stage = Stage(idx, flags)
            q.stages.append(stage)
        elif sig == "QSDT" and stage is not None:
            log_flags = v[0]
        elif sig == "CNAM" and stage is not None and objective is None and not in_aliases:
            stage.log.append(LogEntry(log_flags, gd.lstring(plugin, v)))
        elif sig == "QOBJ":
            objective = Objective(struct.unpack_from("<H", v, 0)[0], 0, None)
            q.objectives.append(objective)
        elif sig == "FNAM" and objective is not None and not in_aliases:
            objective.flags = struct.unpack_from("<I", v, 0)[0]
        elif sig == "NNAM" and objective is not None and not in_aliases:
            objective.text = gd.lstring(plugin, v)
        elif sig in ("ALST", "ALLS"):
            in_aliases = True
            alias = Alias(struct.unpack_from("<I", v, 0)[0], "", sig == "ALLS")
            q.aliases.append(alias)
        elif sig == "ALID" and alias is not None:
            alias.name = zstring(v)
        elif sig == "ALFR" and alias is not None:
            alias.forced_ref = plugin.formkey(struct.unpack_from("<I", v, 0)[0])
        elif sig == "ALUA" and alias is not None:
            alias.unique_actor = plugin.formkey(struct.unpack_from("<I", v, 0)[0])
        elif sig == "ALED":
            alias = None
    return q


def quest_to_dict(q: QuestDef) -> dict:
    return asdict(q)


def quest_from_dict(d: dict) -> QuestDef:
    fk = lambda v: tuple(v) if v else None  # noqa: E731
    return QuestDef(
        formkey=tuple(d["formkey"]), defined_in=d["defined_in"], editor_id=d["editor_id"], name=d["name"],
        flags=d["flags"], priority=d["priority"], type=d["type"],
        stages=[Stage(s["index"], s["flags"], [LogEntry(**e) for e in s["log"]]) for s in d["stages"]],
        objectives=[Objective(**o) for o in d["objectives"]],
        aliases=[Alias(a["id"], a["name"], a["is_location"], fk(a["forced_ref"]), fk(a["unique_actor"]))
                 for a in d["aliases"]],
    )


def load_quests(gd: GameData, load_order: list[str]) -> dict[tuple[str, int], QuestDef]:
    """Read QUST records from every plugin in load order; later plugins override earlier ones."""
    quests: dict[tuple[str, int], QuestDef] = {}
    for name in load_order:
        plugin = gd.plugin(name)
        if plugin is None:
            continue
        for rec in plugin.records({"QUST"}):
            q = decode_quest(gd, plugin, rec)
            quests[q.formkey] = q
    return quests
