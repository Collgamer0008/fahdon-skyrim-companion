"""Compact, comparable snapshot of one save: what the player has seen and done at that point."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..facts.progress import ProgressReport

_FILETIME_EPOCH = 116444736000000000      # 1601-01-01 -> 1970-01-01 in 100 ns ticks
_NAME = re.compile(r"^(?P<kind>[A-Za-z]+?)(?P<num>\d+)_(?P<char>[0-9A-F]{8})_")


@dataclass
class QuestSnap:
    name: str
    type: str
    status: str                               # completed | in progress | no longer active
    done: list[int] = field(default_factory=list)
    objectives: list[str] = field(default_factory=list)   # active objective texts
    log: dict[int, str] = field(default_factory=dict)     # done stage -> journal text


@dataclass
class Snapshot:
    file: str
    character_id: str
    player_name: str
    level: int
    location: str
    play_seconds: int
    saved_at: str                             # ISO real-world time
    save_kind: str                            # Save / Autosave / Quicksave / Exitsave
    quests: dict[str, QuestSnap]              # key: quest EditorID (or formkey string)
    stats: dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Snapshot":
        quests = {k: QuestSnap(**{**v, "log": {int(i): t for i, t in v["log"].items()}})
                  for k, v in d["quests"].items()}
        return Snapshot(**{**d, "quests": quests})


def parse_play_time(game_date: str) -> int:
    try:
        h, m, s = (int(x) for x in game_date.split("."))
        return h * 3600 + m * 60 + s
    except ValueError:
        return 0


def filetime_to_iso(ft: int) -> str:
    try:
        return datetime.fromtimestamp((ft - _FILETIME_EPOCH) / 1e7, tz=timezone.utc).astimezone().isoformat(
            timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return ""


def take_snapshot(path: Path, report: ProgressReport) -> Snapshot:
    h = report.save.header
    m = _NAME.match(path.name)
    quests: dict[str, QuestSnap] = {}
    for fk, qp in report.quests.items():
        if not qp.is_player_facing or not qp.player_started:
            continue
        key = qp.quest.editor_id or f"{fk[1]:06X}:{fk[0]}"
        by_index = {s.index: s for s in qp.quest.stages}
        log = {}
        for idx in qp.state.done_stages():
            st = by_index.get(idx)
            text = next((qp._t(e.text) for e in st.log if e.text), None) if st else None
            if text:
                log[idx] = text
        quests[key] = QuestSnap(qp.name or key, "Misc" if qp.is_misc else qp.quest.type_name, qp.status,
                                qp.state.done_stages(), qp.objective_texts(qp.state.active_objectives()), log)
    return Snapshot(
        file=path.name,
        character_id=m.group("char") if m else h.player_name,
        player_name=h.player_name,
        level=h.player_level,
        location=h.player_location,
        play_seconds=parse_play_time(h.game_date),
        saved_at=filetime_to_iso(h.filetime),
        save_kind=m.group("kind") if m else "Save",
        quests=quests,
        stats=dict(report.stats),
    )
