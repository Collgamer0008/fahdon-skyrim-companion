"""The memory journal: snapshots of every save, cached in SQLite, turned into a timeline of sessions.

Snapshots are cached by (file name, size, mtime), so only new saves are parsed. The timeline for a
save follows its own branch (save -> parent -> ...), so reloading an older save never produces
"un-completed" quests and abandoned timelines don't leak into the story.
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..facts.progress import build_report
from ..formats.ess import read_save
from ..formats.gamedata import GameData
from ..world.store import World
from .diff import Event, baseline_events, diff, find_parents
from .snapshot import Snapshot, take_snapshot

ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LLMCompanion"
SESSION_GAP_HOURS = 3.0


@dataclass
class Entry:
    """Events between a save and its parent."""
    save: Snapshot
    parent: str | None
    events: list[Event]
    gap_hours: float = 0.0          # play time since the parent save (large = saves missing in between)


@dataclass
class Session:
    """Consecutive saves with no long real-world gap between them."""
    started: str
    ended: str
    entries: list[Entry] = field(default_factory=list)

    @property
    def events(self) -> list[Event]:
        return [e for en in self.entries for e in en.events]

    @property
    def label(self) -> str:
        try:
            return datetime.fromisoformat(self.ended).strftime("%d %b %Y")
        except ValueError:
            return self.ended[:10]


class Journal:
    def __init__(self, saves_dir: Path, gd: GameData, world: World, db_path: Path | None = None):
        self.saves_dir = saves_dir
        self.gd = gd
        self.world = world
        path = db_path or ROOT / "journal.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS snapshot(file TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, "
                        "data TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS recap(file TEXT, spoiler INTEGER, model TEXT, text TEXT, "
                        "PRIMARY KEY(file, spoiler))")
        # recaps from the time Groq also answered as Fahdon: drop them so he tells them again himself
        self.db.execute("DELETE FROM recap WHERE model NOT LIKE 'local:%'")
        self.db.commit()

    # ---- snapshots ------------------------------------------------------------------
    def refresh(self, progress=lambda m: None) -> list[Snapshot]:
        """Snapshot every save (cached); returns all snapshots."""
        snaps: list[Snapshot] = []
        files = sorted(self.saves_dir.glob("*.ess"), key=lambda p: p.stat().st_mtime)
        for i, p in enumerate(files):
            st = p.stat()
            row = self.db.execute("SELECT size, mtime, data FROM snapshot WHERE file=?", (p.name,)).fetchone()
            if row and row[0] == st.st_size and row[1] == st.st_mtime_ns:
                snaps.append(Snapshot.from_dict(json.loads(row[2])))
                continue
            progress(f"Reading save {i + 1}/{len(files)}: {p.name[:40]}")
            try:
                save = read_save(p)
                report = build_report(save, self.gd, self.world.quests, self.world.forms)
                snap = take_snapshot(p, report)
            except Exception as e:           # a broken or foreign save must not break the journal
                progress(f"Skipped {p.name}: {e}")
                continue
            self.db.execute("INSERT OR REPLACE INTO snapshot VALUES (?,?,?,?)",
                            (p.name, st.st_size, st.st_mtime_ns, json.dumps(snap.to_dict())))
            snaps.append(snap)
        self.db.commit()
        names = {p.name for p in files}
        return [s for s in snaps if s.file in names]

    # ---- timeline -------------------------------------------------------------------
    def timeline(self, save_file: str, snaps: list[Snapshot] | None = None) -> list[Entry]:
        """Entries along the branch that ends at `save_file`, oldest first."""
        snaps = snaps if snaps is not None else self.refresh()
        by_file = {s.file: s for s in snaps}
        parents = find_parents(snaps)
        chain: list[Snapshot] = []
        cur: str | None = save_file
        while cur is not None and cur in by_file:
            chain.append(by_file[cur])
            cur = parents.get(cur)
        chain.reverse()
        entries: list[Entry] = []
        for i, s in enumerate(chain):
            if i == 0:
                entries.append(Entry(s, None, baseline_events(s)))
            else:
                entries.append(Entry(s, chain[i - 1].file, diff(chain[i - 1], s),
                                     (s.play_seconds - chain[i - 1].play_seconds) / 3600))
        return entries

    def sessions(self, save_file: str, snaps: list[Snapshot] | None = None) -> list[Session]:
        sessions: list[Session] = []
        last_time: datetime | None = None
        for en in self.timeline(save_file, snaps):
            try:
                t = datetime.fromisoformat(en.save.saved_at)
            except ValueError:
                t = None
            new = (not sessions or t is None or last_time is None
                   or (t - last_time).total_seconds() > SESSION_GAP_HOURS * 3600)
            if new:
                sessions.append(Session(en.save.saved_at, en.save.saved_at))
            sessions[-1].entries.append(en)
            sessions[-1].ended = en.save.saved_at
            last_time = t
        return sessions

    # ---- recap cache --------------------------------------------------------------------
    def cached_recap(self, save_file: str, spoiler: int) -> str | None:
        row = self.db.execute("SELECT text FROM recap WHERE file=? AND spoiler=?", (save_file, spoiler)).fetchone()
        return row[0] if row else None

    def store_recap(self, save_file: str, spoiler: int, model: str, text: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO recap VALUES (?,?,?,?)", (save_file, spoiler, model, text))
        self.db.commit()
