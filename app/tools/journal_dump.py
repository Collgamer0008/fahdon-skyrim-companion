"""Print the memory journal (sessions and events) for a save's timeline.

Usage:
    python tools/journal_dump.py [save.ess]      (default: most recent save)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.discovery import discover, latest_save  # noqa: E402
from companion.formats.ess import read_save  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402
from companion.journal.journal import Journal  # noqa: E402
from companion.world.store import WorldStore  # noqa: E402


def main(argv: list[str]) -> None:
    env = discover()
    gd = GameData(env.data_dir, env.language)
    path = Path(argv[0]) if argv else latest_save(env)
    save = read_save(path)
    world = WorldStore(gd).open(save.plugins + save.light_plugins, progress=lambda m: None)
    j = Journal(env.saves_dir, gd, world)
    t = time.perf_counter()
    snaps = j.refresh(progress=lambda m: print("  " + m))
    print(f"{len(snaps)} snapshots ready in {time.perf_counter() - t:.1f} s\n")
    for s in j.sessions(path.name, snaps):
        print(f"=== Session ending {s.label}  ({len(s.entries)} saves)")
        for en in s.entries:
            h = en.save.play_seconds // 3600
            print(f"  -- {en.save.file[:28]}  level {en.save.level}, {en.save.location}, {h} h played")
            for ev in en.events:
                print(f"       [{ev.kind}] {ev.text[:150]}")
    others = sorted({s.character_id for s in snaps} - {snaps[-1].character_id if snaps else ''})
    if others:
        print(f"\nOther characters in the saves folder: {others}")


if __name__ == "__main__":
    main(sys.argv[1:])
