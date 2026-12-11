"""Phase 0 spike S5: print a 'where am I' summary for a save.

Usage:
    python tools/where_am_i.py [save.ess]     (default: most recent save)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.progress import build_report  # noqa: E402
from companion.formats.ess import read_save  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402

GAME_DATA = Path(r"D:\Games\TES - Skyrim - Anniversary Edition\Data")
SAVES = Path.home() / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"

HIGHLIGHT_STATS = [
    "Quests Completed", "Main Quests Completed", "Side Quests Completed", "Daedric Quests Completed",
    "Locations Discovered", "Dungeons Cleared", "Dragon Souls Collected", "Shouts Learned",
    "People Killed", "Books Read", "Days as a Vampire", "Total Lifetime Bounty",
]


def play_time(game_date: str) -> str:
    try:
        h, m, _s = (int(x) for x in game_date.split("."))
        return f"{h} h {m} min"
    except ValueError:
        return game_date


def main(argv: list[str]) -> None:
    path = Path(argv[0]) if argv else max(SAVES.glob("*.ess"), key=lambda p: p.stat().st_mtime)
    t0 = time.perf_counter()
    save = read_save(path)
    report = build_report(save, GameData(GAME_DATA))
    dt = time.perf_counter() - t0
    h = save.header

    print(f"\n{h.player_name} — {h.player_race.replace('Race', '')}, level {h.player_level}")
    print(f"Last seen: {h.player_location}   Play time: {play_time(h.game_date)}")
    print(f"Save: {path.name}")

    print("\n== Story so far ==")
    for sl in report.storylines:
        if not sl.started:
            print(f"  {sl.title}: not started")
            continue
        qp = sl.current
        state = "finished" if sl.finished else qp.status
        print(f"  {sl.title}: step {sl.step} of {sl.total} — \"{qp.name}\" ({state})")
        if not sl.finished:
            for o in qp.objective_texts(qp.state.active_objectives()):
                print(f"      objective: {o}")
            j = qp.latest_journal()
            if j:
                print(f"      journal: {j}")

    print("\n== Other active quests ==")
    story_ids = {sl.current.quest.formkey for sl in report.storylines if sl.current}
    for qp in sorted(report.active_quests(), key=lambda q: q.quest.type_name):
        if qp.quest.formkey in story_ids:
            continue
        objs = "; ".join(qp.objective_texts(qp.state.active_objectives()))
        print(f"  [{qp.quest.type_name}] {qp.name}: {objs}")

    print("\n== Miscellaneous objectives ==")
    for o in report.misc_objectives():
        print(f"  - {o}")

    print(f"\n== Completed quests: {len(report.completed_quests())} ==")
    by_type: dict[str, list[str]] = {}
    for qp in report.completed_quests():
        by_type.setdefault(qp.quest.type_name, []).append(qp.name)
    for t, names in sorted(by_type.items()):
        print(f"  {t}: {', '.join(sorted(names))}")

    print("\n== Stats ==")
    print("  " + " | ".join(f"{k}: {report.stats[k]}" for k in HIGHLIGHT_STATS if k in report.stats))
    print(f"\n(built in {dt:.2f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
