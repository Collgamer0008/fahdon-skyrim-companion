"""Dump a Skyrim save's structure (Phase 0 spikes S1/S2).

Usage:
    python tools/ess_dump.py [save.ess ...]      (default: 6 most recent saves)
"""
from __future__ import annotations

import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.formats.ess import read_save  # noqa: E402

SAVES = Path.home() / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"


def default_saves(n: int = 6) -> list[Path]:
    return sorted(SAVES.glob("*.ess"), key=lambda p: p.stat().st_mtime, reverse=True)[:n]


def main(argv: list[str]) -> None:
    paths = [Path(a) for a in argv] or default_saves()
    for p in paths:
        t0 = time.perf_counter()
        s = read_save(p)
        dt = time.perf_counter() - t0
        h = s.header
        print(f"\n=== {p.name}  ({dt * 1000:.0f} ms)")
        print(f"  name={h.player_name!r} level={h.player_level} race={h.player_race} sex={h.player_sex}")
        print(f"  location={h.player_location!r} date={h.game_date!r} save#={h.save_number}")
        print(f"  version={h.version} formVersion={s.form_version} compression={h.compression}")
        print(f"  plugins={len(s.plugins)} light={len(s.light_plugins)}")
        print(f"  globals={[g.type for g in s.global_data]}")
        types = collections.Counter(cf.form_type for cf in s.change_forms)
        print(f"  changeForms={len(s.change_forms)} by type={dict(sorted(types.items()))}")
        print(f"  formIDArray={len(s.form_id_array)} visitedWorldspaces={len(s.visited_worldspaces)}")


if __name__ == "__main__":
    main(sys.argv[1:])
