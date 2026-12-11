"""Build (or load) the cached world store and report timings.

Usage:
    python tools/build_world.py [--force]
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.discovery import discover, latest_save  # noqa: E402
from companion.formats.ess import read_save  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402
from companion.world.store import WorldStore  # noqa: E402


def main(argv: list[str]) -> None:
    env = discover()
    gd = GameData(env.data_dir, env.language)
    save = read_save(latest_save(env))
    load_order = save.plugins + save.light_plugins
    store = WorldStore(gd)
    if "--force" in argv and store.dir.exists():
        shutil.rmtree(store.dir)
        store = WorldStore(gd)
    t = time.perf_counter()
    world = store.open(load_order, progress=lambda m: print("  " + m))
    print(f"{'loaded from cache' if world.from_cache else 'built'} in {time.perf_counter() - t:.2f} s -> {store.dir}")
    print(f"  forms={len(world.forms):,} quests={len(world.quests):,} entities={len(world.entities):,} "
          f"lore passages={len(world.lore.chunks):,}")
    size = sum(f.stat().st_size for f in store.dir.iterdir()) / 1e6
    print(f"  cache size on disk: {size:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
