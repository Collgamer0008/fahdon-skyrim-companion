"""Router eval: does the question router pick the right intents (and entities) for held-out phrasings?

Runs the app's real pipeline up to routing (speller -> router -> entity linker) on the newest save.
No LLM calls, no API key needed beyond what the app normally loads.

Usage:
    python eval/router/run_router_eval.py [--show-misses] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252

import yaml  # noqa: E402

from companion.discovery import discover, latest_save  # noqa: E402
from companion.formats.ess import read_save  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402
from companion.lore.index import Embedder  # noqa: E402
from companion.nlu.router import EntityLinker, Router  # noqa: E402
from companion.nlu.speller import Speller  # noqa: E402
from companion.world.store import EMBED_MODEL, WorldStore  # noqa: E402


def load_router():
    env = discover()
    save = read_save(latest_save(env))
    gd = GameData(env.data_dir, env.language)
    embedder = Embedder(EMBED_MODEL)
    world = WorldStore(gd).open(save.plugins + save.light_plugins, embedder=embedder, progress=lambda m: None)
    router = Router(embedder, EntityLinker(world.entities, set()))
    speller = Speller.from_fts(world.lore.keyword.db, [e.name for e in world.entities])
    return router, speller


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--json", type=Path, help="write per-case results here")
    args = ap.parse_args()

    cases = yaml.safe_load((Path(__file__).parent / "cases.yaml").read_text(encoding="utf-8"))
    t = time.perf_counter()
    router, speller = load_router()
    print(f"router loaded in {time.perf_counter() - t:.1f} s; {len(cases)} cases\n")

    per_intent: dict[str, list[bool]] = defaultdict(list)
    results, lat = [], []
    entity_total = entity_ok = 0
    for c in cases:
        router.last_entities, router.last_intents = [], []          # every case is a fresh conversation
        t = time.perf_counter()
        q = speller.correct(c["q"])
        u = router.understand(q)
        lat.append((time.perf_counter() - t) * 1000)
        got = list(u.intents)
        missing = [i for i in c["expect"] if i not in got]
        wrong = [i for i in c.get("forbid", []) if i in got]
        ent_pass = True
        if c.get("entity"):
            entity_total += 1
            ent_pass = any(c["entity"].lower() in le.entity.name.lower() for le in u.entities)
            entity_ok += ent_pass
        ok = not missing and not wrong and ent_pass
        per_intent[c["expect"][0]].append(ok)
        results.append({"q": c["q"], "corrected": q, "expect": c["expect"], "got": got, "ok": ok,
                        "missing": missing, "forbidden_hit": wrong, "entity_ok": ent_pass,
                        "entities": [le.entity.name for le in u.entities]})

    n = len(results)
    passed = sum(r["ok"] for r in results)
    typo = [r for r, c in zip(results, cases) if c.get("typo")]
    lat.sort()
    print(f"overall pass rate      {passed}/{n} = {passed / n:.0%}")
    if typo:
        print(f"typo questions         {sum(r['ok'] for r in typo)}/{len(typo)}")
    if entity_total:
        print(f"entity linking         {entity_ok}/{entity_total} = {entity_ok / entity_total:.0%}")
    print(f"latency p50 / p95      {lat[n // 2]:.0f} ms / {lat[int(n * .95)]:.0f} ms\n")
    print(f"{'intent':20} pass")
    for intent, oks in sorted(per_intent.items()):
        print(f"{intent:20} {sum(oks)}/{len(oks)}")
    if args.show_misses:
        print()
        for r in results:
            if not r["ok"]:
                print(f"MISS  {r['q']!r}\n      expect {r['expect']}  got {r['got']}  entities {r['entities']}")
    if args.json:
        args.json.write_text(json.dumps({"pass_rate": passed / n, "cases": results}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
