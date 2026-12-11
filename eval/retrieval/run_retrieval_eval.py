"""Retrieval eval (spike S6): hit rate@k and MRR for bm25 / dense / hybrid / hybrid+rerank.

Usage:
    python eval/retrieval/run_retrieval_eval.py [--show-misses]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

import yaml  # noqa: E402

from companion.formats.ess import read_save  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402
from companion.lore.index import Embedder, LoreIndex, Reranker, build_chunks  # noqa: E402
from companion.world.forms import FormIndex  # noqa: E402
from companion.world.quests import load_quests  # noqa: E402

GAME_DATA = Path(r"D:\Games\TES - Skyrim - Anniversary Edition\Data")
SAVES = Path.home() / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"
K = 8
MODES = ["bm25", "dense", "hybrid", "hybrid+rerank"]


def relevant(chunk, case: dict) -> bool:
    title = (chunk.title or "").lower()
    if chunk.kind != "dialogue" and any(t.lower() in title for t in case.get("titles", [])):
        return True
    if chunk.speaker and chunk.speaker in case.get("speakers", []):
        return True
    text = chunk.text.lower()
    return any(t.lower() in text for t in case.get("text", []))


def main() -> None:
    show_misses = "--show-misses" in sys.argv
    cases = yaml.safe_load((Path(__file__).parent / "queries.yaml").read_text(encoding="utf-8"))
    save = read_save(max(SAVES.glob("*.ess"), key=lambda p: p.stat().st_mtime))
    lo = save.plugins + save.light_plugins
    gd = GameData(GAME_DATA)
    forms = FormIndex(gd, lo)
    quests = load_quests(gd, lo)
    chunks = build_chunks(gd, lo, forms, quests)

    # label sanity: every case must have at least one relevant chunk in the corpus
    for c in cases:
        n = sum(relevant(ch, c) for ch in chunks)
        if n == 0:
            print(f"LABEL ERROR (no relevant chunk in corpus): {c['q']}")

    idx = LoreIndex(chunks, Embedder(), Reranker())
    print(f"corpus: {len(chunks)} chunks; embedding pass: {idx.embed_seconds:.1f} s\n")

    print(f"{'mode':15} {'hit@' + str(K):>7} {'hit@3':>7} {'MRR':>6} {'p50 ms':>7} {'p95 ms':>7}   by style (hit@{K})")
    for mode in MODES:
        hits8 = hits3 = 0
        rr = 0.0
        lat = []
        style_hits: dict[str, list[int]] = {}
        misses = []
        for c in cases:
            t = time.perf_counter()
            res = idx.search(c["q"], k=K, mode=mode)
            lat.append((time.perf_counter() - t) * 1000)
            ranks = [i for i, h in enumerate(res) if relevant(h.chunk, c)]
            hit = bool(ranks)
            hits8 += hit
            hits3 += bool(ranks and ranks[0] < 3)
            rr += 1 / (ranks[0] + 1) if ranks else 0
            style_hits.setdefault(c["style"], []).append(hit)
            if not hit:
                misses.append((c["q"], [h.chunk.header for h in res[:3]]))
        n = len(cases)
        lat.sort()
        styles = "  ".join(f"{s}={sum(v)}/{len(v)}" for s, v in sorted(style_hits.items()))
        print(f"{mode:15} {hits8 / n:7.0%} {hits3 / n:7.0%} {rr / n:6.2f} {lat[n // 2]:7.0f} {lat[int(n * .95)]:7.0f}   {styles}")
        if show_misses and misses:
            for q, top in misses:
                print(f"     MISS: {q}\n           got: {top}")


if __name__ == "__main__":
    main()
