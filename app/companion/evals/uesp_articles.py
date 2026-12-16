"""UESP lore articles for the evals and the dataset: intro passages and topic popularity."""
from __future__ import annotations

import collections
import gzip
import json
import re
import sqlite3
from pathlib import Path

MIN_WORDS = 50
# list / naming / calendar pages are not "topics", so difficulty would mean something else
META_TITLE = re.compile(r"\b(names?|naming|list|glossary|calendar|timeline|index)\b", re.IGNORECASE)
TIERS = {"easy": (0.95, 1.00), "medium": (0.60, 0.90), "hard": (0.00, 0.30)}


def load_articles(pack: Path) -> dict[str, dict]:
    """url -> {url, title, intro, text: [sections], spoiler}"""
    arts: dict[str, dict] = collections.OrderedDict()
    with gzip.open(pack, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "__pack__" in r:
                continue
            a = arts.setdefault(r["url"], {"url": r["url"], "title": r["title"], "intro": None, "text": [],
                                           "spoiler": False})
            a["text"].append(r["text"])
            a["spoiler"] |= bool(r["spoiler"])
            if a["intro"] is None and len(r["text"].split()) >= MIN_WORDS:
                a["intro"] = r["text"]
    return arts


def clean_title(title: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", title).strip()


def popularity(arts: dict[str, dict]) -> dict[str, int]:
    """How many OTHER articles mention each article's title (FTS5 phrase search)."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(url UNINDEXED, body)")
    db.executemany("INSERT INTO t VALUES (?, ?)", [(u, "\n".join(a["text"])) for u, a in arts.items()])
    counts = {}
    for url, a in arts.items():
        words = re.findall(r"[\w']+", clean_title(a["title"]))
        if not words:
            counts[url] = 0
            continue
        try:
            counts[url] = db.execute("SELECT count(*) FROM t WHERE t MATCH ? AND url != ?",
                                     ('"' + " ".join(words) + '"', url)).fetchone()[0]
        except sqlite3.OperationalError:
            counts[url] = 0
    return counts


def tiered(arts: dict[str, dict], counts: dict[str, int]) -> dict[str, list[str]]:
    """tier -> article urls (usable topics only: has an intro, not a spoiler, not a list page)."""
    usable = [u for u, a in arts.items() if a["intro"] and not a["spoiler"] and not META_TITLE.search(a["title"])]
    ranked = sorted(usable, key=lambda u: counts[u])
    n = len(ranked)
    return {t: ranked[int(n * lo):int(n * hi)] for t, (lo, hi) in TIERS.items()}
