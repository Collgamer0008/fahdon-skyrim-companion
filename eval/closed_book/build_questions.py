"""Build the closed-book lore test: how much Elder Scrolls lore does a model know WITHOUT any passages?

Difficulty is measured, not guessed: an article's "popularity" is how many OTHER UESP lore articles mention its
title. Models learn often-repeated facts far better than rare ones, so:
    easy   = most-mentioned topics (top 5%)        e.g. Alduin, the Dwemer, Talos
    medium = moderately mentioned (60th-90th pct)  e.g. specific wars, factions, artifacts
    hard   = rarely mentioned (bottom 30%)         e.g. minor people, single events

For each sampled article the teacher (Groq) reads the article's intro and writes ONE factual question with a short
reference answer and 2-3 key facts used for grading. Spoiler-tagged passages (Skyrim's own plot) are skipped.

Usage:
    python eval/closed_book/build_questions.py --per-tier 40
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.llm.gateway import LLMError, LLMGateway  # noqa: E402
from companion.world.store import UESP_PACK  # noqa: E402

TEACHER = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
TIERS = {"easy": (0.95, 1.00), "medium": (0.60, 0.90), "hard": (0.00, 0.30)}
MIN_WORDS = 50

PROMPT = """You are writing a closed-book quiz about Elder Scrolls lore. Read the passage, then write ONE question
about the subject's DEFINING fact: who or what "{title}" is, or the single most central thing about it, the one fact
anyone who has heard of it would know. Not a side detail.

Rules:
- The question must make sense on its own, without the passage (name the subject: "Who led the Five Hundred
  Companions?", not "Who led them?").
- It must have one short, checkable answer: a name, place, event, cause or relationship. No opinions, no
  "describe" questions, no yes/no.
- Write it the way a curious player would ask it.
- Use only facts stated in the passage.

Return ONLY JSON:
{{"question": "...", "reference": "one-sentence correct answer", "key_facts": ["2-3 short facts a correct answer must contain"]}}

<passage title="{title}">
{text}
</passage>"""


def load_articles() -> dict[str, dict]:
    """url -> {title, intro passage, full text}"""
    arts: dict[str, dict] = collections.OrderedDict()
    with gzip.open(UESP_PACK, "rt", encoding="utf-8") as f:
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


def popularity(arts: dict[str, dict]) -> dict[str, int]:
    """How many other articles mention each article's title (FTS5 phrase search)."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(url UNINDEXED, body)")
    db.executemany("INSERT INTO t VALUES (?, ?)", [(u, "\n".join(a["text"])) for u, a in arts.items()])
    counts = {}
    for url, a in arts.items():
        name = re.sub(r"\s*\(.*?\)", "", a["title"]).strip()
        words = re.findall(r"[\w']+", name)
        if not words:
            counts[url] = 0
            continue
        phrase = '"' + " ".join(words).replace('"', "") + '"'
        try:
            n = db.execute("SELECT count(*) FROM t WHERE t MATCH ? AND url != ?", (phrase, url)).fetchone()[0]
        except sqlite3.OperationalError:
            n = 0
        counts[url] = n
    return counts


def ask_teacher(llm: LLMGateway, a: dict) -> dict | None:
    text = PROMPT.format(title=a["title"], text=a["intro"][:2500])
    for attempt in range(3):
        try:
            out = "".join(llm.stream([{"role": "user", "content": text}], temperature=0.4, max_tokens=500))
            m = re.search(r"\{.*\}", out, re.DOTALL)
            d = json.loads(m.group(0)) if m else None
            if d and d.get("question") and d.get("reference"):
                return d
            return None
        except (LLMError, json.JSONDecodeError) as e:
            if isinstance(e, LLMError) and e.code in ("NO_KEY", "BAD_KEY"):
                raise
            time.sleep(20 * (attempt + 1))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tier", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sleep", type=float, default=4.0)
    ap.add_argument("--out", type=Path, default=HERE / "questions.jsonl")
    args = ap.parse_args()

    arts = load_articles()
    counts = popularity(arts)
    # one variable at a time: difficulty = topic popularity only, so skip list / naming / calendar pages
    meta = re.compile(r"\b(names?|naming|list|glossary|calendar|timeline|index)\b", re.IGNORECASE)
    usable = [u for u, a in arts.items() if a["intro"] and not a["spoiler"] and not meta.search(a["title"])]
    ranked = sorted(usable, key=lambda u: counts[u])
    n = len(ranked)
    print(f"{len(arts)} articles, {n} usable. Mentions: median {counts[ranked[n // 2]]}, "
          f"p90 {counts[ranked[int(n * .9)]]}, p95 {counts[ranked[int(n * .95)]]}, max {counts[ranked[-1]]}")

    done = {}
    if args.out.exists():
        done = {json.loads(l)["url"]: json.loads(l) for l in args.out.read_text(encoding="utf-8").splitlines() if l}
    rng = random.Random(args.seed)
    llm = LLMGateway(models=TEACHER)
    with args.out.open("a", encoding="utf-8") as f:
        for tier, (lo, hi) in TIERS.items():
            pool = ranked[int(n * lo):int(n * hi)]
            rng.shuffle(pool)
            have = sum(1 for d in done.values() if d["tier"] == tier)
            print(f"{tier}: {len(pool)} candidate articles ({counts[pool[0]]}..), {have} already built")
            for url in pool:
                if have >= args.per_tier:
                    break
                if url in done:
                    continue
                a = arts[url]
                q = ask_teacher(llm, a)
                if not q:
                    continue
                row = {"id": f"{tier}-{have + 1:03d}", "tier": tier, "mentions": counts[url], "title": a["title"],
                       "url": url, "question": q["question"].strip(), "reference": q["reference"].strip(),
                       "key_facts": q.get("key_facts", []), "passage": a["intro"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                have += 1
                print(f"  [{row['id']}] ({row['mentions']} mentions) {row['question']}")
                time.sleep(args.sleep)


if __name__ == "__main__":
    main()
