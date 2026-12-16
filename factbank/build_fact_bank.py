"""Build the fact bank: atomic Elder Scrolls facts from UESP articles, split by article BEFORE any data is made.

Every fine-tuning dataset and every eval set is generated from this one bank, so the split decides what can be
measured. Articles (not single facts) are split, so no topic leaks across groups:

    core     facts we will TEACH (knowledge fine-tune). Some phrasings go to training, the rest only to the eval.
    calib    facts used to teach HONESTY (R-Tuning): ask the model, train "I'm not sure" where it was wrong.
    heldout  facts never used in any training: measures whether honesty generalises to unseen topics.

The 108 articles of the earlier closed-book test are forced into `heldout`, so that test stays valid.

Each fact: fact sentence, question, short answer + aliases, 2 paraphrased questions, and a reversed question
("Which dragon is called the World-Eater?") when the clue identifies the subject uniquely.

Usage:
    python factbank/build_fact_bank.py              # resumable: re-run continues where it stopped
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.evals.match import contains, norm, supported  # noqa: E402
from companion.evals.teacher import TeacherPool  # noqa: E402
from companion.evals.uesp_articles import clean_title, load_articles, popularity, tiered  # noqa: E402
from companion.world.store import UESP_PACK  # noqa: E402

TEACHERS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
SKYRIM = re.compile(r"\b(Skyrim|Nords?|Nordic|Atmora|Atmoran|Solitude|Windhelm|Whiterun|Markarth|Riften|Winterhold"
                    r"|Dawnstar|Falkreath|Morthal|Ysgramor|Dragonborn|Tongues|Thu'um)\b")
# articles per split and tier
PLAN = {
    "core":    {"easy": 110, "medium_skyrim": 40},
    "calib":   {"easy": 30, "medium": 60, "hard": 50},
    "heldout": {"easy": 999, "medium": 80, "hard": 76},     # easy: whatever is left
}
MAX_FACTS = 3

PROMPT = """You are building a fact bank about Elder Scrolls lore from one encyclopedia passage.

Extract up to 3 atomic facts about "<TITLE>", most central first: the first fact is the one anyone who has heard
of <TITLE> would know. Use only what the passage states. Skip trivia about the wiki, games or editions.

For each fact give:
- "fact": one plain sentence stating it.
- "question": a self-contained question whose answer is the fact. Name the subject (no "it"/"they"), no yes/no
  questions, never "according to the passage".
- "answer": the short answer, 1-6 words, in the passage's wording.
- "aliases": other short forms that should also count as correct (e.g. "Wood Elves" for "Bosmer"), or [].
- "paraphrases": 2 more questions with the SAME answer but clearly different wording; make one casual, the way
  a player would ask a companion.
- "reverse": a question in the opposite direction whose answer is "<NAME>" (fact "Alduin is called the
  World-Eater" -> "Which dragon is called the World-Eater?"), ONLY if the clue identifies <NAME> uniquely;
  otherwise null. Format: {"question": "...", "answer": "<NAME>"}
Never put the answer inside any question.

Return ONLY JSON: {"facts": [ ... ]}

<passage title="<TITLE>">
<TEXT>
</passage>"""


def select_articles(arts: dict, counts: dict, seed: int) -> dict[str, dict]:
    """url -> {split, tier}"""
    rng = random.Random(seed)
    tiers = tiered(arts, counts)
    old = HERE.parent / "eval" / "closed_book" / "questions.jsonl"
    forced = {json.loads(l)["url"] for l in old.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if old.exists() else set()
    tier_of = {u: t for t, us in tiers.items() for u in us}
    chosen = {u: {"split": "heldout", "tier": tier_of[u]} for u in forced if u in tier_of}

    pools = {t: [u for u in us if u not in chosen] for t, us in tiers.items()}
    for p in pools.values():
        rng.shuffle(p)
    skyrim_medium = [u for u in pools["medium"] if SKYRIM.search(arts[u]["intro"])]

    def take(pool: list[str], n: int, split: str, tier: str) -> None:
        got = 0
        for u in pool:
            if got >= n:
                break
            if u in chosen:
                continue
            chosen[u] = {"split": split, "tier": tier}
            got += 1

    take(pools["easy"], PLAN["core"]["easy"], "core", "easy")
    take(skyrim_medium, PLAN["core"]["medium_skyrim"], "core", "medium")
    for split in ("calib", "heldout"):
        for tier in ("easy", "medium", "hard"):
            take(pools[tier], PLAN[split][tier], split, tier)
    return chosen


# "Which city is one of the eight major cities…" has several right answers, so it can't be graded.
AMBIGUOUS = re.compile(r"^(which|what)\b[^?]*?\b(is|was|are|were)\s+(one of|among|an example of)\b|^name (a|an|one)\b",
                       re.IGNORECASE)


def _para_text(p) -> str:
    """Teachers sometimes return a paraphrase as {"question": …} (or its str()) instead of a plain string."""
    if isinstance(p, dict):
        p = p.get("question", "")
    p = str(p).strip()
    if p.startswith("{"):
        try:
            d = ast.literal_eval(p)
            p = str(d.get("question", "")).strip() if isinstance(d, dict) else ""
        except (ValueError, SyntaxError):
            p = ""
    return p


def validate(f: dict, title: str, passage: str) -> tuple[dict | None, str]:
    """Clean one teacher fact; returns (fact or None, reason)."""
    q, a = str(f.get("question", "")).strip(), str(f.get("answer", "")).strip()
    if not q or not a or not f.get("fact"):
        return None, "missing_field"
    aliases = [str(x).strip() for x in (f.get("aliases") or []) if str(x).strip()]
    if not any(supported(x, passage) for x in [a] + aliases):
        return None, "answer_not_in_passage"
    if len(a.split()) > 10:
        return None, "answer_too_long"
    names = [a] + aliases
    if any(contains(q, x) for x in names if len(norm(x)) >= 4):
        return None, "answer_in_question"
    if re.search(r"\b(passage|text|article|according to)\b", q, re.IGNORECASE):
        return None, "refers_to_passage"
    if AMBIGUOUS.search(q):
        return None, "ambiguous"
    paras = [s for s in (_para_text(p) for p in (f.get("paraphrases") or [])) if s]
    paras = [p for p in paras if not any(contains(p, x) for x in names if len(norm(x)) >= 4) and norm(p) != norm(q)]
    rev = f.get("reverse")
    name = clean_title(title)
    if isinstance(rev, dict) and rev.get("question") and not contains(rev["question"], name) \
            and norm(name) not in norm(rev["question"]) and norm(rev["question"]) != norm(q):
        rev = {"question": rev["question"].strip(), "answer": name}
    else:
        rev = None
    return {"fact": str(f["fact"]).strip(), "question": q, "answer": a, "aliases": aliases,
            "paraphrases": paras[:2], "reverse": rev}, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--limit", type=int, default=0, help="only this many articles (smoke test)")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--assemble-only", action="store_true", help="no teacher calls: rebuild facts.jsonl from raw")
    args = ap.parse_args()

    arts = load_articles(UESP_PACK)
    counts = popularity(arts)
    chosen = select_articles(arts, counts, args.seed)
    print("articles:", Counter((v["split"], v["tier"]) for v in chosen.values()))

    args.out.mkdir(parents=True, exist_ok=True)
    art_path, facts_path, raw_path = args.out / "articles.jsonl", args.out / "facts.jsonl", args.out / "raw.jsonl"
    with art_path.open("w", encoding="utf-8") as f:
        for u, v in sorted(chosen.items(), key=lambda x: (x[1]["split"], x[1]["tier"], x[0])):
            a = arts[u]
            f.write(json.dumps({"url": u, "title": a["title"], "split": v["split"], "tier": v["tier"],
                                "mentions": counts[u], "passage": a["intro"]}, ensure_ascii=False) + "\n")

    done = set()
    if raw_path.exists():
        done = {r["url"] for r in map(json.loads, filter(str.strip, raw_path.read_text(encoding="utf-8").splitlines()))
                if r["data"]}                 # failed calls are retried on the next run
    todo = [u for u in chosen if u not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} articles already done, {len(todo)} to go")

    def prompt(u: str) -> str:
        a = arts[u]
        return (PROMPT.replace("<TITLE>", a["title"]).replace("<NAME>", clean_title(a["title"]))
                .replace("<TEXT>", a["intro"][:2500]))

    raw_f = raw_path.open("a", encoding="utf-8")
    progress = {"n": 0}

    def on_result(u: str, data, model) -> None:
        raw_f.write(json.dumps({"url": u, "model": model, "data": data}, ensure_ascii=False) + "\n")
        raw_f.flush()
        progress["n"] += 1
        if progress["n"] % 25 == 0:
            print(f"  {progress['n']}/{len(todo)} articles", flush=True)

    if not args.assemble_only:
        pool = TeacherPool(TEACHERS, temperature=0.3, max_tokens=1200)
        pool.map(((u, prompt(u)) for u in todo), on_result)
        if pool.failures:
            print("failed attempts:", dict(pool.failures.most_common()))
    raw_f.close()

    # assemble + validate (always from the full raw file, so re-runs are consistent)
    reasons: Counter = Counter()
    facts, seen = [], set()
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        u = r["url"]
        if u not in chosen:
            continue
        items = (r["data"] or {}).get("facts", []) if isinstance(r["data"], dict) else []
        kept = 0
        for f in items:
            if kept >= MAX_FACTS or not isinstance(f, dict):
                break
            fact, why = validate(f, arts[u]["title"], arts[u]["intro"])
            reasons[why] += 1
            if not fact or norm(fact["question"]) in seen:
                continue
            seen.add(norm(fact["question"]))
            kept += 1
            facts.append({"id": f"{chosen[u]['split'][0]}{len(facts):05d}", "url": u, "title": arts[u]["title"],
                          "split": chosen[u]["split"], "tier": chosen[u]["tier"], "mentions": counts[u],
                          "rank": kept, **fact})
    with facts_path.open("w", encoding="utf-8") as f:
        for x in facts:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    stats = {"articles": Counter(v["split"] for v in chosen.values()),
             "facts": Counter(x["split"] for x in facts),
             "facts_by_tier": Counter(f"{x['split']}/{x['tier']}" for x in facts),
             "with_reverse": sum(1 for x in facts if x["reverse"]),
             "with_2_paraphrases": sum(1 for x in facts if len(x["paraphrases"]) == 2),
             "validation": reasons}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
