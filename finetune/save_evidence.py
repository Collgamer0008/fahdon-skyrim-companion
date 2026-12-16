"""Save-data material for Fahdon: what the app would show the model for questions about the player's own game.

Uses the app's real pipeline (Session -> router -> EvidenceBuilder) on every save in the saves folder, so the
training data and suite F see exactly the facts the app produces.

Saves are split, never mixed:
  held-out saves (F_SAVES of them) -> eval suite F: questions with exact gold answers from the save itself
                                      (level, race, location, statistics), graded by rules
  the other saves                  -> finetune/data/fahdon_v2/save_evidence.jsonl: a broad question bank
                                      (recaps, next steps, quests, people, places, stats, and things the save
                                      can't answer); the dataset builder turns these into training examples

Everything here contains the player's save details and Bethesda's quest text: it stays out of git.
Usage: python finetune/save_evidence.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.discovery import discover  # noqa: E402
from companion.facts.recipes import SPOILER_HINTS  # noqa: E402
from companion.orchestrator.session import Session  # noqa: E402

OUT_DIR = ROOT / "finetune" / "data" / "fahdon_v2"
F_PATH = ROOT / "eval" / "suite" / "v1" / "F.jsonl"
F_SAVES = 6
FACTS_CHARS = 6000           # about what the app's facts budget allows
MAX_PAGES = 3

# training questions: varied wording, every kind of thing a player asks about their own game
TRAIN_QS = [
    ("recap", "Where was I in the story?"), ("recap", "Remind me what I was doing."),
    ("recap", "What did I do last time I played?"), ("recap", "Summarize my journey so far."),
    ("recap", "What have I been up to lately?"),
    ("next", "What should I do next?"), ("next", "Which quest should I focus on now?"),
    ("next", "What's my next step in the main quest?"),
    ("quests", "Which quests am I on right now?"), ("quests", "What quests have I finished?"),
    ("quests", "How far am I in the Dragonborn questline?"), ("quests", "Have I finished the Companions questline?"),
    ("quests", "What have I done for the Thieves Guild?"), ("quests", "Did I join the Stormcloaks or the Legion?"),
    ("character", "Tell me about my character."), ("character", "What level am I now?"),
    ("character", "What race am I?"), ("character", "Where did we stop last time?"),
    ("stats", "How many dragons have I killed?"), ("stats", "How many people have I killed?"),
    ("stats", "How much gold have I found?"), ("stats", "How many days have passed?"),
    ("stats", "How many books have I read?"), ("stats", "How many places have I discovered?"),
    ("people", "Who is Lydia to me?"), ("people", "Have I met Delphine?"), ("people", "Who is Serana?"),
    ("places", "Have I been to Solstheim?"), ("places", "Have I visited Markarth?"),
    ("places", "Have I been to Blackreach?"),
    ("unknown", "What's my horse called?"), ("unknown", "How many times have I died?"),
    ("unknown", "What did I eat for breakfast in game?"),
]

# suite F: worded differently from the training bank; gold comes from the save, not from the model
F_TEMPLATES = [
    ("level", "Remind me, what level is my character?"),
    ("race", "What race did I choose for my character?"),
    ("location", "Where was I when I last saved?"),
    ("stat:Dragon Souls Collected", "How many dragon souls have I absorbed so far?"),
    ("stat:Shouts Learned", "How many shouts do I know?"),
    ("stat:Quests Completed", "How many quests have I completed?"),
    ("stat:Dungeons Cleared", "How many dungeons have I cleared?"),
    ("stat:Books Read", "How many books have I read so far?"),
    ("stat:Locations Discovered", "How many locations have I found?"),
]

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " and " + number_words(rest))
    if n < 10000:
        rest = n % 1000
        return number_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


def race_name(raw: str) -> list[str]:
    base = raw.replace("Race", "").replace("Vampire", "")
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", base).strip()
    extra = {"Dark Elf": ["Dunmer"], "High Elf": ["Altmer"], "Wood Elf": ["Bosmer"], "Orc": ["Orsimer"]}
    return [spaced] + extra.get(spaced, [])


def evidence(session: Session, question: str) -> tuple[list[str], list[dict]]:
    u = session.router.understand(session.speller.correct(question))
    ev = session.builder.build(u)
    facts, used = [], 0
    for f in ev.facts:
        if used + len(f.text) > FACTS_CHARS:
            break
        facts.append(f.text)
        used += len(f.text)
    pages = [{"title": h.chunk.title, "text": h.chunk.text} for h in ev.lore[:MAX_PAGES]]
    return facts, pages


def main() -> None:
    env = discover()
    saves = sorted(env.saves_dir.glob("*.ess"), key=lambda p: p.stat().st_mtime)
    # suite F saves spread evenly over the playthrough (sorted by save time, every k-th one), so F covers early,
    # middle and late game instead of whatever a random draw picks
    step = len(saves) / F_SAVES
    f_saves = {saves[int(step * i + step / 2)] for i in range(F_SAVES)}
    print(f"{len(saves)} saves: {F_SAVES} held out for suite F, {len(saves) - F_SAVES} for training")

    session, train_rows, f_items = None, [], []
    for i, path in enumerate(saves, 1):
        session = Session(env, save_path=path, spoiler_level=SPOILER_HINTS, progress=lambda m: None, reuse=session)
        h = session.save.header
        print(f"[{i}/{len(saves)}] {path.name[:50]}  level {h.player_level}, {h.player_location}"
              f"{'  (suite F)' if path in f_saves else ''}", flush=True)
        if path in f_saves:
            stats = session.report.stats
            for kind, q in F_TEMPLATES:
                if kind == "level":
                    gold = [str(h.player_level), number_words(h.player_level)]
                elif kind == "race":
                    gold = race_name(h.player_race)
                elif kind == "location":
                    if h.player_location in ("Skyrim", "Tamriel", "Solstheim"):
                        continue    # saved outdoors: the save only names the world, not a fair gold answer
                    gold = [h.player_location]
                else:
                    key = kind.split(":", 1)[1]
                    if key not in stats:
                        continue
                    gold = [str(stats[key]), f"{stats[key]:,}", number_words(stats[key])]
                    if stats[key] == 0:
                        gold.append("none")          # "I know none yet" answers "how many shouts?"
                facts, _pages = evidence(session, q)
                if not any(g.lower() in " ".join(facts).lower() for g in gold):
                    continue        # the app didn't surface the answer: the question isn't fair, skip it
                f_items.append({"id": f"F-{len(f_items):03d}", "suite": "F", "kind": kind, "question": q,
                                "answer": gold[0], "aliases": list(dict.fromkeys(gold)), "spoiler": "hints",
                                "save": path.name, "save_facts": facts})
        else:
            for kind, q in TRAIN_QS:
                facts, pages = evidence(session, q)
                train_rows.append({"save": path.name, "kind": kind, "question": q, "save_facts": facts,
                                   "pages": pages, "level": h.player_level})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "save_evidence.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    F_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in f_items), encoding="utf-8")
    print(f"training rows: {len(train_rows)} -> {OUT_DIR / 'save_evidence.jsonl'}")
    print(f"suite F items: {len(f_items)} -> {F_PATH}")


if __name__ == "__main__":
    main()
