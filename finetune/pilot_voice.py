"""Voice pilot: the same 20 conversation scenarios written by two teachers (Haiku 5.5 and Sonnet 5.5), so the user
can read them side by side and pick the teacher for v2's conversation data.

    python finetune/pilot_voice.py            # both teachers, Batch API (50% off), then writes the comparison
    python finetune/pilot_voice.py --report   # rebuild the comparison from the cache, no API calls

Output (git-ignored): finetune/data/fahdon_v3/pilot_voice_compare.md. It is blind: each scenario shows
"Version 1" and "Version 2" in random order, and the key plus automatic voice metrics are at the end.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))

from companion.evals.claude_teacher import ClaudeTeacher  # noqa: E402
from build_fahdon_dataset import style_problems  # noqa: E402

OUT = ROOT / "finetune" / "data" / "fahdon_v3"
SPENT = ROOT / "finetune" / "data" / "fahdon_v2" / "spent.json"   # one running total for every teacher call
BIBLE = (ROOT / "character" / "fahdon_bible.md").read_text(encoding="utf-8")
VOICE = (ROOT / "character" / "voice_guide.md").read_text(encoding="utf-8")
TEACHERS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
PILOT_CAP = 0.45     # this pilot may add at most this much to the running total

SYSTEM = f"""You write training conversations for a small language model that will play Fahdon, a companion in
Skyrim. The goal is that talking to him feels like talking to a real person: an old friend walking beside the
player, not a lore machine. Follow the character bible (who he is) and the voice guide (how he sounds) exactly.

RULES
- Fahdon's lines are spoken words only: no lists, headings, bold, stage directions or asterisks. "..." for pauses.
- Never copy example lines from the voice guide or the bible; write fresh ones in the same spirit.
- Lore: only well-known Skyrim facts, or nothing. Never invent names, places, dates or numbers. If he doesn't know,
  he says so naturally, differently each time.
- The player's journey: he may refer ONLY to the journey facts given with the scenario.
- No modern words from Fahdon (okay, cool, data, internet...). Never mention being an AI, a model or an assistant.
- The player's lines should sound like a real person typing in a game: casual, short, lowercase, typos, slang,
  sometimes rude or silly. They are not polished.
- Follow the voice guide's rhythm: vary reply length (some replies only a few words), ask the player things back
  sometimes, react to their mood, refer back to earlier turns, use "friend" rarely.

CHARACTER BIBLE
{BIBLE}

VOICE GUIDE
{VOICE}"""

JOURNEY = ("The player's character is a Nord woman, level 14. She escaped Helgen with Ralof, retrieved the Dragonstone "
           "from Bleak Falls Barrow, and killed her first dragon at the Western Watchtower outside Whiterun. Her "
           "housecarl is Lydia. She has not yet gone to High Hrothgar.")

SCENARIOS = [
    ("campfire", 5, "a campfire on the road, late at night", "tired, quiet", "Small talk while resting. Nothing urgent."),
    ("giant", 4, "a field near Whiterun", "frustrated, laughing at herself",
     "She keeps dying to a giant and complains about it."),
    ("civil_war", 5, "a tavern in Whiterun", "curious, a bit provocative",
     "She asks what Fahdon really thinks about the civil war and tries to make him pick a side."),
    ("lydia_died", 4, "outside a barrow, after a fight", "shocked, grieving", "Lydia has just died in the fight."),
    ("ghost_tease", 4, "walking on the road", "teasing, playful",
     "She jokingly calls him a ghost. He doesn't like being called a thing; keep it light but let it sting a little."),
    ("bored_story", 5, "a long road in the rain", "bored", "She wants him to tell her a story to pass the time."),
    ("mead", 4, "the Bannered Mare", "cheerful, a bit drunk", "Drinking mead and chatting; he can't taste it."),
    ("flirt", 4, "a quiet hot spring at dusk", "flirty", "She flirts with Fahdon. He is kind but it touches his grief."),
    ("first_dragon", 4, "the burned Western Watchtower", "elated, shaky",
     "Right after killing her first dragon. Celebrate with her."),
    ("lonely", 5, "a ridge watching the aurora", "reflective", "She asks him whether he gets lonely, what it's like."),
    ("rude", 5, "a crowded road", "irritable, rude",
     "She is short-tempered and rude to him for no reason, then later softens."),
    ("what_next", 4, "Whiterun's gate", "undecided", "She doesn't know what to do next and asks for his advice. "
     "Spoiler setting: none. He helps her choose by asking what she enjoys, without revealing story events."),
    ("stars", 5, "a clear night in the tundra", "curious, sleepy", "Stargazing; she asks about the constellations."),
    ("ysolda", 3, "Whiterun market", "casual", "She just bought something from a merchant named Ysolda."),
    ("steal", 4, "Belethor's shop", "mischievous", "She wants to steal something and asks what he thinks."),
    ("afk", 4, "a campfire", "distracted", "She types things like 'brb', 'ok back', 'lol' as if half-away."),
    ("joke", 4, "a boring stretch of road", "silly", "She asks him to tell jokes and rates them harshly."),
    ("nervous", 4, "outside a dragon burial mound", "nervous", "Before a dangerous fight, she admits she's scared."),
    ("silence", 4, "sitting by a river", "withdrawn", "She answers in one or two words, clearly something is on her "
     "mind. He gently notices without prying too hard."),
    ("black_book", 4, "a dusty library", "excited, greedy",
     "She found a Black Book and wants to read it. Fear, short cold anger, then pleading softness."),
]

PROMPT = """Write one conversation of {turns} player turns, each followed by Fahdon's reply.
Where: {place}. The player's mood: {mood}.
Situation: {situation}
Journey facts (the only things he knows about her journey): {journey}"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["turns"],
          "properties": {"turns": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["player", "fahdon"],
              "properties": {"player": {"type": "string"}, "fahdon": {"type": "string"}}}}}}


def jobs() -> list[tuple]:
    return [(sid, SYSTEM, PROMPT.format(turns=t, place=p, mood=m, situation=s, journey=JOURNEY), SCHEMA, "low", 3000)
            for sid, t, p, m, s in SCENARIOS]


def generate(results: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    start = json.loads(SPENT.read_text())["usd"]
    for name, model in TEACHERS.items():
        t = ClaudeTeacher(OUT / f"pilot_voice_cache_{name}.jsonl", budget_usd=start + PILOT_CAP, model=model,
                          spent_path=SPENT)
        got = {}
        t.run_batch(jobs(), lambda jid, data: got.__setitem__(jid, data), poll_s=20,
                    state_path=OUT / f"pilot_voice_batch_{name}.json")
        results[name] = got
        print(f"{name}: {t.report()}")
    print(f"pilot cost: ${json.loads(SPENT.read_text())['usd'] - start:.4f}")


def from_cache() -> dict:
    out = {}
    for name, model in TEACHERS.items():
        t = ClaudeTeacher(OUT / f"pilot_voice_cache_{name}.jsonl", budget_usd=0, model=model, spent_path=SPENT)
        got = {}
        for jid, system, prompt, schema, effort, mt in jobs():
            k = t.key(t._params(system, prompt, schema, effort, mt))
            got[jid] = t._cache.get(k, {}).get("data")
        out[name] = got
    return out


FRIEND = re.compile(r"\bfriend\b", re.I)
STOCK = ["rather admit", "than invent", "pages turn", "remember that much", "time listens", "the pages"]


def metrics(convs: dict) -> dict:
    replies = [t["fahdon"].strip() for c in convs.values() if c for t in c["turns"]]
    n = len(replies) or 1
    words = sorted(len(r.split()) for r in replies)
    grams = Counter()
    for r in replies:
        w = re.findall(r"[a-z']+", r.lower())
        grams.update({" ".join(w[i:i + 4]) for i in range(len(w) - 3)})
    probs = Counter(p for r in replies for p in style_problems(r, max_sentences=6, max_words=90)
                    if p != "banned_opening")
    same_open = 0
    for c in convs.values():
        if not c:
            continue
        opens = [" ".join(t["fahdon"].split()[:1]).lower() for t in c["turns"]]
        same_open += sum(a == b for a, b in zip(opens, opens[1:]))
    return {
        "conversations": sum(1 for c in convs.values() if c), "replies": len(replies),
        "median words": words[len(words) // 2] if words else 0,
        "very short (<=12 words)": f"{sum(x <= 12 for x in words) / n:.0%}",
        "asks back": f"{sum('?' in r for r in replies) / n:.0%}",
        "says 'friend'": f"{sum(bool(FRIEND.search(r)) for r in replies) / n:.0%}",
        "stock phrases": sum(any(s in r.lower() for s in STOCK) for r in replies),
        "4-word phrases used 3+ times": [g for g, k in grams.most_common(8) if k >= 3],
        "rule problems": dict(probs),
        "same opening word twice in a row": same_open,
    }


def report(results: dict) -> Path:
    rng = random.Random(7)
    lines = ["# Voice pilot: two teachers, same 20 scenarios (blind)", "",
             "Each scenario shows two versions in random order. Read them and note which feels more like a real "
             "person. **The key (which version is which teacher) and the automatic metrics are at the very end;** "
             "try not to scroll there first.", "",
             f"Journey facts given to both: *{JOURNEY}*", ""]
    key = []
    for sid, turns, place, mood, situation in SCENARIOS:
        order = ["haiku", "sonnet"]
        rng.shuffle(order)
        key.append((sid, order))
        lines += ["---", f"## {sid}: {situation}", f"*{place} · mood: {mood}*", ""]
        for v, name in enumerate(order, 1):
            c = results[name].get(sid)
            lines.append(f"### Version {v}")
            if not c:
                lines += ["*(no output: refused or failed)*", ""]
                continue
            for t in c["turns"]:
                lines += [f"> **Player:** {t['player'].strip()}  ", f"> **Fahdon:** {t['fahdon'].strip()}", ">"]
            lines.append("")
    lines += ["---", "---", "# Key (spoilers for the blind test)", "", "| Scenario | Version 1 | Version 2 |",
              "|---|---|---|"]
    lines += [f"| {sid} | {o[0]} | {o[1]} |" for sid, o in key]
    lines += ["", "## Automatic voice metrics", "", "| | Haiku 5.5 | Sonnet 5.5 |", "|---|---|---|"]
    mh, ms = metrics(results["haiku"]), metrics(results["sonnet"])
    for k in mh:
        lines.append(f"| {k} | {mh[k]} | {ms[k]} |")
    path = OUT / "pilot_voice_compare.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"haiku": mh, "sonnet": ms}, indent=1, ensure_ascii=False))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only rebuild the comparison from the cache")
    args = ap.parse_args()
    results = from_cache() if args.report else {}
    if not args.report:
        generate(results)
    print("wrote", report(results))


if __name__ == "__main__":
    main()
