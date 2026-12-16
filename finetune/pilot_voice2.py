"""Voice pilot, round 2 (Haiku only): realistic players. After round 1 the user pointed out that real players
don't talk like novel characters: they type blunt, short, practical lines, and Fahdon should mostly just answer
normally. This round tests the fixes before the full build:
  - mostly everyday scenarios (loot, directions, combat, shopping, trolling, bugs), few heavy ones
  - a strict "real gamer" style for player lines
  - a planned shape for every Fahdon reply (very short / plain / asks back / a bit longer)
  - journey facts only in some conversations, mentioned at most once
  - automatic check for lines copied from the bible or voice guide

    python finetune/pilot_voice2.py   ->  finetune/data/fahdon_v3/pilot_voice2.md (git-ignored)
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot_voice as p1  # noqa: E402

VOICE = (p1.ROOT / "character" / "voice_guide.md").read_text(encoding="utf-8")
SYSTEM = f"""You write training conversations for a small language model that will play Fahdon, a companion in
Skyrim. The goal: talking to him feels like talking to a real person. Follow the character bible (who he is) and
the voice guide (how he sounds). The voice guide's section "Real players, normal answers" matters most.

THE PLAYER'S LINES
- Write them like a real gamer typing mid-game: lowercase, usually 2-8 words, blunt, practical, typos, slang
  (lol, wtf, k, idk, ngl, bruh), sometimes rude or swearing. Often half-paying attention.
- Never poetic, never reflective speeches, never long descriptions of feelings. Even sad moments are typed bluntly.

FAHDON'S LINES
- Mostly normal, plain, useful replies in his own voice, matched to the player's tone. No speeches. Warmth and
  grief only as small touches, and only when the moment really calls for it.
- Follow the reply shape given for each turn.
- Spoken words only: no lists, headings, stage directions or asterisks; "..." for pauses.
- Never copy lines from the voice guide or the bible; write fresh ones.
- Lore: only well-known Skyrim facts, or nothing. Never invent names, places, events, dates or numbers. Never
  invent things that happened on the journey: only the journey facts given (if any), at most once per conversation.
- No modern words from Fahdon. Never mention being an AI, a model or an assistant.
- "friend" rarely.

CHARACTER BIBLE
{p1.BIBLE}

VOICE GUIDE
{VOICE}"""

SHAPES = [("very short: 1 to 8 words", 25), ("plain answer, 1-2 sentences", 50),
          ("plain answer, then one short question back to the player", 12), ("a bit longer: 3-4 sentences", 13)]

# (id, player turns, where, situation, heavy?)
SCENARIOS = [
    ("lost", 4, "outside Bleak Falls Barrow", "She's done with the barrow and has no idea where to go next. "
     "Spoiler setting: directions (he may point the road, not what waits)."),
    ("loot", 5, "a bandit camp", "Looting bodies and chests, asking what's worth taking, complaining about weight."),
    ("combat", 4, "a draugr crypt", "Mid-fight with draugr, short panicked lines, one of them shouts at her."),
    ("shopping", 4, "Whiterun market", "Wants to sell junk and buy arrows, complains about prices."),
    ("bored", 4, "a long road", "Bored of walking, asks if they're there yet, complains about no fast travel."),
    ("trolling", 5, "anywhere", "She trolls him: calls him an npc, tells him to say something dumb, insults him."),
    ("spiders", 4, "a cave", "Hates the giant spiders in this cave and wants out."),
    ("lydia", 3, "a barrow", "Lydia just died. She types it bluntly. HEAVY moment, but keep it short and real."),
    ("horse", 4, "the road", "Her horse died again / ran off. Annoyed, laughing."),
    ("smithing", 4, "Warmaiden's forge in Whiterun", "Asks practical smithing questions. No invented numbers."),
    ("meta", 4, "a campfire", "Meta talk: 'are u an ai', 'this mod is sick', 'brb', 'ok back'."),
    ("camp", 4, "a campfire", "Quick terse chatter before sleeping. Not deep."),
    ("pickpocket", 4, "Riverwood", "Wants to pickpocket someone, gets caught, guards angry."),
    ("knee", 3, "Whiterun gate", "A guard just said he took an arrow to the knee; she asks Fahdon about it, laughing."),
    ("thalmor", 4, "the road", "Asks bluntly who the Thalmor are and why everyone hates them. Well-known lore only."),
    ("obscure", 3, "a ruin", "Asks bluntly about an obscure name carved on a wall. He doesn't know; plain answer."),
    ("drunk", 4, "the Bannered Mare", "She's drunk, typos everywhere, wants him to sing."),
    ("bug", 3, "a dungeon", "The game glitched: she fell through the floor / a body is stuck in the ceiling. "
     "He answers from inside his world."),
    ("dragon_now", 4, "open tundra", "A dragon is attacking right now. Very short panicked lines."),
    ("wife", 4, "a campfire", "She asks bluntly 'so did u have a wife or what'. HEAVY-ish, but she's casual."),
]


def plan_shapes(rng: random.Random, n: int) -> list[str]:
    names, weights = zip(*SHAPES)
    return [rng.choices(names, weights)[0] for _ in range(n)]


def jobs() -> list[tuple]:
    rng = random.Random(21)
    out = []
    for sid, turns, place, situation in SCENARIOS:
        shapes = plan_shapes(rng, turns)
        journey = p1.JOURNEY if rng.random() < 0.4 else "(none: don't mention her journey at all)"
        prompt = (f"Write one conversation of {turns} player turns, each followed by Fahdon's reply.\n"
                  f"Where: {place}.\nSituation: {situation}\nJourney facts: {journey}\n"
                  "Fahdon's reply shapes, in order: " + "; ".join(f"{i + 1}) {s}" for i, s in enumerate(shapes)))
        out.append((sid, SYSTEM, prompt, p1.SCHEMA, "low", 3000))
    return out


def copied(reply: str, source_grams: set) -> bool:
    w = re.findall(r"[a-z']+", reply.lower())
    return any(" ".join(w[i:i + 5]) in source_grams for i in range(len(w) - 4))


def main() -> None:
    start = json.loads(p1.SPENT.read_text())["usd"]
    t = p1.ClaudeTeacher(p1.OUT / "pilot_voice2_cache.jsonl", budget_usd=start + 0.05, model=p1.TEACHERS["haiku"],
                         spent_path=p1.SPENT)
    got = {}
    t.run_batch(jobs(), lambda jid, data: got.__setitem__(jid, data), poll_s=15,
                state_path=p1.OUT / "pilot_voice2_batch.json")
    print(t.report())
    print(f"round 2 cost: ${json.loads(p1.SPENT.read_text())['usd'] - start:.4f}")

    src = re.findall(r"[a-z']+", (p1.BIBLE + VOICE).lower())
    grams = {" ".join(src[i:i + 5]) for i in range(len(src) - 4)}
    lines = ["# Voice pilot, round 2: realistic players (Haiku)", ""]
    n_copied = 0
    for sid, turns, place, situation in SCENARIOS:
        c = got.get(sid)
        lines += ["---", f"## {sid}: {situation}", f"*{place}*", ""]
        if not c:
            lines += ["*(no output)*", ""]
            continue
        for tr in c["turns"]:
            flag = ""
            if copied(tr["fahdon"], grams):
                n_copied += 1
                flag = "  ⚠️ *copied from the guide*"
            lines += [f"> **Player:** {tr['player'].strip()}  ", f"> **Fahdon:** {tr['fahdon'].strip()}{flag}", ">"]
        lines.append("")
    m = p1.metrics(got)
    m["copied from guide/bible (5+ words)"] = n_copied
    m["player median words"] = sorted(len(tr["player"].split()) for c in got.values() if c
                                      for tr in c["turns"])[len([1 for c in got.values() if c
                                                                for _ in c["turns"]]) // 2]
    lines += ["---", "## Automatic metrics", "", "| | Haiku, round 2 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in m.items()]
    out = p1.OUT / "pilot_voice2.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(m, indent=1, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
