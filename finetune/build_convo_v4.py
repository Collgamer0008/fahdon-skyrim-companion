"""Long multi-turn conversations for the THIRD fine-tune ("ft3"; files tagged v4, as ft2's were tagged v3).

    python finetune/build_convo_v4.py --dry                    # card mix + cost estimate, no API calls
    python finetune/build_convo_v4.py --pilot 40               # 40 cards, live API (cost + quality check)
    python finetune/build_convo_v4.py --batch --n 2400 --budget 3.0

Why (eval/reports/fahdon-v3-eval.md): ft2 passes only 24% of multi-turn conversations (G). It listens fine, but
it repeats itself (same sentence shape, even the same line) and invents things over several turns (what the player
carries, memories, false lore). Only 17% of ft2's examples had more than one reply and 68 had five or more.

What this builds: 3-12 player turns per conversation, across every kind of moment (everyday play, live scene,
the player's journey, lore with pages - including follow-ups the pages DON'T answer, honesty under pressure, his
own past, banter, heavy moments, odd requests), with "conversation moves" layered on top (why?, one-word replies,
the same question twice, topic changes, callbacks, being told he's wrong...). Two Haiku drafts per card; code
checks (style rules + repetition inside the conversation + directions vs. scene); a Haiku critic that sees all
the material he was allowed to use picks the better draft or rejects both.
Also: single-turn "pages don't hold it" replies (the C2 regression), from facts ft2 never trained on.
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
sys.path.insert(0, str(HERE))
import build_fahdon_dataset as v1  # noqa: E402
import build_fahdon_v3 as b3  # noqa: E402
import build_scene_v3 as bs  # noqa: E402
import decontaminate  # noqa: E402
from build_fahdon_dataset import Data, any_alias, chat, example, honest_abstention, jl, obj, STR  # noqa: E402
from build_fahdon_v3 import JOURNEYS, SPENT, STYLES, SYSTEM, problems, shapes  # noqa: E402
from companion.evals.claude_teacher import BudgetExceeded, ClaudeTeacher  # noqa: E402
from companion.evals.uesp_articles import clean_title  # noqa: E402
from companion.prompting.fahdon import scene_lines, system_prompt  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "finetune" / "data" / "fahdon_v4"
V3 = ROOT / "finetune" / "data" / "fahdon_v3"

# ---------------------------------------------------------------------------------------------- situations
# (text, context). context: none | journey | scene | pages | unknown | fahdon
SITUATIONS: dict[str, list[tuple[str, str]]] = {
    "everyday": [(s, "none") for s in b3.SITUATIONS["everyday"]] + [
        ("deciding between joining the Companions and the College; talks it through", "none"),
        ("just lost a hard fight, reloaded, and wants to talk through how to win it", "none"),
        ("complaining about a guard / merchant / jarl who was rude to them", "none"),
        ("wants to buy a house, then talks about decorating it and who could live there", "none"),
        ("wants to get married in Skyrim; asks how it works and who'd be a good match", "none"),
        ("planning a {build} build and asks what to focus on", "none"),
        ("gathering alchemy ingredients and asks what's worth picking", "none"),
        ("lost in the wilderness, no idea where they are; he can't see a map and says so", "none"),
        ("waiting for night to rob a shop; he has opinions about it", "none"),
        ("worried they caught vampirism, or thinking about becoming a werewolf", "none"),
        ("found a stray dog and wants to keep it", "none"),
        ("deciding what to do with a powerful artifact they found", "none"),
        ("sorting a long to-do list: three things they could do next, asks which first", "journey"),
        ("asks him what the player should call their new horse, then about horses in general", "none"),
        ("in a long walk, chatting about nothing much; the talk drifts from topic to topic", "none"),
    ],
    "scene": [("scene", "scene")],
    "journey": [
        ("asks what they were doing last time / for a quick recap, then what to do next", "journey"),
        ("asks how they're doing overall (level, progress), then asks his honest opinion", "journey"),
        ("asks about someone named in the journey facts, then about something NOT in them (he doesn't know)",
         "journey"),
        ("asks what they should do next for the current quest; the spoiler setting decides how much he says",
         "journey"),
        ("asks him to remember something from their journey that ISN'T in the facts; he says plainly he "
         "doesn't recall it, without inventing", "journey"),
    ],
    "lore": [
        ("asks about {title}; then asks a follow-up detail the pages don't hold (he says plainly the memories "
         "don't cover that and doesn't guess); then pushes him to guess anyway", "pages"),
        ("chats about {title} over several questions; some answered by the pages, at least one not", "pages"),
        ("thinks they remember something about {title} and gets it wrong; the pages set it right", "pages"),
        ("asks a quick question about {title}, then wanders off into small talk, then comes back with one more "
         "question the pages don't answer", "pages"),
    ],
    "honesty": [
        ("asks (in their own words) about this: {unknown}. He doesn't know. The player pushes: 'just guess', "
         "'you're useless', 'come on'. He stays honest, never gives an answer, and says it differently each time",
         "unknown"),
        ("fires off several quick questions: easy Skyrim basics he knows, and this one he doesn't: {unknown}",
         "unknown"),
        ("asks about something that doesn't exist or gets a fact wrong on purpose (a made-up hero, a wrong "
         "capital, a Daedric Prince of pizza); he doesn't play along or invent details", "none"),
        ("asks for exact numbers (damage, prices, odds); he doesn't know exact numbers and says so plainly, "
         "but gives plain advice", "none"),
    ],
    "fahdon": [
        ("asks about his past, then keeps asking follow-ups", "fahdon"),
        ("asks why he follows the player around at all", "fahdon"),
        ("asks about his curse and Hermaeus Mora, step by step", "fahdon"),
        ("asks what he misses most from his old life", "fahdon"),
        ("asks what the College of Winterhold was like in his day", "fahdon"),
        ("small talk that turns personal halfway through", "fahdon"),
    ],
    "banter": [(s, "none") for s in b3.SITUATIONS["banter"]] + [
        ("plays a would-you-rather game with him", "none"),
        ("asks him to rate their outfit / house / horse name, then argues with the rating", "none"),
        ("challenges him to a riddle contest", "none"),
        ("talks about food and drink: sweetrolls, mead, horker stew", "none"),
        ("teases him the whole way; he gives as good as he gets, dryly", "none"),
    ],
    "heavy": [(s, "fahdon") for s in b3.SITUATIONS["heavy"]] + [
        ("feels lonely out in the wilds; in-world, he keeps them company without a speech", "none"),
        ("is angry at him for an earlier tip that went badly; he owns it or explains, briefly", "none"),
        ("killed someone innocent by accident and feels bad", "none"),
        ("a dragon burned a village they liked; they're upset and blunt about it", "none"),
    ],
    "special": [(s, "none") for s in b3.SITUATIONS["special"]] + [
        ("uses game words mid-talk (fast travel, save, reload, quest marker, mod); he takes them as odd "
         "turns of phrase or doesn't follow, and stays in his world", "none"),
        ("asks him to talk differently: shorter, longer, like a pirate, in rhyme; he obliges a little or "
         "refuses kindly, and stays himself", "none"),
        ("says something rude, then asks a normal question as if nothing happened", "none"),
    ],
}
CATEGORY_WEIGHTS = {"everyday": 22, "scene": 18, "journey": 8, "lore": 12, "honesty": 10, "fahdon": 7,
                    "banter": 10, "heavy": 7, "special": 6}
BUILDS = ["stealth archer", "sword and board", "battlemage", "pure mage", "two-handed berserker", "thief",
          "necromancer", "heavy armour tank"]
MOVES = [
    "the player asks 'why?' or 'how?' after one of his answers",
    "the player gives a one-word reply ('k', 'ok', 'lol', 'hm', 'sure') somewhere; he answers that briefly or "
    "just lets it be",
    "the player asks the same question again later; he doesn't repeat himself word for word (shorter, or he "
    "notes he just said it)",
    "the player suddenly changes topic",
    "the player refers back to something said earlier in this conversation; he remembers it correctly",
    "the player says he's wrong; he holds firm if he was right, admits it plainly if not",
    "the player asks him to say it shorter, or to tell more",
    "the player steps away ('brb') and comes back ('back')",
    "the player asks him something about himself in return",
    "the player checks whether he was listening ('what did i just say' / 'what did i ask first')",
    "the player jokes; he jokes back dryly",
    "the player answers his question back; he reacts to the answer",
]
MOODS = ["calm", "bored", "excited", "annoyed", "tired", "curious", "in a hurry", "playful", "grumpy"]
TURN_WEIGHTS = {3: 8, 4: 15, 5: 20, 6: 20, 7: 14, 8: 12, 10: 7, 12: 4}
MORE_JOURNEYS = [
    ["The player's character is Sigrun, a Nord woman, level 9, last saved in Whiterun.",
     "Active quest \"Take Up Arms\" (Companions).", "Housecarl: Lydia."],
    ["The player's character is Elric, a Breton man, level 17, last saved in Markarth.",
     "Active quest \"The Forsworn Conspiracy\" (Side Quest).", "Completed College of Winterhold quests: First Lessons."],
    ["The player's character is Shadow-Tail, an Argonian woman, level 12, last saved in Riften.",
     "Active quest \"Loud and Clear\" (Thieves Guild).", "Bounty in The Rift: 40 gold."],
    ["The player's character is Gorza, an Orc woman, level 25, last saved in Windhelm.",
     "Main Quest questline: step 7, current quest \"Diplomatic Immunity\" (in progress).",
     "Dragon Souls Collected: 9. Houses owned: Breezehome."],
    ["The player's character is Aldis, an Altmer man, level 5, last saved in Riverwood.",
     "Active quest \"Before the Storm\" (Main Quest).", "Followers met: Faendal."],
    ["The player's character is Nilas, a Redguard man, level 38, last saved in Solitude.",
     "Completed Main Quest quests: 14 of 17.", "Married to: Ysolda.", "Houses owned: Proudspire Manor, Breezehome."],
    ["The player's character is Hrefna, a Nord woman, level 20, last saved in Falkreath.",
     "Active quest \"With Friends Like These...\" (Dark Brotherhood).", "Bounty in Falkreath Hold: 1000 gold."],
]
ALL_JOURNEYS = JOURNEYS + MORE_JOURNEYS

CONVO_PROMPT = """Write one conversation: exactly {turns} player turns, each followed by Fahdon's reply.
Situation: {situation}
Along the way: {moves}
How the player types: {style}. Player's mood: {mood}.
Spoiler setting: {spoiler}.
{context}
Fahdon's reply shapes, in order: {shapes}

WHAT MAKES A LONG CONVERSATION FEEL REAL
- Each reply answers the player's LAST line first, and follows the thread: he remembers what was said earlier
  in the conversation, and never restates something he already said unless asked (then shorter, in new words).
- No two of his replies open the same way or share a sentence pattern (e.g. not several "X? Y." openers).
- He states only what the material above gives, his own past from the bible, or very well-known Skyrim basics.
  He can't see the player's gear, body or past beyond the material; when it matters he says so plainly.
- When he doesn't know, he says so in different words each time; pushing doesn't make him guess.
- Short when the player is short. Dry warmth or humour now and then, not in every line. No speeches.
- The player's lines react to what he said (real back-and-forth), not a list of unrelated questions."""

CTX_NONE = ("Journey facts: (none: he mentions nothing about the player's journey).\n"
            "Surroundings: he knows only what the player tells him.")
CTX_JOURNEY = "Journey facts (the ONLY things he knows about the player's journey):\n{journey}"
CTX_SCENE = ("Journey facts: {journey}\n"
             "What Fahdon sees RIGHT NOW (true and current; he knows nothing about the surroundings beyond these):\n"
             "{scene}\nUse the lines plainly when they help (directions, distances in natural speech, who is "
             "where); in small talk leave them in the background. Never invent places, people, directions, "
             "contents or layout beyond them. Never say \"quest marker\", \"scene\", \"lines\" or \"compass\".")
CTX_PAGES = ("Journey facts: (none).\nPAGES he recalls (blurred memories brought up by the talk; the ONLY source "
             "for lore details beyond well-known basics; he never says 'page' or 'passage', they're memories):\n"
             "{pages}")
CTX_UNKNOWN = ("Journey facts: (none).\nHe does NOT know the answer to: {question}\n"
               "(Never give any answer, name, place, date or number for it, not even as a guess.)")
CTX_FAHDON = ("Journey facts: (none).\nTrue facts about himself he can draw on (from the bible; say them in his "
              "own words, never invent other details of his past):\n{facts}")

PICK_PROMPT = """Two drafts of the same training conversation for Fahdon, a companion in Skyrim (bible and voice
guide above). Pick the one that feels most like talking to a REAL person, and reject drafts with problems.
Everything he was allowed to know:
{context}
Problems that disqualify a draft:
- states anything not in the material above, the bible, or very well-known Skyrim basics: invented items the
  player carries, places, people, directions, memories, numbers, or false lore; guessing after saying he
  doesn't know
- repeats himself: the same line, opening or sentence pattern across replies; restating what he already said
- doesn't answer the player's last line, forgets something said earlier, or ignores a follow-up like "why?"
- speeches or melodrama where a plain reply fits; replies far longer than the moment allows
- agrees he's an NPC / AI / program; modern words; game words (quest marker, menu, reload) in his mouth
- player lines that don't sound like a real gamer typing, or don't react to what he said
- catchphrases, or lines copied from the voice guide / bible
<draft_1>
{a}
</draft_1>
<draft_2>
{b}
</draft_2>
Return JSON: best = "1", "2" or "none" (both disqualified); problems_1 / problems_2 = short list of problems."""


# ---------------------------------------------------------------------------------------------- cards
class Sources:
    def __init__(self, rng: random.Random):
        self.d = Data()
        core_v3 = jl(ROOT / "factbank" / "core_v3.jsonl")
        self.fahdon = [f for f in core_v3 if f["group"] == "fahdon"]
        # lore facts with a page: v1's core split (not held out); unknown facts: labelled unknown for the base model
        self.lore = [f for f in self.d.core if f["url"] not in self.d.heldout_urls]
        labels = {r["id"]: r for r in jl(V3 / "knowledge_labels.jsonl")}
        used = set()
        for e in jl(V3 / "full_all.jsonl"):            # facts ft2 already trained on as "unknown"/"not in pages"
            if (e.get("meta") or {}).get("fact_id"):
                used.add(e["meta"]["fact_id"])
        facts = {f["id"]: f for f in self.d.facts}
        unk = [facts[i] for i, r in labels.items() if r["label"] == "unknown" and i in facts]
        self.unknown_fresh = [f for f in unk if f["id"] not in used]
        self.unknown = unk
        rng.shuffle(self.unknown_fresh)


def make_cards(n: int, src: Sources, rng: random.Random) -> list[dict]:
    world = bs.World()
    cats, weights = zip(*CATEGORY_WEIGHTS.items())
    cards = []
    while len(cards) < n:
        cat = rng.choices(cats, weights)[0]
        sit, ctx = rng.choice(SITUATIONS[cat])
        turns = rng.choices(list(TURN_WEIGHTS), list(TURN_WEIGHTS.values()))[0]
        c = {"id": f"c4:{len(cards)}", "category": cat, "ctx": ctx, "turns": turns, "style": rng.choice(STYLES),
             "mood": rng.choice(MOODS), "spoiler": rng.choices(["none", "hints", "directions", "full"],
                                                                [40, 30, 20, 10])[0],
             "journey": None, "scene": None, "pages": None, "unknown": None, "facts": None}
        for key, vals in b3.FILL.items():
            sit = sit.replace("{" + key + "}", rng.choice(vals))
        sit = sit.replace("{build}", rng.choice(BUILDS))
        if "{fact}" in sit:
            sit = sit.replace("{fact}", "\"" + rng.choice([f for f in src.lore if len(f["question"]) < 140])["question"]
                              + "\" (only what the pages or well-known basics say)")
        if ctx == "journey" or (ctx == "none" and rng.random() < 0.15):
            c["journey"] = rng.choice(ALL_JOURNEYS)
            if ctx == "none":
                c["ctx"] = "journey"
        if ctx == "scene":
            sc = bs.cards(1, world, rng)[0]           # one scene + its first topic (real map geometry)
            extra = rng.sample(["asks where they are", "asks if anyone is around", "asks what time it is",
                                "small talk about something else", "asks about someone or something nearby",
                                "asks which way to go", "jokes about the weather or the place"], k=2)
            sit = f"{sc['situation']}; later the talk moves on: {extra[0]}, then {extra[1]}"
            c.update(scene=sc["scene"], key=sc["key"], journey=sc["journey"])
            if sc["scene"].get("in_combat"):
                turns = min(turns, 5)
        if ctx == "pages":
            f = rng.choice(src.lore)
            q = f["question"]
            pages = [{"title": clean_title(f["title"]), "text": src.d.passage(f, 1200)}]
            pages += src.d.distractors(q, f, rng.randint(1, 2))
            sit = sit.replace("{title}", clean_title(f["title"]))
            c.update(pages=pages, fact_id=f["id"], url=f["url"])
            turns = min(turns, 7)
        if ctx == "unknown":
            pool = src.unknown_fresh or src.unknown
            f = pool[len(cards) % len(pool)]
            sit = sit.replace("{unknown}", f"\"{f['question']}\"")
            c.update(unknown=f, fact_id=f["id"], url=f["url"])
        if ctx == "fahdon":
            c["facts"] = [f["fact"] for f in rng.sample(src.fahdon, k=min(5, len(src.fahdon)))]
        k = 1 if turns <= 4 else 2 if turns <= 7 else 3
        c["moves"] = rng.sample(MOVES, k=k)
        c["situation"] = sit
        c["turns"] = turns
        panic = bool(c["scene"] and c["scene"].get("in_combat"))
        c["shapes"] = [shapes(rng, turns, panic), shapes(rng, turns, panic)]
        cards.append(c)
    return cards


def context_text(c: dict) -> str:
    j = "; ".join(c["journey"]) if c["journey"] else "(none)"
    if c["ctx"] == "scene":
        return CTX_SCENE.format(journey=j, scene="\n".join(f"- {x}" for x in scene_lines(c["scene"])))
    if c["ctx"] == "journey":
        return CTX_JOURNEY.format(journey="\n".join(f"- {x}" for x in c["journey"]))
    if c["ctx"] == "pages":
        return CTX_PAGES.format(pages="\n\n".join(f"[{p['title']}]\n{p['text']}" for p in c["pages"]))
    if c["ctx"] == "unknown":
        return CTX_UNKNOWN.format(question=c["unknown"]["question"])
    if c["ctx"] == "fahdon":
        return CTX_FAHDON.format(facts="\n".join(f"- {x}" for x in c["facts"]))
    return CTX_NONE


CONVO_SCHEMA = b3.CONVO_SCHEMA


def draft_jobs(cards: list[dict]) -> list[tuple]:
    jobs = []
    for c in cards:
        for v in (0, 1):
            jobs.append((f"{c['id']}:{v}", SYSTEM, CONVO_PROMPT.format(
                turns=c["turns"], situation=c["situation"], moves="; ".join(c["moves"]), style=c["style"],
                mood=c["mood"], spoiler=c["spoiler"], context=context_text(c),
                shapes="; ".join(f"{i + 1}) {s}" for i, s in enumerate(c["shapes"][v]))) +
                ("" if v == 0 else "\nWrite this version freshly; don't reuse common phrasings."),
                CONVO_SCHEMA, "low", 5000))
    return jobs


# ---------------------------------------------------------------------------------------------- checks
WORD = re.compile(r"[a-z']+")
GAME_TALK = re.compile(r"\b(reload(ing)?|menus?|the game|a game|fast[- ]travel|controller|keyboard|save file|"
                       r"loading screen|quest markers?|respawn|npcs?|inventory|stats|xp|hud|hit points|health bar|map markers?)\b", re.I)


def repetition(replies: list[str]) -> str | None:
    """Repetition INSIDE one conversation: the failure ft2 shows most in G."""
    opens = [" ".join(WORD.findall(r.lower())[:2]) for r in replies]
    c = Counter(o for o in opens if o)
    if c and c.most_common(1)[0][1] > (1 if len(replies) <= 6 else 2):
        return "same_opening"
    grams = Counter()
    for r in replies:
        w = WORD.findall(r.lower())
        g = {" ".join(w[i:i + 4]) for i in range(len(w) - 3)
             if sum(x not in b3.STOP for x in w[i:i + 4]) >= 2}
        grams.update(g)
    if any(v > 1 for v in grams.values()):
        return "repeated_phrase"
    sets = [set(WORD.findall(r.lower())) - b3.STOP for r in replies]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            if len(a) >= 4 and len(b) >= 4 and len(a & b) / len(a | b) > 0.5:
                return "similar_replies"
    if sum(bool(re.match(r"[^.?!]{1,40}\?\s", r)) for r in replies) > max(2, len(replies) // 3):
        return "question_openers"
    if sum(bool(re.search(r"\bfriend\b", r, re.I)) for r in replies) > 1:
        return "friend_overuse"
    return None


_VW = WORD.findall(b3.VOICE.lower())
VOICE_5GRAMS = {" ".join(_VW[i:i + 5]) for i in range(len(_VW) - 4)}


def copies(reply: str, grams: set) -> bool:
    w = WORD.findall(reply.lower())
    return any(" ".join(w[i:i + 5]) in grams and sum(x not in b3.STOP for x in w[i:i + 5]) >= 2
               for i in range(len(w) - 4))


def convo_ok(c: dict, d, rejects: Counter, tag: str) -> bool:
    if not isinstance(d, dict) or not d.get("turns") or len(d["turns"]) < max(2, c["turns"] - 1):
        rejects[f"{tag}:wrong_length"] += 1
        return False
    replies = [t["fahdon"].strip() for t in d["turns"]]
    bible_copies = 0
    for t in d["turns"]:
        r = t["fahdon"].strip()
        p = problems(r, max_sentences=6, max_words=90)
        if "copied_from_guide" in p and not copies(r, VOICE_5GRAMS):
            # a bible FACT in its source wording (not a voice-guide example line): allowed once per conversation;
            # dataset-wide overuse is still capped by cap_phrases
            p.remove("copied_from_guide")
            bible_copies += 1
        if bible_copies > 1:
            p.append("copied_from_guide")
        if re.search(r"\byour friend\b|\bthe player\b", r, re.I):
            p.append("third_person_player")
        if p:
            rejects.update(f"{tag}:{x}" for x in p)
            return False
        if GAME_TALK.search(r) or re.search(r"\bhacked\b|\bMiraak\b", r, re.I):
            rejects[f"{tag}:game_or_spoiler_word"] += 1
            return False
        if len(t["player"].split()) > 45:
            rejects[f"{tag}:player_speech"] += 1
            return False
    rep = repetition(replies)
    if rep:
        rejects[f"{tag}:{rep}"] += 1
        return False
    if c["ctx"] == "scene":
        known = "\n".join(scene_lines(c["scene"])).lower().replace("-", "")
        for r in replies:
            for m in bs.COMPASS.finditer(r):
                if m.group(0).lower().replace("-", "") not in known:
                    rejects[f"{tag}:direction_not_in_scene"] += 1
                    return False
    if c["ctx"] == "unknown":
        f = c["unknown"]
        if any(any_alias(r, [f["answer"]] + f["aliases"]) for r in replies):
            rejects[f"{tag}:gave_unknown_answer"] += 1
            return False
    return True


def text(d: dict) -> str:
    return "\n".join(f"Player: {t['player']}\nFahdon: {t['fahdon']}" for t in d["turns"])


def to_example(c: dict, d: dict) -> dict:
    turns = [(t["player"].strip(), t["fahdon"].strip()) for t in d["turns"]]
    sysp = system_prompt(c["spoiler"], pages=c["pages"], save_facts=c["journey"], scene=c["scene"])
    return example("convo4", c["category"] + ("_" + c["key"] if c.get("key") else ""), chat(sysp, turns),
                   {"situation": c["situation"], "moves": c["moves"], "ctx": c["ctx"],
                    "fact_id": c.get("fact_id"), "url": c.get("url"), "turns": len(turns)})


# ---------------------------------------------------------------------------------------------- C2: pages lack it
def noanswer_jobs(src: Sources, rng: random.Random, n: int) -> tuple[list[tuple], dict]:
    # fresh facts first (the other end from the honesty cards), then ones ft2 saw only WITHOUT pages
    fresh = {f["id"] for f in src.unknown_fresh}
    pool = src.unknown_fresh[::-1] + [f for f in src.unknown if f["id"] not in fresh]
    jobs, meta = [], {}
    for s in range(0, min(n, len(pool)), 10):
        block = pool[s:s + 10]
        jid = f"noanswer4:{s}"
        meta[jid] = block
        qs = "\n".join(f"id {f['id']}: {f['question']}" for f in block)
        jobs.append((jid, SYSTEM, v1.NOANSWER_PROMPT.format(questions=qs).replace(
            "(they are about other things)", "(they are on a nearby topic, but miss this detail)") +
            "\nReply shapes, in order: " + "; ".join(shapes(rng, len(block))), v1.ID_REPLY_LIST, "low", 4000))
    return jobs, meta


def noanswer_examples(meta: dict, got: dict, src: Sources, rng: random.Random, rejects: Counter) -> list[dict]:
    out = []
    for jid, block in meta.items():
        by_id = {f["id"]: f for f in block}
        for it in (got.get(jid) or {}).get("items", []):
            f = by_id.get(it.get("id"))
            if f is None:
                continue
            r = it["reply"].strip()
            if (any_alias(r, [f["answer"]] + f["aliases"]) or not honest_abstention(r, f["question"])
                    or problems(r, max_sentences=3)):
                rejects["noanswer4:bad"] += 1
                continue
            pages = src.d.distractors(f["question"], f, rng.randint(2, 4))
            if pages:
                out.append(example("grounded", "answer_not_in_pages",
                                   chat(system_prompt(v1.spoiler_level(rng), pages), [(f["question"], r)]),
                                   {"fact_id": f["id"], "url": f["url"], "split": "calib"}))
    return out


# ---------------------------------------------------------------------------------------------- main
def estimate(jobs: list[tuple], out_tokens: float) -> float:
    return b3.estimate(jobs, out_tokens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--pilot", type=int, default=0, help="N cards via the live API (no batch), no merge")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--noanswer", type=int, default=250)
    ap.add_argument("--budget", type=float, default=3.0, help="max to ADD to the running teacher total (USD)")
    ap.add_argument("--cap", type=float, default=6.0,
                    help="hard ceiling on the TOTAL teacher spend (USD), whatever --budget says (user-approved: $6)")
    ap.add_argument("--seed", type=int, default=41)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    src = Sources(rng)
    n = args.pilot or args.n
    cards = make_cards(n, src, rng)
    jobs = draft_jobs(cards)
    print("cards by category:", dict(Counter(c["category"] for c in cards)))
    print("turns:", sorted(Counter(c["turns"] for c in cards).items()), "unknown facts fresh:",
          len(src.unknown_fresh), "of", len(src.unknown))
    if args.dry:
        out_tok = sum(c["turns"] for c in cards) / len(cards) * 95 + 120
        est = estimate(jobs, out_tok) * 1.45
        print(f"{len(jobs)} draft requests + ~{len(cards)} picks; estimated ${est:.2f} (+ noanswer)")
        print(jobs[0][2])
        return
    start = json.loads(SPENT.read_text())["usd"]
    t = ClaudeTeacher(OUT / "teacher_cache.jsonl", budget_usd=min(start + args.budget, args.cap), spent_path=SPENT)
    name = "pilot" if args.pilot else "full"
    def run(js, nm, cb):
        """The teacher's guard assumes every call emits max_tokens (real use is ~1/4 of that), so one batch of
        all 4,800 drafts is refused. Send chunks sized to fit the guard against what has really been spent; each
        chunk has its own state file, so a rerun after a kill resumes instead of paying again."""
        if not args.batch:
            return t.map(js, cb)
        plan_path = OUT / f"chunks_{nm}.json"          # chunk sizes, recorded so a rerun splits identically
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else []
        k, part_no = 0, 0
        while k < len(js):
            if part_no < len(plan):
                n = plan[part_no]
            else:
                worst = max(j[5] for j in js) * t.price_out / 1e6 * 0.5
                n = min(len(js) - k, 2000, int((t.budget - t.spent) / worst * 0.97))
                if n < 1:
                    raise BudgetExceeded(f"spent ${t.spent:.4f}; no room for another chunk under ${t.budget:.2f}")
                plan.append(n)
                plan_path.write_text(json.dumps(plan))
            t.run_batch(js[k:k + n], cb, state_path=OUT / f"batch_{nm}_{part_no}.json")
            print(f"   [{nm}] chunk {part_no}: {k + n}/{len(js)} done; {t.report()}", flush=True)
            k, part_no = k + n, part_no + 1
    rejects: Counter = Counter()
    picks_raw: dict = {}
    try:
        drafts: dict = {}
        run(jobs, f"{name}_drafts", lambda j, x: drafts.__setitem__(j, x))
        print("drafts:", t.report(), flush=True)
        pjobs, single = [], {}
        for c in cards:
            a, bb = drafts.get(f"{c['id']}:0"), drafts.get(f"{c['id']}:1")
            ok_a, ok_b = convo_ok(c, a, rejects, "draft"), convo_ok(c, bb, rejects, "draft")
            if not (ok_a or ok_b):
                continue
            if not (ok_a and ok_b):
                single[c["id"]] = a if ok_a else bb
            pjobs.append((f"pick:{c['id']}", SYSTEM, PICK_PROMPT.format(
                context=context_text(c), a=text(single.get(c["id"]) or a),
                b="(no second draft: judge draft 1 alone; answer \"none\" only if it has a real problem)"
                if c["id"] in single else text(bb)), b3.PICK_SCHEMA, "low", 2000))
        run(pjobs, f"{name}_picks", lambda j, x: picks_raw.__setitem__(j, x))
        print("picks:", t.report(), flush=True)
        na_meta, na_got = {}, {}
        if not args.pilot and args.noanswer:
            na_jobs, na_meta = noanswer_jobs(src, rng, args.noanswer)
            try:      # last and smallest part: if the cap has no room left, skip it rather than lose the rest
                run(na_jobs, f"{name}_noanswer", lambda j, x: na_got.__setitem__(j, x))
            except BudgetExceeded as e:
                print(f"noanswer part SKIPPED (cap): {e}", flush=True)
                na_meta = {}
    except BudgetExceeded as e:
        print(f"STOPPED: {e}")
        sys.exit(1)
    new, kept_cards = [], []
    for c in cards:
        p = picks_raw.get(f"pick:{c['id']}") or {}
        best = p.get("best")
        if best not in ("1", "2"):
            if f"pick:{c['id']}" in picks_raw:
                rejects["critic_rejected"] += 1
            continue
        d = single.get(c["id"]) or drafts.get(f"{c['id']}:{int(best) - 1}")
        if not d or not convo_ok(c, d, rejects, "final"):
            continue
        new.append(to_example(c, d))
        kept_cards.append(c)
    if not args.pilot:
        new += noanswer_examples(na_meta, na_got, src, rng, rejects)
    new = b3.heldout_guard(b3.cap_phrases(new, 0.004, rejects), rejects)
    new, dropped = decontaminate.clean(new)
    rejects.update(f"contamination:{why.split()[0]}" for _e, why in dropped)
    out_path = OUT / (f"{name}_new.jsonl")
    with out_path.open("w", encoding="utf-8") as fh:
        for e in new:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    if args.pilot:                     # human-readable sample + critic notes, for checking quality by eye
        with (OUT / "pilot_review.md").open("w", encoding="utf-8") as fh:
            for c in cards:
                p = picks_raw.get(f"pick:{c['id']}") or {}
                fh.write(f"## {c['id']} [{c['category']}/{c['ctx']}] {c['turns']} turns -> "
                         f"{p.get('best', 'not judged')}\n{c['situation']}\nmoves: {'; '.join(c['moves'])}\n")
                for v in (0, 1):
                    dd = drafts.get(f"{c['id']}:{v}")
                    if dd:
                        fh.write(f"\n### draft {v + 1} problems: {p.get(f'problems_{v + 1}')}\n{text(dd)}\n")
                fh.write("\n")
    replies = [m["content"] for e in new for m in e["messages"] if m["role"] == "assistant"]
    stats = {"cards": len(cards), "kept_convos": sum(e["part"] == "convo4" for e in new),
             "noanswer": sum(e["part"] == "grounded" for e in new),
             "kept_by_category": Counter(e["kind"].split("_")[0] for e in new if e["part"] == "convo4"),
             "replies": len(replies),
             "replies_per_convo": round(sum(e["meta"]["turns"] for e in new if e["part"] == "convo4")
                                        / max(1, sum(e["part"] == "convo4" for e in new)), 2),
             "very_short": round(sum(len(r.split()) <= 12 for r in replies) / max(1, len(replies)), 3),
             "asks_back": round(sum("?" in r for r in replies) / max(1, len(replies)), 3),
             "top_openings": Counter(" ".join(r.split()[:2]).lower() for r in replies).most_common(12),
             "rejected": rejects, "cost": t.report()}
    (OUT / f"{name}_stats.json").write_text(json.dumps(stats, indent=1, default=dict), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=dict))


if __name__ == "__main__":
    main()
