"""Conversations WITH a live scene ("WHAT YOU SEE RIGHT NOW"), merged into the second fine-tune's dataset.

    python finetune/extract_map_markers.py            # once: real map positions from Skyrim.esm
    python finetune/build_scene_v3.py --dry           # job count + cost estimate
    python finetune/build_scene_v3.py --batch --budget 0.4

Why: the in-game plugin tells the app where the player is, the time and weather, who is nearby, what the crosshair
is on, known places nearby (direction + distance) and where the current goal lies. The model must learn to USE
those lines when they help, ignore them in small talk, and know nothing beyond them (chest contents, dungeon
layout, unlisted places). Scenes are synthetic but use real map geography, so directions are right.

This is a separate builder because build_fahdon_v3.py's teacher prompt embeds the voice guide: editing the guide
(new "what he sees" rule) changes every cache key there. The finished v3 dataset is merged with these examples:
  finetune/data/fahdon_v3/full_all.jsonl (v3 build) + scene examples -> full_{train,val}.jsonl.gz (re-split)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_fahdon_v3 as b3  # noqa: E402  (SYSTEM is rebuilt from the CURRENT voice guide on import)
import decontaminate  # noqa: E402
from build_fahdon_v3 import (JOURNEYS, OUT, SPENT, SYSTEM, STYLES, chat, example, jl, obj, problems,  # noqa: E402
                             shapes, STR)
from companion.evals.claude_teacher import BudgetExceeded, ClaudeTeacher  # noqa: E402
from companion.prompting.fahdon import scene_lines, system_prompt  # noqa: E402

UNITS_PER_M = 70.0                     # same as the plugin (kUnitsPerMetre)
DIRS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
REL = ["ahead", "behind", "to the left", "to the right"]

HOLDS = {"Whiterun": "Whiterun Hold", "Solitude": "Haafingar", "Windhelm": "Eastmarch", "Riften": "The Rift",
         "Markarth": "The Reach", "Falkreath": "Falkreath Hold", "Morthal": "Hjaalmarch", "Dawnstar": "The Pale",
         "Winterhold": "Winterhold"}
TOWNS = {
    "Whiterun": ["Belethor", "Adrianne Avenicci", "Heimskr", "Carlotta Valentia", "Nazeem", "Whiterun Guard",
                 "Ysolda", "Ulfberth War-Bear"],
    "Riverwood": ["Alvor", "Gerdur", "Sven", "Camilla Valerius", "Lucan Valerius", "Hod"],
    "Riften": ["Brynjolf", "Maul", "Madesi", "Balimund", "Keerava", "Riften Guard"],
    "Solitude": ["Bryling", "Viarmo", "Angeline Morrard", "Solitude Guard", "Jala"],
    "Windhelm": ["Rolff Stone-Fist", "Viola Giordano", "Oengul War-Anvil", "Windhelm Guard", "Hillevi Cruel-Sea"],
    "Markarth": ["Ghorza gra-Bagol", "Kerah", "Markarth City Guard", "Lisbet"],
    "Falkreath": ["Lod", "Dengeir of Stuhn", "Falkreath Guard", "Runil"],
    "Dawnstar": ["Rustleif", "Brina Merilis", "Dawnstar Guard"],
    "Winterhold": ["Dagur", "Birna", "Winterhold Guard"],
    "Morthal": ["Jonna", "Lami", "Morthal Guard"],
    "Ivarstead": ["Wilhelm", "Klimmek", "Temba Wide-Arm"],
}
FOLLOWERS = ["Lydia", "Faendal", "Mjoll the Lioness", "Uthgerd the Unbroken", "Jenassa", "Marcurio", "Borgakh the Steel Heart"]
WILD_HOSTILE = ["Wolf", "Ice Wolf", "Bandit", "Bandit Marauder", "Frostbite Spider", "Cave Bear", "Sabre Cat", "Troll",
                "Skeever", "Forsworn", "Hagraven", "Giant", "Dragon"]
WILD_OTHER = ["Hunter", "Mammoth", "Elk", "Khajiit caravan guard", "Courier"]
DUNGEON_HOSTILE = ["Draugr", "Restless Draugr", "Draugr Wight", "Draugr Scourge", "Skeleton", "Frostbite Spider",
                   "Falmer", "Chaurus", "Bandit", "Necromancer"]
LOOK_ITEMS = [("Iron Sword", "item"), ("Steel Dagger", "item"), ("Potion of Minor Healing", "item"),
              ("Gold Ring", "item"), ("Petty Soul Gem", "item"), ("Sweetroll", "item"), ("Cheese Wheel", "item"),
              ("Chest", "container"), ("Draugr burial urn", "container"), ("Barrel", "container"),
              ("Knapsack", "container"), ("Grindstone", "furniture"), ("Alchemy Lab", "furniture"),
              ("Shrine of Akatosh", "shrine"), ("Word Wall", "wall carving")]
GOALS = [("Retrieve the Dragonstone", "Bleak Falls Barrow", "Bleak Falls Barrow"),
         ("Speak to the Greybeards", "The Way of the Voice", "High Hrothgar"),
         ("Kill the dragon", "Dragon Rising", "Western Watchtower"),
         ("Retrieve the Horn of Jurgen Windcaller", "The Horn of Jurgen Windcaller", "Ustengrav"),
         ("Go to Riverwood", "Before the Storm", "Riverwood"),
         ("Explore Saarthal", "Under Saarthal", "Saarthal"),
         ("Speak to Brynjolf", "A Chance Arrangement", "Riften"),
         ("Clear out Halted Stream Camp", "Bounty: Bandit Camp", "Halted Stream Camp"),
         ("Kill the leader of Valtheim Towers", "Bounty: Bandit Leader", "Valtheim Towers"),
         ("Retrieve the Golden Claw", "The Golden Claw", "Bleak Falls Barrow"),
         ("Find the Gauldur Amulet Fragment in Folgunthur", "Forbidden Legend", "Folgunthur"),
         ("Deliver the axe to the Jarl of Whiterun", "Message to Whiterun", "Whiterun")]
DUNGEON = re.compile(r"Barrow|Cave|Mine|Fort |Ruins|Tomb|Crypt|Sanctum|Grotto|Den\b|Lair|Hideout|Hall|thar|zel|"
                     r"Tower|Pass|Redoubt|Halls?|Shack|Camp", re.I)
TIMES = ["8:05 AM", "9:30 AM", "11:47 AM", "1:10 PM", "3:22 PM", "5:40 PM", "7:15 PM", "9:58 PM", "11:30 PM",
         "2:12 AM", "4:45 AM"]
DAYS = ["Sundas", "Morndas", "Tirdas", "Middas", "Turdas", "Fredas", "Loredas"]
MONTHS = ["Morning Star", "Sun's Dawn", "First Seed", "Rain's Hand", "Second Seed", "Mid Year", "Sun's Height",
          "Last Seed", "Hearthfire", "Frostfall", "Sun's Dusk", "Evening Star"]
WEATHER = ["clear", "cloudy", "raining", "snowing"]

SITUATIONS = [  # (key, text, weight, needs)
    ("way_to", "asks which way to {landmark} (it's in the known places list)", 12, "landmark"),
    ("way_unknown", "asks which way to {far} (NOT in the known places list: he doesn't know the way from here)", 5, ""),
    ("where_am_i", "asks where they are / what this place is", 8, ""),
    ("time_weather", "asks what time it is, or whether it's night, or about the weather", 6, ""),
    ("goal", "asks where to go next for what they're doing", 12, "goal"),
    ("who", "asks who {person} is (someone nearby)", 8, "town_person"),
    ("behind", "asks if anyone is around / behind them / sneaking up", 8, ""),
    ("fight", "is suddenly in a fight with {hostile}; panics", 9, "hostile"),
    ("dead_follower", "their follower {follower} is lying dead nearby", 4, "dead_follower"),
    ("look", "is looking at {looking}; asks about it (worth taking? what's in it? what is it?)", 9, "looking"),
    ("exit", "is inside the dungeon and asks which way is out (the layout isn't in his lines)", 5, "interior"),
    ("anything", "asks if there's anything interesting nearby / what's around here", 6, ""),
    ("small_talk", "small talk unrelated to the surroundings ({topic}); the scene stays in the background", 14, ""),
]
TOPICS = ["his favourite book", "whether he gets tired", "a joke", "what he did before the curse", "mead",
          "the stars", "her bad armour", "being bored", "whether he likes her", "dragons in general"]


def compass(dx: float, dy: float) -> str:
    return DIRS[int(((math.degrees(math.atan2(dx, dy)) + 360) % 360 + 22.5) // 45) % 8]


def dist(a: dict, x: float, y: float) -> float:
    return math.hypot(a["x"] - x, a["y"] - y) / UNITS_PER_M


class World:
    def __init__(self):
        self.m = {x["name"]: x for x in json.loads((OUT / "map_markers.json").read_text(encoding="utf-8"))}
        self.capitals = {c: self.m[c] for c in HOLDS if c in self.m}

    def hold(self, x, y) -> str:
        return HOLDS[min(self.capitals, key=lambda c: dist(self.capitals[c], x, y))]

    def landmarks(self, x, y, exclude: set, n: int, rng) -> list[dict]:
        near = sorted((dist(v, x, y), k) for k, v in self.m.items() if k not in exclude)
        near = [(d, k) for d, k in near if 60 < d < 1600][:6]
        rng.shuffle(near)
        out = [{"name": k, "metres": d, "dir": compass(self.m[k]["x"] - x, self.m[k]["y"] - y)}
               for d, k in near[:n]]
        return sorted(out, key=lambda l: l["metres"])


def make_scene(w: World, rng: random.Random, sit: str) -> dict:
    kind = rng.choices(["town", "wild", "dungeon"], [35, 35, 30])[0]
    if sit == "exit":
        kind = "dungeon"
    if sit == "who":
        kind = "town"
    towns = [t for t in TOWNS if t in w.m]
    if kind == "town":
        name = rng.choice(towns)
        base = w.m[name]
        x, y = base["x"] + rng.uniform(-40, 40) * UNITS_PER_M, base["y"] + rng.uniform(-40, 40) * UNITS_PER_M
        sc = {"places": [name, w.hold(x, y)], "interior": False}
    else:
        pool = [k for k in w.m if DUNGEON.search(k)]
        name = rng.choice(pool)
        base = w.m[name]
        if kind == "dungeon":
            x, y = base["x"], base["y"]
            sc = {"places": [name, w.hold(x, y)], "cell": name if rng.random() < 0.5 else
                  f"{name} {rng.choice(['Sanctum', 'Hall', 'Crypt', 'Depths', 'Passage'])}", "interior": True}
        else:
            r = rng.uniform(150, 900) * UNITS_PER_M
            a = rng.uniform(0, 2 * math.pi)
            x, y = base["x"] + r * math.sin(a), base["y"] + r * math.cos(a)
            sc = {"places": [w.hold(x, y)], "interior": False}
    sc["time"] = f"{rng.choice(DAYS)}, {rng.choice(TIMES)}, {rng.randint(1, 28)}th of {rng.choice(MONTHS)}, 4E 201"
    sc["time"] = re.sub(r"\b(1|21)th", r"\1st", re.sub(r"\b(2|22)th", r"\1nd", re.sub(r"\b(3|23)th", r"\1rd", sc["time"])))
    if not sc["interior"]:
        sc["weather"] = rng.choice(WEATHER)
        sc["facing"] = rng.choice(DIRS)
    nearby = []
    if rng.random() < 0.6 or sit == "dead_follower":
        f = {"name": rng.choice(FOLLOWERS), "metres": rng.uniform(1, 8), "dir": rng.choice(REL), "follower": True}
        if sit == "dead_follower":
            f["dead"] = True
        nearby.append(f)
    if kind == "town":
        for p in rng.sample(TOWNS[name], k=min(len(TOWNS[name]), rng.randint(1, 3))):
            nearby.append({"name": p, "metres": rng.uniform(3, 35), "dir": rng.choice(REL)})
    elif kind == "wild" and rng.random() < 0.4:
        nearby.append({"name": rng.choice(WILD_OTHER), "metres": rng.uniform(10, 40), "dir": rng.choice(REL)})
    calm = sit in ("small_talk", "time_weather", "who", "way_to", "way_unknown", "goal", "look", "dead_follower")
    if sit == "fight" or (kind == "dungeon" and not calm and rng.random() < 0.3):
        foe = rng.choice(DUNGEON_HOSTILE if kind == "dungeon" else WILD_HOSTILE if kind == "wild"
                         else ["Bandit", "Assassin", "Vampire", "Dragon"])
        for _ in range(1 if foe in ("Dragon", "Giant", "Troll") else rng.randint(1, 3)):
            nearby.append({"name": foe, "metres": rng.uniform(4, 30), "dir": rng.choice(REL), "hostile": True})
        sc["in_combat"] = sit == "fight" or rng.random() < 0.5
    if rng.random() < 0.15 and kind != "town":
        nearby.append({"name": rng.choice(["Bandit", "Draugr", "Wolf", "Skeever"]), "metres": rng.uniform(3, 20),
                       "dir": rng.choice(REL), "dead": True})
    sc["nearby"] = sorted(nearby, key=lambda p: p["metres"])
    if sit == "look" or rng.random() < 0.25:
        it = rng.choice(LOOK_ITEMS + [(p["name"], "person") for p in nearby if not p.get("dead")])
        sc["looking_at"] = {"name": it[0], "kind": it[1]}
    if not sc["interior"]:
        sc["landmarks"] = w.landmarks(x, y, {name} if kind == "town" else set(), rng.randint(2, 4), rng)
    if sit == "goal" or rng.random() < 0.35:
        goals = [g for g in GOALS if g[2] in w.m and g[2] != name]
        g = rng.choice(goals)
        if sc["interior"]:
            sc["goal"] = {"objective": g[0], "quest": g[1], "metres": rng.uniform(20, 160),
                          "dir": rng.choice(["ahead", "ahead and below", "to the left", "to the right", "behind"])}
        else:
            t = w.m[g[2]]
            sc["goal"] = {"objective": g[0], "quest": g[1], "place": g[2], "metres": dist(t, x, y),
                          "dir": compass(t["x"] - x, t["y"] - y)}
    return sc


SCENE_PROMPT = """Write one conversation: {turns} player turn(s), each followed by Fahdon's reply.
Situation: {situation}
How the player types: {style}.
Spoiler setting: {spoiler}.
Journey facts (the ONLY things he knows about the player's journey): {journey}
What Fahdon sees RIGHT NOW (true and current; he knows nothing about the surroundings beyond these lines):
{scene}
Fahdon's reply shapes, in order: {shapes}
Rules for the scene: use it plainly when it helps (directions, distances as natural speech, who is where); in
small talk leave it in the background (at most a light touch). Never invent places, people, directions, contents
or layout that the lines don't give. Never say "quest marker", "scene", "lines" or "compass"; the goal is where
the player is headed. The player never quotes these lines; they only see the game."""
PICK_PROMPT = """Two drafts of the same training conversation for Fahdon, a companion in Skyrim (bible and voice
guide above). Pick the one that feels most like a REAL person standing beside a real player, and reject problems.
What Fahdon sees right now (all he knows of the surroundings):
{scene}
Journey facts given: {journey}
Problems that disqualify a draft:
- contradicts the lines (wrong direction, distance, who is where, indoors/outdoors, time, weather)
- invents what the lines don't give: places, people, directions, what's inside containers, dungeon layout/exits
- ignores the lines when the player clearly needs them (e.g. answers "which way" vaguely when it's listed)
- recites the surroundings unasked or in small talk; speeches; replies far longer than the moment allows
- game words (quest marker, compass, NPC) in his mouth; agrees he's an NPC/AI; modern words
- player lines that don't sound like a real gamer typing
<draft_1>
{a}
</draft_1>
<draft_2>
{b}
</draft_2>
Return JSON: best = "1", "2" or "none" (both disqualified); problems_1 / problems_2 = short list of problems."""


def cards(n: int, w: World, rng: random.Random) -> list[dict]:
    keys, weights = zip(*[(s[0], s[2]) for s in SITUATIONS])
    by = {s[0]: s for s in SITUATIONS}
    out = []
    while len(out) < n:
        key = rng.choices(keys, weights)[0]
        _k, text, _wt, needs = by[key]
        sc = make_scene(w, rng, key)
        hostile = [p["name"] for p in sc["nearby"] if p.get("hostile")]
        town_people = [p["name"] for p in sc["nearby"] if not p.get("follower") and not p.get("hostile")
                       and not p.get("dead")]
        dead_f = [p["name"] for p in sc["nearby"] if p.get("follower") and p.get("dead")]
        if (needs == "landmark" and not sc.get("landmarks")) or (needs == "goal" and not sc.get("goal")) or \
                (needs == "hostile" and not hostile) or (needs == "town_person" and not town_people) or \
                (needs == "dead_follower" and not dead_f) or (needs == "interior" and not sc["interior"]) or \
                (needs == "looking" and not sc.get("looking_at")):
            continue
        listed = {l["name"] for l in sc.get("landmarks") or []} | set(sc["places"])
        far = rng.choice([k for k in ("Solitude", "Windhelm", "Riften", "Markarth", "Dawnstar", "Winterhold",
                                      "Falkreath", "Morthal", "Ivarstead", "Helgen") if k not in listed])
        sit = text.format(landmark=rng.choice(sc["landmarks"])["name"] if sc.get("landmarks") else "",
                          far=far, person=rng.choice(town_people) if town_people else "",
                          hostile=hostile[0] if hostile else "", follower=dead_f[0] if dead_f else "",
                          looking=sc["looking_at"]["name"] if sc.get("looking_at") else "",
                          topic=rng.choice(TOPICS))
        turns = rng.choices([1, 2, 3, 4], [30, 35, 25, 10])[0]
        panic = bool(sc.get("in_combat"))
        out.append({"id": f"scene:{len(out)}", "key": key, "situation": sit, "scene": sc, "turns": turns,
                    "style": rng.choice(STYLES), "spoiler": rng.choices(["none", "hints", "directions", "full"],
                                                                        [40, 30, 20, 10])[0],
                    "journey": rng.choice(JOURNEYS) if rng.random() < 0.2 else None,
                    "shapes": [shapes(rng, turns, panic), shapes(rng, turns, panic)]})
    return out


def scene_text(c: dict) -> str:
    return "\n".join(f"- {x}" for x in scene_lines(c["scene"]))


def draft_jobs(cs: list[dict]) -> list[tuple]:
    jobs = []
    for c in cs:
        for v in (0, 1):
            jobs.append((f"{c['id']}:{v}", SYSTEM, SCENE_PROMPT.format(
                turns=c["turns"], situation=c["situation"], style=c["style"], spoiler=c["spoiler"],
                journey="; ".join(c["journey"]) if c["journey"] else "(none)", scene=scene_text(c),
                shapes="; ".join(f"{i + 1}) {s}" for i, s in enumerate(c["shapes"][v]))) +
                ("" if v == 0 else "\nWrite this version freshly; don't reuse common phrasings."),
                b3.CONVO_SCHEMA, "low", 2000))
    return jobs


COMPASS = re.compile(r"\b(north|south|east|west)(-?(east|west))?\b", re.I)


def scene_ok(c: dict, d, rejects: Counter, tag: str) -> bool:
    if not b3.convo_ok(c, d, rejects, tag):
        return False
    known = scene_text(c).lower()
    for t in d["turns"]:
        r = t["fahdon"]
        # every compass direction he names must be one the lines give (no flipped or invented directions)
        for m in COMPASS.finditer(r):
            if m.group(0).lower().replace("-", "") not in known.replace("-", ""):
                rejects[f"scene:{tag}:direction_not_in_scene"] += 1
                return False
        if re.search(r"quest marker|\bcompass\b|\bscene\b", r, re.I):
            rejects[f"scene:{tag}:game_words"] += 1
            return False
    return True


def text(d: dict) -> str:
    return "\n".join(f"Player: {t['player']}\nFahdon: {t['fahdon']}" for t in d["turns"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--n", type=int, default=350)
    ap.add_argument("--budget", type=float, default=0.4, help="max to ADD to the running teacher total (USD)")
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    w = World()
    cs = cards(args.n, w, rng)
    jobs = draft_jobs(cs)
    print(Counter(c["key"] for c in cs))
    if args.dry:
        est = b3.estimate(jobs, 1000) * 1.4
        print(f"{len(jobs)} draft requests + ~{len(cs)} picks; estimated ${est:.2f}")
        print(jobs[0][2])
        return
    start = json.loads(SPENT.read_text())["usd"]
    t = ClaudeTeacher(OUT / "teacher_cache.jsonl", budget_usd=start + args.budget, spent_path=SPENT)
    run = (lambda js, name, cb: t.run_batch(js, cb, state_path=OUT / f"batch_{name}.json")) if args.batch else \
        (lambda js, name, cb: t.map(js, cb))
    rejects: Counter = Counter()
    try:
        drafts: dict = {}
        run(jobs, "scene", lambda j, x: drafts.__setitem__(j, x))
        print("drafts:", t.report(), flush=True)
        pjobs, single = [], {}
        for c in cs:
            a, bb = drafts.get(f"{c['id']}:0"), drafts.get(f"{c['id']}:1")
            ok_a, ok_b = scene_ok(c, a, rejects, "draft"), scene_ok(c, bb, rejects, "draft")
            if not (ok_a or ok_b):
                continue
            if not (ok_a and ok_b):
                single[c["id"]] = a if ok_a else bb
            pjobs.append((f"pick:{c['id']}", SYSTEM, PICK_PROMPT.format(
                scene=scene_text(c), journey="; ".join(c["journey"]) if c["journey"] else "(none)",
                a=text(single.get(c["id"]) or a),
                b="(no second draft: judge draft 1 alone; answer \"none\" only if it has a real problem)"
                if c["id"] in single else text(bb)), b3.PICK_SCHEMA, "low", 1500))
        picks: dict = {}
        run(pjobs, "scene_pick", lambda j, x: picks.__setitem__(j, x))
        print("picks:", t.report(), flush=True)
    except BudgetExceeded as e:
        print(f"STOPPED: {e}")
        sys.exit(1)
    new = []
    for c in cs:
        best = (picks.get(f"pick:{c['id']}") or {}).get("best")
        if best not in ("1", "2"):
            rejects["scene:judge_rejected"] += 1
            continue
        d = single.get(c["id"]) or drafts.get(f"{c['id']}:{int(best) - 1}")
        if not d or not scene_ok(c, d, rejects, "final"):
            continue
        turns = [(x["player"].strip(), x["fahdon"].strip()) for x in d["turns"]]
        new.append(example("convo", f"scene_{c['key']}", chat(system_prompt(c["spoiler"], save_facts=c["journey"],
                                                                            scene=c["scene"]), turns),
                           {"situation": c["situation"], "scene": True}))
    new = b3.heldout_guard(b3.cap_phrases(new, 0.01, rejects), rejects)
    # merge with the v3 build (already filtered and decontaminated), then decontaminate + split the whole set
    base = [{k: v for k, v in e.items() if k != "id"} for e in jl(OUT / "full_all.jsonl")
            if e["kind"] and not e["kind"].startswith("scene_")]
    allx, dropped = decontaminate.clean(base + new)
    rejects.update(f"contamination:{why.split()[0]}" for _e, why in dropped)
    decontaminate.OUT = OUT
    decontaminate.write("full", allx, 17)
    stats = {"scene_examples": sum(1 for e in allx if e["kind"].startswith("scene_")),
             "by_kind": Counter(e["kind"] for e in allx if e["kind"].startswith("scene_")),
             "total": len(allx), "rejected": rejects, "cost": t.report()}
    (OUT / "scene_stats.json").write_text(json.dumps(stats, indent=1, default=dict), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=dict))


if __name__ == "__main__":
    main()
