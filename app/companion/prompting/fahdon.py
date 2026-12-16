"""Fahdon's system prompt: ONE builder shared by the eval suite, the fine-tuning dataset and (later) the app.

Why one builder: a fine-tuned model learns the exact prompt layout it was trained on. If the dataset, the eval and
the app each assembled the prompt their own way, the model would be tested and used on a format it never saw.

Layout (sections appear only when they have content):
  character sheet (character/system_prompt.txt, with the spoiler level filled in)
  PAGES YOU RECALL ...        lore passages retrieved for the question (may include unrelated ones)
  WHAT YOU KNOW OF ...        facts read from the player's save (quests, stats, journal), one per line
  WHAT YOU SEE RIGHT NOW ...  live surroundings sent by the in-game plugin (scene_lines() renders the dict)
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PERSONA_PATH = ROOT / "character" / "system_prompt.txt"
PERSONA = PERSONA_PATH.read_text(encoding="utf-8")

SPOILER_LEVELS = ("none", "hints", "directions", "full")

PAGES_HEADER = "PAGES YOU RECALL (blurred memories the player's question brought up; some may be unrelated):"
SAVE_HEADER = ("WHAT YOU KNOW OF YOUR FRIEND'S JOURNEY (you have walked beside them; these are true, use them "
               "over guesses):")


_SESSION = re.compile(r"Session ending \d{1,2} [A-Z][a-z]{2,8} \d{4}")
_REAL_DATE = re.compile(r"\b(on )?(the )?\d{1,2}(st|nd|rd|th)? (of )?(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
                        r"[a-z]*,? \d{4}\b ?")


def clean_save_facts(facts: list[str]) -> list[str]:
    """Real-world calendar dates (the journal labels sessions by the day they were played) break immersion:
    a model that sees "Session ending 23 Nov 2024" reads the date aloud. The label becomes plain "Session" (each
    line already gives level and hours played, which order the sessions); any other real date is dropped."""
    return [re.sub(r"\s{2,}", " ", _REAL_DATE.sub("", _SESSION.sub("Session", f))).strip() for f in facts]


SCENE_HEADER = ("WHAT YOU SEE RIGHT NOW (you are standing beside your friend; this is true and current, use it when "
                "it helps, and know nothing beyond it):")


def _dist(m: float) -> str:
    if m < 20:
        return f"{max(1, round(m)):.0f} m"
    return f"{round(m / 10) * 10:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def _where(x: dict) -> str:
    """Distance and direction of a scene item; either may be missing (the plugin omits what it can't measure)."""
    m, d = x.get("metres"), x.get("dir")
    if isinstance(m, (int, float)):
        return f"{_dist(m)} {d}" if d else _dist(m)
    return d or ""


def scene_lines(scene: dict) -> list[str]:
    """The live scene from the in-game plugin, as plain sentences. Keys (all optional):
      places      ["Bleak Falls Barrow", "Falkreath Hold"]  (innermost first)   cell  "Bleak Falls Sanctum"
      interior    bool          time  "Morndas, 9:30 AM, 17th of Last Seed, 4E 201"     weather  "snowing"
      in_combat   bool          facing  "north" (compass, outdoors)
      nearby      [{"name", "metres", "dir" (ahead/behind/left/right), "follower", "hostile", "dead"}]
      looking_at  {"name", "kind"}   what the player's crosshair is on (kind: person/item/container/door/...)
      landmarks   [{"name", "metres", "dir" (compass)}]   known map places near the player
      goal        {"objective", "quest", "place", "metres", "dir"}   where the current quest objective lies
    """
    out = []
    places = [p for p in scene.get("places") or [] if p]
    cell = scene.get("cell") or ""
    where = ", ".join(places[:3]) or cell or "an unnamed place"
    if cell and places and cell not in places:
        where = f"{cell} ({where})"
    out.append(f"Where: {where}, {'indoors' if scene.get('interior') else 'outdoors'}.")
    when = [x for x in (scene.get("time") and f"Time: {scene['time']}",
                        (not scene.get("interior") and scene.get("weather")) and f"weather: {scene['weather']}") if x]
    if when:
        out.append("; ".join(when) + ".")
    if scene.get("in_combat"):
        out.append("Your friend is IN COMBAT right now.")
    if scene.get("facing"):
        out.append(f"Your friend is facing {scene['facing']}.")
    if "nearby" in scene:
        people = []
        for p in scene.get("nearby") or []:
            tags = [t for t, on in (("your friend's follower", p.get("follower")), ("hostile", p.get("hostile")),
                                    ("dead", p.get("dead"))) if on]
            where_p = _where(p)
            info = ", ".join(tags + ([where_p] if where_p else []))
            people.append(f"{p.get('name', 'someone')} ({info})" if info else p.get("name", "someone"))
        out.append("Nearby: " + ("; ".join(people) if people else "nobody else within about 40 m") + ".")
    if scene.get("looking_at"):
        la = scene["looking_at"]
        out.append(f"Your friend is looking at: {la['name']}" + (f" ({la['kind']})" if la.get("kind") else "") + ".")
    if scene.get("landmarks"):
        marks = [f"{l['name']}, {_where(l)}" if _where(l) else l["name"]
                 for l in scene["landmarks"] if l.get("name")]
        if marks:
            out.append("Known places nearby: " + "; ".join(marks) + ".")
    if scene.get("goal"):
        g = scene["goal"]
        what = f"Your friend's current goal \"{g.get('objective', '?')}\" (from \"{g.get('quest', '?')}\")"
        at = f" at {g['place']}" if g.get("place") else ""
        if _where(g):
            out.append(f"{what} lies {_where(g)}{at}.")
        elif g.get("place"):        # the plugin can't point at it from here (e.g. we're indoors, it's elsewhere)
            out.append(f"{what} lies{at}, not here.")
        else:
            out.append(f"{what}: you can't tell from here where it lies.")
    return out


MEMORY_HEADER = ("WHAT YOU REMEMBER OF EARLIER TALKS WITH YOUR FRIEND (true; older talk you no longer recall word for "
                 "word):")


def system_prompt(spoiler: str = "none", pages: list[dict] | None = None,
                  save_facts: list[str] | None = None, scene: dict | None = None,
                  memory: list[str] | None = None) -> str:
    """pages: [{"title", "text"}]; save_facts: plain sentences about the player's game; scene: live surroundings
    from the in-game plugin (see scene_lines); memory: notes about earlier talk (companion.memory). Memory sits right
    after the persona: it changes rarely, so llama-server's prompt cache keeps persona + memory between questions."""
    if spoiler not in SPOILER_LEVELS:
        raise ValueError(f"spoiler level must be one of {SPOILER_LEVELS}")
    s = PERSONA.replace("{spoiler_level}", spoiler)
    if memory:
        s += f"\n\n{MEMORY_HEADER}\n" + "\n".join(f"- {m}" for m in memory)
    if pages:
        body = "\n\n".join(f"[{p['title']}]\n{p['text']}" for p in pages)
        s += f"\n\n{PAGES_HEADER}\n" + body
    if save_facts:
        s += f"\n\n{SAVE_HEADER}\n" + "\n".join(f"- {f}" for f in clean_save_facts(save_facts))
    if scene:
        try:
            lines = scene_lines(scene)
        except Exception:           # a malformed scene from the plugin must never stop him answering
            lines = []
        if lines:
            s += f"\n\n{SCENE_HEADER}\n" + "\n".join(f"- {f}" for f in lines)
    return s
