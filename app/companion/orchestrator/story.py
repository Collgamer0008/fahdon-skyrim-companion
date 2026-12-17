"""Telling a long story ("summarise my journey from the beginning") with a small model.

Given 8+ chapters at once, the 4B model skips ahead, stops after the first ones, or tells things that haven't happened
yet. So it tells the story in parts: it sees a few chapters at a time and continues its own telling. Each part is
checked against those chapters (all covered, nothing that isn't in them) and tried
again if needed. If no try is clean, that part is told in the quest journal's own words. Where things stand now is written from the save, not by the model.
"""
from __future__ import annotations

import re
from typing import Iterator

from ..facts.recipes import Evidence, _clip
from ..prompting.fahdon import SPOILER_LEVELS, system_prompt

CHAPTERS_PER_PART, MAX_PARTS, TRIES = 2, 6, 3
JOURNAL_CHARS = 420           # per chapter, when the journal's own words are used
OPENINGS = ("From the beginning, then. You", "Then", "After that,")
ORDER = "Tell it in order, every chapter."

_CLOSING = re.compile(r"^(\.\.\.|(and )?that'?s\b|that is\b|i'll stop\b)|\b(so far|the rest of it|keep (going|walking))\b", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]{3,}")
_NAME = re.compile(r"(?<=[a-z,;] )[A-Z][a-z'\-]{3,}")             # capitalised inside a sentence
_COMMON = {w[:5] for w in """main quest finished happening their there they about which where when what with from have
been that this then than back more into some after before being other would could should will your you're""".split()}
_ALWAYS_FINE = {w[:5].lower() for w in "Fahdon Skyrim Tamriel Nord Dragonborn Jarl Thane Dragon Dragons Greybeards".split()}
# the model's favourite inventions; fine only when the journal mentions them
_EMBELLISH = re.compile(r"\b(draugr|wol(?:f|ves)|bandits?|giants?|vampires?|trolls?|spiders?|skeletons?|assassins?|kings?|queens?|"
                        r"years?|months?|weeks?|gods?|curse[ds]?|wife|husband|brother|sister|family|mother|father|die[sd]?|dead|were killed|betray\w*|"
                        r"housecarls?|reward\w*|new|again|followed|watched)\b", re.I)
_PRESENT = re.compile(r"\b(stand(ing)?|you're|we're|you are|we are|that's where \w+) (right )?now\b|standing here", re.I)


# "you finished the main quest" after its first chapter, or Fahdon putting himself in the story ("I had to carry you off")
_WRONG_TURN = re.compile(r"\b(finished|completed|done with|through)\b.{0,25}\bmain (quest|story)\b|"
                         r"\bmain (quest|story)\b.{0,8}\b(finished|done|over|complete)\b|\b(I|I'\w+|[Ww]e|my|our)\b")


def can_tell(ev: Evidence) -> bool:
    return len(ev.chapters) > CHAPTERS_PER_PART


def parts_of(chapters: list[str]) -> list[list[str]]:
    n = len(chapters)
    k = min(MAX_PARTS, -(-n // CHAPTERS_PER_PART))
    cuts = [round(i * n / k) for i in range(k + 1)]
    return [chapters[a:b] for a, b in zip(cuts, cuts[1:])]


def messages(question: str, facts: list[str], spoiler_level: int, told: str) -> list[dict]:
    """One part. `told`: the story up to here, which the model continues (an assistant prefill). No chat history or
    pages: earlier short answers only teach it to be short again."""
    spoiler = SPOILER_LEVELS[max(0, min(spoiler_level, len(SPOILER_LEVELS) - 1))]
    return [{"role": "system", "content": system_prompt(spoiler, save_facts=facts)},
            {"role": "user", "content": f"{question.rstrip(' .?!')}. {ORDER}"},
            {"role": "assistant", "content": told}]


def tidy(text: str) -> str:
    """Whole sentences only, without closing chatter ("That's the road so far. Want the rest?"): the story goes on."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1 and not re.search(r"[.!?][\"')]*$", sentences[-1]):
        sentences.pop()                                   # cut off by the token limit
    return " ".join(s for i, s in enumerate(sentences) if i == 0 or not (s.endswith("?") or _CLOSING.search(s)))


def your_deeds(text: str, source: str) -> str:
    """"You escaped my execution" -> "your execution", wherever the journal says "your execution"."""
    return re.sub(r"\bmy (\w+)", lambda m: f"your {m[1]}" if f"your {m[1]}" in source else m[0], text)


def _stems(text: str) -> set[str]:
    return {w[:5].lower() for w in _WORD.findall(text)} - _COMMON


def faults(text: str, chapters: list[str], told: str = "", player: str = "", last: bool = False) -> list[str]:
    """What is wrong with one part: chapters left out, names or embellishments that aren't in them, and finished
    chapters told as if the player were still there."""
    out, said = [], _stems(text)
    for i, c in enumerate(chapters):
        others = set().union(*(_stems(x) for j, x in enumerate(chapters) if j != i))
        own = _stems(c) - others
        if len(said & own) < min(2, len(own)):
            out.append(f"left out: {c[:60]}")
    source = " ".join(chapters)               # not what was told before: he gave them "a new housecarl" in each later part
    known = {w[:5].lower() for w in _WORD.findall(source + " " + player)} | _ALWAYS_FINE
    out += [f"not in the journal: {n}" for n in set(_NAME.findall(text)) if n[:5].lower() not in known]
    out += [f"not in the journal: {w}" for w in {x.lower() for x in _EMBELLISH.findall(text)} if w not in source.lower()]
    if _WRONG_TURN.search(text):
        out.append("not the player's deeds, or cut short")
    if not last and _PRESENT.search(text):
        out.append("told as if still happening")
    return out


_CHAPTER = re.compile(r'^The quest "(.+?)" \((.+?)\): (.*)$', re.S)


def from_journal(chapters: list[str], first: bool = False) -> str:
    """The same chapters in the journal's words: plainer than his, but true."""
    out = []
    for i, c in enumerate(chapters):
        m = _CHAPTER.match(c)
        name, state, text = m.groups() if m else ("", "", c)
        text = _clip(text, JOURNAL_CHARS)
        if first and i == 0:
            out.append(f"From the beginning, then. {text}")
        elif not name:
            out.append(text)
        else:
            out.append(f"{'Then came' if state == 'finished' else 'Now you are on'} {name}. {text}")
    return " ".join(out)


def tell(engine, question: str, ev: Evidence, spoiler_level: int, stats, player: str = "") -> Iterator[str]:
    """Yields the story part by part, then where things stand now."""
    told = ""
    parts = parts_of(ev.chapters)
    for i, chapters in enumerate(parts):
        opening = OPENINGS[0] if i == 0 else OPENINGS[1 + (i - 1) % 2]
        msgs = messages(question, chapters, spoiler_level, f"{told} {opening}".strip())
        best, fewest = "", None
        for attempt in range(TRIES):
            text = "".join(engine.stream(msgs, temperature=0.3 + 0.15 * attempt, max_tokens=90 + 60 * len(chapters),
                                         stats=stats))
            part = your_deeds(tidy(opening + ("" if text[:1] in " ,.'’" else " ") + text), " ".join(chapters))
            wrong = len(faults(part, chapters, told, player, last=i == len(parts) - 1))
            if fewest is None or wrong < fewest:
                best, fewest = part, wrong
            if not wrong:
                break
        if fewest:           # the least bad try still told of "the dragon who had killed your family"
            best = from_journal(chapters, first=i == 0)
        yield (" " if told else "") + best
        told = f"{told} {best}".strip()
    if ev.story_now:
        yield " " + " ".join(ev.story_now)
