"""Fahdon's worn-out phrases. The model sees its own recent answers and copies their habits ("...Keep walking.", "are you
testing me?"), so a stock phrase he used lately is dropped from new answers and from the answers he is shown."""
from __future__ import annotations

import re
from typing import Iterable, Iterator

RECENT = 6              # answers looked back on
STOCK = [re.compile(p, re.I) for p in (
    r"\bkeep (on )?(walking|moving|going)\b|\bkeep up( the pace)?\b|\bstart walking\b",
    r"\btesting me\b",
    r"\b(what's|what is) on your mind\b",
    r"\bask me (something|about something|anything)\b",
    r"\bkeep your (eyes|wits|hands)\b",
    r"\b(i'd|i would) rather not\b",
    r"\b(want|shall we|ready|are you going) (to )?(go on|go|get (going|moving)|move on|keep)\b.*\?",
)]
_DOTS = re.compile(r"^\s*(\.{3}|…)\s*")


def _used(text: str) -> set[int]:
    text = text.replace("’", "'")
    return {i for i, rx in enumerate(STOCK) if rx.search(text)}


def worn_out(sentence: str, recent: list[str]) -> bool:
    used = _used(sentence)
    return bool(used) and bool(used & set().union(*(_used(a) for a in recent[-RECENT:])) if recent else False)


def _no_dots(sentence: str) -> str:
    s = _DOTS.sub("", sentence)
    return s[:1].upper() + s[1:] if s != sentence else sentence


def fresh(sentences: Iterable[str], recent: list[str]) -> Iterator[str]:
    """Drops sentences with a stock phrase used in the last answers or already in this one, and the "..." he opens
    sentences with. If nothing else was said, the first dropped sentence is used after all: never an empty answer."""
    seen, held, said = list(recent[-RECENT:]), "", False
    for s in sentences:
        if worn_out(s, seen):
            held = held or s
            continue
        said = said or bool(s.strip())
        seen.append(s)
        yield _no_dots(s)
    if not said and held:
        yield _no_dots(held)


def for_history(answer: str) -> str:
    """An earlier answer as he is shown it again: without the stock phrases, unless it was nothing else."""
    parts = re.split(r"(?<=[.!?])\s+", answer.strip())
    kept = [_no_dots(p) for p in parts if not _used(p)]
    return " ".join(kept) if kept else answer
