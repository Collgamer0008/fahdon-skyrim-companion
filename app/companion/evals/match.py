"""Answer matching for short factual answers: normalisation and alias search."""
from __future__ import annotations

import re
import unicodedata

_ARTICLES = re.compile(r"\b(the|a|an)\b")
_NONWORD = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")
_STOP = set("the a an of in on at to and or is was were be by for with from as that this it its".split())


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = _NONWORD.sub(" ", s.lower())
    return _WS.sub(" ", _ARTICLES.sub(" ", s)).strip()


def contains(text: str, phrase: str) -> bool:
    """Whole-word containment after normalisation."""
    p = norm(phrase)
    return bool(p) and f" {p} " in f" {norm(text)} "


def any_alias(text: str, aliases: list[str]) -> bool:
    return any(contains(text, a) for a in aliases if a and len(norm(a)) >= 2)


def content_tokens(s: str) -> list[str]:
    return [t for t in norm(s).split() if t not in _STOP]


def supported(answer: str, passage: str, min_overlap: float = 0.6) -> bool:
    """Is a short answer stated in the passage (verbatim, or most of its content words)?"""
    if contains(passage, answer):
        return True
    toks = content_tokens(answer)
    if not toks:
        return False
    ptoks = set(content_tokens(passage))
    return sum(t in ptoks for t in toks) / len(toks) >= min_overlap
