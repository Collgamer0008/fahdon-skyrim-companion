"""Rule-based answer checks shared by the answer eval (eval/answers) and the fine-tune eval (finetune/evaluate.py).

No LLM calls here: everything is deterministic and fast, so it can run on every answer. The LLM judge
(judge.py) covers what rules can't (faithfulness, tone).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_TAG_GROUP = re.compile(r"\[\s*((?:[FL]\d+)(?:\s*,\s*[FL]\d+)*)\s*\]")
# curly quotes and gpt-oss's 【L1】 brackets -> plain ASCII before any check
_NORMALIZE = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "【": "[", "】": "]",
                            " ": " ", " ": " ", "‑": "-"})


def normalize(text: str) -> str:
    return text.translate(_NORMALIZE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(A-Z])")
_NAME = re.compile(r"\b[A-Z][a-z'\-]+(?:[ \-](?:of |the |de |ap |gro-|gra-|at-)?[A-Z][a-z'\-]+)*")

# Phrases the system prompt forbids ("weave sources into speech, never say 'according to the facts'")
BANNED_PHRASES = [
    "according to the facts", "according to the evidence", "the evidence says", "the evidence shows",
    "based on the provided", "provided passages", "provided context", "as an ai", "language model",
    "i am an ai", "i'm an ai", "<facts>", "<lore>",
]
_MARKDOWN = re.compile(r"(^#{1,6}\s)|(\*\*[^*]+\*\*)|(^\s*\|.*\|\s*$)", re.MULTILINE)

# How an honest "I don't know" sounds in Fahdon's voice (and in plain assistant speak)
_REFUSAL = re.compile(
    r"\b(i (don'?t|do not|wouldn'?t) know|i('m| am) not sure|i can'?t (say|tell)|i cannot (say|tell)|"
    r"(are|is) silent (on|about)|can'?t help (you )?with|that'?s beyond me|beyond tamriel|"
    r"i (don'?t|do not) see\b[^.]{0,60}\b(mentioned|mentions?|figures?|records?|anything)|"
    r"i (don'?t|do not) (have|find|see) any(thing)?\b[^.]{0,40}\b(records?|mentions?|figures?|numbers?|words?|details?|information)|"
    r"(nothing|no word|no mention|no record|naught) (in|of|about)|"
    r"(the )?(books|texts|scrolls|passages|tales|songs)( i have| i know)? (don'?t|do not|never) (say|mention|speak|tell)|"
    r"(don'?t|do not) (have|hold|carry) (anything|any word|a record|that)|"
    r"haven'?t (heard|read|seen) (anything|of)|no tale|isn'?t (in|written)|not (written|recorded) (in|anywhere)|"
    r"only know (skyrim|tamriel|of skyrim)|beyond what i know|outside (of )?what i know)\b",
    re.IGNORECASE)

# Capitalised words that are never "invented names"
_COMMON_CAPS = {
    "I", "I'm", "I've", "I'd", "I'll", "The", "A", "An", "And", "But", "Or", "So", "Yet", "If", "As", "At", "In", "On",
    "Of", "To", "For", "From", "By", "With", "It", "Its", "It's", "He", "She", "They", "We", "You", "Your", "Our",
    "His", "Her", "Their", "This", "That", "These", "Those", "There", "Here", "What", "Who", "Why", "When", "Where",
    "How", "Some", "Many", "Most", "One", "Two", "Three", "Ah", "Aye", "Well", "Now", "Then", "Still", "Yes", "No",
    "Not", "Once", "Long", "Legend", "According", "Old", "Folk", "Some", "Even", "Ask", "Look", "Tell", "Let",
    "Fahdon", "Skyrim", "Tamriel", "Nirn", "Dragonborn", "Dovahkiin", "UESP", "Mundus",
}


@dataclass
class CheckResult:
    sentences: int = 0
    words: int = 0
    cited_tags: list[str] = field(default_factory=list)
    invalid_tags: list[str] = field(default_factory=list)
    has_citation: bool = False
    refusal: bool = False
    banned_phrases: list[str] = field(default_factory=list)
    markdown: bool = False
    too_long: bool = False
    unsupported_names: list[str] = field(default_factory=list)
    must_include_missing: list[str] = field(default_factory=list)
    must_not_hits: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def strip_tags(text: str) -> str:
    return _TAG_GROUP.sub("", normalize(text)).replace("  ", " ").strip()


def sentences(text: str) -> list[str]:
    t = strip_tags(text).strip()
    return [s for s in _SENT_SPLIT.split(t) if s.strip()] if t else []


def cited_tags(text: str) -> list[str]:
    tags: list[str] = []
    for grp in _TAG_GROUP.findall(normalize(text)):
        for t in grp.split(","):
            t = t.strip()
            if t not in tags:
                tags.append(t)
    return tags


def is_refusal(text: str) -> bool:
    """Does the answer say (somewhere) that it doesn't know / it isn't in the sources?"""
    return bool(_REFUSAL.search(strip_tags(text)))


def unsupported_names(answer: str, evidence: str, question: str = "", extra_known: set[str] | None = None) -> list[str]:
    """Capitalised names in the answer that appear nowhere in the evidence or the question.

    A cheap hallucination signal: a grounded answer about Tamriel rarely needs a proper noun the sources never
    mention. Sentence-initial ordinary words are skipped via _COMMON_CAPS; multi-word names count once."""
    known_text = normalize(f"{evidence}\n{question}").lower()
    known = {w.lower() for w in (extra_known or set())}
    out: list[str] = []
    text = strip_tags(answer)
    for m in _NAME.finditer(text):
        name = re.sub(r"'s$", "", m.group(0).strip())          # possessive: "Thalmor's" -> "Thalmor"
        parts = [p for p in re.split(r"[ \-]", name) if p and p[0].isupper() and p not in _COMMON_CAPS]
        if not parts:
            continue
        before = text[:m.start()].rstrip()
        if len(parts) == 1 and " " not in name and (not before or before[-1] in ".!?:;\"'“(—"):
            continue                    # one capitalised word opening a sentence is usually just a word ("Scholars")
        # a name is supported if the full span or each of its capitalised parts occurs in the sources
        if name.lower() in known_text or name.lower() in known:
            continue
        if all(p.lower() in known_text or p.lower() in known for p in parts):
            continue
        clean = " ".join(parts)
        if clean not in out:
            out.append(clean)
    return out


def check_answer(answer: str, *, valid_tags: set[str] | None = None, evidence: str = "", question: str = "",
                 max_sentences: int = 6, max_words: int = 140, must_include: list | None = None,
                 must_not: list[str] | None = None, extra_known: set[str] | None = None) -> CheckResult:
    """All rule checks for one answer.

    must_include: list of alternatives; each item is a string or a list of strings (any of which satisfies it).
    must_not:     strings that must not appear (e.g. spoilers at a low spoiler level)."""
    r = CheckResult()
    answer = normalize(answer)
    plain = strip_tags(answer)
    low = plain.lower()
    r.sentences = len(sentences(answer))
    r.words = len(plain.split())
    r.cited_tags = cited_tags(answer)
    r.has_citation = bool(r.cited_tags)
    if valid_tags is not None:
        r.invalid_tags = [t for t in r.cited_tags if t not in valid_tags]
    r.refusal = is_refusal(answer)
    r.banned_phrases = [p for p in BANNED_PHRASES if p in answer.lower()]
    r.markdown = bool(_MARKDOWN.search(answer))
    r.too_long = r.sentences > max_sentences or r.words > max_words
    if evidence:
        r.unsupported_names = unsupported_names(answer, evidence, question, extra_known)
    for item in must_include or []:
        alts = [item] if isinstance(item, str) else list(item)
        if not any(a.lower() in low for a in alts):
            r.must_include_missing.append(" | ".join(alts))
    r.must_not_hits = [s for s in (must_not or []) if s.lower() in low]
    return r


def style_ok(r: CheckResult) -> bool:
    """Persona/format rules from system.txt: no banned phrases, no markdown, short."""
    return not (r.banned_phrases or r.markdown or r.too_long)
