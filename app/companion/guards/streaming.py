"""Sentence-level streaming guards: drop invalid citations and block spoiler sentences before display."""
from __future__ import annotations

import re
from typing import Iterable, Iterator

# tolerant of "[ L2]" / "[L2 ]" (gpt-oss writes these; see eval/answers)
_CITE = re.compile(r"\[\s*(?:[FL]\d+)(?:\s*,\s*[FL]\d+)*\s*\]")
_TAG = re.compile(r"[FL]\d+")
_SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s*\[\s*[FL]\d+(?:\s*,\s*[FL]\d+)*\s*\])*\s+")
# gpt-oss models often cite with CJK lenticular brackets: 【L5】 -> [L5]
_BRACKETS = str.maketrans({"【": "[", "】": "]"})

SPOILER_PLACEHOLDER = "(A detail was hidden by your spoiler setting.)"
_INVISIBLE = {0x200B: None, 0x200C: None, 0x200D: None, 0x2060: None, 0xFEFF: None}


class StreamGuard:
    def __init__(self, valid_tags: set[str], blocked_names: Iterable[str], hide_citations: bool = False):
        """`hide_citations`: keep track of which sources were cited but don't show the tags (in-game text)."""
        self.valid = valid_tags
        self.hide_citations = hide_citations
        names = sorted({n for n in blocked_names if n and len(n) > 3}, key=len, reverse=True)
        # case-sensitive: quest titles are capitalised; "awakening" in prose must not match "Awakening"
        self.blocked = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b") if names else None
        self.used_tags: list[str] = []
        self.blocked_sentences = 0
        self.removed_tags = 0

    def _fix_citations(self, s: str) -> str:
        def sub(m: re.Match) -> str:
            tags = _TAG.findall(m.group(0))
            ok = [t for t in tags if t in self.valid]
            self.removed_tags += len(tags) - len(ok)
            for t in ok:
                if t not in self.used_tags:
                    self.used_tags.append(t)
            return f"[{', '.join(ok)}]" if ok and not self.hide_citations else ""
        out = _CITE.sub(sub, s)
        if self.hide_citations:
            out = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", out))
        return out

    def _check(self, sentence: str) -> str:
        if self.blocked and self.blocked.search(sentence):
            self.blocked_sentences += 1
            return SPOILER_PLACEHOLDER if self.blocked_sentences == 1 else ""
        # Plain text only: some fallback models add markdown emphasis (and invisible zero-width
        # characters, even inside citation tags) despite the prompt.
        sentence = sentence.translate(_INVISIBLE)
        return self._fix_citations(sentence).replace("**", "").replace("__", "")

    def filter(self, deltas: Iterable[str]) -> Iterator[str]:
        buf = ""
        for d in deltas:
            buf += d.translate(_BRACKETS)
            while True:
                m = _SENTENCE_END.search(buf)
                if not m:
                    break
                sentence, buf = buf[:m.end()], buf[m.end():]
                out = self._check(sentence)
                if out:
                    yield out if out.endswith(("\n", " ")) else out + " "
        if buf.strip():
            out = self._check(buf)
            if out:
                yield out
