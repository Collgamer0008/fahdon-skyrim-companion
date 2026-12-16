"""Sentence-level streaming guards: block spoiler sentences and strip citation tags and markdown before display."""
from __future__ import annotations

import re
from typing import Iterable, Iterator

# Fahdon never cites, but a cloud model may still write [F1] or "[ L2]" out of habit
_CITE = re.compile(r"\[\s*(?:[FL]\d+)(?:\s*,\s*[FL]\d+)*\s*\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s*\[\s*[FL]\d+(?:\s*,\s*[FL]\d+)*\s*\])*\s+")
# gpt-oss models often cite with CJK lenticular brackets: 【L5】 -> [L5]
_BRACKETS = str.maketrans({"【": "[", "】": "]"})

SPOILER_PLACEHOLDER = "(A detail was hidden by your spoiler setting.)"
_INVISIBLE = {0x200B: None, 0x200C: None, 0x200D: None, 0x2060: None, 0xFEFF: None}


class StreamGuard:
    def __init__(self, blocked_names: Iterable[str]):
        names = sorted({n for n in blocked_names if n and len(n) > 3}, key=len, reverse=True)
        # case-sensitive: quest titles are capitalised; "awakening" in prose must not match "Awakening"
        self.blocked = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b") if names else None
        self.blocked_sentences = 0
        self.removed_tags = 0

    def _strip_tags(self, s: str) -> str:
        out, n = _CITE.subn("", s)
        if n:
            self.removed_tags += n
            out = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", out))
        return out

    def _check(self, sentence: str) -> str:
        if self.blocked and self.blocked.search(sentence):
            self.blocked_sentences += 1
            return SPOILER_PLACEHOLDER if self.blocked_sentences == 1 else ""
        # Plain text only: some fallback models add markdown emphasis (and invisible zero-width
        # characters, even inside citation tags) despite the prompt.
        sentence = sentence.translate(_INVISIBLE)
        return self._strip_tags(sentence).replace("**", "").replace("__", "")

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
