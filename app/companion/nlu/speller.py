"""Spelling correction against the game's own vocabulary (books + dialogue + names).

Fixes typos ("dwemr" -> "dwemer") and run-together words ("elderscrools" -> "elder scrolls") before
routing and search. Only words the game's texts don't know are touched, so lore names stay intact.
"""
from __future__ import annotations

import re
import sqlite3

from rapidfuzz import fuzz, process

MIN_LEN = 4             # shorter words are left alone
MIN_DOCS = 2            # vocabulary = terms that occur in at least this many passages
WORD_CUTOFF = 84        # similarity needed to replace a whole word
PART_CUTOFF = 80        # similarity needed for the second half of a split word
CLOSE_WHOLE = 90        # a whole-word match this close is preferred over splitting

_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")

# Words players use that Skyrim's texts don't ("recap" used to become "rec ap")
MODERN_WORDS = "recap playthrough app ai bro savegame questline storyline timeline"


class Speller:
    def __init__(self, vocabulary: dict[str, int]):
        self.freq = vocabulary
        self.words = list(vocabulary)

    @staticmethod
    def from_fts(db: sqlite3.Connection, extra_names: list[str] = ()) -> "Speller":
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.lore_vocab USING fts5vocab(main, lore_fts, 'row')")
        vocab = {t: d for t, d in db.execute("SELECT term, doc FROM temp.lore_vocab WHERE doc >= ?", (MIN_DOCS,))
                 if t.isalpha()}
        for name in (*extra_names, MODERN_WORDS):
            for w in _WORD.findall(name.lower()):
                vocab.setdefault(w, MIN_DOCS)
        return Speller(vocab)

    def _best(self, word: str, cutoff: int) -> str | None:
        """Closest vocabulary word; ties go to the word Skyrim's texts use most ("scrolls" over "schools")."""
        hits = process.extract(word, self.words, scorer=fuzz.ratio, score_cutoff=cutoff, limit=8)
        if not hits:
            return None
        top = max(h[1] for h in hits)
        return max((h for h in hits if h[1] >= top - 0.5), key=lambda h: self.freq[h[0]])[0]

    def _known(self, w: str) -> bool:
        """Known as-is, or a plural/possessive of a known word ("falmers", "miraak's")."""
        if w in self.freq:
            return True
        for suffix in ("'s", "es", "s"):
            if w.endswith(suffix) and w[:-len(suffix)] in self.freq:
                return True
        return False

    def correct_word(self, word: str) -> str:
        w = word.lower()
        if len(w) < MIN_LEN or self._known(w):
            return word
        # run-together words: "elderscrools" -> "elder" + fuzzy("scrools") = "elder scrolls"
        best_split, best_score = None, 0
        for i in range(3, len(w) - 1):
            left, right = w[:i], w[i:]
            if left not in self.freq:
                continue
            fixed = right if right in self.freq else self._best(right, PART_CUTOFF)
            if fixed:
                score = self.freq[left] + self.freq[fixed]
                if score > best_score:
                    best_split, best_score = f"{left} {fixed}", score
        whole = self._best(w, WORD_CUTOFF)
        if whole and fuzz.ratio(w, whole) >= CLOSE_WHOLE:
            return whole                    # a near-identical single word beats splitting
        if best_split and (not whole or fuzz.ratio(w, best_split.replace(" ", "")) >= fuzz.ratio(w, whole)):
            return best_split
        return whole or word

    def correct(self, text: str) -> str:
        return _WORD.sub(lambda m: self.correct_word(m.group(0)), text)
