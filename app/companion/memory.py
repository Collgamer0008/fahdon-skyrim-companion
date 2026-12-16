"""Fahdon's memory of earlier talk: a rolling window of recent exchanges + compact, verified notes.

How it works (design agreed with the user; see eval/reports or the project notes):
  - The model sees the last WINDOW exchanges word for word (prompting/messages.HISTORY_TURNS).
  - When BATCH exchanges have fallen out of that window, a background job turns them into short notes
    ("The player named their horse Shadowmere Jr.") and drops them from the window store.
  - Notes are written by Groq, or, when Groq is unavailable, by the local model with its fine-tune switched OFF
    (plain Qwen3-4B, constrained to JSON). Every note is CHECKED against the lines it came from: names and
    numbers must appear there, and most of its content words too; anything else is thrown away.
  - Being SAID doesn't make it true: Fahdon gets lore and the player's journey wrong sometimes, and a note would turn
    that mistake into a memory. So a note about the player must be backed by the player's own lines, and a note about
    Fahdon is kept only if it is a promise or something he said he didn't know (worth_keeping).
  - Notes are append-only (never re-summarised, so errors can't compound). Over the size cap, the oldest notes
    of the least important kinds go first; promises, names and decisions stay longest.
  - Everything persists per character (%LOCALAPPDATA%/LLMCompanion/memory/<name>.json), so he remembers across
    play sessions, until the player tells him to forget (forget()).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable

def memory_root() -> Path:
    """FAHDON_MEMORY_DIR overrides it (the tests use a temporary folder, never the player's real memory)."""
    override = os.environ.get("FAHDON_MEMORY_DIR")
    return Path(override) if override else Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LLMCompanion" / "memory"

WINDOW = 12             # exchanges kept word for word (= what the prompt shows)
BATCH = 4               # compact once this many exchanges have fallen out of the window
MAX_BACKLOG = 24        # if compaction keeps failing, never keep more than this beyond the window
NOTES_CHARS = 1500      # ~400 tokens of notes in the prompt
KINDS = {"promise": 5, "name": 5, "decision": 4, "player": 4, "unknown": 3, "other": 2, "joke": 1}

NOTES_SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "array", "maxItems": 8, "items": {
        "type": "object",
        "properties": {"text": {"type": "string", "maxLength": 200},
                       "kind": {"type": "string", "enum": list(KINDS)},
                       "refs": {"type": "array", "items": {"type": "integer"}}},
        "required": ["text", "kind", "refs"]}}},
    "required": ["notes"],
}

SUMMARY_SYSTEM = ("You keep short, accurate notes about a conversation between a player and Fahdon, a companion in "
                  "Skyrim. Write only what the lines actually say. Never guess, never add details, never interpret.")
SUMMARY_PROMPT = """Notes already kept (do not repeat these):
{existing}

New lines (numbered by exchange):
{lines}

From the NEW lines only, write the notes worth remembering in later talks:
- promise: something Fahdon or the player promised or planned to do
- name: a name the player gave to something or someone (a horse, a house, a weapon)
- decision: a choice the player made (a side, a guild, a target)
- player: something the player said about themselves or their character
- unknown: something Fahdon said he didn't know
- joke: a running joke the player started
- other: anything else the player said that is clearly worth remembering
Rules:
- one short sentence per note, starting with "The player" or "Fahdon"
- call the player "the player" or "they", never "he" or "she" (you don't know their gender)
- keep the player's own tense: "I'm going to" -> "plans to", "I'm joining" -> "is joining"; don't turn plans into done deeds
- copy names and numbers exactly as written; refs = the exchange numbers the note comes from
- Fahdon can be wrong. Never note what he claims about himself, the world, its people or the player's journey. The
  only notes about Fahdon are his promises and what he said he didn't know
- a promise by Fahdon counts only if he can keep it by talking (warn, remind, tell, stay silent), not deeds in the
  world (send someone, fetch something, investigate)
- never quote Fahdon's lines; never note greetings, weather, jokes in passing, "ok"/"lol", or questions alone
- don't miss: names the player gave, promises by either of them, the player's choices and plans, facts about
  the player, things Fahdon said he didn't know
- if nothing is worth keeping, return no notes
Return JSON: {{"notes": [{{"text": "...", "kind": "...", "refs": [n]}}]}}"""

_CAP_OR_NUM = re.compile(r"\b[A-Z][\w'’-]*|\b\d[\d,.]*\b")
_WORD = re.compile(r"[a-z][a-z'’]+")
_FREE = {"the", "player", "players", "fahdon", "he", "she", "they", "it", "his", "her", "their", "i", "you",
         "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "that", "this", "was", "is", "are",
         "be", "been", "about", "from", "said", "says", "asked", "told", "will", "would", "wants", "want", "his",
         "has", "have", "had", "not", "did", "does", "do", "him", "them", "who", "what", "which", "when", "into",
         "named", "name", "called", "promised", "plans", "planned", "decided", "chose", "joked", "know", "knew",
         "didn't", "doesn't", "don't", "does't", "himself", "herself", "themselves", "also", "there", "then"}


def _stem(w: str) -> str:
    """Crude but enough to match "sided"/"siding", "wheels"/"wheel", "named"/"naming"."""
    for suf in ("ing", "ed", "es", "s", "ly", "er"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            break
    return w[:5]


def verify(note: str, source: str) -> bool:
    """Is every name/number in the note in the source lines, and are most of its content words there too?"""
    note = re.sub(r"\b([Pp]layer|[Ff]ahdon)['’]s\b", r"\1", note)        # "The player's horse": not a content word
    src = source.lower()
    for i, tok in enumerate(_CAP_OR_NUM.findall(note)):
        t = tok.lower().strip(".,")
        if t in _FREE or (i == 0 and t in ("the", "fahdon")):
            continue
        if t not in src:
            return False
    content = [w for w in _WORD.findall(note.lower()) if w not in _FREE and len(w) > 3]
    if not content:
        return False
    stems = {_stem(w) for w in _WORD.findall(src)}
    return sum(_stem(w) in stems for w in content) / len(content) >= 0.6


_PROMISES = re.compile(r"\b(promis\w*|swore|swears?|vow\w*|agree[sd]?|offer\w*|will|would)\b")
_UNKNOWNS = re.compile(r"\b(not know|didn't know|doesn't know|never knew|not sure|unsure|no idea|not remember|"
                       r"didn't remember|doesn't remember|couldn't (say|tell|remember))\b")


def worth_keeping(text: str, kind: str) -> bool:
    """May this note be kept at all? Notes are about the player; about Fahdon only promises and things he didn't
    know, never his claims ("Fahdon claims Hermaeus Mora is dead"), which would come back to him as true."""
    low = text.lower().replace("’", "'")
    if low.startswith(("the player", "player")):
        return True
    return low.startswith("fahdon") and bool((kind == "promise" and _PROMISES.search(low)) or
                                             (kind == "unknown" and _UNKNOWNS.search(low)))


def supported(text: str, kind: str, exchanges: list[dict]) -> bool:
    """worth_keeping + verify against the right speaker: the player's own lines for a note about the player."""
    if not worth_keeping(text, kind):
        return False
    if text.lower().startswith("fahdon"):
        return verify(text, "\n".join(f"{r['q']}\n{r['a']}" for r in exchanges))
    return verify(text, "\n".join(r["q"] for r in exchanges))


def _similar(a: str, b: str) -> bool:
    x, y = set(_WORD.findall(a.lower())) - _FREE, set(_WORD.findall(b.lower())) - _FREE
    return bool(x and y) and len(x & y) / len(x | y) >= 0.7


def _parse(text: str) -> dict | None:
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class Memory:
    def __init__(self, character: str, summarize: Callable[[list[dict]], str | None] | None = None,
                 root: Path | None = None, background: bool = True):
        self.character = character or "unknown"
        safe = re.sub(r"[^\w-]+", "_", self.character).strip("_") or "unknown"
        self.path = (root or memory_root()) / f"{safe}.json"
        self.summarize = summarize          # messages -> raw model text (None: no compaction, window only)
        self.background = background
        self.lock = threading.RLock()
        self._job: threading.Thread | None = None
        self.next_no = 1
        self.recent: list[dict] = []        # {"no", "q", "a"}: not yet compacted
        self.notes: list[dict] = []         # {"text", "kind", "refs", "at"}
        self.last_error = ""
        self._load()

    # ---- persistence ------------------------------------------------------------------------------------------
    def _load(self) -> None:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        self.next_no = int(d.get("next_no", 1))
        self.recent = [r for r in d.get("recent", []) if isinstance(r, dict) and "q" in r and "a" in r]
        # also drops notes saved before worth_keeping existed
        self.notes = [n for n in d.get("notes", []) if isinstance(n, dict) and n.get("text")
                      and worth_keeping(n["text"], n.get("kind", "other"))]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "character": self.character, "next_no": self.next_no,
                                   "recent": self.recent, "notes": self.notes}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    # ---- what the prompt uses ---------------------------------------------------------------------------------
    def history(self) -> list[tuple[str, str]]:
        with self.lock:
            return [(r["q"], r["a"]) for r in self.recent]

    def note_texts(self) -> list[str]:
        with self.lock:
            return [n["text"] for n in self.notes]

    # ---- updates ------------------------------------------------------------------------------------------------
    def record(self, question: str, answer: str) -> None:
        with self.lock:
            self.recent.append({"no": self.next_no, "q": question, "a": answer})
            self.next_no += 1
            self._save()
        if len(self.recent) - WINDOW >= BATCH:
            self.compact_soon()

    def log(self, question: str, answer: str, source: str = "app", model: str = "") -> None:
        """Full transcript, every exchange ever (for reviewing real talks; Fahdon never reads it). Not wiped by
        forget(): that clears what *he* remembers. Delete memory/transcripts/ to remove it."""
        path = self.path.parent / "transcripts" / f"{self.path.stem}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source, "model": model,
                                    "q": question, "a": answer}, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def drop_window(self) -> None:
        """Forget the word-for-word window without noting it (e.g. answers given under another spoiler level)."""
        with self.lock:
            self.recent.clear()
            self._save()

    def forget(self) -> None:
        """The player asked him to forget everything: window, notes and the file."""
        with self.lock:
            self.recent.clear()
            self.notes.clear()
            self.next_no = 1
            try:
                self.path.unlink()
            except OSError:
                pass

    def compact_soon(self) -> None:
        if self.summarize is None or (self._job and self._job.is_alive()):
            return
        if self.background:
            self._job = threading.Thread(target=self.compact, daemon=True)
            self._job.start()
        else:
            self.compact()

    def compact(self) -> int:
        """Turn the exchanges that fell out of the window into verified notes. Returns notes added (-1: failed)."""
        with self.lock:
            spill = self.recent[:max(0, len(self.recent) - WINDOW)]
            existing = [n["text"] for n in self.notes]
        if not spill or self.summarize is None:
            return 0
        lines = "\n".join(f"[{r['no']}] Player: {r['q']}\n[{r['no']}] Fahdon: {r['a']}" for r in spill)
        msgs = [{"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": SUMMARY_PROMPT.format(
                    existing="\n".join(f"- {t}" for t in existing) or "(none)", lines=lines)}]
        try:
            raw = self.summarize(msgs)
        except Exception as e:              # both engines down: keep the lines, try again after the next turn
            raw, self.last_error = None, f"{e.__class__.__name__}: {e}"
        data = _parse(raw) if raw else None
        with self.lock:
            if data is None:
                if len(self.recent) > WINDOW + MAX_BACKLOG:       # never let the store grow without bound
                    del self.recent[:len(self.recent) - WINDOW - MAX_BACKLOG]
                    self._save()
                return -1
            nos = {r["no"] for r in spill}
            added = 0
            for n in data.get("notes") or []:
                text = re.sub(r"\s+", " ", str(n.get("text", ""))).strip()
                kind = n.get("kind") if n.get("kind") in KINDS else "other"
                if not text or len(text) > 220 or not supported(text, kind, spill):
                    continue
                if any(_similar(text, m["text"]) for m in self.notes):
                    continue
                refs = [r for r in n.get("refs") or [] if isinstance(r, int) and r in nos] or sorted(nos)[:1]
                self.notes.append({"text": text, "kind": kind, "refs": refs, "at": int(time.time())})
                added += 1
            self._prune()
            done = {r["no"] for r in spill}
            self.recent = [r for r in self.recent if r["no"] not in done]
            self._save()
            return added

    def _prune(self) -> None:
        while sum(len(n["text"]) + 3 for n in self.notes) > NOTES_CHARS and self.notes:
            victim = min(range(len(self.notes)),
                         key=lambda i: (KINDS.get(self.notes[i]["kind"], 2), self.notes[i].get("at", 0), i))
            del self.notes[victim]

    def wait(self, timeout: float = 60.0) -> None:
        if self._job:
            self._job.join(timeout)


def make_summarizer(local, groq) -> Callable[[list[dict]], str | None]:
    """Groq first: in the accuracy test (eval/memory) its notes were all true and kept 15/16 planted facts, while
    the local 4B model (fine-tune switched off) invented small details. The local model is the fallback when Groq
    is unavailable (no key, offline, rate-limited), with its output constrained to the notes JSON."""
    def summarize(msgs: list[dict]) -> str | None:
        if groq is not None:
            try:
                text = "".join(groq.stream(msgs, temperature=0.1, max_tokens=700))
                if _parse(text) is not None:
                    return text
            except Exception:
                pass
        if local is not None and local.available():
            return local.complete(msgs, temperature=0.1, max_tokens=500, lora_scale=0.0,
                                  extra={"response_format": {"type": "json_schema", "json_schema": {
                                      "name": "notes", "schema": NOTES_SCHEMA}}})
        return None
    return summarize
