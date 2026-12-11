"""Build lore passages from the player's game files (books, notes, loading screens)."""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass

from ..formats.gamedata import GameData
from ..formats.plugin import Plugin, zstring

BOOK_FLAG_SKILL = 0x01
BOOK_FLAG_SPELL = 0x04

_TAG = re.compile(r"<[^>]+>")
_PAGEBREAK = re.compile(r"\[pagebreak\]", re.IGNORECASE)
_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")

TARGET_TOKENS = 320      # approx. words*1.3; we chunk by words below
CHUNK_WORDS = 250
OVERLAP_WORDS = 40


@dataclass
class Document:
    formkey: tuple[str, int]
    kind: str                # "book" | "note" | "loading_screen" | "dialogue"
    title: str
    plugin: str
    text: str
    speaker: str | None = None
    quest: str | None = None         # quest EditorID (spoiler tag)
    quest_name: str | None = None

    @property
    def key(self) -> str:
        base = f"{self.formkey[1]:06X}:{self.formkey[0]}"
        return f"{base}@{self.quest}" if self.quest else base


@dataclass
class Chunk:
    id: str
    formkey: tuple[str, int]
    kind: str
    title: str
    plugin: str
    part: int
    parts: int
    text: str                # body only
    header: str              # contextual header, prepended for indexing
    speaker: str | None = None
    quest: str | None = None

    @property
    def indexed_text(self) -> str:
        return f"{self.header}\n{self.text}"


def clean_book_text(raw: str) -> str:
    t = raw.replace("\r\n", "\n")
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(r"</?p[^>]*>", "\n", t, flags=re.IGNORECASE)
    t = _PAGEBREAK.sub("\n", t)
    t = _TAG.sub("", t)
    t = html.unescape(t)
    t = _WS.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return _BLANKS.sub("\n\n", t).strip()


def extract_documents(gd: GameData, load_order: list[str]) -> list[Document]:
    docs: dict[tuple[str, int], Document] = {}
    for name in load_order:
        plugin = gd.plugin(name)
        if plugin is None:
            continue
        for rec in plugin.records({"BOOK", "LSCR"}):
            fk = plugin.formkey(rec.formid)
            if rec.type == "BOOK":
                title = gd.lstring(plugin, rec.first("FULL")) or ""
                text = gd.lstring(plugin, rec.first("DESC")) or ""
                text = clean_book_text(text)
                if len(text) < 40 or not title:
                    continue
                kind = "note" if _is_note(plugin, rec) else "book"
                docs[fk] = Document(fk, kind, title, name, text)
            else:
                text = gd.lstring(plugin, rec.first("DESC")) or ""
                text = clean_book_text(text)
                if len(text) < 30:
                    continue
                docs[fk] = Document(fk, "loading_screen", "Loading screen", name, text)
    return list(docs.values())


def _is_note(plugin: Plugin, rec) -> bool:
    # Notes use a note-style model/inventory art; approximate via the model path.
    model = rec.first("MODL")
    return bool(model and b"note" in model.lower())


def dedupe(docs: list[Document]) -> list[Document]:
    seen: dict[str, Document] = {}
    for d in docs:
        h = hashlib.sha1(d.text.encode("utf-8")).hexdigest()
        if h not in seen:
            seen[h] = d
    return list(seen.values())


def chunk_document(d: Document) -> list[Chunk]:
    paras = [p for p in d.text.split("\n") if p.strip()]
    words_total = sum(len(p.split()) for p in paras)
    pieces: list[str] = []
    if words_total <= CHUNK_WORDS * 1.5:
        pieces = ["\n".join(paras)]
    else:
        cur: list[str] = []
        cur_words = 0
        for p in paras:
            w = len(p.split())
            if cur and cur_words + w > CHUNK_WORDS:
                pieces.append("\n".join(cur))
                # overlap: carry trailing paragraphs up to OVERLAP_WORDS
                carry: list[str] = []
                carry_words = 0
                for q in reversed(cur):
                    qw = len(q.split())
                    if carry_words + qw > OVERLAP_WORDS:
                        break
                    carry.insert(0, q)
                    carry_words += qw
                cur, cur_words = carry, carry_words
            cur.append(p)
            cur_words += w
        if cur:
            pieces.append("\n".join(cur))

    out = []
    n = len(pieces)
    for i, body in enumerate(pieces):
        part = f" — part {i + 1}/{n}" if n > 1 else ""
        if d.kind == "dialogue":
            about = f', quest "{d.quest_name}"' if d.quest_name else ""
            header = f"[Dialogue: {d.speaker}{about}{part} | {d.plugin}]"
        elif d.kind == "loading_screen":
            header = f"[Loading screen | {d.plugin}]"
        elif d.kind == "uesp":
            header = f"[UESP wiki: {d.title}{part} | {d.plugin}]"
        else:
            label = "Book" if d.kind == "book" else "Note"
            header = f'[{label} "{d.title}"{part} | {d.plugin}]'
        out.append(Chunk(f"{d.key}#{i}", d.formkey, d.kind, d.title, d.plugin, i + 1, n, body, header,
                         d.speaker, d.quest))
    return out
