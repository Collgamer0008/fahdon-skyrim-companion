"""UESP lore pack: build lore passages from a UESP wiki XML dump (Lore: namespace only).

Source: the weekly "current" dump UESP publishes for download (dumps.uesp.net). Text is
CC BY-SA 2.5 (https://en.uesp.net/wiki/UESPWiki:Copyrights): every passage keeps its article
title and URL so answers can credit it.

What is kept: UESP's own encyclopedia articles (gods, races, places, people, events).
What is skipped:
  - {{Lore Book}} pages: transcripts of Bethesda's in-game books, which are Bethesda's text, not
    UESP's (and Skyrim's own books already come from the player's game files)
  - redirects, disambiguation, index and list pages, stubs
Spoilers: passages about the events of Skyrim itself (4E 201/202, the Last Dragonborn) are tagged
so the spoiler filter only uses them at the "full" level.
"""
from __future__ import annotations

import gzip
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import mwparserfromhell

from .corpus import Document

LORE_NS = "130"
WIKI_URL = "https://en.uesp.net/wiki/"
LICENSE = "CC BY-SA 2.5"
PACK_VERSION = 1

MIN_SECTION_WORDS = 40
MIN_ARTICLE_WORDS = 60
SKIP_SECTIONS = {"see also", "references", "notes", "gallery", "external links", "books", "appearances",
                 "bibliography", "sources", "related", "trivia"}
SKIP_TITLE = re.compile(r"^Lore:(Books|Books by|List of|Appendix|Index|Timeline/|Calendar/|Maps?/)|/(Archive|Sandbox)",
                        re.IGNORECASE)
SKIP_TEMPLATES = re.compile(r"\{\{\s*(Lore Book|Disambig|Disambiguation|Lore Index|Book Header)\b", re.IGNORECASE)
# Passages describing what happens in Skyrim's own story (the player's journey) are spoilers.
SKYRIM_EVENTS = re.compile(r"\b4E\s*20[12]\b|\bLast Dragonborn\b", re.IGNORECASE)
SPOILER_TAG = "UESP:SKYRIM_EVENTS"

_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.MULTILINE)
_BLANKS = re.compile(r"\n{3,}")


@dataclass
class PackInfo:
    dump: str
    articles: int
    passages: int
    built_at: str
    license: str = LICENSE
    version: int = PACK_VERSION


# Inline templates whose words belong in the sentence: {{Year|3E 38}} -> "3E 38", {{Lore Link|Dwemer}} -> "Dwemer".
_INLINE_TEMPLATES = {"year", "lore link", "book link", "item link", "ll", "bl", "sic", "nowrap", "small", "nobr",
                     "faction"}
_NON_TEXT_LINKS = ("file:", "image:", "category:", "media:")
_INCLUDEONLY = re.compile(r"<includeonly>.*?</includeonly>", re.DOTALL | re.IGNORECASE)
_WRAPPER_TAGS = re.compile(r"</?(noinclude|onlyinclude)\s*/?>", re.IGNORECASE)


def _template_text(tmpl) -> str | None:
    """Replacement text for a template, or None to drop it."""
    name = str(tmpl.name).strip().lower()
    if name in _INLINE_TEMPLATES:
        param = "2" if tmpl.has("2") and name in ("lore link", "book link", "item link", "ll", "bl") else "1"
        return tmpl.get(param).value.strip_code().strip() if tmpl.has(param) else ""
    if name.startswith("quote") and tmpl.has(1):
        return f"\n\"{tmpl.get(1).value.strip_code().strip()}\"\n"
    return None                     # infoboxes, navigation, references, notes


_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)


def _plain(wikitext: str) -> str:
    wikitext = _BR.sub("\n", _WRAPPER_TAGS.sub("", _INCLUDEONLY.sub("", wikitext)))
    code = mwparserfromhell.parse(wikitext)
    for tmpl in code.filter_templates(recursive=False):
        repl = _template_text(tmpl)
        try:
            if repl is None:
                code.remove(tmpl)
            else:
                code.replace(tmpl, repl)
        except ValueError:
            pass
    for link in code.filter_wikilinks(recursive=False):
        if str(link.title).strip().lower().startswith(_NON_TEXT_LINKS):
            try:
                code.remove(link)
            except ValueError:
                pass
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).lower() in ("ref", "gallery", "table", "references"):
            try:
                code.remove(tag)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ([,.;:])", r"\1", text)
    return _BLANKS.sub("\n\n", text).strip()


def _sections(wikitext: str) -> Iterator[tuple[str, str]]:
    """(section heading, wikitext) pairs; the lead section has heading ''."""
    pos, heading = 0, ""
    for m in _HEADING.finditer(wikitext):
        yield heading, wikitext[pos:m.start()]
        heading, pos = m.group(2).strip(), m.end()
    yield heading, wikitext[pos:]


def iter_lore_articles(dump: Path) -> Iterator[tuple[str, str]]:
    """(title, wikitext) for Lore: articles in the dump, streaming (constant memory)."""
    for _event, el in ET.iterparse(str(dump), events=("end",)):
        if not el.tag.endswith("}page"):
            continue
        if el.findtext("{*}ns") == LORE_NS and el.find("{*}redirect") is None:
            title = el.findtext("{*}title") or ""
            text = el.findtext("{*}revision/{*}text") or ""
            if title and not SKIP_TITLE.search(title) and not SKIP_TEMPLATES.search(text[:600]):
                yield title, text
        el.clear()


def build_pack(dump: Path, out: Path, progress=print) -> PackInfo:
    """Read the dump once and write the processed pack (gzip JSON lines). Takes about a minute."""
    t0 = time.time()
    articles = passages = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for title, wikitext in iter_lore_articles(dump):
            name = title.split(":", 1)[1]
            kept = 0
            rows = []
            for heading, body in _sections(wikitext):
                if heading.lower() in SKIP_SECTIONS:
                    continue
                text = _plain(body)
                if len(text.split()) < MIN_SECTION_WORDS:
                    continue
                rows.append({"title": name, "section": heading, "text": text,
                             "url": WIKI_URL + title.replace(" ", "_"),
                             "spoiler": bool(SKYRIM_EVENTS.search(text))})
                kept += len(text.split())
            if kept < MIN_ARTICLE_WORDS:
                continue
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            articles += 1
            passages += len(rows)
            if articles % 1000 == 0:
                progress(f"UESP pack: {articles:,} articles…")
    info = PackInfo(dump.name, articles, passages, time.strftime("%Y-%m-%d %H:%M"))
    with gzip.open(tmp, "at", encoding="utf-8") as f:
        f.write(json.dumps({"__pack__": info.__dict__}) + "\n")
    tmp.replace(out)
    progress(f"UESP pack built: {articles:,} articles, {passages:,} passages in {time.time() - t0:.0f} s")
    return info


def load_pack(path: Path) -> tuple[list[Document], PackInfo | None]:
    """Pack rows -> lore documents (one per article section)."""
    docs: list[Document] = []
    info = None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if "__pack__" in row:
                info = PackInfo(**row["__pack__"])
                continue
            label = row["title"] + (f" — {row['section']}" if row["section"] else "")
            # formkey slot carries the article URL so citations can link back to UESP
            doc = Document((row["url"], len(docs)), "uesp", label, "UESP", row["text"],
                           quest=SPOILER_TAG if row["spoiler"] else None, quest_name=None)
            docs.append(doc)
    return docs, info
